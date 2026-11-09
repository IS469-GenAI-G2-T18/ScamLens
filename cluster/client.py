"""Talks to the SMU cluster from the laptop over SSH: uploads, Slurm jobs and the tunnel to the LLM server.

The password or key passphrase is only used to log in; it is never stored.
All cluster work lives in ~/scratch/scamlens. Only jobs named scamlens-* are ever listed or cancelled.
"""
import hashlib
import json
import math
import re
import select
import shlex
import shutil
import socketserver
import stat
import threading
from collections.abc import Collection
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path, PurePosixPath

import paramiko

KNOWN_HOSTS = Path.home() / ".ssh" / "known_hosts"
SCRIPTS = ("finetune.py", "finetune.sbatch", "serve_llm.sbatch", "setup_finetune.sh",
           "quick_score_train.py", "quick_score.sbatch")
SERVE_JOB = "scamlens-llm"
FINETUNE_JOB = "scamlens-finetune"
QSCORE_JOB = "scamlens-qscore"   # quick_score BERT training, kept apart from the LLM runs
SERVER_PORT = 8000  # the laptop end of the tunnel by default, and the node end for jobs that predate "Port:"
# The venvs were built with this module loaded, and its python needs the module's libpython3.12.so to start.
# Keep it the same as the `module load` lines in the .sbatch and setup scripts.
PYTHON_MODULE = "Python/3.12.8-GCCcore-13.3.0"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")  # becomes a folder, a job setting and a model name
MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
HF_TOKEN_RE = re.compile(r"^hf_[A-Za-z0-9]{20,}$")
GPU_RE = re.compile(r"^[a-z0-9_]+$")
GPUS = ("a40", "l40s")  # see cluster/serve_llm.sbatch
# Where setup_finetune.sh downloads base models. Left for the cluster's shell to fill in, like the scripts do.
HF_HUB = '"${HF_HOME:-$HOME/scratch/hf}/hub"'
SCHEDULERS = ("linear", "cosine", "constant", "constant_with_warmup")
MAX_LORA_RANK = 64      # must match --max-lora-rank in serve_llm.sbatch, or vLLM refuses the adapter
# field -> (lowest, highest). The API sends this table to the form, so both check the same limits.
PARAM_LIMITS = {
    "epochs": (0.1, 20), "lr": (1e-6, 1e-2), "batch_size": (1, 32), "grad_accum": (1, 32),
    "max_length": (128, 8192), "warmup_ratio": (0, 0.5), "weight_decay": (0, 1),
    "lora_r": (1, MAX_LORA_RANK), "lora_alpha": (1, 256), "lora_dropout": (0, 0.5),
    "val_ratio": (0, 0.5), "seed": (0, 2**31 - 1), "hours": (1, 24),
}
CLASS_WEIGHTS = ("balanced", "none")
# quick_score settings. BERT trains on the cluster; TF-IDF trains on the laptop inside the web app.
QS_LIMITS = {
    "bert": {"epochs": (0.1, 20), "lr": (1e-6, 1e-3), "batch_size": (1, 128), "max_length": (16, 512),
             "warmup_ratio": (0, 0.5), "weight_decay": (0, 1), "val_ratio": (0, 0.5), "seed": (0, 2**31 - 1),
             "hours": (1, 24)},
    "tfidf": {"max_word_features": (100, 50000), "max_char_features": (100, 50000), "l2_c": (0.01, 100),
              "lr": (0.001, 5), "steps": (10, 5000), "prior_blend": (0, 1), "sg_weight": (1, 100),
              "val_ratio": (0, 0.5), "seed": (0, 2**31 - 1)},
}


class ClusterError(Exception):
    """Something the user should read, such as a failed command or login."""


class UnknownHostKey(ClusterError):
    """First connection to this host. The user must confirm the fingerprint, as ssh would ask."""

    def __init__(self, fingerprint: str):
        super().__init__(f"Unknown host key {fingerprint}")
        self.fingerprint = fingerprint


@dataclass
class FinetuneParams:
    """Every setting of one training run. Creating one checks it. Uploaded as runs/<name>/params.json."""
    epochs: float = 3
    lr: float = 2e-4
    batch_size: int = 4
    grad_accum: int = 1
    max_length: int = 1024
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    scheduler: str = "linear"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    val_ratio: float = 0.1
    seed: int = 42
    gpu: str = "a40"
    hours: int = 8

    def __post_init__(self):
        _check_limits(self, PARAM_LIMITS)
        if self.scheduler not in SCHEDULERS:
            raise ClusterError(f"scheduler must be one of {', '.join(SCHEDULERS)}, not {self.scheduler!r}.")
        if not isinstance(self.gpu, str) or not GPU_RE.match(self.gpu):
            raise ClusterError(f"Not a valid GPU type: {self.gpu!r}")

    @classmethod
    def from_dict(cls, data: dict) -> "FinetuneParams":
        _refuse_unknown(cls, data)
        return cls(**data)


def _check_limits(params, limits: dict) -> None:
    """Every field in limits must be a number in its range. Whole-number fields are stored as int."""
    for f in fields(params):
        value = getattr(params, f.name)
        if f.name in limits:
            low, high = limits[f.name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ClusterError(f"{f.name} must be a number, not {value!r}.")
            if not low <= value <= high:  # also refuses NaN
                raise ClusterError(f"{f.name} must be between {low} and {high}, not {value}.")
            if f.type is int:
                if value != int(value):
                    raise ClusterError(f"{f.name} must be a whole number, not {value}.")
                setattr(params, f.name, int(value))


def _refuse_unknown(cls, data: dict) -> None:
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ClusterError(f"Unknown settings: {', '.join(sorted(unknown))}")


@dataclass
class BertParams:
    """quick_score BERT settings. Creating one checks it. Uploaded as qs_runs/<name>/params.json."""
    base_model: str = "google-bert/bert-base-uncased"
    epochs: float = 3
    lr: float = 2e-5
    batch_size: int = 16
    max_length: int = 128
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    scheduler: str = "linear"
    class_weights: str = "balanced"
    val_ratio: float = 0.1
    seed: int = 42
    gpu: str = "a40"
    hours: int = 2

    def __post_init__(self):
        _check_limits(self, QS_LIMITS["bert"])
        if not isinstance(self.base_model, str):
            raise ClusterError(f"Not a valid model name: {self.base_model!r}")
        _check_model(self.base_model)
        if self.scheduler not in SCHEDULERS:
            raise ClusterError(f"scheduler must be one of {', '.join(SCHEDULERS)}, not {self.scheduler!r}.")
        if self.class_weights not in CLASS_WEIGHTS:
            raise ClusterError(f"class_weights must be one of {', '.join(CLASS_WEIGHTS)}, not {self.class_weights!r}.")
        if not isinstance(self.gpu, str) or not GPU_RE.match(self.gpu):
            raise ClusterError(f"Not a valid GPU type: {self.gpu!r}")

    @classmethod
    def from_dict(cls, data: dict) -> "BertParams":
        _refuse_unknown(cls, data)
        return cls(**data)


@dataclass
class TfidfParams:
    """quick_score TF-IDF settings, the knobs of scripts/train_quick_score.py's linear model. Trained on the laptop."""
    max_word_features: int = 3500
    max_char_features: int = 3500
    l2_c: float = 2.5
    lr: float = 0.25
    steps: int = 450
    prior_blend: float = 0.35
    sg_weight: float = 5.0
    val_ratio: float = 0.2
    seed: int = 42

    def __post_init__(self):
        _check_limits(self, QS_LIMITS["tfidf"])

    @classmethod
    def from_dict(cls, data: dict) -> "TfidfParams":
        _refuse_unknown(cls, data)
        return cls(**data)


@dataclass
class Job:
    id: str
    name: str
    state: str      # RUNNING, PENDING, ...
    elapsed: str
    limit: str
    node: str       # empty until it runs
    reason: str


def parse_jobs(squeue_output: str) -> list[Job]:
    """Keep only ScamLens jobs. Login scripts may print extra lines, so anything not matching the format is ignored."""
    jobs = []
    for line in squeue_output.splitlines():
        parts = line.strip().split("|")
        if len(parts) == 7 and parts[1].startswith("scamlens-"):
            jobs.append(Job(*parts))
    return jobs


def node_for_tunnel(node_list: str) -> str:
    """Single-GPU jobs get one node, e.g. 'avenue'; take the first if Slurm ever lists several."""
    return node_list.split(",")[0].strip()


def parse_metrics(data: bytes) -> tuple[list[dict], int]:
    """Rows from new metrics.jsonl bytes, and how many bytes they used. A half-written last line waits for the next read."""
    end = data.rfind(b"\n") + 1
    rows = []
    for line in data[:end].splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("step"), int):
            # fp16 training can log grad_norm Infinity or NaN on a skipped step. Those aren't valid JSON, so the
            # metrics request fails and the page breaks. A gap in the chart is the honest way to show them.
            rows.append({k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in row.items()})
    return rows, end


def merge_metrics(rows: list[dict]) -> list[dict]:
    """A resumed job logs the same steps again, so the latest training and validation entry for each step wins."""
    latest = {(row["step"], "val_loss" in row): row for row in rows}
    return [latest[key] for key in sorted(latest)]


@dataclass
class ServeProfile:
    """vLLM settings that depend on the model family."""
    tool_parser: str = "hermes"
    vllm_args: tuple[str, ...] = ()
    # Sent with every chat request by the agent. vLLM passes them to the model's chat template.
    chat_template_kwargs: dict = field(default_factory=dict)


# Hybrid Qwen3 models (Qwen/Qwen3-14B, Qwen/Qwen3-30B-A3B, and their FP8 or AWQ copies) think by default.
# The 2507 Instruct models have no thinking mode, so they don't match.
QWEN3_HYBRID_RE = re.compile(r"qwen/qwen3-[\d.]+b(-a[\d.]+b)?(-fp8|-awq)?")
# Qwen3.5 (Qwen/Qwen3.5-9B, Qwen/Qwen3.5-35B-A3B, ...) also thinks by default, but writes tool calls as XML.
# Base models have no chat template for tools, so they don't match.
QWEN35_RE = re.compile(r"qwen/qwen3\.5-[\d.]+b(-a[\d.]+b)?(-fp8|-awq)?")
# meta-llama/Llama-3.1-8B-Instruct, meta-llama/Meta-Llama-3.1-70B-Instruct, meta-llama/Llama-3.3-70B-Instruct...
LLAMA3_RE = re.compile(r"meta-llama/(meta-)?llama-3\.[123]-")


def serve_profile(model: str) -> ServeProfile:
    """Settings for one base model. Check a new family's model card for its vLLM command before adding it here."""
    name = model.lower()
    if name.startswith("mistralai/"):
        # Mistral's own tokenizer, config and weight files, as its model cards recommend for vLLM.
        return ServeProfile("mistral", ("--tokenizer-mode", "mistral", "--config-format", "mistral",
                                        "--load-format", "mistral"))
    if LLAMA3_RE.match(name):
        # Llama 3.1 to 3.3 write tool calls as bare JSON ({"name": ..., "parameters": ...}), not hermes's <tool_call>
        # tags. With hermes, vLLM hands those calls back as plain text and the agent never sees one.
        return ServeProfile("llama3_json")
    if QWEN35_RE.fullmatch(name):
        # Tool calls look like <tool_call><function=x><parameter=y>...</parameter></function></tool_call>, which
        # hermes (JSON inside the tags) can't read. Thinking off for the same reason as hybrid Qwen3 below.
        return ServeProfile("qwen3_coder", chat_template_kwargs={"enable_thinking": False})
    if QWEN3_HYBRID_RE.fullmatch(name):
        # Off, so speed and token counts compare fairly with models that answer directly.
        return ServeProfile(chat_template_kwargs={"enable_thinking": False})
    return ServeProfile()


def model_folder(model: str) -> str:
    """A model's folder in the Hugging Face cache: 'Qwen/Qwen2.5-7B' -> 'models--Qwen--Qwen2.5-7B'. Never contains a /."""
    return "models--" + _check_model(model).replace("/", "--")


def parse_model_sizes(du_output: str) -> dict[str, int]:
    """Model id -> bytes, from `du -sk` of the cache's model folders. Login scripts may print extra lines."""
    sizes = {}
    for line in du_output.splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].startswith("models--"):
            # The Hub forbids -- in names, so every -- in a folder name stands for a /.
            sizes[parts[1].removeprefix("models--").replace("--", "/")] = int(parts[0]) * 1024
    return sizes


def _check_name(name: str) -> str:
    if not NAME_RE.match(name):
        raise ClusterError("Use lowercase letters, numbers, - and _ only (at most 41 characters, no leading symbol).")
    return name


def _check_model(model: str) -> str:
    if not MODEL_RE.match(model):
        raise ClusterError(f"Not a valid model name: {model!r}")
    return model


def _load_json(raw: str | None) -> dict | None:
    try:
        return json.loads(raw) if raw else None
    except ValueError:
        return None


class _ConfirmHostKey(paramiko.MissingHostKeyPolicy):
    """Accept a new host only if the user confirmed this exact fingerprint, then remember it like ssh does."""

    def __init__(self, trusted: str | None):
        self.trusted = trusted

    def missing_host_key(self, client, hostname, key):
        fingerprint = key.fingerprint
        if fingerprint != self.trusted:
            raise UnknownHostKey(fingerprint)
        KNOWN_HOSTS.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with KNOWN_HOSTS.open("a") as f:
            f.write(f"{hostname} {key.get_name()} {key.get_base64()}\n")


class Tunnel:
    """Same as `ssh -N -L local_port:node:remote_port`, inside the app. Listens on this laptop only."""

    def __init__(self, transport: paramiko.Transport, node: str, local_port: int, remote_port: int = SERVER_PORT):
        self.node, self.local_port, self.remote_port = node, local_port, remote_port

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                try:
                    channel = transport.open_channel("direct-tcpip", (node, remote_port), self.request.getpeername())
                except (paramiko.SSHException, OSError):
                    return  # the LLM server isn't up yet; the HTTP client just sees a closed connection
                try:
                    while True:
                        ready, _, _ = select.select([self.request, channel], [], [])
                        if self.request in ready:
                            data = self.request.recv(65536)
                            if not data:
                                break
                            channel.sendall(data)
                        if channel in ready:
                            data = channel.recv(65536)
                            if not data:
                                break
                            self.request.sendall(data)
                except OSError:
                    pass
                finally:
                    channel.close()

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        try:
            self._server = Server(("127.0.0.1", local_port), Handler)
        except OSError as e:
            raise ClusterError(f"Local port {local_port} is busy ({e}). Stop any manual SSH tunnel on that port, "
                               "or choose another port.") from e
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class Cluster:
    def __init__(self, host: str, user: str, password: str | None = None, key_path: str | None = None,
                 passphrase: str | None = None, port: int = 22, trusted_fingerprint: str | None = None):
        self.host, self.user = host, user
        self.tunnel: Tunnel | None = None
        self._client = paramiko.SSHClient()
        if KNOWN_HOSTS.exists():
            self._client.load_host_keys(str(KNOWN_HOSTS))
        self._client.set_missing_host_key_policy(_ConfirmHostKey(trusted_fingerprint))
        try:
            self._client.connect(
                host, port=port, username=user, password=password or None,
                key_filename=str(Path(key_path).expanduser()) if key_path else None,
                passphrase=passphrase or None, look_for_keys=False, allow_agent=not password, timeout=15)
        except UnknownHostKey:
            raise
        except paramiko.AuthenticationException as e:
            if not (password and self._password_by_prompt(user, password)):
                self._client.close()
                raise ClusterError(f"Login refused for {user}@{host}: {e}") from e
        except (paramiko.SSHException, OSError) as e:
            raise ClusterError(f"Could not reach {host}: {e}. Off campus, check that the SMU VPN is on.") from e
        self._transport = self._client.get_transport()
        self._transport.set_keepalive(30)
        self.home = self.check('printf "%s\\n" "$HOME"').splitlines()[-1].strip()
        self.workspace = f"{self.home}/scratch/scamlens"

    def _password_by_prompt(self, user: str, password: str) -> bool:
        """Try the password again as keyboard-interactive, the method `ssh` itself uses.

        Some clusters reject the plain password method even for the right password, and only accept it at a prompt.
        Only hidden prompts get the password, so it is never typed into something like a visible menu.
        """
        transport = self._client.get_transport()
        if transport is None or not transport.is_active():
            return False

        def answer(_title, _instructions, prompts):
            return [password if not shown else "" for _prompt, shown in prompts]

        try:
            transport.auth_interactive(user, answer)
        except paramiko.SSHException:  # includes a refusal, and servers without keyboard-interactive
            return False
        return transport.is_authenticated()

    # ---- basics ------------------------------------------------------------------------

    @property
    def alive(self) -> bool:
        return self._transport.is_active()

    def run(self, command: str, timeout: float = 60) -> tuple[int, str, str]:
        # A login shell, because `sbatch` and `module` often aren't set up in plain SSH commands.
        try:
            _, stdout, stderr = self._client.exec_command(f"bash -lc {shlex.quote(command)}", timeout=timeout)
            out, err = stdout.read().decode(errors="replace"), stderr.read().decode(errors="replace")
            return stdout.channel.recv_exit_status(), out, err
        except (paramiko.SSHException, OSError) as e:  # socket.timeout is an OSError
            raise ClusterError(f"Lost contact with the cluster: {e}") from e

    def check(self, command: str, timeout: float = 60) -> str:
        code, out, err = self.run(command, timeout)
        if code != 0:
            raise ClusterError((err or out).strip()[-800:] or f"Command failed with exit code {code}")
        return out

    def upload(self, data: bytes, remote_path: str) -> None:
        self.check(f"mkdir -p {shlex.quote(str(PurePosixPath(remote_path).parent))}")
        with self._client.open_sftp() as sftp:
            with sftp.open(remote_path, "wb") as f:
                f.set_pipelined(True)
                f.write(data)

    def read_text(self, remote_path: str) -> str | None:
        with self._client.open_sftp() as sftp:
            try:
                with sftp.open(remote_path, "r") as f:
                    return f.read().decode(errors="replace")
            except OSError:
                return None

    def read_from(self, remote_path: str, offset: int = 0, limit: int = 1 << 20) -> bytes:
        """Up to limit bytes after offset, for following a growing file. Empty if the file isn't there yet."""
        with self._client.open_sftp() as sftp:
            try:
                with sftp.open(remote_path, "rb") as f:
                    f.seek(offset)
                    return f.read(limit)
            except OSError:
                return b""

    def list_dir(self, remote_path: str) -> list[str]:
        with self._client.open_sftp() as sftp:
            try:
                return sorted(sftp.listdir(remote_path))
            except OSError:
                return []

    def tail(self, remote_path: str, lines: int = 60) -> str:
        return self.run(f"tail -n {int(lines)} {shlex.quote(remote_path)}")[1]

    def close(self) -> None:
        if self.tunnel:
            self.tunnel.close()
            self.tunnel = None
        self._client.close()

    # ---- setup -------------------------------------------------------------------------

    def upload_scripts(self) -> None:
        for name in SCRIPTS:
            self.upload((Path(__file__).parent / name).read_bytes(), f"{self.workspace}/scripts/{name}")

    def save_hf_token(self, token: str) -> None:
        """Saves a Hugging Face token where `hf auth login` would, so downloads of gated models (Llama) work.

        The token goes over SFTP, never in a command: command lines on the shared login node show up in `ps`.
        The file is created empty with mode 600 first, so the token is never readable by others.
        """
        if not HF_TOKEN_RE.match(token):
            raise ClusterError("That doesn't look like a Hugging Face token. It starts with hf_.")
        out = self.check('d="${HF_HOME:-$HOME/scratch/hf}"; mkdir -p "$d" && (umask 077 && : > "$d/token") '
                         '&& echo "$d/token"').strip().splitlines()
        if not out or not out[-1].endswith("/token"):
            raise ClusterError("Couldn't create the Hugging Face token file on the cluster.")
        self.upload(token.encode(), out[-1])

    def start_setup(self, model: str, hf_token: str | None = None) -> None:
        """Leaving hf_token out keeps whichever token is already saved on the cluster."""
        model = _check_model(model)
        if hf_token:
            self.save_hf_token(hf_token)
        self.upload_scripts()
        q = shlex.quote
        log = f"{self.workspace}/logs/setup.log"
        # Only the nohup line goes in the background. Anything else in it would hold the SSH channel open until it ends.
        self.check(f"mkdir -p {q(self.workspace)}/logs && rm -f {q(self.workspace)}/setup.ok || exit 1\n"
                   f"SCAMLENS_DIR={q(self.workspace)} MODEL={q(model)} "
                   f"nohup bash {q(self.workspace)}/scripts/setup_finetune.sh > {q(log)} 2>&1 < /dev/null &")

    def setup_state(self) -> str:
        """'ready', 'running', 'failed' or 'not_started'."""
        w = shlex.quote(self.workspace)
        # [s] stops pgrep from matching this very command, whose text would otherwise contain the name.
        out = self.run(f'if [ -f {w}/setup.ok ]; then echo ready; '
                       f'elif pgrep -u "$USER" -f "[s]etup_finetune.sh" > /dev/null; then echo running; '
                       f'elif [ -f {w}/logs/setup.log ]; then echo failed; else echo not_started; fi')[1]
        state = out.strip().splitlines()[-1] if out.strip() else "not_started"
        return state if state in ("ready", "running", "failed", "not_started") else "not_started"

    def setup_log(self, lines: int = 40) -> str:
        return self.tail(f"{self.workspace}/logs/setup.log", lines)

    # ---- downloaded base models ------------------------------------------------------

    def _model_sizes(self) -> dict[str, int]:
        return parse_model_sizes(self.check(
            f'cd {HF_HUB} 2>/dev/null || exit 0; shopt -s nullglob; set -- models--*; [ $# -eq 0 ] || du -sk -- "$@"',
            timeout=120))

    def downloaded_models(self) -> list[dict]:
        """Base models in the cluster's Hugging Face cache, with their size, adapters trained on them, and if served."""
        sizes, adapters = self._model_sizes(), self.adapters()
        job = self.serve_job()
        serving = self.served_model(job) if job else None
        return [{"id": model, "size_bytes": size, "serving": model == serving,
                 "adapters": sorted(n for n, meta in adapters.items() if meta.get("base_model") == model)}
                for model, size in sorted(sizes.items(), key=lambda item: item[0].lower())]

    def delete_model(self, model: str) -> int:
        """Delete a downloaded base model from the cache, and return the bytes freed.

        Refused while something may be using it: setup (which may be downloading it), the LLM server or a training run.
        When it can't tell which model a job uses, it refuses too.
        """
        folder = model_folder(model)
        if self.setup_state() == "running":
            raise ClusterError("Setup is running and may be downloading this model. Wait until it finishes.")
        for job in self.jobs():
            if job.name == SERVE_JOB:
                served = self.served_model(job)
                if served is None or served == model:
                    raise ClusterError(f"The LLM server (job {job.id}) {'uses' if served else 'may use'} {model}. "
                                       "Stop the server first.")
            elif job.name.startswith(f"{FINETUNE_JOB}-"):
                name = job.name.removeprefix(f"{FINETUNE_JOB}-")
                trained_on = (self.run_params(name) or {}).get("model") if NAME_RE.match(name) else None
                if trained_on is None or trained_on == model:
                    raise ClusterError(f"Fine-tuning run {name!r} (job {job.id}) {'trains on' if trained_on else 'may train on'} "
                                       f"{model}. Wait for it to finish or cancel it first.")
            elif job.name.startswith(f"{QSCORE_JOB}-"):
                name = job.name.removeprefix(f"{QSCORE_JOB}-")
                trained_on = (self.qs_run_params(name) or {}).get("base_model") if NAME_RE.match(name) else None
                if trained_on is None or trained_on == model:
                    raise ClusterError(f"quick_score run {name!r} (job {job.id}) {'trains on' if trained_on else 'may train on'} "
                                       f"{model}. Wait for it to finish or cancel it first.")
        size = self._model_sizes().get(model)
        if size is None:
            raise ClusterError(f"{model} is not downloaded on the cluster.")
        q = shlex.quote
        self.check(f"cd {HF_HUB} && rm -rf -- {q(folder)} {q('.locks/' + folder)}", timeout=300)
        return size

    # ---- jobs --------------------------------------------------------------------------

    def jobs(self) -> list[Job]:
        return parse_jobs(self.check("squeue -u \"$USER\" -h -o '%i|%j|%T|%M|%l|%N|%R'"))

    def cancel(self, job_id: str) -> None:
        if job_id not in {j.id for j in self.jobs()}:
            raise ClusterError(f"Job {job_id} is not a running ScamLens job of yours.")
        self.check(f"scancel {shlex.quote(job_id)}")

    def _submit(self, assignments: dict[str, str], options: list[str], script: str) -> str:
        q = shlex.quote
        env = " ".join(f"{k}={q(v)}" for k, v in assignments.items())
        flags = " ".join(q(o) for o in options)
        out = self.check(f"cd {q(self.workspace)} && env {env} sbatch --parsable {flags} {q(script)}")
        return out.strip().splitlines()[-1].split(";")[0]

    def start_finetune(self, name: str, dataset: bytes, model: str, params: FinetuneParams,
                       test_dataset: bytes | None = None) -> str:
        """Upload the dataset and settings, and submit the training job. Returns the job id."""
        _check_name(name)
        _check_model(model)
        run_dir = f"{self.workspace}/runs/{name}"
        adapter_dir = f"{self.workspace}/adapters/{name}"
        if self.read_text(f"{adapter_dir}/adapter_config.json") is not None:
            raise ClusterError(f"An adapter named {name!r} already exists. Choose another name.")
        job_name = f"{FINETUNE_JOB}-{name}"
        if any(j.name == job_name for j in self.jobs()):
            raise ClusterError(f"A job named {name!r} is already queued or running.")
        config = {"model": model, **asdict(params), "dataset_sha256": hashlib.sha256(dataset).hexdigest(),
                  "test_sha256": hashlib.sha256(test_dataset).hexdigest() if test_dataset else None}
        # The same name resumes from its checkpoint, which only makes sense with the same data and settings.
        if (previous := self.run_params(name)) is not None:
            changed = {k for k in config.keys() | previous.keys()
                       if k not in ("gpu", "hours") and config.get(k) != previous.get(k)}
            if changed:
                raise ClusterError(f"A stopped run named {name!r} used different settings or data "
                                   f"({', '.join(sorted(changed))}). Choose another name.")
        self.upload_scripts()
        self.upload(dataset, f"{run_dir}/dataset.jsonl")
        if test_dataset:
            self.upload(test_dataset, f"{run_dir}/test.jsonl")
        self.upload(json.dumps(config, indent=2).encode(), f"{run_dir}/params.json")
        self.check(f"mkdir -p {shlex.quote(run_dir)}")
        return self._submit(
            {"SCAMLENS_DIR": self.workspace, "MODEL": model, "DATASET": f"{run_dir}/dataset.jsonl",
             "RUN_DIR": run_dir, "ADAPTER_DIR": adapter_dir},
            [f"--job-name={job_name}", f"--output={run_dir}/slurm-%j.log", f"--time={params.hours:02d}:00:00",
             f"--gres=gpu:{params.gpu}:1"],
            f"{self.workspace}/scripts/finetune.sbatch")

    def runs(self) -> list[dict]:
        """Every fine-tuning run: state, log path and, once finished, metrics. Newest job state wins."""
        active = {j.name.removeprefix(f"{FINETUNE_JOB}-"): j for j in self.jobs() if j.name.startswith(FINETUNE_JOB)}
        finished = self.adapters()
        out = []
        for name in sorted(set(self.list_dir(f"{self.workspace}/runs")) | set(finished) | set(active)):
            job = active.get(name)
            state = job.state if job else "FINISHED" if name in finished else "STOPPED"
            out.append({"name": name, "state": state, "job": job, "metrics": finished.get(name)})
        return out

    def run_log(self, name: str, lines: int = 60) -> str:
        return self._latest_slurm_log(f"{self.workspace}/runs/{_check_name(name)}", lines)

    def _latest_slurm_log(self, run_dir: str, lines: int) -> str:
        logs = [f for f in self.list_dir(run_dir) if f.startswith("slurm-")]
        if not logs:
            return ""
        latest = max(logs, key=lambda f: int(re.sub(r"\D", "", f) or 0))
        return self.tail(f"{run_dir}/{latest}", lines)

    def run_params(self, name: str) -> dict | None:
        return _load_json(self.read_text(f"{self.workspace}/runs/{_check_name(name)}/params.json"))

    def run_metrics(self, name: str, offset: int = 0) -> tuple[list[dict], int]:
        """New metrics.jsonl rows after this offset, and the offset to continue from."""
        data = self.read_from(f"{self.workspace}/runs/{_check_name(name)}/metrics.jsonl", offset)
        rows, used = parse_metrics(data)
        return rows, offset + used

    def run_eval(self, name: str) -> dict | None:
        """The quick classification result, once the job has written it."""
        return _load_json(self.read_text(f"{self.workspace}/adapters/{_check_name(name)}/eval.json"))

    def run_dataset(self, name: str) -> bytes:
        """The training data, to warn when a test set overlaps it."""
        path, out = f"{self.workspace}/runs/{_check_name(name)}/dataset.jsonl", b""
        while chunk := self.read_from(path, len(out)):
            out += chunk
        return out

    def adapters(self) -> dict[str, dict]:
        """Finished adapters: name -> metrics (which include base_model)."""
        out = {}
        for name in self.list_dir(f"{self.workspace}/adapters"):
            raw = self.read_text(f"{self.workspace}/adapters/{name}/metrics.json")
            if raw is not None:
                try:
                    out[name] = json.loads(raw)
                except ValueError:
                    out[name] = {}
        return out

    # ---- quick_score (BERT) training -----------------------------------------------------
    # Its own folders and job names, so these runs never show up as LLM runs or adapters.

    def ensure_base_model(self, model: str) -> None:
        """Download a base model on the login node if it isn't cached yet: GPU nodes are offline.

        Only the safetensors weights, config and tokenizer files are fetched (BERT repos also hold TF, Flax and ONNX copies).
        """
        _check_model(model)
        if model in self._model_sizes():
            return
        if self.setup_state() != "ready":
            raise ClusterError("Run the setup on the Cluster page first: it installs the training packages.")
        script = ("import glob, os, sys; from huggingface_hub import snapshot_download; "
                  "keep = ['*.json', '*.txt', '*.model', '*.safetensors']; "
                  "path = snapshot_download(sys.argv[1], allow_patterns=keep); "
                  "glob.glob(os.path.join(path, '*.safetensors')) or "
                  "snapshot_download(sys.argv[1], allow_patterns=keep + ['pytorch_model*.bin'])")
        self.check(f'module load {PYTHON_MODULE} && export HF_HOME="${{HF_HOME:-$HOME/scratch/hf}}" && '
                   f'~/venvs/finetune/bin/python -c {shlex.quote(script)} {shlex.quote(model)}', timeout=900)

    def start_quick_score(self, name: str, dataset: bytes, params: "BertParams", test_dataset: bytes | None = None) -> str:
        """Upload {"text", "label"} JSONL rows and the settings, and submit the BERT training job. Returns the job id."""
        _check_name(name)
        run_dir = f"{self.workspace}/qs_runs/{name}"
        model_dir = f"{self.workspace}/qs_models/{name}"
        if self.read_text(f"{model_dir}/config.json") is not None:
            raise ClusterError(f"A quick_score model named {name!r} already exists. Choose another name.")
        job_name = f"{QSCORE_JOB}-{name}"
        if any(j.name == job_name for j in self.jobs()):
            raise ClusterError(f"A job named {name!r} is already queued or running.")
        config = {**asdict(params), "dataset_sha256": hashlib.sha256(dataset).hexdigest(),
                  "test_sha256": hashlib.sha256(test_dataset).hexdigest() if test_dataset else None}
        if (previous := self.qs_run_params(name)) is not None:
            changed = {k for k in config.keys() | previous.keys()
                       if k not in ("gpu", "hours") and config.get(k) != previous.get(k)}
            if changed:
                raise ClusterError(f"A stopped run named {name!r} used different settings or data "
                                   f"({', '.join(sorted(changed))}). Choose another name.")
        self.ensure_base_model(params.base_model)
        self.upload_scripts()
        self.upload(dataset, f"{run_dir}/dataset.jsonl")
        if test_dataset:
            self.upload(test_dataset, f"{run_dir}/test.jsonl")
        self.upload(json.dumps(config, indent=2).encode(), f"{run_dir}/params.json")
        return self._submit(
            {"SCAMLENS_DIR": self.workspace, "MODEL": params.base_model, "DATASET": f"{run_dir}/dataset.jsonl",
             "RUN_DIR": run_dir, "MODEL_DIR": model_dir},
            [f"--job-name={job_name}", f"--output={run_dir}/slurm-%j.log", f"--time={params.hours:02d}:00:00",
             f"--gres=gpu:{params.gpu}:1"],
            f"{self.workspace}/scripts/quick_score.sbatch")

    def delete_quick_score_run(self, name: str) -> None:
        """Delete a quick_score run's folders on the cluster: its settings, logs and charts, and its trained model.
        Refused while its job is queued or running, because the job would write the folders back."""
        _check_name(name)
        job = next((j for j in self.jobs() if j.name == f"{QSCORE_JOB}-{name}"), None)
        if job:
            raise ClusterError(f"{name!r} is still {job.state.lower()} (job {job.id}). Cancel it first.")
        q = shlex.quote
        self.check(f"rm -rf -- {q(f'{self.workspace}/qs_runs/{name}')} {q(f'{self.workspace}/qs_models/{name}')}",
                   timeout=120)

    def qs_runs(self, with_files: bool = False, known: Collection[str] = ()) -> list[dict]:
        """Every quick_score run: name, state ("FINISHED" once qs_models/<name>/metrics.json exists), Slurm job.

        Two round trips however many runs there are: squeue, then one command that lists both folders. With
        `with_files`, that command also prints each run's params.json and its model's metrics.json, except for the
        runs in `known` (the laptop already has them), as "params" and "metrics"; otherwise those are None.
        """
        active = {j.name.removeprefix(f"{QSCORE_JOB}-"): j for j in self.jobs() if j.name.startswith(f"{QSCORE_JOB}-")}
        listing = self._qs_listing(with_files, {n for n in known if NAME_RE.match(n)})
        out = []
        for name in sorted(listing["runs"] | listing["finished"] | set(active)):
            if not NAME_RE.match(name):
                continue
            job = active.get(name)
            state = job.state if job else "FINISHED" if name in listing["finished"] else "STOPPED"
            out.append({"name": name, "state": state, "job": job, "metrics": listing["metrics"].get(name),
                        "params": listing["params"].get(name)})
        return out

    def _qs_listing(self, with_files: bool, known: set[str]) -> dict:
        """One shell command over qs_runs/ and qs_models/. Each file goes between "@@FILE <kind> <name>" and "@@END"
        lines; anything else a login script prints is ignored."""
        script = f"""
cd {shlex.quote(self.workspace)} 2>/dev/null || exit 0
files={"yes" if with_files else "no"}
skip={shlex.quote(" " + " ".join(sorted(known)) + " ")}
show() {{
  [ "$files" = yes ] && [ -f "$3" ] || return 0
  case "$skip" in *" $2 "*) return 0;; esac
  echo "@@FILE $1 $2"; cat "$3"; echo; echo "@@END"
}}
for d in qs_runs/*/; do [ -d "$d" ] || continue; n=$(basename "$d"); echo "@@RUN $n"; show params "$n" "$d/params.json"; done
for d in qs_models/*/; do [ -f "$d/metrics.json" ] || continue; n=$(basename "$d"); echo "@@FINISHED $n"; show metrics "$n" "$d/metrics.json"; done
"""
        out = {"runs": set(), "finished": set(), "params": {}, "metrics": {}}
        block: tuple[str, str] | None = None
        lines: list[str] = []
        for line in self.check(script, timeout=120).splitlines():
            if block:
                if line == "@@END":
                    out[block[0]][block[1]] = _load_json("\n".join(lines)) or {}
                    block, lines = None, []
                else:
                    lines.append(line)
            elif line.startswith("@@RUN "):
                out["runs"].add(line[6:].strip())
            elif line.startswith("@@FINISHED "):
                out["finished"].add(line[11:].strip())
            elif line.startswith("@@FILE ") and len(parts := line.split()) == 3 and parts[1] in ("params", "metrics"):
                block = (parts[1], parts[2])
        return out

    def qs_run_log(self, name: str, lines: int = 60) -> str:
        return self._latest_slurm_log(f"{self.workspace}/qs_runs/{_check_name(name)}", lines)

    def qs_run_params(self, name: str) -> dict | None:
        return _load_json(self.read_text(f"{self.workspace}/qs_runs/{_check_name(name)}/params.json"))

    def qs_run_metrics(self, name: str, offset: int = 0) -> tuple[list[dict], int]:
        data = self.read_from(f"{self.workspace}/qs_runs/{_check_name(name)}/metrics.jsonl", offset)
        rows, used = parse_metrics(data)
        return rows, offset + used

    def qs_run_eval(self, name: str) -> dict | None:
        return _load_json(self.read_text(f"{self.workspace}/qs_models/{_check_name(name)}/eval.json"))

    def download_quick_score_model(self, name: str, local_dir: Path) -> None:
        """Copy a finished model to the laptop. It lands in a temporary folder first, so a broken copy is never used."""
        remote = f"{self.workspace}/qs_models/{_check_name(name)}"
        if self.read_text(f"{remote}/config.json") is None:
            raise ClusterError(f"{name!r} has no finished model on the cluster yet.")
        temporary = local_dir.with_name(local_dir.name + ".download")
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir(parents=True)
        with self._client.open_sftp() as sftp:
            for entry in sftp.listdir_attr(remote):
                if stat.S_ISREG(entry.st_mode or 0):
                    sftp.get(f"{remote}/{entry.filename}", str(temporary / entry.filename))
        for kept in ("params.json", "eval.json", "metrics.json", "log.txt"):  # the laptop's own notes survive
            if (local_dir / kept).exists() and not (temporary / kept).exists():
                shutil.copy2(local_dir / kept, temporary / kept)
        shutil.rmtree(local_dir, ignore_errors=True)
        temporary.rename(local_dir)

    # ---- serving -----------------------------------------------------------------------

    def serve_job(self) -> Job | None:
        return next((j for j in self.jobs() if j.name == SERVE_JOB), None)

    def start_server(self, model: str, adapters: list[str], hours: int, gpu: str) -> str:
        """Start the vLLM job with the base model and these adapters, replacing a running one.

        vLLM reads its adapter list at start-up, so a different list needs a new job.
        """
        _check_model(model)
        if not GPU_RE.match(gpu):
            raise ClusterError(f"Not a valid GPU type: {gpu!r}")
        known = self.adapters()
        for name in adapters:
            if name not in known:
                raise ClusterError(f"No finished adapter named {name!r}.")
            trained_on = known[name].get("base_model")
            if trained_on and trained_on != model:
                raise ClusterError(f"Adapter {name!r} was trained on {trained_on}, so it can't run on {model}.")
        self.upload_scripts()
        self.check(f"mkdir -p {shlex.quote(self.workspace)}/logs")
        current = self.serve_job()
        if current:
            self.cancel(current.id)
        q = shlex.quote
        modules = " ".join(f"{n}={self.workspace}/adapters/{n}" for n in adapters)
        profile = serve_profile(model)
        env = (f"MODEL={q(model)} LORA_MODULES={q(modules)} TOOL_PARSER={q(profile.tool_parser)} "
               f"VLLM_EXTRA_ARGS={q(' '.join(profile.vllm_args))}")
        flags = " ".join(q(o) for o in [f"--job-name={SERVE_JOB}", f"--output={self.workspace}/logs/serve-%j.log",
                                        f"--time={int(hours):02d}:00:00", f"--gres=gpu:{gpu}:1"])
        script = q(f"{self.workspace}/scripts/serve_llm.sbatch")
        # The key travels in the environment, so it never appears in a process list or a log.
        out = self.check(f'export VLLM_API_KEY="$(cat ~/.vllm_key)" && [ -n "$VLLM_API_KEY" ] && '
                         f"cd {q(self.workspace)} && env {env} sbatch --parsable {flags} {script}")
        return out.strip().splitlines()[-1].split(";")[0]

    def _serve_log_path(self, job_id: str) -> str:
        return f"{self.workspace}/logs/serve-{re.sub(r'[^0-9_]', '', job_id)}.log"

    def serve_log(self, job_id: str, lines: int = 40) -> str:
        return self.tail(self._serve_log_path(job_id), lines)

    def serve_header(self, job: Job) -> tuple[str | None, int | None]:
        """The base model and node port of this server job, from the "Node: ... Model: ... Port: ..." log line.

        A requeued job appends a new line with a new port, so the last one counts. Both are None until the job
        has started. The port is None for jobs started before serve_llm.sbatch chose its own; those use 8000.
        """
        line = self.run(f"grep -a '^Node: ' {shlex.quote(self._serve_log_path(job.id))} | tail -n 1")[1]
        model = re.search(r"\bModel: (\S+)", line)
        port = re.search(r"\bPort: (\d{1,5})\b", line)
        return (model.group(1) if model else None), (int(port.group(1)) if port else None)

    def served_model(self, job: Job) -> str | None:
        """The base model this server job runs. None until the job has started."""
        return self.serve_header(job)[0]

    def api_key(self) -> str:
        """The key the vLLM job was started with, for this app's requests. Kept in memory only."""
        key = (self.read_text(f"{self.home}/.vllm_key") or "").strip()
        if not key:
            raise ClusterError("~/.vllm_key is missing on the cluster. Run the setup step.")
        return key

    def open_tunnel(self, node: str, local_port: int = SERVER_PORT, remote_port: int = SERVER_PORT) -> Tunnel:
        """Point the tunnel at this node and port. A requeued job can move, so an older tunnel is replaced."""
        if self.tunnel:
            if (self.tunnel.node, self.tunnel.local_port, self.tunnel.remote_port) == (node, local_port, remote_port):
                return self.tunnel
            self.tunnel.close()
            self.tunnel = None
        self.tunnel = Tunnel(self._transport, node, local_port, remote_port)
        return self.tunnel


# Logging in again must not leave an old login holding the tunnel's port.
_current: Cluster | None = None
_current_lock = threading.Lock()


def connect(**kwargs) -> Cluster:
    """Log in, replacing the previous connection from this app."""
    global _current
    with _current_lock:
        if _current:
            _current.close()
            _current = None
        _current = Cluster(**kwargs)
        return _current
