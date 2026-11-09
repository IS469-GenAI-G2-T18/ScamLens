import json
import socket
import subprocess
import threading
from pathlib import Path

import paramiko
import pytest

from cluster import client as client_module

from cluster.client import (Cluster, ClusterError, FinetuneParams, Job, Tunnel, merge_metrics, model_folder,
                            node_for_tunnel, parse_jobs, parse_metrics, parse_model_sizes, serve_profile)
from cluster.dataset import CLASSIFIER_SYSTEM, count_overlap, prepare_dataset, prepare_test_set
from cluster.finetune import (cadence, encode_example, label_of, metrics_row, parse_args, parse_risk, split,
                              template_options, total_steps)

ROOT = Path(__file__).resolve().parents[1]


def jsonl(*rows):
    return "\n".join(json.dumps(r) for r in rows).encode()


CHAT = {"messages": [
    {"role": "user", "content": "Check this"},
    {"role": "assistant", "content": "Checking the link.", "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": "check_link", "arguments": '{"url": "dbs-secure.co"}'}}]},
    {"role": "tool", "content": "{\"ok\": true}"},
    {"role": "assistant", "content": "It is a look-alike."},
]}


def test_labelled_csv_becomes_chat_examples():
    d = prepare_dataset("a.csv", b"id,text,label\n1,Pay now,scam\n2,Your OTP,genuine\n")
    assert d.kind == "labelled" and d.counts == {"likely_scam": 1, "likely_genuine": 1}
    assert d.examples[0]["messages"][0]["content"] == CLASSIFIER_SYSTEM
    assert json.loads(d.examples[0]["messages"][2]["content"]) == {"risk": "likely_scam"}
    assert any("classification" in w for w in d.warnings)


def test_repo_datasets_are_accepted():
    for path in ("data/sample_messages.jsonl", "mcp/data/training/sources/sg_messages.csv"):
        d = prepare_dataset(path, (ROOT / path).read_bytes())
        assert d.examples and len(d.counts) == 2 and not d.skipped


def test_tool_arguments_become_dicts_for_the_chat_template():
    d = prepare_dataset("a.jsonl", jsonl(CHAT))
    assert d.kind == "chat"
    assert d.examples[0]["messages"][1]["tool_calls"][0]["function"]["arguments"] == {"url": "dbs-secure.co"}


def test_bad_rows_are_reported_and_duplicates_dropped():
    bad_args = {"messages": [{"role": "assistant", "tool_calls": [{"function": {"name": "x", "arguments": "{oops"}}]}]}
    no_answer = {"messages": [{"role": "user", "content": "hi"}]}
    data = jsonl(CHAT, CHAT, bad_args, no_answer) + b"\nnot json"
    d = prepare_dataset("a.jsonl", data)
    assert len(d.examples) == 1
    assert len(d.skipped) == 4 and "duplicate" in d.skipped[0] and "not valid JSON" in d.skipped[3]


def test_unusable_files_are_refused():
    with pytest.raises(ValueError, match="no rows"):
        prepare_dataset("a.jsonl", b"")
    with pytest.raises(ValueError, match="text and a label"):
        prepare_dataset("a.csv", b"foo,bar\n1,2\n")


def test_warns_about_one_label_and_missing_tool_calls():
    assert any("same label" in w for w in prepare_dataset("a.csv", b"text,label\nx,scam\n").warnings)
    plain = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}
    assert any("tool call" in w for w in prepare_dataset("a.jsonl", jsonl(plain)).warnings)


class CharTokenizer:
    """One token per character: enough to check which characters get labels."""

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}</>" for m in messages)
        return text + "<assistant>" if add_generation_prompt else text

    def __call__(self, text, truncation, max_length, return_offsets_mapping, add_special_tokens):
        text = text[:max_length]
        return {"input_ids": [ord(c) for c in text], "attention_mask": [1] * len(text),
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def labelled_text(row):
    return "".join(chr(t) for t in row["labels"] if t != -100)


def test_only_assistant_turns_get_labels():
    example = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "A1"},
                            {"role": "user", "content": "more"}, {"role": "assistant", "content": "A2"}]}
    assert labelled_text(encode_example(CharTokenizer(), example, 1000)) == "A1</>A2</>"


class ThinkingTokenizer(CharTokenizer):
    """Like hybrid Qwen3: the template has a thinking switch, and an empty think block when it is off."""
    chat_template = "{% if enable_thinking is defined and enable_thinking is false %}...{% endif %}"

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, enable_thinking=True):
        text = super().apply_chat_template(messages, tools, tokenize, add_generation_prompt)
        return text + ("" if enable_thinking else "<think></think>") if add_generation_prompt else text


def test_thinking_is_off_only_for_templates_with_the_switch():
    assert template_options(CharTokenizer()) == {}
    assert template_options(ThinkingTokenizer()) == {"enable_thinking": False}
    example = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "A1"}]}
    # CharTokenizer takes no enable_thinking argument, so passing one there would raise.
    assert labelled_text(encode_example(CharTokenizer(), example, 1000)) == "A1</>"


def test_truncation_that_removes_the_answer_drops_the_example():
    example = {"messages": [{"role": "user", "content": "x" * 100}, {"role": "assistant", "content": "A"}]}
    assert encode_example(CharTokenizer(), example, 20) is None


def test_validation_split_is_repeatable_and_skipped_for_tiny_data():
    rows = [{"i": i} for i in range(20)]
    assert split(rows, 0.1, 1) == split(rows, 0.1, 1)
    assert len(split(rows, 0.1, 1)[1]) == 2
    assert split(rows[:5], 0.1, 1)[1] == []


def test_squeue_parsing_ignores_login_noise_and_other_jobs():
    out = ("Welcome to origami!\n"
           "101|scamlens-llm|RUNNING|5:00|8:00:00|avenue|avenue\n"
           "102|my-other-job|RUNNING|1:00|1:00:00|lucas|lucas\n"
           "103|scamlens-finetune-v1|PENDING|0:00|8:00:00||(Priority)\n")
    jobs = parse_jobs(out)
    assert [j.id for j in jobs] == ["101", "103"]
    assert jobs[0].node == "avenue" and jobs[1].state == "PENDING"
    assert node_for_tunnel("avenue,lucas") == "avenue"


class FakeCluster(Cluster):
    """Cluster without SSH: records commands and answers from canned output."""

    def __init__(self, jobs="", adapters=None):
        self.workspace, self.home, self.tunnel = "/home/me/scratch/scamlens", "/home/me", None
        self.commands, self.uploads, self.queue, self.done = [], {}, jobs, adapters or {}

    def run(self, command, timeout=60):
        self.commands.append(command)
        if command.startswith("squeue"):
            return 0, self.queue, ""
        if "sbatch" in command:
            return 0, "banner\n555;cluster\n", ""
        return 0, "", ""

    def upload(self, data, remote_path):
        self.uploads[remote_path] = data

    def adapters(self):
        return self.done

    def read_text(self, remote_path):
        name = remote_path.split("/")[-2]
        return "{}" if name in self.done else None


FINETUNE_ARGS = dict(dataset=b"{}\n", model="Qwen/Qwen2.5-14B-Instruct", params=FinetuneParams())


def test_finetune_uploads_and_submits():
    c = FakeCluster()
    assert c.start_finetune("v1", **FINETUNE_ARGS) == "555"
    assert c.uploads["/home/me/scratch/scamlens/runs/v1/dataset.jsonl"] == b"{}\n"
    assert "/home/me/scratch/scamlens/scripts/finetune.py" in c.uploads
    submit = next(cmd for cmd in c.commands if "sbatch" in cmd)
    assert "--job-name=scamlens-finetune-v1" in submit and "--time=08:00:00" in submit and "gpu:a40:1" in submit


@pytest.mark.parametrize("name", ["../evil", "a b", "x;rm -rf ~", "UPPER", "$(id)", ""])
def test_unsafe_run_names_never_reach_the_shell(name):
    c = FakeCluster()
    with pytest.raises(ClusterError):
        c.start_finetune(name, **FINETUNE_ARGS)
    assert not c.commands and not c.uploads


def test_finetune_refuses_to_overwrite_an_adapter_or_double_submit():
    with pytest.raises(ClusterError, match="already exists"):
        FakeCluster(adapters={"v1": {}}).start_finetune("v1", **FINETUNE_ARGS)
    with pytest.raises(ClusterError, match="already queued"):
        FakeCluster(jobs="9|scamlens-finetune-v1|RUNNING|1:00|8:00:00|avenue|avenue\n").start_finetune("v1", **FINETUNE_ARGS)


def test_server_replaces_old_job_and_lists_adapters():
    base = "Qwen/Qwen2.5-14B-Instruct"
    c = FakeCluster(jobs="7|scamlens-llm|RUNNING|1:00|8:00:00|avenue|avenue\n", adapters={"v1": {"base_model": base}})
    assert c.start_server(base, ["v1"], 8, "a40") == "555"
    assert any(cmd == "scancel 7" for cmd in c.commands)
    submit = next(cmd for cmd in c.commands if "sbatch" in cmd)
    assert "v1=/home/me/scratch/scamlens/adapters/v1" in submit


@pytest.mark.parametrize("model, parser, thinking_off, mistral_files", [
    ("Qwen/Qwen2.5-14B-Instruct", "hermes", False, False),
    ("Qwen/Qwen3-14B", "hermes", True, False),
    ("qwen/qwen3-14b-awq", "hermes", True, False),
    ("Qwen/Qwen3-30B-A3B", "hermes", True, False),
    ("Qwen/Qwen3-30B-A3B-Instruct-2507", "hermes", False, False),  # no thinking mode to turn off
    ("Qwen/Qwen3-14B-Base", "hermes", False, False),
    ("mistralai/Ministral-3-14B-Instruct-2512", "mistral", False, True),
    ("Qwen/Qwen3.5-9B", "qwen3_coder", True, False),
    ("Qwen/Qwen3.5-35B-A3B-FP8", "qwen3_coder", True, False),
    ("Qwen/Qwen3.5-9B-Base", "hermes", False, False),
    ("meta-llama/Llama-3.1-8B-Instruct", "llama3_json", False, False),
    ("meta-llama/Meta-Llama-3.1-8B-Instruct", "llama3_json", False, False),
    ("meta-llama/Llama-3.3-70B-Instruct", "llama3_json", False, False),
])
def test_serve_settings_follow_the_model_family(model, parser, thinking_off, mistral_files):
    profile = serve_profile(model)
    assert profile.tool_parser == parser
    assert (profile.chat_template_kwargs == {"enable_thinking": False}) == thinking_off
    assert ("--tokenizer-mode" in profile.vllm_args) == mistral_files


def test_server_job_gets_the_parser_and_extra_settings():
    c = FakeCluster()
    c.start_server("mistralai/Ministral-3-14B-Instruct-2512", [], 8, "l40s")
    submit = next(cmd for cmd in c.commands if "sbatch" in cmd)
    assert "TOOL_PARSER=mistral" in submit and "VLLM_EXTRA_ARGS='--tokenizer-mode mistral" in submit
    c = FakeCluster()
    c.start_server("Qwen/Qwen2.5-14B-Instruct", [], 8, "a40")
    assert "TOOL_PARSER=hermes VLLM_EXTRA_ARGS=''" in next(cmd for cmd in c.commands if "sbatch" in cmd)


def test_server_refuses_adapter_from_another_base_model():
    c = FakeCluster(adapters={"v1": {"base_model": "other/model"}})
    with pytest.raises(ClusterError, match="trained on"):
        c.start_server("Qwen/Qwen2.5-14B-Instruct", ["v1"], 8, "a40")
    assert not any("sbatch" in cmd for cmd in c.commands)


def test_cancel_only_touches_scamlens_jobs():
    c = FakeCluster(jobs="102|my-other-job|RUNNING|1:00|1:00:00|lucas|lucas\n")
    with pytest.raises(ClusterError):
        c.cancel("102")
    assert not any(cmd.startswith("scancel") for cmd in c.commands)


QWEN = "Qwen/Qwen2.5-14B-Instruct"
CACHE = "Welcome to origami!\n29360128\tmodels--Qwen--Qwen2.5-14B-Instruct\n1024\tmodels--gpt2\n"


class CacheCluster(FakeCluster):
    """FakeCluster with a model cache, a setup state, a server log and saved run settings."""

    def __init__(self, cache=CACHE, setup="ready", serve_head="", params=None, **kwargs):
        super().__init__(**kwargs)
        self.cache, self.setup, self.serve_head, self.params = cache, setup, serve_head, params or {}

    def run(self, command, timeout=60):
        if "du -sk" in command:
            self.commands.append(command)
            return 0, self.cache, ""
        if "setup.ok" in command:
            return 0, self.setup + "\n", ""
        if command.startswith("grep -a '^Node: '"):
            return 0, self.serve_head, ""
        return super().run(command, timeout)

    def run_params(self, name):
        return self.params.get(name)

    def deletes(self):
        return [cmd for cmd in self.commands if "rm -rf" in cmd]


def test_model_cache_folders_map_to_model_ids():
    assert parse_model_sizes(CACHE) == {QWEN: 29360128 * 1024, "gpt2": 1024 * 1024}
    assert model_folder(QWEN) == "models--Qwen--Qwen2.5-14B-Instruct"
    assert "/" not in model_folder("a/../../etc")


def test_downloaded_models_show_size_adapters_and_the_served_one():
    c = CacheCluster(jobs="7|scamlens-llm|RUNNING|1:00|8:00:00|avenue|avenue\n", serve_head="Node: avenue  Model: gpt2\n",
                     adapters={"v1": {"base_model": QWEN}, "v2": {"base_model": "other/model"}})
    models = c.downloaded_models()
    assert [m["id"] for m in models] == ["gpt2", QWEN]
    assert models[1]["adapters"] == ["v1"] and not models[1]["serving"] and models[0]["serving"]


def test_delete_model_removes_its_cache_folder_and_reports_the_space():
    c = CacheCluster()
    assert c.delete_model(QWEN) == 29360128 * 1024
    assert c.deletes() == ['cd "${HF_HOME:-$HOME/scratch/hf}/hub" && rm -rf -- models--Qwen--Qwen2.5-14B-Instruct '
                           ".locks/models--Qwen--Qwen2.5-14B-Instruct"]


@pytest.mark.parametrize("kwargs, message", [
    ({"setup": "running"}, "Setup is running"),
    ({"jobs": "7|scamlens-llm|RUNNING|1:00|8:00:00|avenue|avenue\n", "serve_head": f"Model: {QWEN}\n"}, "uses"),
    ({"jobs": "7|scamlens-llm|PENDING|0:00|8:00:00||(Priority)\n"}, "may use"),
    ({"jobs": "9|scamlens-finetune-v1|RUNNING|1:00|8:00:00|avenue|avenue\n", "params": {"v1": {"model": QWEN}}}, "trains on"),
    ({"jobs": "9|scamlens-finetune-v1|RUNNING|1:00|8:00:00|avenue|avenue\n"}, "may train on"),
    ({"cache": "1024\tmodels--gpt2\n"}, "not downloaded"),
])
def test_delete_model_is_refused_while_it_may_be_in_use(kwargs, message):
    c = CacheCluster(**kwargs)
    with pytest.raises(ClusterError, match=message):
        c.delete_model(QWEN)
    assert not c.deletes()


def test_delete_model_allows_one_the_server_and_runs_dont_use():
    c = CacheCluster(jobs="7|scamlens-llm|RUNNING|1:00|8:00:00|avenue|avenue\n"
                          "9|scamlens-finetune-v1|RUNNING|1:00|8:00:00|avenue|avenue\n",
                     serve_head="Model: gpt2\n", params={"v1": {"model": "gpt2"}})
    c.delete_model(QWEN)
    assert len(c.deletes()) == 1


@pytest.mark.parametrize("model", ["$(id)", "a b", "x;rm -rf ~", "../evil", ""])
def test_unsafe_model_names_never_reach_the_shell(model):
    c = CacheCluster()
    with pytest.raises(ClusterError):
        c.delete_model(model)
    assert not c.commands


@pytest.mark.parametrize("script", ["finetune.sbatch", "serve_llm.sbatch", "setup_finetune.sh"])
def test_shell_scripts_parse(script):
    subprocess.run(["bash", "-n", script], cwd=ROOT / "cluster", check=True)


def test_finetune_params_check_their_limits():
    assert FinetuneParams(batch_size=8.0).batch_size == 8
    for bad in ({"lora_r": 65}, {"lr": 1.0}, {"epochs": float("nan")}, {"batch_size": 2.5}, {"batch_size": True},
                {"epochs": "3"}, {"scheduler": "magic"}, {"gpu": "a40; rm -rf ~"}, {"hours": 25}, {"val_ratio": 0.9}):
        with pytest.raises(ClusterError):
            FinetuneParams(**bad)
    with pytest.raises(ClusterError, match="Unknown settings"):
        FinetuneParams.from_dict({"nope": 1})


def test_finetune_uploads_params_and_test_file():
    c = FakeCluster()
    params = FinetuneParams(epochs=1, lora_r=8, lora_alpha=16, hours=2, gpu="l40s")
    c.start_finetune("v1", b"{}\n", "Qwen/x", params=params, test_dataset=b"t\n")
    run = "/home/me/scratch/scamlens/runs/v1"
    saved = json.loads(c.uploads[f"{run}/params.json"])
    assert saved["lora_r"] == 8 and saved["epochs"] == 1 and saved["model"] == "Qwen/x" and saved["test_sha256"]
    assert c.uploads[f"{run}/test.jsonl"] == b"t\n"
    submit = next(cmd for cmd in c.commands if "sbatch" in cmd)
    assert "--time=02:00:00" in submit and "gpu:l40s:1" in submit


def test_same_name_resumes_only_with_the_same_settings():
    c = FakeCluster()
    c.read_text = lambda path: c.uploads.get(path, b"").decode() or None
    c.start_finetune("v1", b"{}\n", "Qwen/x", params=FinetuneParams())
    c.start_finetune("v1", b"{}\n", "Qwen/x", params=FinetuneParams(hours=3))  # time limit may change
    with pytest.raises(ClusterError, match="different settings.*lora_r"):
        c.start_finetune("v1", b"{}\n", "Qwen/x", params=FinetuneParams(lora_r=8))
    with pytest.raises(ClusterError, match="dataset_sha256"):
        c.start_finetune("v1", b"other\n", "Qwen/x", params=FinetuneParams())


def test_non_finite_metrics_become_gaps_so_the_response_is_valid_json():
    rows, _ = parse_metrics(b'{"step": 1, "loss": 0.2, "grad_norm": Infinity}\n{"step": 2, "loss": NaN}\n')
    assert rows == [{"step": 1, "loss": 0.2, "grad_norm": None}, {"step": 2, "loss": None}]
    json.dumps(rows, allow_nan=False)


def test_metrics_wait_for_complete_lines_and_latest_entry_wins():
    rows, used = parse_metrics(b'{"step": 1, "loss": 2.0}\nnot json\n{"step": 2, "lo')
    assert [r["step"] for r in rows] == [1] and used == len(b'{"step": 1, "loss": 2.0}\nnot json\n')
    merged = merge_metrics([{"step": 10, "loss": 2.0}, {"step": 20, "loss": 1.5}, {"step": 20, "val_loss": 1.9},
                            {"step": 10, "loss": 1.8}, {"step": 20, "loss": 1.4}])
    assert [(r["step"], r.get("loss"), r.get("val_loss")) for r in merged] == [
        (10, 1.8, None), (20, 1.4, None), (20, None, 1.9)]


def test_stratified_split_keeps_every_class():
    rows = [{"i": i, "label": "likely_scam"} for i in range(95)] + [{"i": i, "label": "likely_genuine"} for i in range(5)]
    train, val = split(rows, 0.1, 1)
    assert {r["label"] for r in val} == {"likely_scam", "likely_genuine"}
    assert len(train) + len(val) == 100 and not ({id(r) for r in train} & {id(r) for r in val})
    assert split(rows, 0, 1)[1] == []


def test_labels_and_replies_are_read_for_scoring():
    labelled = prepare_dataset("a.csv", b"text,label\nPay now,scam\n").examples[0]
    assert label_of(labelled) == "likely_scam"
    assert label_of(CHAT) is None
    assert parse_risk('{"risk": "likely_genuine"}') == "likely_genuine"
    assert parse_risk("likely_scam or likely_genuine") is None
    assert parse_risk("I cannot tell") is None and parse_risk(None) is None


def test_chart_cadence_follows_run_length():
    assert cadence(50) == (1, 5)
    assert cadence(10_000) == (100, 1000)
    assert total_steps(100, 4, 2, 3) == 36
    assert total_steps(1, 4, 8, 0.1) == 1


def test_metrics_rows_keep_only_training_and_validation_logs():
    assert metrics_row({"train_runtime": 3.0, "epoch": 1}, 5, 10, 1.0) is None
    assert metrics_row({"loss": 1.2, "learning_rate": 1e-4, "grad_norm": 0.5, "epoch": 0.5}, 5, 10, 1.0) == {
        "step": 5, "total_steps": 10, "epoch": 0.5, "time": 1.0, "loss": 1.2, "learning_rate": 1e-4, "grad_norm": 0.5}
    assert metrics_row({"eval_loss": 0.9, "epoch": 1}, 10, 10, 1.0)["val_loss"] == 0.9


def test_config_file_fills_defaults_and_flags_override(tmp_path):
    config = tmp_path / "params.json"
    config.write_text(json.dumps({"model": "ignored", "lora_alpha": 8, "grad_accum": 4, "gpu": "a40", "lr": 0.01}))
    args = parse_args(["--config", str(config), "--model", "m", "--dataset", "d", "--run-dir", "r", "--adapter-dir", "a",
                       "--lr", "0.5"])
    assert args.model == "m" and args.lora_alpha == 8 and args.grad_accum == 4 and args.lr == 0.5


def test_test_sets_get_safe_ids_and_overlap_is_found():
    data = jsonl({"id": "../../evil", "text": "Pay NOW", "label": "scam"}, {"id": "ok", "text": "OTP 123", "label": "ham"},
                 {"id": "ok", "text": "dup id", "label": "ham", "channel": "email"}, {"text": "x", "label": "??"})
    messages, skipped = prepare_test_set("a.jsonl", data)
    assert [m["id"] for m in messages] == ["m1", "ok", "m3"] and len(skipped) == 1
    assert [m["label"] for m in messages] == ["scam", "genuine", "genuine"] and messages[2]["channel"] == "email"
    train = prepare_dataset("t.csv", b"text,label\npay   now,scam\n").examples
    assert count_overlap(["Pay NOW", "OTP 123"], train) == 1


def test_test_set_chat_apps_become_chat():
    rows = [{"text": f"msg {c}", "label": "scam", "channel": c}
            for c in ["WhatsApp", "telegram", "dating_app", "Call Transcript", "sms_or_chat", "fax", "EMAIL", ""]]
    messages, _ = prepare_test_set("a.jsonl", jsonl(*rows))
    assert [m["channel"] for m in messages] == ["chat", "chat", "chat", "chat", "sms", "sms", "email", "sms"]


class PromptOnlyServer(paramiko.ServerInterface):
    """Like a cluster whose PAM setup refuses the plain password method and only accepts the password at a prompt."""

    def __init__(self, prompts):
        self.prompts, self.attempts = prompts, []

    def get_allowed_auths(self, username):
        return "password,keyboard-interactive"

    def check_auth_password(self, username, password):
        self.attempts.append("password")
        return paramiko.AUTH_FAILED

    def check_auth_interactive(self, username, submethods):
        self.attempts.append("keyboard-interactive")
        query = paramiko.InteractiveQuery()
        for prompt, shown in self.prompts:
            query.add_prompt(prompt, shown)
        return query

    def check_auth_interactive_response(self, responses):
        expected = ["" if shown else "right-password" for _, shown in self.prompts]
        return paramiko.AUTH_SUCCESSFUL if list(responses) == expected else paramiko.AUTH_FAILED

    def check_channel_request(self, kind, chanid):
        return paramiko.OPEN_SUCCEEDED

    def check_channel_exec_request(self, channel, command):
        def reply():
            channel.sendall(b"/home/student\n")
            channel.send_exit_status(0)
            channel.close()
        threading.Timer(0.1, reply).start()  # after paramiko has accepted the request, as a real command would be
        return True


@pytest.fixture
def prompt_server(tmp_path, monkeypatch):
    """Starts one fake SSH server per test. Returns (port, fingerprint, server interface)."""
    monkeypatch.setattr(client_module, "KNOWN_HOSTS", tmp_path / "known_hosts")  # never touch the real file
    host_key = paramiko.RSAKey.generate(2048)
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    servers = []

    def start(prompts=(("Password: ", False),)):
        interface = PromptOnlyServer(list(prompts))

        def serve():
            connection, _ = listener.accept()
            transport = paramiko.Transport(connection)
            transport.add_server_key(host_key)
            transport.start_server(server=interface)
            servers.append(transport)  # keeps it alive while the client works
        threading.Thread(target=serve, daemon=True).start()
        return listener.getsockname()[1], host_key.fingerprint, interface

    yield start
    for transport in servers:
        transport.close()
    listener.close()



def test_password_falls_back_to_keyboard_interactive(prompt_server):
    port, fingerprint, server = prompt_server()
    cluster = Cluster("127.0.0.1", "student", password="right-password", port=port, trusted_fingerprint=fingerprint)
    assert cluster.home == "/home/student" and cluster.workspace == "/home/student/scratch/scamlens"
    assert server.attempts == ["password", "keyboard-interactive"]
    cluster.close()


def test_wrong_password_is_still_refused(prompt_server):
    port, fingerprint, server = prompt_server()
    with pytest.raises(ClusterError, match="Login refused"):
        Cluster("127.0.0.1", "student", password="wrong", port=port, trusted_fingerprint=fingerprint)
    assert server.attempts == ["password", "keyboard-interactive"]


def test_password_is_never_typed_into_a_visible_prompt(prompt_server):
    port, fingerprint, _ = prompt_server(prompts=[("Password: ", False), ("Type 1 for a push: ", True)])
    Cluster("127.0.0.1", "student", password="right-password", port=port, trusted_fingerprint=fingerprint).close()


# ---- Hugging Face token (gated models) -------------------------------------------------

TOKEN = "hf_" + "A1b2C3d4E5f6G7h8I9j0K1l2"


class TokenCluster(FakeCluster):
    """FakeCluster whose shell answers the token-file command with the path it created."""

    def run(self, command, timeout=60):
        if '"$d/token"' in command:
            self.commands.append(command)
            return 0, "Welcome to origami!\n/home/me/scratch/hf/token\n", ""
        return super().run(command, timeout)


def test_hf_token_goes_over_sftp_into_a_private_file_never_a_command():
    c = TokenCluster()
    c.save_hf_token(TOKEN)
    assert c.uploads["/home/me/scratch/hf/token"] == TOKEN.encode()
    assert "umask 077" in c.commands[0]
    assert not any(TOKEN in cmd for cmd in c.commands)


@pytest.mark.parametrize("token", ["", "abc", "hf_short", f"{TOKEN}; rm -rf ~", f"$(id){TOKEN}"])
def test_malformed_hf_tokens_are_refused_before_touching_the_cluster(token):
    c = TokenCluster()
    with pytest.raises(ClusterError, match="Hugging Face token"):
        c.save_hf_token(token)
    assert not c.commands and not c.uploads


def test_setup_saves_the_token_first_and_keeps_the_old_one_when_left_out():
    c = TokenCluster()
    c.start_setup("meta-llama/Llama-3.1-8B-Instruct", hf_token=TOKEN)
    assert list(c.uploads)[0] == "/home/me/scratch/hf/token"
    assert "nohup" in c.commands[-1] and "meta-llama/Llama-3.1-8B-Instruct" in c.commands[-1]
    assert not any(TOKEN in cmd for cmd in c.commands)

    c = TokenCluster()
    c.start_setup("Qwen/Qwen3-14B")
    assert not any(path.endswith("/token") for path in c.uploads)


def test_a_bad_model_name_stops_setup_before_the_token_is_saved():
    c = TokenCluster()
    with pytest.raises(ClusterError):
        c.start_setup("x;rm -rf ~", hf_token=TOKEN)
    assert not c.uploads and not c.commands


# ---- the server job's port ---------------------------------------------------------------

class LocalLogCluster(FakeCluster):
    """Runs the log-reading commands in a local shell, against a log file in a temp folder."""

    def __init__(self, workspace):
        super().__init__()
        self.workspace = str(workspace)

    def run(self, command, timeout=60):
        done = subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=timeout)
        return done.returncode, done.stdout, done.stderr


SERVE_JOB_7 = Job("7", "scamlens-llm", "RUNNING", "1:00", "8:00:00", "avenue", "avenue")


@pytest.mark.parametrize("log, header", [
    # A requeued job appends a new header with a new port; the last one counts.
    ("Node: avenue  Model: gpt2  Port: 41234\nINFO: ...\nNode: lucas  Model: gpt2  Port: 52001\nINFO: ...\n",
     ("gpt2", 52001)),
    ("Node: avenue  Model: Qwen/Qwen3-14B\nTunnel from your laptop: ...\n", ("Qwen/Qwen3-14B", None)),  # an older job
    ("", (None, None)),  # not started yet
])
def test_server_header_gives_the_last_model_and_port(tmp_path, log, header):
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "serve-7.log").write_text(log)
    assert LocalLogCluster(tmp_path).serve_header(SERVE_JOB_7) == header


def test_server_header_of_a_missing_log_is_empty(tmp_path):
    assert LocalLogCluster(tmp_path).serve_header(SERVE_JOB_7) == (None, None)


def test_tunnel_forwards_to_the_jobs_port_on_the_node():
    asked = []

    class Transport:
        def open_channel(self, kind, dest, src):
            asked.append((kind, dest))
            raise paramiko.SSHException("nothing there")  # the tunnel then just closes the connection

    tunnel = Tunnel(Transport(), "avenue", 0, 41234)
    try:
        with socket.create_connection(tunnel._server.server_address, timeout=2):
            for _ in range(200):
                if asked:
                    break
                threading.Event().wait(0.01)
    finally:
        tunnel.close()
    assert asked == [("direct-tcpip", ("avenue", 41234))]
