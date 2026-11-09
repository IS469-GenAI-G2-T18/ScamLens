"""The one in-process app state: cluster login, LLM overrides, uploaded datasets and background jobs.

It lives as long as the server, so the cluster login and tunnel survive a browser reload.
"""
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

from fastapi import HTTPException, Request

from agent import preset
from agent.config import AgentConfig
from agent.llm import list_models
from cluster.client import SERVER_PORT, Cluster, ClusterError, node_for_tunnel, serve_profile

STATUS_TTL_S = 8     # the header polls this, and each check runs squeue over SSH
KEEP_FINISHED_JOBS = 30
KEEP_UPLOADS = 8
# Settings this laptop keeps across restarts. Never secrets: the cluster login stays in memory only.
SETTINGS_FILE = Path(__file__).resolve().parent.parent / "results" / "web_settings.json"


def _read_settings() -> dict:
    try:
        settings = json.loads(SETTINGS_FILE.read_text())
    except (OSError, ValueError):
        return {}
    return settings if isinstance(settings, dict) else {}


def _saved_local_port() -> int:
    port = _read_settings().get("local_port")
    return port if isinstance(port, int) and not isinstance(port, bool) and 1024 <= port <= 65535 else SERVER_PORT


class JobCancelled(Exception):
    """Raised inside a job's thread to stop it at a safe point."""


class Job:
    """Work on a background thread. Events are kept, so a reloaded page can read them again from the start."""

    def __init__(self, job_id: str, kind: str, title: str):
        self.id, self.kind, self.title = job_id, kind, title
        self.status = "running"   # running, done, failed or cancelled
        self.events: list[dict] = []
        self.result = None
        self.error: str | None = None
        self.cancel = threading.Event()

    def emit(self, type_: str, data: dict, t: float | None = None) -> None:
        self.events.append({"type": type_, "t": t, "data": data})

    def summary(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title, "status": self.status, "error": self.error}


class AppState:
    def __init__(self):
        self.cluster: Cluster | None = None
        self.llm_overrides: dict = {}   # base_url, api_key and chat_template_kwargs while the cluster's server is up
        self._served: tuple[str, str, int] | None = None  # (job id, base model, node port), from the job's log
        self.selected_model: str | None = None
        self.local_port = _saved_local_port()
        self.connection_dropped = False
        self.jobs: dict[str, Job] = {}
        self.uploads: dict[str, dict] = {}
        self.metrics_poll_s = 5.0
        self._tools_cache: dict[tuple, list[str]] = {}
        self._lock = threading.Lock()
        self._status_lock = threading.Lock()
        self._status: dict | None = None
        self._status_at = 0.0

    # ---- LLM settings ------------------------------------------------------------------

    def config(self, system: str = "S4", **kwargs) -> AgentConfig:
        return preset(system, **{**self.llm_overrides, **kwargs})

    def models(self) -> dict:
        """What the LLM server offers, and which one is selected. A dead server still shows the configured model."""
        cfg = self.config()
        try:
            models, reachable = list_models(cfg.base_url, cfg.api_key), True
        except Exception:
            models, reachable = [{"id": cfg.model, "parent": None}], False
        ids = [m["id"] for m in models]
        wanted = self.selected_model or cfg.model
        return {"models": models, "reachable": reachable, "selected": wanted if wanted in ids else ids[0] if ids else None,
                "base_url": cfg.base_url, "source": "cluster" if self.llm_overrides else ".env"}

    # ---- cluster -----------------------------------------------------------------------

    def set_cluster(self, cluster: Cluster | None) -> None:
        self.cluster = cluster
        self.connection_dropped = False
        self.llm_overrides = {}
        self.forget_status()

    def require_cluster(self) -> Cluster:
        cluster = self.cluster
        if cluster is None:
            raise HTTPException(409, "Not connected to the cluster.")
        if not cluster.alive:
            self.set_cluster(None)
            self.connection_dropped = True
            raise HTTPException(409, "The connection to the cluster dropped. Jobs keep running there; log in again.")
        return cluster

    def set_local_port(self, port: int) -> None:
        """The laptop end of the tunnel. Saved, so a restarted app opens the tunnel where it was before."""
        self.local_port = port
        try:
            SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
            SETTINGS_FILE.write_text(json.dumps({**_read_settings(), "local_port": port}, indent=2) + "\n")
        except OSError:
            pass  # still used for this run; only the memory of it is lost

    def forget_status(self) -> None:
        self._status_at = 0.0

    def server_status(self) -> dict:
        """State of the LLM job. Also keeps the tunnel pointed at it, because a requeued job can change node."""
        with self._status_lock:
            if self._status is None or time.monotonic() - self._status_at > STATUS_TTL_S:
                self._status = self._check_server()
                self._status_at = time.monotonic()
            return self._status

    def _check_server(self) -> dict:
        cluster = self.cluster
        if cluster is None:
            return {"state": "no_cluster"}
        if not cluster.alive:
            self.set_cluster(None)
            self.connection_dropped = True
            return {"state": "no_cluster"}
        try:
            job = cluster.serve_job()
            if job is None:
                self.llm_overrides = {}
                return {"state": "stopped"}
            info = {"job_id": job.id, "node": job.node, "elapsed": job.elapsed, "limit": job.limit}
            if job.state != "RUNNING":
                return {**info, "state": "queued", "reason": job.reason, "job_state": job.state}
            header = self._serve_header(cluster, job)
            if header is None:  # the job hasn't printed its port yet, and guessing could reach someone else's server
                return {**info, "state": "loading"}
            served, port = header
            info["port"] = port
            tunnel = cluster.open_tunnel(node_for_tunnel(job.node), self.local_port, port)
            base_url = f"http://localhost:{tunnel.local_port}/v1"
            profile = serve_profile(served)
            self.llm_overrides = {"base_url": base_url, "api_key": cluster.api_key(),
                                  "chat_template_kwargs": profile.chat_template_kwargs if profile else {}}
            if profile:
                info |= {"model": served, "tool_parser": profile.tool_parser,
                         "thinking_off": profile.chat_template_kwargs.get("enable_thinking") is False}
        except ClusterError as e:
            return {"state": "error", "error": str(e)}
        try:
            models = list_models(base_url, self.llm_overrides["api_key"], timeout_s=5)
        except Exception:
            self._served = None  # a requeued job prints a new port, so read the log again next time
            return {**info, "state": "loading", "base_url": base_url}
        return {**info, "state": "ready", "base_url": base_url, "models": models}

    def _serve_header(self, cluster: Cluster, job) -> tuple[str, int] | None:
        """The job's base model, which sets per-model request options, and the node port vLLM listens on.

        Cached while the server answers. None until the job has written them to its log.
        """
        if self._served and self._served[0] == job.id:
            return self._served[1], self._served[2]
        served, port = cluster.serve_header(job)
        if not served:
            return None
        port = port or SERVER_PORT  # jobs started before serve_llm.sbatch chose its own port
        self._served = (job.id, served, port)
        return served, port

    def status(self) -> dict:
        server = self.server_status()
        cluster = self.cluster  # read after the check, which can notice a dropped connection
        return {"cluster": {"connected": cluster is not None, "dropped": self.connection_dropped,
                            "user": cluster.user if cluster else None, "host": cluster.host if cluster else None},
                "server": server, "selected_model": self.selected_model}

    # ---- jobs and uploads --------------------------------------------------------------

    def start_job(self, kind: str, title: str, work: Callable[[Job], object], job_id: str | None = None) -> Job:
        """Run work(job) on a thread. Its return value becomes job.result."""
        job = Job(job_id or uuid.uuid4().hex[:12], kind, title)

        def run():
            try:
                job.result = work(job)
                job.status = "done"
            except JobCancelled:
                job.status = "cancelled"
            except Exception as e:
                job.error = str(e) or repr(e)
                job.status = "failed"

        with self._lock:
            finished = [j for j in self.jobs.values() if j.status != "running"]
            for old in finished[:max(0, len(finished) - KEEP_FINISHED_JOBS)]:
                del self.jobs[old.id]
            self.jobs[job.id] = job
        threading.Thread(target=run, daemon=True, name=f"job-{job.id}").start()
        return job

    def running(self, kind: str) -> list[Job]:
        return [j for j in list(self.jobs.values()) if j.kind == kind and j.status == "running"]

    def remember_upload(self, upload: dict) -> str:
        """Uploads wait here between the check and the submit, so the browser only sends a file once."""
        upload_id = uuid.uuid4().hex
        with self._lock:
            self.uploads[upload_id] = upload
            for old in list(self.uploads)[:max(0, len(self.uploads) - KEEP_UPLOADS)]:
                del self.uploads[old]
        return upload_id

    def upload(self, upload_id: str) -> dict:
        if upload_id not in self.uploads:
            raise HTTPException(400, "That upload is gone, because the server restarted. Choose the file again.")
        return self.uploads[upload_id]

    def tool_names(self) -> list[str]:
        return self._tools_cache.get(tuple(self.config().mcp_command), [])

    def remember_tools(self, names: list[str]) -> None:
        if names:  # an empty list means the tool server didn't start, so try again next time
            self._tools_cache[tuple(self.config().mcp_command)] = names

    def close(self) -> None:
        if self.cluster:
            self.cluster.close()


def get_state(request: Request) -> AppState:
    return request.app.state.scamlens
