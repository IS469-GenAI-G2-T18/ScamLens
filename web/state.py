"""The one in-process app state: cluster login, LLM overrides, uploaded datasets and background jobs.

It lives as long as the server, so the cluster login and tunnel survive a browser reload.
"""
import threading
import time
import uuid
from typing import Callable

from fastapi import HTTPException, Request

from agent import preset
from agent.config import AgentConfig
from agent.llm import list_models
from cluster.client import SERVER_PORT, Cluster, ClusterError, node_for_tunnel, serve_profile

STATUS_TTL_S = 8     # the header polls this, and each check runs squeue over SSH
KEEP_FINISHED_JOBS = 30
KEEP_UPLOADS = 8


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
        self._served: tuple[str, str] | None = None  # (job id, base model), read once from the job's log
        self.selected_model: str | None = None
        self.local_port = SERVER_PORT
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
            tunnel = cluster.open_tunnel(node_for_tunnel(job.node), self.local_port)
            base_url = f"http://localhost:{tunnel.local_port}/v1"
            served = self._served_model(cluster, job)
            profile = serve_profile(served) if served else None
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
            return {**info, "state": "loading", "base_url": base_url}
        return {**info, "state": "ready", "base_url": base_url, "models": models}

    def _served_model(self, cluster: Cluster, job) -> str | None:
        """The job's base model, which sets per-model request options. A job never changes model, so it's cached."""
        if self._served and self._served[0] == job.id:
            return self._served[1]
        served = cluster.served_model(job)
        if served:  # the log may not be written yet, so try again next time
            self._served = (job.id, served)
        return served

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
