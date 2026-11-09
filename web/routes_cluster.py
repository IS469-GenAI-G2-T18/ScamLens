"""Cluster login, one-time setup, and the LLM server job. All SSH work is in cluster/client.py."""
import os
import re
from dataclasses import asdict

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, SecretStr

from agent.config import AgentConfig
from agent.present import tool_calling_ok
from cluster.client import GPUS, SERVER_PORT, connect

from .state import AppState, get_state

router = APIRouter(prefix="/api/cluster")
DEFAULT_MODEL = "Qwen/Qwen3-14B"
# Hugging Face names the refused model in its error: "Access to model X is restricted" or ".../X/resolve/...".
GATED_MODEL_RE = re.compile(r"Access to model (\S+?) is restricted|huggingface\.co/([\w.-]+/[\w.-]+)/resolve/")


class Login(BaseModel):
    host: str = Field(min_length=1)
    user: str = Field(min_length=1)
    password: str | None = None
    key_path: str | None = None
    passphrase: str | None = None
    port: int = Field(default=22, ge=1, le=65535)
    trusted_fingerprint: str | None = None


class Setup(BaseModel):
    model: str = DEFAULT_MODEL
    hf_token: SecretStr | None = None  # for gated models; SecretStr keeps it out of logs and reprs


class ServerStart(BaseModel):
    model: str = DEFAULT_MODEL
    adapters: list[str] = []
    hours: int = Field(default=8, ge=1, le=24)
    gpu: str = GPUS[0]
    local_port: int = Field(default=SERVER_PORT, ge=1024, le=65535)


class ToolTest(BaseModel):
    model: str


class ModelDelete(BaseModel):
    model: str = Field(min_length=1)


@router.get("/defaults")
def defaults(state: AppState = Depends(get_state)):
    return {"host": os.getenv("CLUSTER_HOST", ""), "user": os.getenv("CLUSTER_USER", ""),
            "key_path": "~/.ssh/id_ed25519", "model": DEFAULT_MODEL, "gpus": list(GPUS), "local_port": state.local_port}


@router.post("/login")
def login(body: Login, state: AppState = Depends(get_state)):
    """The secret is only passed on to the SSH login. It is never stored, logged or returned."""
    state.set_cluster(None)
    state.set_cluster(connect(host=body.host.strip(), user=body.user.strip(), password=body.password or None,
                              key_path=(body.key_path or "").strip() or None, passphrase=body.passphrase or None,
                              port=body.port, trusted_fingerprint=body.trusted_fingerprint))
    return state.status()


@router.post("/logout")
def logout(state: AppState = Depends(get_state)):
    if state.cluster:
        state.cluster.close()
    state.set_cluster(None)
    return state.status()


@router.get("/setup")
def setup_status(state: AppState = Depends(get_state)):
    cluster = state.require_cluster()
    setup_state = cluster.setup_state()
    log = cluster.setup_log() if setup_state != "not_started" else ""
    # A gated model (e.g. Llama) needs an approved Hugging Face account and its token. Say so plainly.
    gated = setup_state == "failed" and ("GatedRepoError" in log or "Cannot access gated repo" in log)
    match = GATED_MODEL_RE.search(log) if gated else None
    gated_model = (match.group(1) or match.group(2)) if match else None
    return {"state": setup_state, "log": log, "gated": gated, "gated_model": gated_model}


@router.post("/setup")
def run_setup(body: Setup, state: AppState = Depends(get_state)):
    token = body.hf_token.get_secret_value().strip() if body.hf_token else None
    state.require_cluster().start_setup(body.model.strip(), hf_token=token or None)
    return {"state": "running"}


@router.get("/models")
def downloaded_models(state: AppState = Depends(get_state)):
    """Base models downloaded to the cluster, so unused ones can be deleted to free disk space."""
    return state.require_cluster().downloaded_models()


@router.post("/models/delete")
def delete_model(body: ModelDelete, state: AppState = Depends(get_state)):
    model = body.model.strip()
    return {"deleted": model, "freed_bytes": state.require_cluster().delete_model(model)}


@router.get("/server")
def server(state: AppState = Depends(get_state)):
    cluster = state.require_cluster()
    return {**state.server_status(), "adapters": cluster.adapters(), "local_port": state.local_port}


@router.get("/server/log")
def server_log(state: AppState = Depends(get_state)):
    cluster = state.require_cluster()
    job = cluster.serve_job()
    return {"log": cluster.serve_log(job.id) if job else ""}


@router.post("/server/start")
def start_server(body: ServerStart, state: AppState = Depends(get_state)):
    cluster = state.require_cluster()
    state.set_local_port(body.local_port)
    job_id = cluster.start_server(body.model.strip(), body.adapters, body.hours, body.gpu)
    state.forget_status()
    return {"job_id": job_id}


@router.post("/server/stop")
def stop_server(state: AppState = Depends(get_state)):
    cluster = state.require_cluster()
    if job := cluster.serve_job():
        cluster.cancel(job.id)
    state.llm_overrides = {}
    state.forget_status()
    return {"state": "stopped"}


@router.post("/test-tools")
def test_tools(body: ToolTest, state: AppState = Depends(get_state)):
    """The agent is useless with a model that stops calling tools."""
    try:
        passed, detail = tool_calling_ok(AgentConfig(**state.llm_overrides, model=body.model))
    except Exception as e:
        return {"passed": False, "ran": False, "detail": f"The test could not run: {e}"}
    return {"passed": passed, "ran": True, "detail": detail}


@router.get("/jobs")
def jobs(state: AppState = Depends(get_state)):
    return [asdict(j) for j in state.require_cluster().jobs()]
