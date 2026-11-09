"""App setup: the Host and Origin check, error responses, job streams and the built frontend."""
import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import paramiko
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from cluster.client import ClusterError, UnknownHostKey

from . import routes_cluster, routes_evaluate, routes_finetune, routes_investigate, routes_quick_score
from .state import AppState, get_state

HOST = "127.0.0.1"
LOCAL_NAMES = {"127.0.0.1", "localhost"}
DIST = Path(__file__).parent / "frontend" / "dist"


class LocalOnly:
    """Refuse anything that isn't this app's own page.

    The server holds a live cluster login and has no user accounts. Binding to localhost keeps other machines out.
    This check keeps out other websites open in the same browser, including through DNS rebinding.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
            if problem := self.problem(headers):
                await PlainTextResponse(problem, status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)

    @staticmethod
    def problem(headers: dict) -> str | None:
        host = headers.get("host", "")
        if urlsplit(f"//{host}").hostname not in LOCAL_NAMES:
            return "Unexpected Host header."
        origin = headers.get("origin")
        if origin is not None and urlsplit(origin).netloc != host:
            return "Requests from other websites are not allowed."
        # Some cross-site requests carry no Origin, such as an image tag. Browsers mark those with this header.
        if headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
            return "Requests from other websites are not allowed."
        return None


jobs = APIRouter(prefix="/api/jobs")


@jobs.get("")
def list_jobs(kind: str | None = None, state: AppState = Depends(get_state)):
    return [j.summary() for j in list(state.jobs.values()) if kind is None or j.kind == kind]


@jobs.post("/{job_id}/cancel")
def cancel_job(job_id: str, state: AppState = Depends(get_state)):
    job = state.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "No such job.")
    job.cancel.set()
    return job.summary()


@jobs.get("/{job_id}/events")
async def job_events(job_id: str, request: Request, state: AppState = Depends(get_state),
                     last_event_id: str | None = Header(default=None)):
    """Every event so far, then new ones live. Ends with an event of type "end"."""
    job = state.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "No such job.")
    start = int(last_event_id) + 1 if last_event_id and last_event_id.isdigit() else 0

    async def stream():
        sent = start
        while True:
            finished = job.status != "running"  # read first, so events added just before finishing still go out
            for event in job.events[sent:]:
                yield {"id": str(sent), "data": json.dumps(event, default=str)}
                sent += 1
            if finished:
                yield {"id": str(sent), "data": json.dumps(
                    {"type": "end", "data": {**job.summary(), "result": job.result}}, default=str)}
                return
            await asyncio.sleep(0.1)

    return EventSourceResponse(stream(), ping=15)


def create_app(state: AppState | None = None) -> FastAPI:
    state = state or AppState()

    @asynccontextmanager
    async def lifespan(_app):
        yield
        state.close()

    app = FastAPI(title="ScamLens", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.scamlens = state
    app.add_middleware(LocalOnly)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, exc: RequestValidationError):
        # FastAPI's default response repeats the request body, which can include a password.
        problems = [f"{'.'.join(str(p) for p in e['loc'][1:])}: {e['msg']}" for e in exc.errors()]
        return JSONResponse({"detail": "; ".join(problems)}, status_code=422)

    @app.exception_handler(UnknownHostKey)
    async def unknown_host(_request, exc: UnknownHostKey):
        return JSONResponse({"detail": str(exc), "fingerprint": exc.fingerprint}, status_code=409)

    @app.exception_handler(ClusterError)
    async def cluster_error(_request, exc: ClusterError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(paramiko.SSHException)
    async def ssh_error(_request, exc: paramiko.SSHException):
        return JSONResponse({"detail": f"Lost contact with the cluster: {exc}"}, status_code=502)

    @app.exception_handler(EOFError)
    async def ssh_closed(_request, exc: EOFError):
        return JSONResponse({"detail": "Lost contact with the cluster."}, status_code=502)

    @app.get("/api/status")
    def status():
        return state.status()

    for router in (routes_investigate.router, routes_cluster.router, routes_finetune.router, routes_evaluate.router,
                   routes_quick_score.router, jobs):
        app.include_router(router)

    if DIST.is_dir():
        app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
    else:
        @app.get("/")
        def no_frontend():
            return PlainTextResponse("The frontend has not been built. Run: cd web/frontend && npm ci && npm run build")
    return app
