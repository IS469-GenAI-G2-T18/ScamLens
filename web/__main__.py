"""Run:  .venv/bin/python -m web    then open http://127.0.0.1:8600"""
import argparse

import uvicorn

from .server import HOST, create_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8600)
    args = parser.parse_args()
    print(f"ScamLens: http://{HOST}:{args.port}", flush=True)
    # No --host option on purpose: this server holds a live cluster login and has no user accounts.
    uvicorn.run(create_app(), host=HOST, port=args.port, log_level="warning", timeout_graceful_shutdown=2)


if __name__ == "__main__":
    main()
