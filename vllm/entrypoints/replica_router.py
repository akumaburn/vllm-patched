# SPDX-License-Identifier: Apache-2.0
"""One OpenAI endpoint in front of independent single-GPU replicas.

`--data-parallel-size` steps its ranks in lockstep: an MoE model's expert
dispatch is collective, so whenever one rank has work every rank runs that
forward, padding with a dummy batch. A replica that is idle still costs a
forward, which on this hardware makes two data-parallel cards slower than one
card alone at every load tested.

This router instead serves N replicas that share nothing: each is a separate
server pinned to its own GPU, so a card runs only its own requests. Throughput
adds across cards, while one request still runs at one card's speed.

Requests go to the replica with the fewest in flight. A conversation keeps its
prefix cache by sticking to the replica its prefix last landed on, as long as
that replica is not the busiest.

    python -m vllm.entrypoints.replica_router \
        --port 8000 --backend localhost:8001 --backend localhost:8002
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import sys
from collections import OrderedDict

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from vllm.logger import init_logger

logger = init_logger(__name__)

# How many prefixes to remember for sticky routing.
_STICKY_ENTRIES = 4096
# Body bytes hashed to identify a conversation's prefix.
_STICKY_PREFIX_BYTES = 4096


class Replica:
    def __init__(self, url: str) -> None:
        self.url = url if "://" in url else f"http://{url}"
        self.inflight = 0
        self.healthy = True

    def __repr__(self) -> str:  # pragma: no cover - logging only
        return f"Replica({self.url}, inflight={self.inflight}, healthy={self.healthy})"


class Router:
    """Picks a replica per request and tracks how many each is serving."""

    def __init__(self, replicas: list[Replica]) -> None:
        self.replicas = replicas
        self._sticky: OrderedDict[str, int] = OrderedDict()

    def _live(self) -> list[Replica]:
        live = [r for r in self.replicas if r.healthy]
        return live or list(self.replicas)

    def pick(self, key: str | None) -> Replica:
        live = self._live()
        least = min(r.inflight for r in live)
        # Keep a conversation on its own replica unless that one is the busiest,
        # so the prefix cache keeps paying off without starving the other card.
        if key is not None and (idx := self._sticky.get(key)) is not None:
            chosen = self.replicas[idx]
            if chosen.healthy and chosen.inflight <= least + 1:
                self._sticky.move_to_end(key)
                return chosen
        chosen = min(live, key=lambda r: r.inflight)
        if key is not None:
            self._sticky[key] = self.replicas.index(chosen)
            self._sticky.move_to_end(key)
            while len(self._sticky) > _STICKY_ENTRIES:
                self._sticky.popitem(last=False)
        return chosen


def _sticky_key(body: bytes) -> str | None:
    """Hash the head of the prompt, which a follow-up turn repeats verbatim."""
    if not body:
        return None
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    head = payload.get("messages") or payload.get("prompt")
    if head is None:
        return None
    raw = json.dumps(head, sort_keys=True).encode()[:_STICKY_PREFIX_BYTES]
    return hashlib.sha256(raw).hexdigest()


def build_app(replicas: list[Replica], timeout: float) -> FastAPI:
    app = FastAPI()
    router = Router(replicas)
    # No read timeout: a long prefill can go minutes before the first token.
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=64)
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(timeout, read=None), limits=limits
    )

    @app.on_event("shutdown")
    async def _close() -> None:
        await client.aclose()

    @app.get("/health")
    async def health() -> Response:
        healthy = [r for r in replicas if r.healthy]
        if not healthy:
            return Response(status_code=503)
        return Response(status_code=200)

    @app.get("/router/status")
    async def status() -> JSONResponse:
        return JSONResponse(
            {
                "replicas": [
                    {"url": r.url, "inflight": r.inflight, "healthy": r.healthy}
                    for r in replicas
                ]
            }
        )

    @app.api_route(
        "/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"]
    )
    async def proxy(path: str, request: Request) -> Response:
        body = await request.body()
        replica = router.pick(_sticky_key(body) if request.method == "POST" else None)
        headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in ("host", "content-length")
        }
        url = f"{replica.url}/{path}"
        replica.inflight += 1
        req = client.build_request(
            request.method, url, content=body, headers=headers,
            params=request.query_params,
        )
        try:
            response = await client.send(req, stream=True)
        except httpx.HTTPError as exc:
            replica.inflight -= 1
            replica.healthy = False
            logger.warning("Replica %s failed: %s", replica.url, exc)
            return JSONResponse(
                {"error": {"message": f"replica {replica.url} unreachable: {exc}",
                           "type": "replica_unreachable"}},
                status_code=502,
            )
        replica.healthy = True

        async def stream():
            try:
                async for chunk in response.aiter_raw():
                    yield chunk
            finally:
                await response.aclose()
                replica.inflight -= 1

        passthrough = {
            k: v
            for k, v in response.headers.items()
            if k.lower() not in ("content-length", "transfer-encoding")
        }
        return StreamingResponse(
            stream(), status_code=response.status_code, headers=passthrough
        )

    return app


async def _await_replicas(replicas: list[Replica], timeout: float) -> None:
    """Wait for every replica to answer /health, so the first request lands."""
    async with httpx.AsyncClient(timeout=5.0) as probe:
        deadline = asyncio.get_running_loop().time() + timeout
        pending = list(replicas)
        while pending and asyncio.get_running_loop().time() < deadline:
            still: list[Replica] = []
            for replica in pending:
                with contextlib.suppress(httpx.HTTPError):
                    if (await probe.get(f"{replica.url}/health")).status_code == 200:
                        logger.info("Replica %s is up", replica.url)
                        continue
                still.append(replica)
            pending = still
            if pending:
                await asyncio.sleep(2.0)
        for replica in pending:
            logger.warning("Replica %s did not come up in time", replica.url)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="vllm-replica-router", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--backend", action="append", default=None, metavar="HOST:PORT",
        help="a replica's address; repeat once per card",
    )
    parser.add_argument(
        "--connect-timeout", type=float, default=30.0,
        help="seconds to wait for a replica to accept a connection",
    )
    parser.add_argument(
        "--wait", type=float, default=0.0,
        help="seconds to wait for replicas to report healthy before serving",
    )
    args = parser.parse_args()
    if not args.backend:
        parser.error("give at least one --backend")

    replicas = [Replica(b) for b in args.backend]
    if args.wait:
        asyncio.run(_await_replicas(replicas, args.wait))
    logger.info(
        "Routing %s to %d replica(s): %s",
        f"{args.host}:{args.port}", len(replicas), ", ".join(r.url for r in replicas),
    )
    uvicorn.run(
        build_app(replicas, args.connect_timeout),
        host=args.host, port=args.port, log_level="warning",
    )


if __name__ == "__main__":
    sys.exit(main())
