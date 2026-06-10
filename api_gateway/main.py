"""
API Gateway (port 8000)
=======================

Single entry point for the Medical AI platform:

* JWT authentication middleware
* Redis-based sliding-window rate limiting
* ``asyncio.gather`` parallel fan-out across the 5 services
* Prometheus metrics endpoint (``/metrics``)
* Reverse-proxy routing to the 5 backend services
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Dict, List, Optional

import httpx
import jwt
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# --- configuration ---------------------------------------------------------

JWT_SECRET = os.getenv("JWT_SECRET", "change-me-in-production")
JWT_ALGORITHM = "HS256"
RATE_LIMIT = int(os.getenv("RATE_LIMIT", "60"))          # requests
RATE_WINDOW = int(os.getenv("RATE_WINDOW", "60"))        # seconds
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")

SERVICE_URLS: Dict[str, str] = {
    "imaging": os.getenv("IMAGING_URL", "http://imaging:8001"),
    "risk_scoring": os.getenv("RISK_URL", "http://risk_scoring:8002"),
    "survival": os.getenv("SURVIVAL_URL", "http://survival:8003"),
    "nlp": os.getenv("NLP_URL", "http://nlp:8004"),
    "interpretability": os.getenv("INTERP_URL", "http://interpretability:8005"),
}

# --- Prometheus metrics ----------------------------------------------------

from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

REQUEST_COUNT = Counter(
    "gateway_requests_total", "Total requests", ["method", "path", "status"]
)
REQUEST_LATENCY = Histogram(
    "gateway_request_latency_seconds", "Request latency", ["path"]
)

# --- token / auth helpers --------------------------------------------------


def create_access_token(subject: str, expires_in: int = 3600) -> str:
    payload = {"sub": subject, "iat": int(time.time()), "exp": int(time.time()) + expires_in}
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> Dict[str, Any]:
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")


async def require_auth(authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    token = authorization.split(" ", 1)[1]
    return decode_token(token)


# --- Redis rate limiting ---------------------------------------------------


class RateLimiter:
    """Fixed-window rate limiter backed by Redis (fails open if unreachable)."""

    def __init__(self, url: str, limit: int, window: int):
        self.url = url
        self.limit = limit
        self.window = window
        self._client = None

    async def client(self):
        if self._client is None:
            import redis.asyncio as redis

            self._client = redis.from_url(self.url, decode_responses=True)
        return self._client

    async def check(self, identity: str) -> bool:
        """Return True if the request is allowed."""
        try:
            client = await self.client()
            key = f"ratelimit:{identity}:{int(time.time() // self.window)}"
            count = await client.incr(key)
            if count == 1:
                await client.expire(key, self.window)
            return count <= self.limit
        except Exception:
            # fail open: never block traffic just because Redis is down
            return True


limiter = RateLimiter(REDIS_URL, RATE_LIMIT, RATE_WINDOW)

# --- application -----------------------------------------------------------

app = FastAPI(title="Medical AI API Gateway", version="1.0.0")


@app.middleware("http")
async def metrics_and_ratelimit(request: Request, call_next):
    start = time.time()
    # rate limit by client host (auth subject would be better but is per-route)
    identity = request.client.host if request.client else "anonymous"
    if request.url.path not in ("/metrics", "/health", "/token"):
        allowed = await limiter.check(identity)
        if not allowed:
            REQUEST_COUNT.labels(request.method, request.url.path, "429").inc()
            return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded"})

    response = await call_next(request)
    REQUEST_LATENCY.labels(request.url.path).observe(time.time() - start)
    REQUEST_COUNT.labels(request.method, request.url.path, str(response.status_code)).inc()
    return response


class TokenRequest(BaseModel):
    username: str
    password: str


class OrchestrateRequest(BaseModel):
    """Fan-out request: a mapping of service name -> (path, json body)."""

    calls: Dict[str, Dict[str, Any]]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "gateway"}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/token")
def token(req: TokenRequest) -> dict:
    # Demo auth: any non-empty credentials issue a token. Replace with a real
    # user store in production.
    if not req.username or not req.password:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return {"access_token": create_access_token(req.username), "token_type": "bearer"}


async def _proxy(client: httpx.AsyncClient, service: str, path: str, body: Any) -> Any:
    base = SERVICE_URLS[service]
    url = f"{base}{path}"
    resp = await client.post(url, json=body, timeout=30.0)
    resp.raise_for_status()
    return resp.json()


@app.post("/route/{service}/{path:path}")
async def route(
    service: str, path: str, body: Dict[str, Any], _claims=Depends(require_auth)
) -> Any:
    if service not in SERVICE_URLS:
        raise HTTPException(status_code=404, detail=f"Unknown service '{service}'")
    async with httpx.AsyncClient() as client:
        try:
            return await _proxy(client, service, f"/{path}", body)
        except httpx.HTTPStatusError as e:
            raise HTTPException(status_code=e.response.status_code, detail=e.response.text)
        except httpx.RequestError as e:
            raise HTTPException(status_code=502, detail=f"Upstream error: {e}")


@app.post("/orchestrate")
async def orchestrate(req: OrchestrateRequest, _claims=Depends(require_auth)) -> Dict[str, Any]:
    """Call multiple services in parallel with ``asyncio.gather``."""
    async with httpx.AsyncClient() as client:
        names = list(req.calls.keys())
        tasks = []
        for name in names:
            spec = req.calls[name]
            tasks.append(_proxy(client, name, spec.get("path", "/health"), spec.get("body", {})))
        results = await asyncio.gather(*tasks, return_exceptions=True)

    out: Dict[str, Any] = {}
    for name, res in zip(names, results):
        out[name] = {"error": str(res)} if isinstance(res, Exception) else res
    return out


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
