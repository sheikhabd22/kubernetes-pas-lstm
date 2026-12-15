from fastapi import FastAPI, Request, Response
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST
import time
import hashlib
import asyncio

app = FastAPI(title="CostAware-PAS Benchmark Target Microservice")

# Prometheus Metrics Definitions
REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests received",
    ["method", "endpoint", "status"]
)

REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["endpoint"],
    buckets=[0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 2.0, 5.0]
)

IN_FLIGHT_REQUESTS = Gauge(
    "http_requests_in_flight",
    "Current in-flight requests (Queue Depth indicator)"
)


@app.middleware("http")
async def track_requests(request: Request, call_next):
    # Track queue depth / concurrency
    IN_FLIGHT_REQUESTS.inc()
    start_time = time.time()
    try:
        response = await call_next(request)
        status_code = response.status_code
    except Exception as exc:
        status_code = 500
        raise exc
    finally:
        duration = time.time() - start_time
        IN_FLIGHT_REQUESTS.dec()
        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=request.url.path,
            status=status_code
        ).inc()
        REQUEST_DURATION.labels(endpoint=request.url.path).observe(duration)
    return response


@app.get("/")
def health():
    """Liveness & readiness probe endpoint."""
    return {"status": "ok", "service": "costaware-pas-target"}


@app.get("/work")
def simulate_workload(iterations: int = 15000):
    """
    Simulates CPU-bound computation and memory allocation
    typical of microservice payload handling and cryptography.
    """
    start_time = time.time()
    # CPU-bound hashing workload
    data = b"benchmark-payload-data"
    h = data
    for _ in range(iterations):
        h = hashlib.sha256(h).digest()

    # Small transient memory allocation
    buffer = [x for x in range(min(5000, iterations // 3))]

    elapsed = time.time() - start_time
    return {
        "status": "completed",
        "iterations": iterations,
        "elapsed_seconds": round(elapsed, 4),
        "buffer_size": len(buffer)
    }


@app.get("/metrics")
def metrics():
    """Prometheus metrics scrape target."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

