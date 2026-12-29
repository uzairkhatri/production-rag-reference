from concurrent.futures import ThreadPoolExecutor
from threading import Event

from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
import pytest

from app.limits import Admission, BodyLimit


def test_rate_refill_and_isolation(monkeypatch):
    monkeypatch.setenv("RAG_BURST", "1")
    monkeypatch.setenv("RAG_REQUESTS_PER_MINUTE", "30")
    clock = [0.]
    gate = Admission(lambda: clock[0])
    with gate.slot("a"):
        pass
    with gate.slot("b"):
        pass
    clock[0] = .25
    with pytest.raises(HTTPException) as error, gate.slot("a"):
        pytest.fail("admitted over quota")
    assert error.value.status_code == 429
    assert error.value.headers["Retry-After"] == "2"
    clock[0] = 2.
    with gate.slot("a"):
        pass


def test_concurrency_and_cleanup(monkeypatch):
    monkeypatch.setenv("RAG_MAX_INFLIGHT", "1")
    monkeypatch.setenv("RAG_MAX_TOTAL_INFLIGHT", "2")
    gate = Admission()
    started, release = Event(), Event()

    def hold():
        with gate.slot("a"):
            started.set()
            assert release.wait(5)
            raise ValueError("operation failed")

    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(hold)
        try:
            assert started.wait(5)
            with pytest.raises(HTTPException), gate.slot("a"):
                pytest.fail("tenant limit bypassed")
            with gate.slot("b"):
                with pytest.raises(HTTPException), gate.slot("c"):
                    pytest.fail("global limit bypassed")
        finally:
            release.set()
        with pytest.raises(ValueError):
            job.result()
    with gate.slot("a"):
        assert gate.total == 1
    assert gate.total == 0


def test_streamed_body_limit():
    api = FastAPI()
    api.add_middleware(BodyLimit, maximum=5)

    @api.post("/size")
    async def size(request: Request):
        return len(await request.body())

    with TestClient(api) as client:
        assert client.post("/size", content=b"12345").json() == 5
        assert client.post("/size", content=iter([b"123", b"456"])).status_code == 413


def test_invalid_limit(monkeypatch):
    monkeypatch.setenv("RAG_MAX_INFLIGHT", "0")
    with pytest.raises(ValueError):
        Admission()
