import httpx
import pytest
from fastapi.testclient import TestClient

from app import main
from app.cost import BudgetExceeded, TokenWindow
from app.providers import ProviderPolicy, retry_delay
from scripts.resilience import provider_runs
from scripts.tenant_load import waves


def test_budget_rolls_without_resetting_later_charges():
    now = [0]
    limit = TokenWindow(10, lambda: now[0])
    limit.reserve(6)
    now[0] = 30
    limit.reserve(4)
    now[0] = 59.9
    with pytest.raises(BudgetExceeded):
        limit.reserve(1)
    now[0] = 60
    limit.reserve(6)
    assert limit.used == 10
    with pytest.raises(BudgetExceeded):
        limit.reserve(1)


@pytest.mark.parametrize("value", [0, -1, True, 1.2])
def test_invalid_budget(value):
    with pytest.raises(ValueError):
        TokenWindow(value)
    with pytest.raises(ValueError):
        TokenWindow(10).reserve(value)


def test_adapter_fault_matrix_and_concurrent_budget():
    pytest.importorskip("openai")
    result = provider_runs()
    assert result["accepted"] == 10 and result["blocked"] == 90
    assert result["window_recovered"] and result["unreserved_retry_blocked"]
    assert [s["attempts"] for s in result["scenarios"]] == [2, 2, 2, 3, 1]
    assert all(s["next_request_ok"] for s in result["scenarios"])


def test_budget_failure_is_throttled(monkeypatch):
    def blocked(*args):
        raise BudgetExceeded("internal")

    monkeypatch.setattr(main, "query", blocked)
    with TestClient(main.app) as client:
        response = client.post("/query", json={"question": "What happened?"})
    assert response.status_code == 429 and response.headers["retry-after"] == "60"
    assert "internal" not in response.text


def test_retry_after_and_opt_out():
    sdk = pytest.importorskip("openai")
    def delay(headers):
        response = httpx.Response(429, headers=headers, request=httpx.Request("POST", "https://provider.invalid"))
        return retry_delay(sdk.RateLimitError("busy", response=response, body=None), .05)

    assert delay({"retry-after-ms": "250"}) == .25
    assert delay({"retry-after": "60"}) is None
    assert delay({"x-should-retry": "false"}) is None
    with pytest.raises(ValueError):
        ProviderPolicy(max_retries=-1)


def test_load_counts_transport_errors_and_fails_on_mismatches():
    def fake(i):
        if i == 2:
            raise httpx.ReadTimeout("slow")
        return 1, str(i), True

    result = waves(fake, 4, 2, 2)
    assert result["error_rate"] == .25 and result["errors"] == {"ReadTimeout": 1}

    def leak(i):
        raise RuntimeError("Wrong tenant")

    with pytest.raises(RuntimeError, match="Wrong tenant"):
        waves(leak, 2, 2, 1)
