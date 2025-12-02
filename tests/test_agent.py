import pytest
from agents.finance_agent import finance_agent


def test_finance_agent_run(monkeypatch):
    """Test `finance_agent.run` with a patched yfinance tool to avoid network calls."""
    # Replace first tool (YFinanceTools) with a mock that returns deterministic data
    monkeypatch.setattr(finance_agent, "tools", [lambda **kwargs: {"history": {"2022-01-01": {"Close": 150.0}}}])
    res = finance_agent.run("Summarize the stock", ticker="AAPL", start="2022-01-01", end="2022-02-01")
    assert "tools" in res
    assert isinstance(res["tools"], dict)
    assert "history" in res["tools"] or res["tools"] == {}
    assert "result" in res
    assert isinstance(res["result"], str)
