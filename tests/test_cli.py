import sys
import json
import io
import contextlib
import pandas as pd

from main import main as main_entry


def run_cli(args):
    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0]] + args
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main_entry()
        return buf.getvalue()
    finally:
        sys.argv = old_argv


def test_list_agents():
    out = run_cli(["list-agents"])
    assert "Finance Agent" in out
    assert "Web Search Agent" in out


def test_forecast_cli(monkeypatch):
    # Mock yfinance and run_forecast
    import ml_engine.forecast_pipeline as fp

    def fake_download(ticker, start=None, end=None):
        dates = pd.date_range(start='2020-01-01', periods=10, freq='D')
        df = pd.DataFrame({'Close': range(100, 110)}, index=dates)
        return df

    monkeypatch.setattr('yfinance.download', fake_download)

    monkeypatch.setattr(fp, 'run_forecast', lambda df: {'ok': True})

    out = run_cli(["forecast", "--ticker", "NVDA", "--start", "2020-01-01", "--end", "2020-01-10"])
    assert '"ok": true' in out.lower()


def test_agent_run_cli(monkeypatch):
    # Monkeypatch the finance_agent to return deterministic response
    import agents.finance_agent as fa

    def fake_run(prompt, **kwargs):
        return {"result": "fake response", "tools": kwargs}

    monkeypatch.setattr(fa.finance_agent, 'run', fake_run)
    out = run_cli(["agent-run", "--agent", "Finance Agent", "--prompt", "Hello", "--params", '{"ticker":"AAPL"}'])
    assert 'fake response' in out
    assert '"ticker": "AAPL"' in out
