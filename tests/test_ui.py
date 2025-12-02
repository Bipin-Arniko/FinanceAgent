from fastapi.testclient import TestClient
from ui.playground_app import app, playground
import pytest


def test_list_agents():
    client = TestClient(app)
    res = client.get("/agents")
    assert res.status_code == 200
    data = res.json()
    assert "agents" in data


def test_generate_endpoint():
    client = TestClient(app)
    payload = {"agent": "Finance Agent", "prompt": "Provide a short summary", "params": {"ticker": "AAPL", "start": "2022-01-01", "end": "2022-02-01"}}
    # Patch the finance agent tools to avoid network calls
    from agents.finance_agent import finance_agent
    import types
    finance_agent.tools = [lambda **kwargs: {"history": {"2022-01-01": {"Close": 150.0}}}]
    res = client.post("/playground/run", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "tools" in data or "result" in data
