from agents.orchestrator import orchestrator_agent


def test_orchestrator_collates_team(monkeypatch):
    # Create two dummy agents with run() method returning simple results
    class DummyAgent:
        def __init__(self, name):
            self.name = name

        def run(self, prompt, **kwargs):
            return {"result": f"{self.name} says {prompt}"}

    # Replace team with dummy agents
    dummy1 = DummyAgent("dummy1")
    dummy2 = DummyAgent("dummy2")
    monkeypatch.setattr(orchestrator_agent, 'team', [dummy1, dummy2])
    res = orchestrator_agent.run("What do you think?")
    assert 'team' in res
    assert 'dummy1' in res['team']
    assert 'dummy2' in res['team']
    assert 'result' in res
