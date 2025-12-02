"""Minimal playground wrapper using FastAPI.
This implements a small app that lists agents and provides a /generate endpoint
to query an agent for a prompt.
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel
from typing import List


class Prompt(BaseModel):
    agent: str
    prompt: str
    params: dict = {}


class Playground:
    def __init__(self, agents: List):
        self.agents = {a.name: a for a in agents}

    def get_app(self):
        app = FastAPI()

        @app.get("/agents")
        def list_agents():
            return {"agents": list(self.agents.keys())}

        @app.get("/")
        def index():
            agent_list = "<br>".join([f"<li>{a}</li>" for a in self.agents.keys()])
            html = f"""
            <html>
                <head>
                    <title>Playground</title>
                </head>
                <body>
                    <h1>Playground</h1>
                    <p>Available agents:</p>
                    <ul>
                        {agent_list}
                    </ul>
                    <p>API:</p>
                    <ul>
                      <li><a href="/agents">/agents</a> - list agents</li>
                      <li><a href="/docs">/docs</a> - OpenAPI UI</li>
                              <li><a href="/generate">/generate</a> - endpoint to query an agent (POST)</li>
                              <li><a href="/playground/forecast">/playground/forecast (GET)</a> - run a default NVDA forecast</li>
                              <li>/playground/forecast (POST) - run custom forecast (ticker,start,end)</li>
                    </ul>
                </body>
            </html>
            """
            return HTMLResponse(content=html, status_code=200)

        # Serve a no-op favicon response to avoid 404 logs
        @app.get("/favicon.ico")
        def favicon():
            return Response(status_code=204)

        # Apple touch icons - serve no-content to avoid the 404 logged in browsers
        @app.get("/apple-touch-icon.png")
        def apple_touch_icon():
            return Response(status_code=204)

        @app.get("/apple-touch-icon-precomposed.png")
        def apple_touch_icon_precomposed():
            return Response(status_code=204)

        @app.post("/generate")
        def generate(prompt: Prompt):
            agent = self.agents.get(prompt.agent)
            if agent is None:
                raise HTTPException(status_code=404, detail="Agent not found")
            res = agent.run(prompt.prompt, **(prompt.params or {}))
            return {"agent": prompt.agent, "result": res}

        return app


def serve_playground_app(app_str_or_obj, reload: bool = False):
    """Helper to run the FastAPI app using uvicorn. Expects import path like 'ui.playground_app:app'
    or a FastAPI app object.
    """
    import uvicorn
    if isinstance(app_str_or_obj, str):
        # import string
        module, attr = app_str_or_obj.split(":")
        mod = __import__(module, fromlist=[attr.split(".")[0]])
        app = getattr(mod, attr)
    else:
        app = app_str_or_obj
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=reload)
