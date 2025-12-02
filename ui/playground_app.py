from phi_local.playground import Playground
from agents.web_search_agent import web_search_agent
from agents.finance_agent import finance_agent
from agents.orchestrator import orchestrator_agent
from pydantic import BaseModel
from typing import Dict, Any
from fastapi import FastAPI
from fastapi.responses import JSONResponse
import yfinance as yf
from ml_engine.forecast_pipeline import run_forecast


class Prompt(BaseModel):
    agent: str
    prompt: str
    params: Dict[str, Any] = {}


# Create a FastAPI app and expose an explicit endpoint that calls the selected agent
playground = Playground(agents=[orchestrator_agent, finance_agent, web_search_agent])
app = playground.get_app()


@app.post('/playground/run')
def run_prompt(payload: Prompt):
    agent = playground.agents.get(payload.agent)
    if agent is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail='Agent not found')
    return agent.run(payload.prompt, **(payload.params or {}))


class ForecastRequest(BaseModel):
    ticker: str = "NVDA"
    start: str = "2020-01-01"
    end: str = "2024-12-01"


@app.get('/playground/forecast')
def forecast_get():
    """Run a default forecast (NVDA) via GET for quick verification."""
    try:
        df = yf.download("NVDA", start="2020-01-01", end="2024-12-01")
        results = run_forecast(df)
        return JSONResponse(status_code=200, content={"success": True, "results": results})
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})


@app.post('/playground/forecast')
def forecast_post(payload: ForecastRequest):
    """Run forecast for a given ticker/date range."""
    try:
        df = yf.download(payload.ticker, start=payload.start, end=payload.end)
        results = run_forecast(df)
        return JSONResponse(status_code=200, content={"success": True, "results": results})
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})
# Legacy export removed; the app is defined above.