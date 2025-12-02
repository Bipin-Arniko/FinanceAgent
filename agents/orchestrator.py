from phi_local.agent import Agent
from phi_local.model import LocalModel
from utils.config import get_model_config
from agents.web_search_agent import web_search_agent
from agents.finance_agent import finance_agent

cfg = get_model_config()

orchestrator_agent = Agent(
    name="Orchestrator Agent",
    role="Combine ML forecasts + finance data + web search insights",
    model=LocalModel(model_name=cfg.model_name, device=cfg.device, backend=cfg.llm_backend),
    team=[web_search_agent, finance_agent],
    instructions=[
        "Summarize predictions, news, fundamentals, and key insights.",
        "Always provide clear tables.",
        "Cite sources properly."
    ],
    show_tool_calls=True,
    markdown=True,
)