from phi_local.agent import Agent
from phi_local.model import LocalModel
from utils.config import get_model_config
from phi_local.tools.duckduckgo import DuckDuckGo


cfg = get_model_config()


web_search_agent = Agent(
    name="Web Search Agent",
    role="Fetch latest news, trends, and market sentiment",
    model=LocalModel(model_name=cfg.model_name, device=cfg.device, backend=cfg.llm_backend),
    tools=[DuckDuckGo()],
    instructions=["Always include sources"],
    markdown=True,
    show_tool_calls=True
)
