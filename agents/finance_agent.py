from phi_local.agent import Agent
from phi_local.model import LocalModel
from phi_local.tools.yfinance import YFinanceTools
from utils.config import get_model_config

cfg = get_model_config()


finance_agent = Agent(
    name="Finance Agent",
    role="Fetch stock data, fundamentals, and analyst recommendations",
    model=LocalModel(model_name=cfg.model_name, device=cfg.device, backend=cfg.llm_backend),
    tools=[
        YFinanceTools(
            stock_price=True,
            analyst_recommendations=True,
            stock_fundamentals=True,
            company_news=True,
            historical_stock_price=True
        )
    ],
    instructions=["Use tables for displaying financial information"],
    markdown=True,
    show_tool_calls=True
)