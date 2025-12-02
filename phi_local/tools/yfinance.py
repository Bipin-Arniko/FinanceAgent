"""Simple yfinance tool to fetch stock data and return organized information."""
import yfinance as yf
import pandas as pd
from typing import Dict, Any


def YFinanceTools(stock_price: bool = True, analyst_recommendations: bool = False, stock_fundamentals: bool = False,
                   company_news: bool = False, historical_stock_price: bool = True):
    """Return a callable tool that can fetch data for a given ticker.
    The tool returns a dictionary with requested data points.
    """
    def tool(ticker: str = "AAPL", start: str = None, end: str = None) -> Dict[str, Any]:
        results = {}
        try:
            t = yf.Ticker(ticker)
            if stock_price or historical_stock_price:
                df = t.history(start=start, end=end)
                results["history"] = df.fillna(0).to_dict(orient="index")
            if stock_fundamentals:
                results["info"] = t.info
            if analyst_recommendations:
                results["recommendations"] = t.recommendations.to_dict(orient="index") if t.recommendations is not None else {}
        except Exception as e:
            results["error"] = str(e)
        return results
    return tool
