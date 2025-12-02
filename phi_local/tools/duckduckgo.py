"""A minimal DuckDuckGo wrapper that uses duckduckgo_search package to fetch results.

This tries to be robust across package API versions and falls back gracefully.
"""
from typing import Any, Dict

try:
    import duckduckgo_search as ddgs
except Exception:
    ddgs = None


def _get_ddg_func():
    if ddgs is None:
        return None
    # Common function names across versions
    for name in ("ddg", "search", "ddg_answers"):
        if hasattr(ddgs, name):
            return getattr(ddgs, name)
    return None


def DuckDuckGo():
    def tool(query: str, max_results: int = 5) -> Dict[str, Any]:
        ddg_func = _get_ddg_func()
        if ddg_func is None:
            return {"error": "duckduckgo_search is not available. Install duckduckgo-search or update your package."}
        try:
            # Different function signatures exist, try to call with common args and fallback to basic signature
            try:
                results = ddg_func(query, region='wt-wt', safesearch='Off', time='y', max_results=max_results)
            except TypeError:
                # Try a simpler call signature
                results = ddg_func(query, max_results)
            return {"results": results}
        except Exception as e:
            return {"error": str(e)}

    return tool

