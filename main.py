from ml_engine.forecast_pipeline import run_forecast
from phi_local.playground import serve_playground_app
import yfinance as yf
import argparse
import json
import os
import importlib


def get_agents():
    # Import agents dynamically after any safe-mode environment variables are set.
    from agents.finance_agent import finance_agent
    from agents.web_search_agent import web_search_agent
    from agents.orchestrator import orchestrator_agent
    return {
        finance_agent.name: finance_agent,
        web_search_agent.name: web_search_agent,
        orchestrator_agent.name: orchestrator_agent,
    }


def cli_forecast(ticker: str, start: str, end: str):
    df = yf.download(ticker, start=start, end=end)
    results = run_forecast(df)
    print(json.dumps(results, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o), indent=2))


def cli_list_agents():
    agents = get_agents()
    print("Available agents:")
    for name in agents:
        print("-", name)


def cli_agent_run(name: str, prompt: str, params: str, max_new_tokens: int = 32, simulate: bool = False, safe_mode: bool = False):
    # get_agents checks the available agents
    parsed_params = {}
    if params:
        try:
            parsed_params = json.loads(params)
        except Exception:
            # params as key=value pairs separated by commas
            try:
                pairs = [s.strip() for s in params.split(",") if s.strip()]
                for p in pairs:
                    k, v = p.split("=", 1)
                    parsed_params[k.strip()] = v.strip()
            except Exception:
                print("Unable to parse params; pass JSON string or key=value pairs")
                return
    agents = get_agents()
    agent = agents.get(name)
    if agent is None:
        print(f"Agent '{name}' not found. Available: {list(agents.keys())}")
        return
    try:
        if simulate:
            print("[simulate] Returning a simulated agent response without calling an LLM")
            res = {"result": f"Simulated response for agent {name} and prompt '{prompt}'", "tools": parsed_params}
        else:
            parsed_params['max_new_tokens'] = max_new_tokens
            # If safe_mode is requested, run the agent in a subprocess to isolate native crashes
            if safe_mode:
                import subprocess, sys
                cmd = [sys.executable, sys.argv[0], 'agent-run-worker', '--agent', name, '--prompt', prompt, '--params', json.dumps(parsed_params), '--max-new-tokens', str(max_new_tokens)]
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                    if proc.returncode == 0:
                        print(proc.stdout)
                        return
                    else:
                        print(f"Worker process failed (returncode {proc.returncode}), stderr:\n", proc.stderr)
                        print("Falling back to local run...")
                except subprocess.TimeoutExpired:
                    print("Worker process timed out; falling back to direct run")
            res = agent.run(prompt, **parsed_params)
        print(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o), indent=2))
    except Exception as e:
        print(f"Agent run raised an exception: {e}")
        import traceback
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description="Financial agent CLI")
    parser.add_argument('--safe-mode', action='store_true', help='Run in safe mode (limits threads, default to small models)')
    sub = parser.add_subparsers(dest="command")

    p_forecast = sub.add_parser("forecast", help="Run ML forecasting for a ticker")
    p_forecast.add_argument("--ticker", default="NVDA")
    p_forecast.add_argument("--start", default="2020-01-01")
    p_forecast.add_argument("--end", default="2024-12-01")

    p_list = sub.add_parser("list-agents", help="List available agents")

    p_agent = sub.add_parser("agent-run", help="Run an agent with a prompt")
    p_agent.add_argument("--agent", required=True)
    p_agent.add_argument("--prompt", required=True)
    p_agent.add_argument("--params", required=False, default="")
    p_agent.add_argument("--max-new-tokens", type=int, default=32, help="Max tokens for model generation (reduces memory usage)")
    p_agent.add_argument("--simulate", action="store_true", help="Run in simulate mode (does not call LLM), useful for testing")

    p_serve = sub.add_parser("serve", help="Start the interactive playground API (optional)")
    p_serve.add_argument("--reload", action="store_true", help="Pass reload to uvicorn")

    # Hidden worker command to run agents inside a subprocess safely; for CLI use only
    p_worker = sub.add_parser("agent-run-worker", help=argparse.SUPPRESS)
    p_worker.add_argument("--agent", required=True)
    p_worker.add_argument("--prompt", required=True)
    p_worker.add_argument("--params", required=False, default="")
    p_worker.add_argument("--max-new-tokens", type=int, default=8)

    args = parser.parse_args()
    # Apply safe-mode early if requested: configure environment & thread limits to avoid OOM or crashes.
    if getattr(args, 'safe_mode', False):
        backend = os.environ.get('LLM_BACKEND', 'transformers')
        # Choose a conservative default model depending on backend
        if backend == 'google':
            os.environ.setdefault('TRANSFORMERS_MODEL', 'models/text-bison-001')
        else:
            # Prefer a small distilled model for local transformers fallback
            os.environ.setdefault('TRANSFORMERS_MODEL', 'distilgpt2')
        os.environ.setdefault('TRANSFORMERS_DEVICE', '-1')
        # Limit threading
        os.environ.setdefault('OMP_NUM_THREADS', '1')
        os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
        os.environ.setdefault('MKL_NUM_THREADS', '1')
        os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
        try:
            import torch
            torch.set_num_threads(1)
        except Exception:
            pass
    # When safe mode is on, reduce requested new tokens to a conservative value
    if getattr(args, 'safe_mode', False) and hasattr(args, 'max_new_tokens'):
        args.max_new_tokens = min(args.max_new_tokens, 8)
    if args.command == "forecast":
        cli_forecast(args.ticker, args.start, args.end)
    elif args.command == "list-agents":
        cli_list_agents()
    elif args.command == "agent-run":
        # Provide max_new_tokens option via params when calling agent.run
        cli_agent_run(args.agent, args.prompt, args.params, max_new_tokens=args.max_new_tokens, simulate=args.simulate, safe_mode=args.safe_mode)
    elif args.command == "serve":
        serve_playground_app("ui.playground_app:app", reload=args.reload)
    elif args.command == "agent-run-worker":
        # Run a worker invocation inside the same process (used by subprocess calls)
        # This avoids the parent process from loading large models or crashing the terminal.
        # Safeties are minimal here; worker prints JSON to stdout.
        agent = get_agents().get(args.agent)
        if agent is None:
            print(json.dumps({"success": False, "error": f"Agent {args.agent} not found"}))
            return
        parsed_params = {}
        if args.params:
            try:
                parsed_params = json.loads(args.params)
            except Exception:
                # parse as key=value pairs
                pairs = [s.strip() for s in args.params.split(",") if s.strip()]
                for p in pairs:
                    k, v = p.split("=", 1)
                    parsed_params[k.strip()] = v.strip()
        parsed_params["max_new_tokens"] = args.max_new_tokens
        try:
            res = agent.run(args.prompt, **parsed_params)
            print(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        except Exception as e:
            print(json.dumps({"success": False, "error": str(e)}))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()