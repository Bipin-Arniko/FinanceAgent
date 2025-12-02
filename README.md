Financial Agent — Local Model Refactor
====================================

This repository demonstrates a finance forecasting agent with a simple UI playground. The code has been refactored to use an in-repo `phi_local` package that provides minimal Agent, Model, and Tool wrappers so the project can run without commercial phi/groq services.

- Key changes:
- Replaced external `phi` & `groq` model usage with `phi_local.LocalModel` using Hugging Face `transformers`.
- Added local tool wrappers (yfinance & duckduckgo) under `phi_local.tools`.
 - Updated agents to use the `LocalModel` and local tool wrappers. By default the project now prefers a Google Gemini/Vertex model id when `LLM_BACKEND=google` is set (for example `models/text-bison-001`).
- Added tests and a simple CI workflow for running tests.
 - Reworked ML pipeline to use PyTorch for the LSTM implementation so it doesn't depend on TensorFlow.

How to run:
1. Create a Python environment and install dependencies

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Run the main script

```bash
python main.py
```

3. Run the API playground

```bash
uvicorn ui.playground_app:app --reload
```

Notes:
 - The LLM model can use a Google Gemini/Vertex model via API (set `LLM_BACKEND=google` and provide `GOOGLE_API_KEY` or ADC). If `LLM_BACKEND` is `transformers`, the code will fall back to a small local model such as `distilgpt2`.
 - Modify `.env` or set environment variables to point to another model by setting `TRANSFORMERS_MODEL` or `LLM_BACKEND`.
CLI Usage
---------
The project includes a simple CLI for interacting with the models and agents. Examples:

Run forecasting for NVDA (default range):
```bash
python main.py forecast
```

Custom forecast:
```bash
python main.py forecast --ticker AAPL --start 2022-01-01 --end 2022-12-31
```

List available agents:
```bash
python main.py list-agents
```

Run an agent with a prompt and optional params (JSON or key=value list):
```bash
python main.py agent-run --agent "Finance Agent" --prompt "Summarize the stock" --params '{"ticker": "AAPL", "start": "2022-01-01", "end": "2022-06-01"}'

Run an agent in simulate mode (no LLM invocation):
```bash
python main.py agent-run --agent "Finance Agent" --prompt "Summarize the stock" --params '{"ticker":"AAPL"}' --simulate
```

Reduce generation tokens to limit memory usage:
```bash
python main.py agent-run --agent "Finance Agent" --prompt "Summarize the stock" --params '{"ticker":"AAPL"}' --max-new-tokens 8
```

Safe mode
---------
If your machine is resource constrained or you want to minimize memory/CPU usage, use `--safe-mode` (global flag) which enforces conservative defaults such as: small LLM model, reduced token generation, and single-threaded BLAS/torch. Example:

```bash
python main.py --safe-mode agent-run --agent "Finance Agent" --prompt "Summarize the stock" --params '{"ticker":"AAPL"}'
```
When `--safe-mode` is enabled, the CLI:
- sets conservative env defaults (small LLM, CPU-only)
- reduces BLAS/torch threading to 1
- reduces generation tokens to a low value
- runs agent generation in a separate subprocess to further isolate native crashes
```

Start the web playground server (optional):
```bash
python main.py serve --reload
```

Troubleshooting XGBoost on macOS:

- If you see an error mentioning `libxgboost.dylib` or `libomp.dylib` when loading XGBoost, you likely need to install OpenMP runtime on macOS. Install it with Homebrew:

```bash
brew install libomp
```

- After installing libomp, reinstall xgboost in your venv to ensure it links properly:

```bash
pip uninstall -y xgboost
pip install xgboost
```

- If you are using Python 3.13 and pip can't find a prebuilt xgboost wheel for your Python version, you may need to:
	- Use Python 3.11/3.12 (recommended) or
	- Install `xgboost` via conda-forge (conda often provides precompiled binaries):

```bash
conda create -n fa python=3.11
conda activate fa
conda install -c conda-forge xgboost libomp
```

- As a fallback, the project includes a safe path where XGBoost is unavailable and it will use a `sklearn` LinearRegression model instead. This keeps the forecast pipeline working even when OS-level libraries are missing.

Dealing with Transformers and Keras 3
-----------------------------------
If you see an error like:

```
ValueError: Your currently installed version of Keras is Keras 3, but this is not yet supported in Transformers. Please install the backwards-compatible tf-keras package with `pip install tf-keras`.
```

It happens when `transformers` imports TensorFlow/Keras utilities but your environment has `keras==3.x` (standalone) instead of `tf.keras` for TensorFlow.

Resolution options:
- Preferred: install `tf-keras` to provide a backwards-compatible shim for `tf.keras`:

```bash
pip install tf-keras
```

- Alternative: Use the PyTorch backend instead of TensorFlow by installing `torch` and ensuring environment doesn't import TF components. For most `transformers` usage with PyTorch:
```bash
pip install --upgrade torch torchvision torchaudio
pip install transformers
```

- If you rely on TensorFlow features (e.g., TF-compatible models), pin `tensorflow` and `tf-keras` to matching versions that `transformers` supports. Example:
```bash
pip install tensorflow==2.13 tf-keras
```

Note: The repo's `phi_local` model supports a simple fallback (non-transformer) and the ML explainability step is now tolerant to shap / transformer import errors, so the pipeline should continue without crashing even if TF is missing.

Helpful checks:

```bash
# Check which Python interpreter is being used by your terminal
which python3
python3 -c "import platform,sys; print(platform.machine(), sys.version)"

# Check Homebrew prefix (on Apple Silicon it is usually /opt/homebrew)
brew --prefix
```

If you have multiple Python installations (system, brew, pyenv, conda), ensure the venv you created is the one for the Python installation that matches the Homebrew install (same arch). If the problem persists, try using a conda environment as noted above.
- Optionally change `LLM_BACKEND` to switch backends (the default is `transformers`).
