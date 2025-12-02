import os
from dataclasses import dataclass


def _load_dotenv_if_present():
	"""Load a simple .env file from the repository root into os.environ.
	This is a minimal, dependency-free parser: it skips comments and blank lines,
	and supports KEY=VALUE with optional surrounding quotes.
	"""
	try:
		repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
		env_path = os.path.join(repo_root, ".env")
		if not os.path.exists(env_path):
			return
		with open(env_path, "r", encoding="utf-8") as f:
			for line in f:
				line = line.strip()
				if not line or line.startswith("#"):
					continue
				if "=" not in line:
					continue
				k, v = line.split("=", 1)
				k = k.strip()
				v = v.strip()
				# Remove surrounding quotes
				if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
					v = v[1:-1]
				# Don't override existing environment variables
				if k not in os.environ:
					os.environ[k] = v
	except Exception:
		# Fail silently; env loading is best-effort
		pass


# Load .env early so other modules can read credentials like GOOGLE_API_KEY
_load_dotenv_if_present()


@dataclass
class ModelConfig:
	model_name: str
	device: int
	llm_backend: str


def get_model_config() -> ModelConfig:
	backend = os.environ.get("LLM_BACKEND", "transformers")
	# Choose a safe default model name depending on backend
	if backend == "google":
		model_name = os.environ.get("TRANSFORMERS_MODEL", "models/text-bison-001")
	else:
		model_name = os.environ.get("TRANSFORMERS_MODEL", "sshleifer/tiny-gpt2")
	device = int(os.environ.get("TRANSFORMERS_DEVICE", -1))
	return ModelConfig(model_name=model_name, device=device, llm_backend=backend)
