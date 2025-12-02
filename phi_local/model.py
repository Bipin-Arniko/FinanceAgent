"""Local model wrappers. Use `transformers` text-generation pipeline.
This will provide a simple `LocalModel` with a generate() method.
"""
from dataclasses import dataclass
from typing import Optional

try:
    from transformers import pipeline
except Exception:
    pipeline = None
try:
    import google.generativeai as genai
except Exception:
    genai = None


@dataclass
class LocalModel:
    model_name: str = "models/text-bison-001"
    device: Optional[int] = None
    backend: str = "transformers"

    def __post_init__(self):
        # Support multiple backends, default to transformers
        if self.backend == "transformers":
            if pipeline is None:
                raise ImportError("transformers is required to use LocalModel. Install with: pip install transformers torch")
            # Attempt to instantiate the pipeline; on failure, try a small fallback model
            try:
                self._generator = pipeline("text-generation", model=self.model_name, device=self.device if self.device is not None else -1)
            except Exception:
                # Try a known small model to reduce memory usage
                try:
                    # prefer a small distilled GPT-2 for local transformers fallback
                    self._generator = pipeline("text-generation", model="distilgpt2", device=-1)
                    self.model_name = "distilgpt2"
                except Exception:
                    # Fallback to no-op generator
                    self._generator = None
                # Try to reduce CPU thread footprint (if torch present)
                try:
                    import torch
                    torch.set_num_threads(1)
                except Exception:
                    pass
        else:
            # Not implemented backend: fallback behavior
            self._generator = None
        # Setup Google Generative AI (Gemini) backend if requested
        if self.backend == "google":
            if genai is None:
                # google generative ai not available
                self._genai = None
            else:
                self._genai = genai
                # Configure API key if provided via env
                try:
                    import os
                    api_key = os.environ.get("GOOGLE_API_KEY")
                    if api_key:
                        self._genai.configure(api_key=api_key)
                except Exception:
                    # best-effort configure; continue without raising
                    pass

    def generate(self, prompt: str, max_length: int = 200, max_new_tokens: int = 32):
        try:
            # Google API backend
            if self.backend == "google":
                if getattr(self, "_genai", None) is None:
                    return f"[LLM:google] google.generativeai package not installed or not configured"
                try:
                    # Use the google generative ai API to generate text
                    resp = self._genai.generate_text(model=self.model_name, prompt=prompt, max_output_tokens=max_new_tokens)
                    # Try to extract text from known response shapes
                    text = None
                    if hasattr(resp, "candidates") and len(resp.candidates) > 0:
                        text = getattr(resp.candidates[0], "content", None) or getattr(resp.candidates[0], "output", None)
                    elif isinstance(resp, dict) and resp.get("candidates"):
                        c = resp.get("candidates")
                        if len(c) > 0:
                            text = c[0].get("content") or c[0].get("output")
                    if text is None:
                        return str(resp)
                    return text
                except Exception as e:
                    return f"[LocalModelError] google backend error: {e}"
            if self.backend != "transformers" or self._generator is None:
                # For unimplemented backends, return a simple echo message to avoid failing
                return f"[LLM:{self.backend}] {prompt[:200]}"
            # Provide minimal logging for debugging
            try:
                print(f"[LocalModel] Generating with model={self.model_name}, max_new_tokens={max_new_tokens}")
            except Exception:
                pass
            # Use conservative default tokens and explicit truncation to avoid large allocations
            res = self._generator(prompt, max_new_tokens=max_new_tokens, truncation=True, do_sample=True, num_return_sequences=1)
            if isinstance(res, list) and len(res) > 0 and "generated_text" in res[0]:
                return res[0]["generated_text"]
            # Some pipelines return text directly
            return str(res)
        except Exception as e:
            # Return error string instead of raising in order to allow callers to continue
            return f"[LocalModelError] {e}"
