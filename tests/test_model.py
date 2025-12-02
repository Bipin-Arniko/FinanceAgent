import os
import pytest

from phi_local.model import LocalModel


def test_local_model_can_generate():
    """Test LocalModel generation.

    If transformers is not installed this will raise ImportError; skip the test in that case so CI can continue
    without the heavy model runtime.
    """
    pytest.importorskip("transformers")
    model = LocalModel(model_name=os.environ.get("TRANSFORMERS_MODEL", "distilgpt2"))
    out = model.generate("Hello world", max_length=30)
    assert isinstance(out, str)
    assert len(out) > 0
