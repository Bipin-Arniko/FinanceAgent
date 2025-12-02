from typing import Any, Tuple, Optional


def explain_model(model: Any, X_sample: Any) -> Tuple[Optional[Any], Optional[Any]]:
    """Return SHAP values and explainer for the provided model and X_sample.

    If SHAP or compatible environment is not available, return `(None, {"error": ...})`.
    This keeps the training and inference pipelines functional when explainability tools
    or dependencies (e.g., tf-keras for Transformers) are missing.
    """
    try:
        import shap
    except Exception as import_err:
        return None, {"error": f"SHAP import failed: {import_err}"}

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        return shap_values, explainer
    except Exception as e:
        return None, {"error": str(e)}