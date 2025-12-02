from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
from typing import Any, Tuple


def evaluate_model(model: Any, X_test: Any, y_test: Any) -> Tuple[float, float, np.ndarray]:
    """Evaluate a model returning RMSE, MAE and predictions array."""
    preds = model.predict(X_test)
    # flatten preds if needed (e.g. Keras returns shape (n,1))
    if hasattr(preds, 'reshape'):
        try:
            preds = preds.reshape(-1)
        except Exception:
            pass
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    return float(rmse), float(mae), preds