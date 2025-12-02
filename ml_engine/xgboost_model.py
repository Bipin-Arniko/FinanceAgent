from typing import Any


def train_xgboost(X_train: Any, y_train: Any) -> Any:
    """Train an XGBoost model if available; otherwise fallback to a lightweight regressor.

    This ensures the module can be safely imported even if XGBoost is not available
    (e.g., missing OS-level dependencies like libomp on macOS).
    """
    try:
        import xgboost as xgb
        model = xgb.XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
        )
        model.fit(X_train, y_train)
        return model
    except Exception:
        # Fall back to sklearn if xgboost fails to load
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()
        model.fit(X_train, y_train)
        return model
from typing import Any


def train_xgboost(X_train: Any, y_train: Any) -> Any:
    """Train an XGBoost model if available; otherwise fallback to a lightweight regressor.

    On macOS, xgboost often fails to load if the OpenMP runtime (libomp) is missing.
    This function attempts to import xgboost dynamically and falls back to sklearn's
    LinearRegression when xgboost cannot be loaded.
    """
    try:
        import xgboost as xgb
        model = xgb.XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8
        )
        model.fit(X_train, y_train)
        return model
    except Exception as e:
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()
        model.fit(X_train, y_train)
        return model
import xgboost as xgb
from typing import Any


def train_xgboost(X_train: Any, y_train: Any) -> xgb.XGBRegressor:
    """Train a simple XGBoost regressor and return it."""
    model = xgb.XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8
    )
    model.fit(X_train, y_train)
    return model