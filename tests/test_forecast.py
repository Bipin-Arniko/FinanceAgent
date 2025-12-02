import pandas as pd
import numpy as np
from ml_engine.forecast_pipeline import run_forecast
from types import SimpleNamespace


class DummyModel:
    def predict(self, X):
        import numpy as np
        n = len(X)
        return np.zeros(n)


def test_run_forecast_smoke(monkeypatch):
    # Create a minimal dummy dataset with 60 rows
    n = 60
    dates = pd.date_range(start='2020-01-01', periods=n, freq='D')
    close = np.linspace(100.0, 120.0, n) + np.random.normal(scale=0.5, size=n)
    df = pd.DataFrame({'Close': close}, index=dates)
    # Monkeypatch train functions to return dummy models to avoid expensive training
    monkeypatch.setattr('ml_engine.xgboost_model.train_xgboost', lambda X, y: DummyModel())
    monkeypatch.setattr('ml_engine.lstm_model.train_lstm', lambda X, y: DummyModel())
    res = run_forecast(df)
    assert 'xgb' in res
    assert 'lstm' in res
    assert 'explainability' in res
    assert isinstance(res['xgb']['preds'], list)
    assert isinstance(res['lstm']['preds'], list)
