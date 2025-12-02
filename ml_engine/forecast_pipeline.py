import pandas as pd
from typing import Dict, Any
from ml_engine.preprocessing import prepare_data
from ml_engine.lstm_model import train_lstm
from ml_engine.xgboost_model import train_xgboost
from ml_engine.evaluate import evaluate_model
from ml_engine.explainability import explain_model
from sklearn.model_selection import train_test_split

def run_forecast(df: pd.DataFrame) -> Dict[str, Any]:
    """Run forecasting pipeline using XGBoost and LSTM.

    Returns a dictionary with model results and explainability outputs.
    """
    df = prepare_data(df)
    X = df[['Return', 'Volatility', 'MA_5', 'MA_10']]
    y = df['Close']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    xgb_model = train_xgboost(X_train, y_train)
    lstm_model = train_lstm(X_train.values.reshape(-1, 4, 1), y_train.values)

    rmse_xgb, mae_xgb, preds_xgb = evaluate_model(xgb_model, X_test, y_test)
    rmse_lstm, mae_lstm, preds_lstm = evaluate_model(lstm_model, X_test.values.reshape(-1, 4, 1), y_test.values)

    sample_n = min(50, len(X_test))
    shap_values, explainer = explain_model(xgb_model, X_test.sample(sample_n))
    # If SHAP is unavailable or explainer failed, shap_values will be None and explainer a dict with an error
    if shap_values is None:
        shap_values = {}
        explainer = explainer if isinstance(explainer, dict) and 'error' in explainer else {"error": "unknown explainability error"}

    # Determine if we have meaningful SHAP values
    try:
        has_shap = hasattr(shap_values, '__len__') and len(shap_values) > 0
    except Exception:
        has_shap = shap_values is not None

    return {
        "xgb": {
            "rmse": rmse_xgb,
            "mae": mae_xgb,
            "preds": preds_xgb.tolist() if hasattr(preds_xgb, 'tolist') else preds_xgb
        },
        "lstm": {
            "rmse": rmse_lstm,
            "mae": mae_lstm,
            "preds": preds_lstm.tolist() if hasattr(preds_lstm, 'tolist') else preds_lstm
        },
        "explainability": {
            "shap_values": shap_values,
            "explainer": "available" if has_shap else str(explainer)
        }
    }