import pandas as pd
from pandas import DataFrame


def prepare_data(df: DataFrame) -> DataFrame:
    """Compute technical features needed for forecasting.

    This will add columns Return, Volatility, MA_5 and MA_10 and drop NaNs.
    """
    df['Return'] = df['Close'].pct_change()
    df['Volatility'] = df['Return'].rolling(5).std()
    df['MA_5'] = df['Close'].rolling(5).mean()
    df['MA_10'] = df['Close'].rolling(10).mean()
    df.dropna(inplace=True)
    return df