import ta
import pandas as pd
import numpy as np


def create_dataset():
    data_df = pd.read_csv(
        'ohlcv_KRW-BTC_202101010000_202501010000_60m.csv',
        parse_dates=["timestamp"]
    )
    data_df = data_df.set_index("timestamp").sort_index()
    data_df = data_df[["opening_price", "high_price", "low_price", "trade_price", "candle_acc_trade_volume"]].copy()
    data_df.columns = ["Open", "High", "Low", "Close", "Volume"]
    ohlcv_dataset = data_df.copy()

    trade_value = data_df["Close"] * data_df["Volume"]
    data_df["trade_value_z_score"] = (trade_value - trade_value.mean()) / trade_value.std()

    # 퍼센트 차이
    time_diffs = [1, 2, 3, 6, 12, 24, 48]
    for time_diff in time_diffs:
        data_df[f"price_pct_change_{time_diff}h"] = data_df["Close"].pct_change(time_diff)
        data_df[f"trade_value_pct_change_{time_diff}h"] = trade_value.pct_change(time_diff)

    # 표준편차
    time_windows = [4, 12, 24]
    for time_window in time_windows:
        data_df[f"price_std_{time_window}"] = data_df["Close"].rolling(time_window).std()

    # 볼린저 밴드
    hband = ta.volatility.BollingerBands(data_df["Close"]).bollinger_hband()
    lband = ta.volatility.BollingerBands(data_df["Close"]).bollinger_lband()
    data_df['rel_dist_to_bb_upper'] = (hband - data_df["Close"]) / data_df["Close"]
    data_df['rel_dist_to_bb_lower'] = (data_df["Close"] - lband) / data_df["Close"]

    # RSI
    data_df['rsi'] = ta.momentum.RSIIndicator(data_df["Close"]).rsi()
    time_diffs = [2, 6, 24]
    for time_diff in time_diffs:
        data_df[f'rsi_pct_change_{time_diff}'] = data_df['rsi'].pct_change(time_diff)

    # ADX
    data_df['adx'] = ta.trend.ADXIndicator(data_df["High"], data_df["Low"], data_df["Close"]).adx()

    # MACD
    macd = ta.trend.MACD(data_df["Close"]).macd()
    macd_signal = ta.trend.MACD(data_df["Close"]).macd_signal()
    time_diffs = [2, 6, 24]
    for time_diff in time_diffs:
        data_df[f'macd_pct_change_{time_diff}'] = macd.pct_change(time_diff)
    data_df['rel_dist_to_signal'] = (macd - macd_signal) / macd

    # 현재봉 관련 지표
    body = abs(data_df["Close"] - data_df["Open"])
    range = (data_df["High"] - data_df["Low"]).replace(0, np.nan) 
    upper_wick = data_df["High"] - data_df[["Open", "Close"]].max(axis=1) 
    lower_wick = data_df[["Open", "Close"]].min(axis=1) - data_df["Low"] 
    data_df["body_frac"] = body / range
    data_df["upper_wick_frac"] = upper_wick / range
    data_df["lower_wick_frac"] = lower_wick / range

    # 시간 feature
    data_df["hour"] = data_df.index.hour

    X = data_df.copy()
    X.drop(columns=["Open", "High", "Low", "Close", "Volume"], inplace=True)

    # 로그 수익률 target
    y = np.log(data_df["Close"].shift(-1) / data_df["Close"])

    X_valid_idx = X.isna().sum(axis=1) == 0
    y_valid_idx = y.notna()
    valid_idx = X_valid_idx & y_valid_idx
    X = X[valid_idx]
    y = y[valid_idx]

    valid_start = pd.Timestamp('2024-01-01')
    valid_end   = pd.Timestamp('2024-06-30')
    test_start  = pd.Timestamp('2024-07-01')
    test_end    = pd.Timestamp('2024-12-31')

    train_mask = (X.index < valid_start)
    valid_mask = (X.index >= valid_start) & (X.index <= valid_end)
    test_mask  = (X.index >= test_start)  & (X.index <= test_end)
    X_train, y_train = X.loc[train_mask], y.loc[train_mask]
    X_valid, y_valid = X.loc[valid_mask], y.loc[valid_mask]
    X_test,  y_test  = X.loc[test_mask],  y.loc[test_mask]
    return ohlcv_dataset, X_train, y_train, X_valid, y_valid, X_test, y_test
