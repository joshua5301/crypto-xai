import numpy as np
import pandas as pd
import mplfinance as mpf


def get_ohlcv_df_from_dataset(train_dataset) -> pd.DataFrame:
    if isinstance(train_dataset, pd.DataFrame):
        df = train_dataset
    else:
        df = getattr(train_dataset, "data_df", None) or getattr(train_dataset, "df", None)

    if df is None:
        raise ValueError("train_dataset에서 OHLCV DataFrame(data_df 또는 df)을 찾을 수 없습니다.")

    required = {"Open", "High", "Low", "Close"}
    if not required.issubset(df.columns):
        raise ValueError(f"OHLCV 컬럼 {required} 이(가) 필요합니다. 현재: {df.columns.tolist()}")

    # index가 datetime이 아니면 가능하면 변환
    if not np.issubdtype(df.index.dtype, np.datetime64):
        try:
            df = df.copy()
            df.index = pd.to_datetime(df.index)
        except Exception:
            # datetime 아니어도 mplfinance는 int index로도 돌아가긴 하지만,
            # 가능하면 datetime 기반을 추천.
            pass

    return df

def plot_chart(
    train_dataset,
    train_index,
    window: int = 50,
    style: str = "charles",
    volume: bool = True,
    highlight: bool = True,
):
    df = get_ohlcv_df_from_dataset(train_dataset)

    if train_index not in df.index:
        raise KeyError(f"{train_index} 는 train_dataset.index 안에 없습니다.")

    # target 위치 찾기
    loc = df.index.get_loc(train_index)
    if isinstance(loc, slice) or isinstance(loc, np.ndarray):
        # 중복 인덱스 안전 처리
        if isinstance(loc, slice):
            loc = loc.stop - 1
        else:
            loc = loc[0]

    end_pos = loc
    start_pos = max(0, end_pos - window + 1)

    win_df = df.iloc[start_pos:end_pos + 1].copy()

    # Volume 표시 여부 결정
    vol_flag = volume and ("Volume" in win_df.columns)

    # highlight용 vline 설정
    vlines_kwargs = None
    if highlight:
        last_ts = win_df.index[-1]
        # mplfinance vlines 옵션 사용 (버전에 따라 지원)
        vlines_kwargs = dict(vlines=[last_ts], linewidths=1, colors="b", alpha=0.7)

    fig, axlist = mpf.plot(
        win_df,
        type="candle",
        volume=vol_flag,
        style=style,
        returnfig=True,
        vlines=vlines_kwargs,
        datetime_format="%Y-%m-%d %H:%M",
        tight_layout=True,
        show_nontrading=False,
    )

    return fig