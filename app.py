import os
import random
import numpy as np
import pandas as pd
import streamlit as st
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
from openai import OpenAI

from src.load_model import load_model
from src.get_shap_value import get_shap_value
from src.create_dataset import create_dataset
from src.build_llm_prompt import build_llm_prompt
from src.plot_chart import plot_chart
from src.get_similar_train_data import get_similar_train_data


st.set_page_config(page_title="CryptoLab SHAP Explainer", layout="wide")

@st.cache_resource
def get_data_and_model():
    ohlcv_dataset, X_train, y_train, X_valid, y_valid, X_test, y_test = create_dataset()
    model = load_model(X_train, y_train, X_valid, y_valid)
    return model, ohlcv_dataset, X_train, y_train, X_test, y_test

def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY", st.secrets.get("OPENAI_API_KEY", ""))
    if not api_key:
        st.error("OPENAI_API_KEY가 설정되어 있지 않습니다.")
        st.stop()
    return OpenAI(api_key=api_key)

st.title("📈 모델 예측 & SHAP 기반 LLM 설명 뷰어")

model, ohlcv_dataset, X_train, y_train, X_test, y_test = get_data_and_model()
client = get_openai_client()

col_left, col_right = st.columns([1, 2])

with col_left:
    st.markdown("**무작위 테스트 시점 하나를 뽑아 설명합니다.**")
    if st.button("🎲 무작위 시점 설명하기"):
        if len(X_test) == 0:
            st.error("X_test가 비어 있습니다.")
            st.stop()

        idx = random.randrange(len(X_test))
        x = X_test.iloc[[idx]]
        ts = X_test.index[idx]
        y_true = y_test.iloc[idx]
        y_true = (np.exp(y_true) * 100) - 100  # 로그 수익률 -> 백분율 수익률

        pred = float(model.predict(x)[0])
        pred = (np.exp(pred) * 100) - 100  # 로그 수익률 -> 백분율 수익률
        shap_exp = get_shap_value(model, X_train, x)

        if isinstance(shap_exp, shap.Explanation):
            shap_vals = np.array(shap_exp.values[0])
        else:
            shap_vals = np.array(shap_exp)[0]

        feat_names = x.columns
        contrib = (
            pd.DataFrame(
                {
                    "feature": feat_names,
                    "value": x.iloc[0].values,
                    "shap": shap_vals
                }
            )
            .assign(abs_shap=lambda d: d["shap"].abs())
            .sort_values("abs_shap", ascending=False)
            .reset_index(drop=True)
        )
        st.session_state["current_sample"] = {
            "idx": idx,
            "ts": ts,
            "pred": pred,
            "y_true": float(y_true) if y_true is not None else None,
            "contrib": contrib,
            "shap_exp": shap_exp,
        }

with col_right:
    if "current_sample" not in st.session_state:
        st.info("왼쪽 버튼을 눌러 무작위 시점을 선택하세요.")
    else:
        s = st.session_state["current_sample"]
        st.subheader("선택된 시점 정보")
        info_cols = st.columns(2)
        info_cols[0].metric("시점", str(s["ts"]))
        if s["y_true"] is not None:
            info_cols[1].metric("실제 레이블", f"{s['y_true']:.4f}")
        else:
            info_cols[1].metric("실제 레이블", "-")

        st.metric("모델 예측값", f"{s['pred']:.4f}")

        st.subheader("유사 과거 패턴 (Leaf 기반)")
        test_idx = s["ts"]

        st.markdown("#### 🟦 현재 Test 시점 차트")
        fig_test = plot_chart(
            train_dataset=ohlcv_dataset,
            train_index=test_idx,
            window=24,
            style="binance",
            volume=True,
            highlight=True,
        )
        st.pyplot(fig_test)
        
        similar_df = get_similar_train_data(
            model=model,
            X_train=X_train,
            X_test=X_test,
            test_index=test_idx,
            top_k=4,
        )

        st.markdown("**캔들 패턴 비교**")
        cols = st.columns(len(similar_df))

        for i, row in similar_df.reset_index(drop=True).iterrows():
            train_idx = row["train_index"]
            with cols[i]:
                st.caption(
                    f"{i+1}. {train_idx}  \n"
                    f"shared_leaf: {int(row['shared_leaf_count'])}, "
                    f"sim: {row['similarity']:.3f}"
                )
                fig_sim = plot_chart(
                    train_dataset=ohlcv_dataset,
                    train_index=train_idx,
                    window=24,
                    style="binance",
                    volume=True,
                    highlight=True,
                )
                st.pyplot(fig_sim)

        st.subheader("SHAP 상위 기여 특징")
        st.dataframe(s["contrib"].head(20), use_container_width=True)
        contrib = s["contrib"].head(10)

        fig, ax = plt.subplots(figsize=(7, 5))
        colors = ["#00b050" if v > 0 else "#ff5050" for v in contrib["shap"]]
        ax.barh(contrib["feature"], contrib["shap"], color=colors)
        ax.set_xlabel("SHAP Value")
        ax.set_ylabel("Feature")
        ax.invert_yaxis()
        ax.grid(axis="x", linestyle="--", alpha=0.6)
        st.pyplot(fig)

        st.subheader("LLM 설명")
        with st.spinner("설명을 생성 중..."):
            prompt = build_llm_prompt(
                prediction_value=s["pred"],
                shap_results=s["shap_exp"],
            )
            resp = client.chat.completions.create(
                model="gpt-5-mini",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "당신은 1시간 봉 BTC 차트와 기술적 지표를 해석해주는 퀀트 리서처입니다. "
                            "SHAP 기반 중요도를 활용해 예측 결과를 직관적으로 설명하고, "
                            "매수/매도 성향을 한국어로 설명하세요. "
                            "모델의 내부 확률 값이나 임계값 숫자는 직접 노출하지 마세요."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            explanation = resp.choices[0].message.content.strip()
        st.markdown(explanation)
