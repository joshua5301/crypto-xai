import numpy as np
import pandas as pd
import lightgbm as lgb

def get_similar_train_data(
    model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    test_index,
    top_k: int = 5,
):
    # leaf index 추출
    train_leaf = model.predict(X_train, pred_leaf=True)
    test_leaf = model.predict(X_test, pred_leaf=True)

    # multiclass 대응
    if isinstance(train_leaf, list):
        train_leaf = np.hstack(train_leaf)
        test_leaf = np.hstack(test_leaf)

    n_trees = train_leaf.shape[1]
    train_indices = np.array(X_train.index)

    # test_index 위치 확인
    if test_index not in X_test.index:
        raise KeyError(f"{test_index}는 X_test.index 안에 없습니다.")
    test_pos = np.where(X_test.index == test_index)[0][0]

    # test 샘플의 leaf index
    ref_leaf = test_leaf[test_pos]

    # shared leaf count 계산
    shared = (train_leaf == ref_leaf).sum(axis=1)

    # shared leaf count 기준 내림차순 정렬
    order = np.argsort(-shared)
    top_order = order[:top_k]

    df = pd.DataFrame({
        "train_index": train_indices[top_order],
        "shared_leaf_count": shared[top_order],
        "similarity": shared[top_order] / n_trees,
    })

    return df
