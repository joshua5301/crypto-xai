import lightgbm as lgb
import os
from sklearn.metrics import accuracy_score

def load_model(X_train, y_train, X_valid, y_valid) -> lgb.Booster:
    if os.path.exists("lgbm_model.txt"):
        model = lgb.Booster(model_file="lgbm_model.txt")
        return model

    train_set = lgb.Dataset(X_train, label=y_train)
    valid_set = lgb.Dataset(X_valid, label=y_valid)
    hyperparams = {
        'objective': 'regression_l1',
        'boosting_type': 'gbdt',
        'metric': 'l1',
        'learning_rate': 0.01,
        'num_leaves': 15,
        'bagging_freq': 1,
        'bagging_fraction': 0.9,
        'feature_fraction': 1.0,
        "verbose": -1,
    }
    model = lgb.train(
        hyperparams,
        train_set,
        valid_sets=[train_set, valid_set],
        callbacks=[lgb.early_stopping(stopping_rounds=50)],
        num_boost_round=1000,
    )

    valid_pred = model.predict(X_valid)
    valid_pred_bin = (valid_pred >= 0).astype(int)
    valid_true_bin = (y_valid >= 0).astype(int)
    valid_acc = accuracy_score(valid_true_bin, valid_pred_bin)
    print(f"valid accuracy: {valid_acc:.4f}")

    model.save_model("lgbm_model.txt")
    return model