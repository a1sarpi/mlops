"""
train_linear.py — обучение линейной регрессии на подготовленных 7 фичах
с автоматическим трекингом экспериментов в MLflow и назначением champion.
"""

import os
import tempfile

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ----------------------------- Конфигурация -----------------------------
DATA_PATH = "features/raw_features.csv"
TARGET_COL = "price"

# Подготовленные признаки (порядок строго как в service/predict.py)
FEATURE_COLS = [
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
]

PARAMS = {
    "model": "ridge",          # "linear" | "ridge"
    "alpha": 100,              # только для ridge
    "test_size": 0.2,
    "random_state": 42,
    "log_target": True,        # обучать на log1p(price), предсказывать в рублях
}

EXPERIMENT_NAME = "domclick_price_regression"
REGISTERED_MODEL_NAME = "LinReg"
CHAMPION_TAG = "champion"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")


# ----------------------------- Загрузка данных -----------------------------
def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Не найден файл с фичами: {path}")

    df = pd.read_csv(path)
    print(f"Загружено строк: {len(df)}")
    print(f"Колонки: {list(df.columns)}")

    raw_feature_cols = {"rooms", "area", "floor", "total_floors", TARGET_COL}
    model_feature_cols = set(FEATURE_COLS + [TARGET_COL])

    if model_feature_cols.issubset(df.columns):
        pass
    elif raw_feature_cols.issubset(df.columns):
        for col in raw_feature_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df["total_meters"] = df["area"]
        df["floors_count"] = df["total_floors"]
        df["rooms_1"] = (df["rooms"] == 1).astype(int)
        df["rooms_2"] = (df["rooms"] == 2).astype(int)
        df["rooms_3"] = (df["rooms"] == 3).astype(int)
        df["first_floor"] = (df["floor"] == 1)
        df["last_floor"] = (df["floor"] == df["total_floors"])
    else:
        missing = raw_feature_cols - set(df.columns)
        raise ValueError(f"В CSV отсутствуют колонки: {missing}")

    df = df[FEATURE_COLS + [TARGET_COL]].copy()
    before = len(df)
    df = df.dropna()
    df = df[(df[TARGET_COL] > 0) & (df["total_meters"] > 0) & (df["floors_count"] >= 1)]

    # Отсекаем явные выбросы по цене (1%–99% квантили)
    q_low, q_high = df[TARGET_COL].quantile([0.01, 0.99])
    df = df[(df[TARGET_COL] >= q_low) & (df[TARGET_COL] <= q_high)]
    print(f"После чистки: {len(df)} (удалено {before - len(df)})")

    if len(df) < 50:
        raise ValueError("Слишком мало данных для обучения (<50 строк).")

    # Выравниваем типы данных под то, что присылает Flask-сервис
    df["total_meters"] = df["total_meters"].astype("float64")
    df["floors_count"] = df["floors_count"].astype("int64")
    for col in ("rooms_1", "rooms_2", "rooms_3"):
        df[col] = df[col].astype("int64")
    for col in ("first_floor", "last_floor"):
        df[col] = df[col].astype(bool)

    return df


# ----------------------------- Модель -----------------------------
def build_model(params: dict):
    if params["model"] == "ridge":
        reg = Ridge(alpha=params["alpha"], random_state=params["random_state"])
    else:
        reg = LinearRegression()

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", reg),
    ])

    if params["log_target"]:
        return TransformedTargetRegressor(
            regressor=pipe,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    return pipe


# ----------------------------- Метрики -----------------------------
def evaluate(y_true, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


# ----------------------------- Обучение -----------------------------
def train():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data(DATA_PATH)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL].astype("float64")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=PARAMS["test_size"],
        random_state=PARAMS["random_state"],
    )

    model = build_model(PARAMS)

    with mlflow.start_run(run_name=f"{PARAMS['model']}_alpha={PARAMS['alpha']}") as run:
        mlflow.log_params({
            "model": PARAMS["model"],
            "alpha": PARAMS["alpha"],
            "test_size": PARAMS["test_size"],
            "random_state": PARAMS["random_state"],
            "log_target": PARAMS["log_target"],
            "n_samples": len(df),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "features": ",".join(FEATURE_COLS),
        })

        model.fit(X_train, y_train)

        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)

        train_metrics = evaluate(y_train, y_pred_train)
        test_metrics = evaluate(y_test, y_pred_test)

        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        print("\nМетрики на train:", train_metrics)
        print("Метрики на test: ", test_metrics)

        fitted_pipe = model.regressor_ if PARAMS["log_target"] else model
        reg = fitted_pipe.named_steps["regressor"]
        if hasattr(reg, "coef_"):
            coefs = dict(zip(
                FEATURE_COLS, map(float, reg.coef_), strict=False))
            mlflow.log_dict(coefs, "coefficients.json")
            print("Коэффициенты (на стандартизованных признаках):", coefs)

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=X_test.head(3),
            registered_model_name=REGISTERED_MODEL_NAME,
        )

        # Назначаем новой версии алиас и тег champion
        client = MlflowClient()
        version = model_info.registered_model_version
        client.set_registered_model_alias(
            name=REGISTERED_MODEL_NAME,
            alias=CHAMPION_TAG,
            version=version,
        )
        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=version,
            key="stage",
            value=CHAMPION_TAG,
        )

        with tempfile.TemporaryDirectory() as tmp:
            pred_path = os.path.join(tmp, "test_predictions.csv")
            pd.DataFrame({
                **{c: X_test[c].values for c in FEATURE_COLS},
                "y_true": y_test.values,
                "y_pred": y_pred_test,
                "abs_error": np.abs(y_test.values - y_pred_test),
            }).to_csv(pred_path, index=False)
            mlflow.log_artifact(pred_path, artifact_path="predictions")

        print(f"\nMLflow run_id: {run.info.run_id}")
        print(f"""Модель '{REGISTERED_MODEL_NAME}'
        v{version}
        зарегистрирована с тегом/алиасом '{CHAMPION_TAG}'.""")


if __name__ == "__main__":
    train()
