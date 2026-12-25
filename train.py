"""
train_linear.py — обучение линейной регрессии на подготовленных 7 фичах
с автоматическим трекингом экспериментов в MLflow и назначением champion.
"""

import os
from pathlib import Path
import hashlib
import re
import subprocess
import tempfile

import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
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
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", (Path(__file__).resolve().parent / "mlruns").as_uri()
)


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def get_dvc_hash(path: str = "data.dvc") -> str:
    try:
        with open(path, encoding="utf-8") as file:
            content = file.read()
    except OSError:
        return "unknown"
    match = re.search(r"^\s*- md5:\s*(\S+)", content, re.MULTILINE)
    return match.group(1) if match else "unknown"


# ----------------------------- Загрузка данных -----------------------------
def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Не найден файл с фичами: {path}")

    df = pd.read_csv(path)
    print(f"Загружено строк: {len(df)}")
    print(f"Колонки: {list(df.columns)}")

    if not set(FEATURE_COLS + [TARGET_COL]).issubset(df.columns):
        required = {"rooms", "area", "floor", "total_floors", TARGET_COL}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"В CSV отсутствуют колонки: {missing}")
        for col in required:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["total_meters"] = df["area"]
        df["floors_count"] = df["total_floors"]
        for rooms in (1, 2, 3):
            df[f"rooms_{rooms}"] = (df["rooms"] == rooms).astype(int)
        df["first_floor"] = df["floor"] == 1
        df["last_floor"] = df["floor"] == df["total_floors"]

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
    if MLFLOW_TRACKING_URI.startswith("file:"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    print(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}")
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
    baseline_prediction = np.full(len(y_test), y_train.median())
    baseline_metrics = evaluate(y_test, baseline_prediction)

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
            "train_py_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "data_sha256": hashlib.sha256(Path(DATA_PATH).read_bytes()).hexdigest(),
            "git_commit": get_git_commit(),
            "data_dvc_hash": get_dvc_hash(),
        })

        cv = KFold(n_splits=5, shuffle=True, random_state=PARAMS["random_state"])
        cv_results = cross_validate(
            build_model(PARAMS), X_train, y_train, cv=cv,
            scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"},
        )
        mlflow.log_metrics({
            "cv_mae_mean": float(-cv_results["test_mae"].mean()),
            "cv_mae_std": float(cv_results["test_mae"].std()),
            "cv_rmse_mean": float(-cv_results["test_rmse"].mean()),
            "cv_rmse_std": float(cv_results["test_rmse"].std()),
        })

        model.fit(X_train, y_train)

        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)

        train_metrics = evaluate(y_train, y_pred_train)
        test_metrics = evaluate(y_test, y_pred_test)

        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_metrics({f"baseline_test_{k}": v for k, v in baseline_metrics.items()})
        mlflow.log_metric("test_mae_improvement_vs_baseline", baseline_metrics["mae"] - test_metrics["mae"])
        beats_baseline = test_metrics["mae"] < baseline_metrics["mae"]
        mlflow.log_param("model_beats_baseline", beats_baseline)

        print("\nМетрики на train:", train_metrics)
        print("Метрики на test: ", test_metrics)
        print("Метрики baseline:", baseline_metrics)

        if not beats_baseline:
            raise RuntimeError("Обученная модель не превосходит baseline по MAE")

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

        # Продвигаем только если тестовая MAE лучше текущего champion.
        client = MlflowClient()
        version = model_info.registered_model_version
        try:
            previous = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_TAG)
            previous_mae = client.get_run(previous.run_id).data.metrics.get("test_mae", float("inf"))
        except MlflowException:
            previous, previous_mae = None, float("inf")
        promoted = test_metrics["mae"] < previous_mae
        if promoted:
            client.set_registered_model_alias(
                name=REGISTERED_MODEL_NAME, alias=CHAMPION_TAG, version=version
            )
            if previous is not None:
                client.set_model_version_tag(
                    REGISTERED_MODEL_NAME, previous.version, "stage", "candidate"
                )
        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=version,
            key="stage",
            value=CHAMPION_TAG if promoted else "candidate",
        )
        mlflow.log_param("promoted_to_champion", promoted)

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
        print(f"Модель '{REGISTERED_MODEL_NAME}' v{version} зарегистрирована; "
              f"champion: {'да' if promoted else 'нет'}")


if __name__ == "__main__":
    train()
