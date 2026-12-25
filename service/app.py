import argparse
import csv
from datetime import datetime
import json
import math
import os
import sqlite3
import time
from logging.config import dictConfig

from flask import Flask, render_template, request

dictConfig(
    {
        "version": 1,
        "formatters": {
            "default": {
                "format": "[%(asctime)s] %(levelname)s in %(module)s: %(message)s",
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
                "formatter": "default",
            },
            "file": {
                "class": "logging.FileHandler",
                "filename": "service/flask.log",
                "encoding": "utf-8",
                "formatter": "default",
            },
        },
        "root": {"level": "DEBUG", "handlers": ["console", "file"]},
    }
)

app = Flask(__name__)

import dotenv
config = {
    **dotenv.dotenv_values('.env.example'),
    **{k: v for k, v in dotenv.dotenv_values('.env').items() if v is not None},
}

from flask_cors import CORS
cors = CORS(app, resources={r"/api/*": {"origins": config.get("ORIGIN", "http://localhost:5500")}})

from flask_httpauth import HTTPTokenAuth
auth = HTTPTokenAuth(scheme='Bearer')
tokens = {config['APP_TOKEN']: "user1"}


@auth.verify_token
def verify_token(token):
    if token in tokens:
        return tokens[token]


try:
    from . import predict as prediction_models
except ImportError:
    import predict as prediction_models

try:
    try:
        from . import llm_chat
    except ImportError:
        import llm_chat
    LLM_IMPORT_ERROR = None
except ImportError as exc:
    llm_chat = None
    LLM_IMPORT_ERROR = str(exc)

for _key in ("OLLAMA_URL", "OLLAMA_EMBED_MODEL", "OLLAMA_LLM_MODEL", "LISTINGS_DB_PATH", "RAG_TOP_K"):
    if config.get(_key):
        os.environ.setdefault(_key, config[_key])

MODEL_NAME = config.get("MODEL_NAME", "baseline_const")
DB_PATH = "service/predictions.db"
REFERENCE_DATA_PATH = "features/raw_features.csv"
DRIFT_THRESHOLD_PERCENT = 20.0

app.config["model_name"] = MODEL_NAME
app.config["predictor"] = None


# ----------------------------- Работа с SQLite -----------------------------
def get_db_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Создает таблицу логов предсказаний в SQLite, если её еще нет."""
    with get_db_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL,
                raw_input TEXT NOT NULL,
                features TEXT,
                prediction INTEGER,
                error TEXT,
                latency_ms REAL
            )
            """
        )
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(prediction_logs)")}
        if "latency_ms" not in columns:
            conn.execute("ALTER TABLE prediction_logs ADD COLUMN latency_ms REAL")
        conn.commit()


def log_prediction(
    raw_input: dict,
    features: dict | None,
    output_price: int | None,
    status: str,
    error: str | None = None,
    latency_ms: float | None = None,
):
    """Записывает вход и выход модели в SQLite."""
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs
                (timestamp, model, status, raw_input, features, prediction, error, latency_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                app.config.get("model_name", MODEL_NAME),
                status,
                json.dumps(raw_input, ensure_ascii=False),
                json.dumps(features, ensure_ascii=False) if features else None,
                output_price,
                error,
                latency_ms,
            ),
        )
        conn.commit()


def get_dashboard_data(limit: int = 100) -> tuple[list[dict], dict]:
    """Возвращает последние записи и агрегированную статистику из SQLite."""
    with get_db_connection() as conn:
        stats_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS ok_count,
                SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS error_count,
                AVG(CASE WHEN status = 'success' THEN prediction END) AS avg_price
            FROM prediction_logs
            """
        ).fetchone()

        latency_rows = conn.execute(
            "SELECT latency_ms FROM prediction_logs WHERE latency_ms IS NOT NULL"
        ).fetchall()

        rows = conn.execute(
            """
            SELECT id, timestamp, model, status, raw_input, features, prediction, error, latency_ms
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    records = []
    for r in rows:
        records.append({
            "id": r["id"],
            "timestamp": r["timestamp"],
            "model": r["model"],
            "status": r["status"],
            "raw_input": json.loads(r["raw_input"]) if r["raw_input"] else {},
            "features": json.loads(r["features"]) if r["features"] else None,
            "prediction": r["prediction"],
            "error": r["error"],
            "latency_ms": r["latency_ms"],
        })

    latencies = sorted(float(row["latency_ms"]) for row in latency_rows)
    p95_latency_ms = latencies[max(0, math.ceil(len(latencies) * 0.95) - 1)] if latencies else 0
    total = stats_row["total"] or 0
    error_count = stats_row["error_count"] or 0
    stats = {
        "total": total,
        "ok_count": stats_row["ok_count"] or 0,
        "error_count": error_count,
        "error_rate": error_count / total * 100 if total else 0,
        "avg_price": stats_row["avg_price"] or 0,
        "p95_latency_ms": p95_latency_ms,
    }
    stats["data_drift"] = get_data_drift()
    return records, stats


def get_data_drift() -> dict:
    """Compares current request means with training-data means."""
    reference = {"area": [], "rooms": []}
    try:
        with open(REFERENCE_DATA_PATH, newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                for name in reference:
                    try:
                        reference[name].append(float(row[name]))
                    except (KeyError, TypeError, ValueError):
                        pass
    except OSError:
        return {"status": "unavailable", "threshold_percent": DRIFT_THRESHOLD_PERCENT, "metrics": {}}

    with get_db_connection() as conn:
        rows = conn.execute(
            "SELECT raw_input FROM prediction_logs WHERE status = 'success'"
        ).fetchall()

    current = {"area": [], "rooms": []}
    for row in rows:
        try:
            raw_input = json.loads(row["raw_input"])
            current["area"].append(float(raw_input["area"]))
            current["rooms"].append(float(raw_input["rooms"]))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue

    metrics = {}
    for name in reference:
        if not reference[name] or not current[name]:
            continue
        reference_mean = sum(reference[name]) / len(reference[name])
        current_mean = sum(current[name]) / len(current[name])
        drift_percent = abs(current_mean - reference_mean) / max(abs(reference_mean), 1e-9) * 100
        metrics[name] = {
            "reference_mean": reference_mean,
            "current_mean": current_mean,
            "drift_percent": drift_percent,
            "drifted": drift_percent >= DRIFT_THRESHOLD_PERCENT,
        }

    status = "drift" if any(metric["drifted"] for metric in metrics.values()) else "ok"
    return {"status": status, "threshold_percent": DRIFT_THRESHOLD_PERCENT, "metrics": metrics}


init_db()


# ----------------------------- Маршруты API -----------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/numbers", methods=["POST"])
@auth.login_required
def process_numbers():
    started_at = time.perf_counter()

    def request_latency_ms() -> float:
        return (time.perf_counter() - started_at) * 1000

    if app.config["predictor"] is None:
        app.config["predictor"] = prediction_models.get_predictor(app.config["model_name"])

    data = request.get_json()
    app.logger.info(f"Request data: {data}")

    try:
        total_meters = float(data["area"])
        floors_count = int(data["total_floors"])
        rooms = int(data["rooms"])
        floor = int(data["floor"])
        if not (total_meters > 0 and floors_count >= 1 and 0 <= rooms <= 3
                and 1 <= floor <= floors_count):
            raise ValueError("Некорректные параметры квартиры")
        rooms_1 = rooms == 1
        rooms_2 = rooms == 2
        rooms_3 = rooms == 3
        first_floor = floor == 1
        last_floor = floor == floors_count
    except (ValueError, KeyError, TypeError) as exc:
        log_prediction(
            raw_input=data or {},
            features=None,
            output_price=None,
            status="error",
            error=str(exc),
            latency_ms=request_latency_ms(),
        )
        return {"status": "error", "data": "Ошибка параметров квартиры"}, 400

    features = {
        "total_meters": total_meters,
        "floors_count": floors_count,
        "rooms_1": rooms_1,
        "rooms_2": rooms_2,
        "rooms_3": rooms_3,
        "first_floor": first_floor,
        "last_floor": last_floor,
    }
    row = [features[name] for name in prediction_models.FEATURES]

    try:
        price = app.config["predictor"]([row])[0]
        price = int(price)
    except NotImplementedError as exc:
        app.logger.error(f"Model error: {exc}")
        log_prediction(
            raw_input=data,
            features=features,
            output_price=None,
            status="error",
            error=str(exc),
            latency_ms=request_latency_ms(),
        )
        return {"status": "error", "data": str(exc)}, 501

    app.logger.info(f"Prediction: {price} | Features: {features}")
    log_prediction(
        raw_input=data,
        features=features,
        output_price=price,
        status="success",
        latency_ms=request_latency_ms(),
    )

    return {"status": "success", "data": price}


@app.route("/api/chat", methods=["POST"])
@auth.login_required
def chat():
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return {"status": "error", "data": "Некорректный запрос"}, 400
    question = str(data.get("question") or data.get("message") or "").strip()
    if not question:
        return {"status": "error", "data": "Пустой вопрос"}, 400
    if llm_chat is None:
        return {"status": "error", "data": f"RAG-модуль недоступен: {LLM_IMPORT_ERROR}"}, 503
    try:
        result = llm_chat.ask(question)
    except llm_chat.ChatError as exc:
        app.logger.warning("Chat error: %s", exc)
        return {"status": "error", "data": str(exc)}, 503
    except Exception:
        app.logger.exception("Chat failed")
        return {"status": "error", "data": "Ошибка чата"}, 500
    return {"status": "success", "data": result}


@app.route("/dashboard")
def dashboard():
    records, stats = get_dashboard_data(limit=100)
    return render_template(
        "dash.html",
        records=records,
        stats=stats,
        db_path=DB_PATH,
        active_model=app.config.get("model_name", MODEL_NAME),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        help="Имя модели из service/predict.py или путь к сохранённой .pkl модели",
        default=MODEL_NAME,
    )
    args = parser.parse_args()

    app.config["model_name"] = args.model
    app.config["predictor"] = prediction_models.get_predictor(args.model)
    app.logger.info(f"Use model: {args.model}")
    app.run(debug=True, port=5500)
