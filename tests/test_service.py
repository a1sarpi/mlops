import os
import sys
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

# Добавляем корень проекта и service в PYTHONPATH
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SERVICE_DIR = os.path.join(ROOT_DIR, "service")
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, SERVICE_DIR)

import app as flask_app
import predict as prediction_models


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Тестовый клиент Flask с изолированной SQLite-базой и тестовой моделью."""
    test_db = str(tmp_path / "test_predictions.db")
    monkeypatch.setattr(flask_app, "DB_PATH", test_db)
    monkeypatch.setitem(flask_app.tokens, "test-ci-token", "ci_user")
    flask_app.init_db()

    # Подменяем предиктор на мини-модель Ridge, обученную на 7 фичах
    X_dummy = pd.DataFrame(
        [
            [35.0, 9, 1, 0, 0, True, False],
            [54.0, 12, 0, 1, 0, False, False],
            [78.0, 17, 0, 0, 1, False, True],
            [42.0, 5, 1, 0, 0, False, True],
        ],
        columns=prediction_models.FEATURES,
    )
    y_dummy = np.array([9_500_000, 14_200_000, 21_000_000, 11_000_000])

    reg = Ridge(alpha=1.0).fit(X_dummy, y_dummy)

    def test_predictor(X):
        df = pd.DataFrame(X, columns=prediction_models.FEATURES)
        return reg.predict(df)

    flask_app.app.config["predictor"] = test_predictor
    flask_app.app.config["model_name"] = "ci_ridge_model"
    flask_app.app.config["TESTING"] = True

    with flask_app.app.test_client() as test_client:
        yield test_client


def test_baseline_predictor_contract():
    """Проверка контракта базового предиктора: принимает матрицу X, возвращает список цен."""
    predictor = prediction_models.get_predictor("baseline_const")
    sample_X = [
        [50.1, 9, 0, 0, 1, False, False],
        [88.0, 21, 0, 0, 1, False, True],
    ]
    preds = predictor(sample_X)
    assert len(preds) == 2
    assert all(p > 0 and np.isfinite(p) for p in preds)


def test_api_predict_and_sqlite_logging(client):
    """Проверка POST /api/numbers, авторизации, записи в SQLite и /dashboard."""
    payload = {"area": 56.0, "total_floors": 9, "rooms": 2, "floor": 5}

    # 1. Без токена должен вернуться 401
    resp_unauth = client.post("/api/numbers", json=payload)
    assert resp_unauth.status_code == 401

    # 2. С валидным токеном возвращается адекватная цена
    resp = client.post(
        "/api/numbers",
        json=payload,
        headers={"Authorization": "Bearer test-ci-token"},
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "success"
    assert isinstance(body["data"], int)
    assert 1_000_000 < body["data"] < 100_000_000

    # 3. Запись появилась в SQLite и отображается на /dashboard
    records, stats = flask_app.get_dashboard_data(limit=10)
    assert stats["total"] == 1
    assert stats["ok_count"] == 1
    assert stats["error_count"] == 0
    assert stats["error_rate"] == 0
    assert stats["p95_latency_ms"] >= 0
    first_record = next(iter(records))
    assert first_record["raw_input"]["area"] == 56.0
    assert first_record["latency_ms"] >= 0

    dash_resp = client.get("/dashboard")
    assert dash_resp.status_code == 200
    assert "ci_ridge_model" in dash_resp.get_data(as_text=True)
def test_data_drift_compares_reference_and_requests(client, tmp_path, monkeypatch):
    reference = tmp_path / "raw_features.csv"
    reference.write_text(
        "rooms,area,floor,total_floors,price\n2,50,3,9,10000000\n2,50,5,9,11000000\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(flask_app, "REFERENCE_DATA_PATH", str(reference))

    response = client.post(
        "/api/numbers",
        json={"area": 80, "total_floors": 9, "rooms": 3, "floor": 5},
        headers={"Authorization": "Bearer test-ci-token"},
    )

    assert response.status_code == 200

    drift = flask_app.get_dashboard_data()[1]["data_drift"]
    assert drift["status"] == "drift"
    assert drift["metrics"]["area"]["drifted"] is True
    assert drift["metrics"]["rooms"]["drifted"] is True


def test_rejects_floor_above_building_height(client):
    response = client.post(
        "/api/numbers",
        json={"area": 34, "rooms": 1, "total_floors": 11, "floor": 14},
        headers={"Authorization": "Bearer test-ci-token"},
    )
    assert response.status_code == 400
    assert response.get_json()["status"] == "error"


def test_chat_authentication_and_response(client, monkeypatch):
    class FakeChat:
        class ChatError(Exception):
            pass

        @staticmethod
        def ask(question):
            return {"answer": question, "documents": []}

    monkeypatch.setattr(flask_app, "llm_chat", FakeChat)
    assert client.post("/api/chat", json={"question": "Квартира"}).status_code == 401
    headers = {"Authorization": "Bearer test-ci-token"}
    assert client.post("/api/chat", json={}, headers=headers).status_code == 400
    response = client.post("/api/chat", json={"question": "Квартира"}, headers=headers)
    assert response.status_code == 200
    assert response.get_json()["data"]["answer"] == "Квартира"
