"""
Tests for the Flask application (routes, validation, API, error pages).

Run from the project root with:  python -m pytest
"""

import pytest

import app as flask_app_module
from app import app as flask_app


@pytest.fixture()
def client():
    flask_app.config.update(TESTING=True)
    with flask_app.test_client() as c:
        yield c


# ---- Page routes ----------------------------------------------------------
def test_home_route(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"AI Crop Recommendation System" in resp.data


def test_predict_get_route(client):
    resp = client.get("/predict")
    assert resp.status_code == 200
    assert b"Recommend Crop" in resp.data


def test_about_route(client):
    resp = client.get("/about")
    assert resp.status_code == 200
    assert b"Model information" in resp.data


# ---- Form prediction (valid + invalid) ------------------------------------
VALID_FORM = {
    "N": "90", "P": "42", "K": "43", "temperature": "20.9",
    "humidity": "82", "ph": "6.5", "rainfall": "202.9",
}


def test_predict_valid_submission(client):
    resp = client.post("/predict", data=VALID_FORM)
    assert resp.status_code == 200
    assert b"Recommended crop" in resp.data


def test_predict_missing_field(client):
    data = dict(VALID_FORM)
    data.pop("N")
    resp = client.post("/predict", data=data)
    assert resp.status_code == 400
    assert b"required" in resp.data


def test_predict_out_of_range(client):
    data = dict(VALID_FORM)
    data["ph"] = "99"  # pH max is 14
    resp = client.post("/predict", data=data)
    assert resp.status_code == 400
    assert b"must be between" in resp.data


def test_predict_non_numeric(client):
    data = dict(VALID_FORM)
    data["temperature"] = "hot"
    resp = client.post("/predict", data=data)
    assert resp.status_code == 400
    assert b"must be a number" in resp.data


# ---- JSON REST API --------------------------------------------------------
def test_api_predict_valid(client):
    resp = client.post("/api/predict", json={
        "N": 90, "P": 42, "K": 43, "temperature": 20.9,
        "humidity": 82, "ph": 6.5, "rainfall": 202.9,
    })
    assert resp.status_code == 200
    body = resp.get_json()
    assert "recommended_crop" in body
    assert body["recommended_crop"] in flask_app_module.ENCODER.classes_


def test_api_predict_invalid(client):
    resp = client.post("/api/predict", json={"N": 90})  # missing fields
    assert resp.status_code == 400
    assert "errors" in resp.get_json()


def test_api_predict_non_json(client):
    resp = client.post("/api/predict", data="not json",
                       content_type="text/plain")
    assert resp.status_code == 400


# ---- Error pages ----------------------------------------------------------
def test_404_page(client):
    resp = client.get("/this-route-does-not-exist")
    assert resp.status_code == 404
    assert b"404" in resp.data


# ---- Missing-model handling -----------------------------------------------
def test_predict_returns_503_when_model_missing(client, monkeypatch):
    monkeypatch.setattr(flask_app_module, "MODEL_READY", False)
    resp = client.get("/predict")
    assert resp.status_code == 503
