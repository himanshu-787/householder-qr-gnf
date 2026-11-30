"""
Integration Tests for FastAPI REST Endpoints.
"""

import pytest
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["project"] == "HQR-GNF"


def test_api_info_endpoint():
    res = client.get("/api/info")
    assert res.status_code == 200
    data = res.json()
    assert "Householder-QR" in data["title"]
    assert len(data["key_contributions"]) > 0


def test_list_algorithms_endpoint():
    res = client.get("/api/algorithms")
    assert res.status_code == 200
    algos = res.json()
    assert len(algos) >= 5
    ids = [a["id"] for a in algos]
    assert "hqr_gnf" in ids
    assert "lm_normal" in ids


def test_list_benchmarks_endpoint():
    res = client.get("/api/benchmarks")
    assert res.status_code == 200
    benchmarks = res.json()
    assert len(benchmarks) >= 3


def test_run_experiment_synthetic():
    payload = {
        "algorithm": "HQR-GNF (Proposed)",
        "benchmark": "synthetic",
        "target_kappa": 1e4,
        "max_iter": 30,
        "noise_level": 1e-4,
        "damping": 1e-8
    }
    res = client.post("/api/experiments/run", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["final_residual_norm"] < 0.01
    assert len(data["cost_history"]) > 1


def test_run_experiment_invalid_benchmark():
    payload = {
        "algorithm": "HQR-GNF (Proposed)",
        "benchmark": "non_existent_benchmark",
        "target_kappa": 1e4,
    }
    res = client.post("/api/experiments/run", json=payload)
    assert res.status_code == 400


def test_sweep_results_endpoint():
    res = client.get("/api/results/sweep")
    assert res.status_code == 200
    data = res.json()
    assert isinstance(data, list)
