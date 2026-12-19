"""Tests for Lentica's norma SQLite PRAGMA and generation vector integration."""

from __future__ import annotations

import sqlite3

import pytest
from norma.core import VectorRecord
from sqlalchemy import text

from backend.app.db.session import engine, open_norma_backend, open_norma_vector_store


def test_sqlalchemy_engine_applies_norma_pragmas_without_breaking_tuples() -> None:
    with engine.connect() as conn:
        assert conn.execute(text("PRAGMA busy_timeout")).scalar_one() == 30000
        assert conn.execute(text("PRAGMA foreign_keys")).scalar_one() == 1
        assert conn.execute(text("PRAGMA temp_store")).scalar_one() == 2


def test_open_norma_backend_and_numpy_vector_store(tmp_path) -> None:
    db_path = tmp_path / "lentica_norma.db"
    db_url = f"sqlite:///{db_path}"
    with open_norma_backend(db_url) as backend:
        backend.execute("CREATE TABLE probe(id INTEGER PRIMARY KEY)")
        with backend.bulk_read() as ro_conn, pytest.raises(sqlite3.OperationalError):
            ro_conn.execute("INSERT INTO probe VALUES (1)")

        vec = open_norma_vector_store(backend)
        assert vec.acceleration_tier == "numpy-f32"
        gen = vec.create_generation(model_id="clip-test", dimension=3)
        vec.upsert_vectors(
            gen.generation_id,
            [
                VectorRecord(record_id="img-1", values=(1.0, 0.0, 0.0)),
                VectorRecord(record_id="img-2", values=(0.0, 1.0, 0.0)),
            ],
        )
        vec.activate_generation(gen.generation_id)
        hits = vec.search((0.9, 0.1, 0.0), model_id="clip-test", limit=2)
        assert [h.record_id for h in hits] == ["img-1", "img-2"]


def test_eval_percentile_and_queue_settings_atomic_write(tmp_path, monkeypatch) -> None:
    import json

    from backend.app.evaluation.runner import _percentile
    from backend.app.workers import queue_controller as qc

    assert _percentile([], 0.95) == 0.0
    assert _percentile([10.0, 20.0, 30.0, 40.0], 0.50) == 25.0

    target = tmp_path / "queue_settings.json"
    monkeypatch.setattr(qc, "SETTINGS_PATH", target)
    settings = qc.QueueSettings(max_concurrency=2, worker_mode="smoke")
    qc.save_queue_settings(settings)
    assert json.loads(target.read_text(encoding="utf-8"))["max_concurrency"] == 2
    assert qc.load_queue_settings().max_concurrency == 2
