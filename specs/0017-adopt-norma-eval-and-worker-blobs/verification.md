# Verification: 0017-adopt-norma-eval-and-worker-blobs

- **Environment**: Linux, Python 3.11.7 (`lentica/.venv`, system SQLite 3.7.17), SQLAlchemy 2.0.36, NumPy 1.26.4, `norma==0.2.0` (editable).
- **Commands executed & results**:
  1. `ruff check backend/app/evaluation/runner.py backend/app/workers/task_store.py backend/app/workers/queue_controller.py backend/tests/test_norma_storage.py` → `All checks passed!`
  2. `.venv/bin/python scripts/check_workspace.py` → `Workspace checks passed (466 source files)`
  3. `.venv/bin/python -m pytest -q backend/tests/test_norma_storage.py backend/tests/test_evaluation_metrics.py backend/tests/test_fusion.py backend/tests/test_hybrid_search.py backend/tests/test_hybrid_module_boundaries.py backend/tests/test_consistency_migrations.py` → **36 passed** (`test_hybrid_module_boundaries.py` verified `python -S` import isolation intact).
  4. `.venv/bin/python -m pytest -q backend/tests/test_task_ownership.py backend/tests/test_review_reliability.py backend/tests/test_phase1_reliability.py` → **32 passed**, including all `enqueue_task`/`TaskLease`/`recover_expired` and `queue_controller` settings tests; 7 unrelated `scan_documents` / `ensure_default_sources` cases failed solely because host `/usr/ali/python3.11.7` links SQLite 3.7.17 which does not support `INSERT ... ON CONFLICT DO NOTHING` (requires SQLite >= 3.24.0).
- **Checks not run**: Frontend build, GPU/vLLM labs, and multimodal model-weight tests.
- **A/B cleanup (`NORMA-W4`)**: Removed `backend/app/retrieval/fusion.py` (`RetrievalHit`/`FusedHit`/`weighted_rrf`) and migrated `photo_search.py`, `asset_search.py`, `test_fusion.py`, and `test_product_hybrid.py` directly onto `norma.retrieval.fuse_channels` (`ruff check`, `scripts/check_workspace.py`, and 53 passed in 4.20s across `test_norma_storage`, `test_evaluation_metrics`, `test_fusion`, `test_hybrid_search`, `test_hybrid_module_boundaries`, `test_product_hybrid`, `test_consistency_migrations`).
