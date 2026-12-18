# 0016: Adopt `norma` SQLite PRAGMA and Generation Vector Primitives

## Problem

`backend/app/db/session.py` manually configures a subset of SQLite PRAGMAs (`journal_mode=WAL`,
`busy_timeout=30000`) and omits `foreign_keys`, `temp_store`, and cache sizing, while vector
storage currently relies on JSON-serialized embeddings without a reusable generation-swappable
float32 store.

## Scope & Requirements

- `NORMA-1`: Declare `norma>=0.1.0` in `pyproject.toml` (with local `[tool.uv.sources]` editable
  override) without breaking existing `backend.app.*` imports or REST APIs.
- `NORMA-2`: Delegate SQLAlchemy's SQLite `connect` event listener in `backend/app/db/session.py`
  to `norma.storage.configure_sqlite_connection(..., set_row_factory=False)` so SQLAlchemy
  tuple row handling remains intact while unifying WAL, `busy_timeout`, `foreign_keys`,
  `temp_store`, and `cache_size`.
- `NORMA-3`: Expose `open_norma_backend()` and `open_norma_vector_store()` helpers in
  `backend/app/db/session.py` providing `BulkReadLane` and generation-aware `numpy-f32` SIMD
  vector search alongside existing SQLAlchemy models.
- `NORMA-4`: Delegate `backend/app/evaluation/metrics.py` (`metrics_for_case`) to `norma.eval`
  and `backend/app/retrieval/fusion.py` (`weighted_rrf`) to `norma.retrieval.fuse_channels`
  while preserving `backend/app/retrieval/hybrid/`'s stdlib-only core boundary.

## Non-Goals

- No schema migration of existing `embedding_json` columns or removal of existing hybrid modules.
- No live model downloads or cloud provider calls.

## Compatibility & Rollback

All existing SQLAlchemy models, `SessionLocal`, `get_db()`, and `init_db()` signatures remain
unchanged. Rollback is a pure code revert with no irreversible database format changes.
