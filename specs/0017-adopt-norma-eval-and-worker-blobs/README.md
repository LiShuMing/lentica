# 0017: Adopt `norma` Evaluation Percentiles and Worker Atomic/Hash Primitives

## Problem

After Spec 0016 unified SQLite PRAGMAs, vector generation stores, evaluation IR metrics, and
RRF fusion onto `norma`, three remaining backend helpers still duplicate `norma` primitives:
1. `backend/app/evaluation/runner.py` hand-computes latency percentiles and writes reports non-atomically.
2. `backend/app/workers/task_store.py` manually serializes canonical JSON and hashes `request_key` via `hashlib.sha256`.
3. `backend/app/workers/queue_controller.py` manually manages `NamedTemporaryFile` + `fsync` + `os.replace` for `save_queue_settings()`.

## Scope & Requirements

- `NORMA-W1`: Delegate `backend/app/evaluation/runner.py:_percentile` to `norma.eval.percentile`
  (via lazy import to preserve `python -S` module isolation) and write CLI report outputs atomically
  via `norma.blobs.atomic_write_text`.
- `NORMA-W2`: Delegate `backend/app/workers/task_store.py:enqueue_task` canonical JSON encoding
  and request-key SHA-256 hashing to `norma.blobs.canonical_json` and `norma.blobs.sha256_bytes`
  while preserving byte-for-byte identical `request_key` hashes.
- `NORMA-W3`: Delegate `backend/app/workers/queue_controller.py:save_queue_settings` to
  `norma.blobs.atomic_write_text` while preserving `fsync` and atomic rename semantics.
- `NORMA-W4`: Remove the thin `backend/app/retrieval/fusion.py` forwarding module (`RetrievalHit` /
  `FusedHit` / `weighted_rrf`); call `norma.retrieval.fuse_channels` directly from `photo_search.py`
  with integer `asset_id` ranking lists.

## Non-Goals

- No change to `backend/app/retrieval/hybrid/` stdlib-only core isolation.
- No change to SQLAlchemy task schema, lease fencing semantics, or frontend code.

## Compatibility & Rollback

All public signatures, `request_key` hashes, and `queue_settings.json` formats are byte-for-byte
compatible. Rollback is a pure code revert with zero data or schema migration.
