# Document candidate budgets

The product currently truncates a chunk list before grouping files. A single long PDF can occupy the whole window. Backend owns this change to MAIN-2 of spec 0009.

- FILE-1. In V2 and chat, select up to max(50, 2 × limit) documents by the native score and chunk ID of each file's best positive chunk. Rank just this representative per file in RRF. Preserve the chunk-level search helper for existing callers.
- FILE-2. Attach at most two supports per selected file in native rank order. Resolve them in the existing final SQL batch. Missing, disabled or inconsistent evidence keeps the existing failure policy.

Acceptance uses the 0010 mixed control (20 distinct documents, 21 supporting chunks), exact-fetch and API regression checks. No schema migration, reindex, photo weight or global file-limit changes. Cross-modal relevance tuning is outside this slice.
