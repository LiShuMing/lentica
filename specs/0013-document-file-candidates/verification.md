# FILE-1 and FILE-2 verification

2026-11-29, macOS arm64, CPython 3.13.5, scikit-learn 1.9.1, local CPU. Based on main at `e4cb2af6b817` with the working-tree implementation.

| Controlled input | Observed result |
| --- | --- |
| 20 matching files, 219 chunks, first file contains 200; request 20 documents | 20 representatives enter RRF, 20 unique files returned, 21 supporting chunks, one final store call. The previous product returned one file and two chunks. |
| Same database in a fresh Python process, one cold call followed by ten warm calls | Identical file order across eleven calls. End-to-end in-process search took 762.03 ms on the first call (including lazy imports) and a median 2.10 ms warm. This small fixture measures mechanism cost only. |
| 200 two-chunk documents and six disjoint fixture photo lists of 200; real fusion and final SQL store | 200 document rank positions, fused window reaches 1,000, 100 selected files, one final store call, both expected supports present for every selected document. |
| Ten photos and ten documents with synthetic evidence, request ten | All ten mixed slots are photos. The explicit document scope returns all ten documents. Cross-modal relevance needs judged queries. |

Reproduce the first and last controls from the repository root:

```sh
run_dir=$(mktemp -d)
python -m backend.app.evaluation.product_benchmark mixed --work-dir "$run_dir/work" --output "$run_dir/report.json"
python -m pytest -q backend/tests/test_product_benchmark.py backend/tests/test_product_hybrid.py
```

The full suite exercised deterministic ordering, legacy and V2/chat compatibility, filtering, final-only hydration, empty results and stale evidence. See the [shared verification](../0014-search-workspace/verification.md) for the environment and suite totals.
