# UI-1, UI-2 and PAGE-1 verification

2026-11-29, macOS arm64, CPython 3.13.5 with project base/development dependencies, Node 24.21 and Chrome 158.0.8127.89. Vite proxied to a real FastAPI server with an isolated SQLite database and a single local CPU/hash worker.

| Browser exercise | Observed result |
| --- | --- |
| Start with empty library, open Library, scan three Markdown files and one PDF, enqueue a photo batch and inspect Jobs | Four documents indexed, worker succeeded, three photo thumbnails appeared on returning to search. Inputs were separate copies of this repository’s README, architecture and operations documents, a generated PDF, and three system-provided pictures converted to JPEG. |
| Submit a query, switch scopes and views | All scope returned three photos and four documents. Document and photo scopes showed their own file types. The screenshot scope showed an empty state; expanding to all restored results. Grid/list, all seven navigation targets and a 375 × 812 mobile menu worked. Desktop viewport was 1320 × 900. No horizontal overflow on the tested mobile results page. |
| Hold a real photo response, change to documents and deliver the older response last | The document results stayed visible. The reproducible browser check below also verifies keyboard focus after Escape. |
| Search for the PDF’s page-two marker and open the citation in search and chat | Both readers opened page two. Bytes displayed in search matched an independently generated page-two PNG (SHA-256 `cb0728285f279d8a21dc6e3386cbccdf79fc2ccd6a21bec5e437d94a5ee7ff5e`), distinct from page one (`273e3bf6e19dd8b0ed399760f339aac86b5c806f5a9b8f12ee22bce9493d2809`). |
| On a held citation, temporarily move the PDF, replace it with same-length bytes or disable its source; separately seed an out-of-range page marker and search again | The reader showed distinct Chinese unavailable-file, changed-version, disabled-source and invalid-page messages. Closing each dialog returned focus to its citation. All fixture changes were restored. |
| Automated page regression | A generated two-page PDF matched the independent second-page image. Also covered stale reference against a new indexed hash, pending file, page 0, page above the last, and a symlink targeting a file outside the source. |

## Repeat the browser check

Use an isolated `LENTICA_DATA_DIR`, `LENTICA_DOCUMENTS_SOURCE` and `LENTICA_PHOTOS_SOURCE`. Set the queue to smoke with automatic enqueue off. Copy a few Markdown documents and images into those source directories. Generate a two-page PDF in the temporary document source with distinct page text; page two must contain `NEEDLE-FOLIO-27`. Start the backend and Vite using the [frontend instructions](../../frontend/README.md). In the UI, scan the documents and index the photo batch. Open this instance in Playwright CLI, then run:

```sh
playwright-cli run-code --filename specs/0014-search-workspace/check-browser.js
```

The script delays delivery of a genuine response and returns the displayed page digest. For a newly generated PDF, render its second page independently with PyMuPDF using a scale of `min(2, 1600 / longest_page_side)` and compare its PNG digest. Font, page size, source content and renderer affect the digest. The fixture from this run also had a green page two with the unique marker. The exact-byte regression can run independently with `python -m pytest -q backend/tests/test_pdf_pages.py`.

## Project checks

The full Python suite, workspace checker (including `--base HEAD`), Ruff lint and workspace format check, Vite production build, frontend search and jobs contract checks, and `git diff --check` were exercised. The Python suite finished with 380 passed and 16 skipped, with dependency deprecation warnings. Optional native retrieval, OCR and multimedia dependencies account for the skips. This exercise covers the local CPU workflow. Semantic-model quality, real GPU performance, a positive screenshot-classification case in the browser, and frozen-label cross-modal ranking remain open.

## UI-3 reading layout

On 2026-11-29, Chrome rendered all seven pages at 1320 × 900 and 375 × 812 on the same isolated local service. The desktop navigation and mobile menu reached every page. Page widths stayed within the viewport, including after opening library paths, model details, queue controls and task output. Keyboard Enter expanded a settings path. A document question returned readable citations. At 320 px we also tested a deliberately long unbroken file name and expanded directory path using a browser-only settings fixture, then opened the real second-page PDF citation and dismissed it with Escape.

The shell, navigation, scope selection, buttons, focus rings and favicon now use warm neutral colors. Actual photo previews retain their source colors. The frontend build, jobs/search contract scripts, workspace checks, Ruff checks and full Python suite passed (380 passed, 16 optional-dependency skips). The browser checks used the existing local sample library and exercised navigation and disclosures without changing queue settings.

## UI-4 mixed result verification

Real Vite, FastAPI, SQLite and CPU indexing served one photo and a two-page PDF from the selected directories. In a 390 × 844 Chrome viewport, both file names started 18 pixels from the left edge. The long PDF name wrapped, and its second-page marker was highlighted in the neighboring excerpt, even though it appeared after the first 360 characters of the chunk. Opening the page showed the PDF page image; Escape restored focus. At 320 px the list and grid stayed within the viewport. A 1320 px desktop pass retained the two ranked files. These are browser viewport checks, not physical handset tests.
