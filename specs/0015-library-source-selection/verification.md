# Local directory selection

On 2026-11-29 an isolated SQLite copy and local CPU/hash worker served the real frontend. From the Library form, a new document directory and a new photo directory were registered on standby and activated independently. Reloading retained both selections. Scanning the document directory indexed a two-page PDF; the photo batch processed a JPEG. After the worker finished, mixed search returned these two files. Switching both categories back restored the seven previously indexed files without rescanning. The experiment used temporary folders and no user-selected private library.

Regression coverage includes repeated registration, category isolation, absolute paths, inaccessible/missing directories, conflicting and nested roots, persistence through default-source bootstrapping, and checking an inactive photo source before processing. Run `python -m pytest backend/tests/test_source_selection.py` and the workspace suite.

The final browser run also waited for the library's photo-task completion message before searching. The current task was polled by ID, the displayed index refreshed, and both resources were searchable. An earlier check that searched immediately after enqueue displayed only the document while the worker was still running.

The final local suite passed with 383 tests and 16 optional-dependency skips. Workspace checks (including comparison to HEAD), Ruff lint/format checks, the Vite production build, and the search/jobs frontend contract checks passed. The existing browser race and PDF digest check also passed on the normal preview after the backend restart.
