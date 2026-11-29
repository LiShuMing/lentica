# Search workspace and PDF evidence

Finding the search page currently requires navigating from chat. Raw scoring fields crowd out photo previews and document excerpts. The citation card gives a page marker but no way to inspect the indexed PDF page.

- UI-1. Open the app in search. Offer all four scopes, keyboard submission, labelled controls, a browsable recent index and a route to scan the library. Keep all seven pages reachable on wide and narrow screens. Expose the existing semantic and smoke profiles in search options.
- UI-2. Present V2 results in API order with file names, thumbnails or citations. Move diagnostic scores and full paths into disclosure. Provide loading, failure, no matches and empty-library states without stale results. Search filters follow the visible scope model in [Immich](https://docs.immich.app/features/searching/).
- PAGE-1. From search and chat, open the cited PDF page in context following [Zotero's reader](https://www.zotero.org/support/pdf_reader). Use an additive reference carrying file ID, indexed SHA-256 and page. Serve a read-only rendition of the requested page after checking enabled source, indexed type, containment, content version and page range. Display an explicit error if the source is unavailable or changed. Preserve older citations without a reference.

Frontend owns navigation, result presentation and the page reader. Backend owns references and validated rendering. No data migration. Private archives, cloud models, OCR, new rankers and indexing other directories are outside this change.

Verify real browser submission through Vite/FastAPI with isolated copies of local documents and photos; check mixed results, filter changes, second-page preview, changed or missing PDF, chat, queue, library and mobile layout. Run root and frontend checks. Record input selection and limits in verification.md.

- UI-3. Across all seven frontend pages, use a warm-neutral default palette, a shared navigation bar, concise Chinese action labels and a centered reading column. Keep file names and actionable status visible. Put environment details, long paths and task payloads behind labelled disclosures. Verify desktop and narrow layouts, keyboard access, failure feedback and access to the existing controls. This presentation change uses the existing routes, data and API contracts.

- UI-4. Mixed results keep the backend order and align file names across types. Show a short excerpt per document citation with a nearby page or segment locator; keep each verified page individually actionable. Highlight literal query terms in returned text, including file names and photo caption/OCR. V2 adds an optional display excerpt drawn from the full selected chunk so matches beyond the legacy 360-character preview can be seen. Legacy excerpts, citation identities and ranking stay compatible. Exercise mixed lists, grid, long names, page opening and keyboard access on narrow screens.
