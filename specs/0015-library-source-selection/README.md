# Select local source directories

The library previously listed sources but could only configure default paths at process startup. The frontend owns a form for registering an existing absolute path on the backend machine and switching directories. The backend owns persistent source selection and routing of new indexing requests.

- DIR-1. Register an accessible local directory as documents or images, initially on standby. Repeating registration of the same canonical directory and type is idempotent. Reject missing paths, conflicting types and nested roots of the same type since indexed files have a unique canonical path and one source owner.
- DIR-2. Selecting a directory atomically enables it and disables its same-type peers. The other category, original files and stored indexes are preserved. Switching back restores existing results. New searches, PDF evidence, bounded document scans and manual/automatic photo batches follow the selected source. Already running batches may finish; queued photo jobs referencing an inactive directory fail before model setup.
- DIR-3. Show active and standby directories, path errors and indexing actions on the library page. Environment variables seed the initial roots. Registration itself performs no scan. The existing queue policy applies once a directory is activated.

Use existing SQLite source rows and revision invalidation. Existing clients and default installations require no migration. Verify register/switch/back for both categories, invalid input, disabled sources, retained evidence and persistent selection with isolated fixtures and actual browser interactions.
