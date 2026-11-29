# Persist source selection in SQLite

Use the existing source ID and enabled flag for a directory selected in the web UI. Each category may be switched independently. Register a path separately from activating it so an existing automatic queue only discovers an explicitly selected directory. Keeping inactive rows preserves chunk and photo identities for later reactivation. The frontend passes directory paths only at registration and uses IDs to switch. See [0015](../../specs/0015-library-source-selection/README.md).
