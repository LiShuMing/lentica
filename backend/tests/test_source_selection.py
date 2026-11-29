"""Directory registration, source isolation and delayed photo task checks."""

import pytest
from sqlalchemy import select

from backend.app.core import config
from backend.app.db import models
from backend.app.ingestion import scanner, source_selection
from backend.app.workers import image_worker


def test_switch_and_restore_independently(db, tmp_path):
    docs_dir = tmp_path / "docs"
    images_dir = tmp_path / "images"
    docs_dir.mkdir()
    images_dir.mkdir()
    doc_id = source_selection.register(db, "documents", str(docs_dir))
    assert not db.get(models.Source, doc_id).enabled
    assert doc_id == source_selection.register(db, "documents", str(docs_dir))
    image_id = source_selection.register(db, "images", str(images_dir))
    old_image = db.scalar(select(models.Source).where(models.Source.kind == "images", models.Source.enabled.is_(True)))
    source_selection.activate(db, doc_id)
    assert old_image.enabled and not db.get(models.Source, image_id).enabled
    source_selection.activate(db, image_id)
    assert not old_image.enabled
    with pytest.raises(ValueError, match="未启用"):
        image_worker._ensure_photo_source(db, config.get_settings().photos_source)
    assert source_selection.selected_root(db, "images", config.get_settings().photos_source) == images_dir
    scanner.ensure_default_sources(db)
    assert not old_image.enabled and db.get(models.Source, doc_id).enabled


def test_registration_rejects_invalid_and_overlapping_paths(db, tmp_path):
    for invalid in ("relative", str(tmp_path / "missing")):
        with pytest.raises(ValueError):
            source_selection.register(db, "documents", invalid)
    source_selection.register(db, "documents", str(tmp_path))
    child = tmp_path / "subfolder"
    child.mkdir()
    for kind, path in [("documents", child), ("images", tmp_path)]:
        with pytest.raises(ValueError):
            source_selection.register(db, kind, str(path))
        db.rollback()
    with pytest.raises(LookupError):
        source_selection.activate(db, 9999)
