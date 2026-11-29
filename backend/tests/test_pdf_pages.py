"""Regression checks for versioned PDF citations and source availability."""

import hashlib

import fitz
import pytest
from fastapi import HTTPException

from backend.app.api import pdf_pages
from backend.app.db import models


def test_pdf_citation_renders_only_verified_page(db, tmp_path):
    root = tmp_path / "documents"
    root.mkdir()
    path = root / "evidence.pdf"
    with fitz.open() as pdf:
        for label in ("Cover", "Page two evidence"):
            pdf.new_page(width=300, height=400).insert_text((30, 40), label)
        expected = pdf[1].get_pixmap(matrix=fitz.Matrix(2, 2)).tobytes("png")
        pdf.save(path)
    content = path.read_bytes()
    version = hashlib.sha256(content).hexdigest()
    source = models.Source(name="pages", root_path=str(root), kind="documents")
    file = models.File(
        source=source,
        canonical_path=str(path),
        windows_path=path.name,
        file_type="pdf",
        ingestion_status="indexed",
        sha256=version,
    )
    db.add(file)
    db.commit()

    def status(page=2):
        with pytest.raises(HTTPException) as error:
            pdf_pages.render_page(db, file.id, version, page)
        return error.value.status_code

    response = pdf_pages.render_page(db, file.id, version, 2)
    assert response.body == expected
    assert response.media_type == "image/png" and response.headers["cache-control"] == "no-store"
    assert status(0) == status(3) == 422
    source.enabled = False
    assert status() == 403
    source.enabled = True
    file.ingestion_status = "pending"
    assert status() == 404
    file.ingestion_status = "indexed"
    replaced = content[:-1] + bytes([content[-1] ^ 1])
    path.write_bytes(replaced)
    assert status() == 409
    file.sha256 = hashlib.sha256(replaced).hexdigest()
    assert status() == 409  # Old search result after a new version has been indexed.
    file.sha256 = version
    path.unlink()
    assert status() == 404
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(content)
    path.symlink_to(outside)
    assert status() == 404
