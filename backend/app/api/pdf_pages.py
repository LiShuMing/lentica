"""Read a single cited page from the verified local PDF revision."""

from __future__ import annotations

import hashlib
from pathlib import Path

import fitz
from fastapi import HTTPException, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.db import models


def render_page(db: Session, file_id: int, version: str, page: int) -> Response:
    """Return a bounded PNG from the same bytes verified against the citation."""
    row = db.execute(
        select(models.File, models.Source)
        .join(models.Source, models.File.source_id == models.Source.id)
        .where(
            models.File.id == file_id,
            models.File.file_type == "pdf",
            models.File.ingestion_status == "indexed",
        )
    ).one_or_none()
    if row is None:
        raise HTTPException(404, "文件或来源不可用")
    file, source = row
    if not source.enabled:
        raise HTTPException(403, "来源已停用")
    if not version or version != file.sha256:
        raise HTTPException(409, "文件版本已变更，请重新搜索")
    try:
        path = Path(file.canonical_path).resolve(strict=True)
        if not path.is_relative_to(Path(source.root_path).resolve(strict=True)) or not path.is_file():
            raise HTTPException(404, "文件不在可用来源中")
        data = path.read_bytes()
    except (OSError, RuntimeError) as exc:
        raise HTTPException(404, "原文件不可读取") from exc
    if hashlib.sha256(data).hexdigest() != version:
        raise HTTPException(409, "原文件已变更，请重新扫描资料库")
    with fitz.open(stream=data, filetype="pdf") as document:
        if not 1 <= page <= document.page_count:
            raise HTTPException(422, "引用页码无效")
        original = document[page - 1]
        zoom = min(2.0, 1600 / max(original.rect.width, original.rect.height, 1))
        image = original.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        return Response(image.tobytes("png"), media_type="image/png", headers={"Cache-Control": "no-store"})
