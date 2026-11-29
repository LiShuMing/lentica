"""Register read-only local directories and persist the active source per type."""

from pathlib import Path

from sqlalchemy import select, text, update
from sqlalchemy.orm import Session

from backend.app.db import models
from backend.app.ingestion import scanner


def checked_directory(value: str) -> Path:
    """Resolve an existing absolute directory that the server can traverse."""
    path = Path(value.strip())
    if not path.is_absolute():
        raise ValueError("请输入后端所在电脑的绝对目录路径")
    try:
        path = path.resolve(strict=True)
        next(path.iterdir(), None)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError("目录不存在或无法读取") from exc
    return path


def register(db: Session, kind: str, value: str) -> int:
    """Save a standby directory and return the existing ID on a duplicate."""
    path = checked_directory(value)
    # Acquire the SQLite write lock before checking other roots, including for
    # concurrent registrations of a parent and child with distinct unique paths.
    db.execute(text("BEGIN IMMEDIATE"))
    scanner.ensure_default_sources(db, commit=db.flush)
    for source in db.scalars(select(models.Source)):
        root = Path(source.root_path)
        if path == root:
            if kind != source.kind:
                raise ValueError("这个目录已经登记为另一种来源")
            identifier = source.id
            db.commit()
            return identifier
        if kind == source.kind and (path.is_relative_to(root) or root.is_relative_to(path)):
            raise ValueError("同类来源目录不能互相包含，请选择独立目录")
    source = models.Source(name=f"{kind} ({path})", root_path=str(path), kind=kind, enabled=False)
    db.add(source)
    db.commit()
    return source.id


def activate(db: Session, source_id: int) -> None:
    """Switch all peers in one update without touching the other category."""
    source = db.get(models.Source, source_id)
    if source is None:
        raise LookupError("找不到这个来源")
    checked_directory(source.root_path)
    db.execute(
        update(models.Source).where(models.Source.kind == source.kind).values(enabled=models.Source.id == source.id)
    )
    db.commit()


def selected_root(db: Session, kind: str, default: Path) -> Path:
    """Prefer the configured root in legacy libraries with several active peers."""
    roots = select(models.Source.root_path).where(models.Source.kind == kind, models.Source.enabled.is_(True))
    selected = db.scalar(roots.order_by((models.Source.root_path == str(default)).desc(), models.Source.id))
    if selected:
        return Path(selected)
    if db.scalar(select(models.Source.id).where(models.Source.root_path == str(default))) is not None:
        raise ValueError("当前没有启用的来源目录")
    return default
