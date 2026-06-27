from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import posixpath
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import uvicorn
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class ColumnConfig:
    image_id: str = "image_id"
    file_name: str = "file_name"
    image_width: str = "image_width"
    image_height: str = "image_height"
    mask_rle_counts: str = "mask_rle_counts"
    mask_rle_height: str = "mask_rle_height"
    mask_rle_width: str = "mask_rle_width"
    mask_score: str = "mask_score"
    bbox: str = "bbox"
    label: str = "label"
    species: str = "species"
    common_name: str = "common_name"
    category: str = "category"
    prompt_class: str = "prompt_class"

    def canonical_to_source(self) -> dict[str, str]:
        return {
            "image_id": self.image_id,
            "file_name": self.file_name,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "mask_rle_counts": self.mask_rle_counts,
            "mask_rle_height": self.mask_rle_height,
            "mask_rle_width": self.mask_rle_width,
            "mask_score": self.mask_score,
            "bbox": self.bbox,
            "label": self.label,
            "species": self.species,
            "common_name": self.common_name,
            "category": self.category,
            "prompt_class": self.prompt_class,
        }


class DecisionRequest(BaseModel):
    key: str
    decision: str
    image_index: int
    mask_index: int


class SaveRequest(BaseModel):
    image_index: int
    mask_index: int


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_relpath(path: str | None) -> str:
    if not path:
        return ""
    return posixpath.normpath(path.replace("\\", "/")).lstrip("/")


def jsonable(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "as_py"):
        return jsonable(value.as_py())
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    return str(value)


def mask_key(record: dict[str, Any]) -> str:
    payload = {
        "image_id": record.get("image_id"),
        "file_name": record.get("file_name"),
        "mask_rle_counts": record.get("mask_rle_counts"),
        "bbox": record.get("bbox"),
        "mask_score": record.get("mask_score"),
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()


def decode_coco_counts(counts: str | list[int]) -> list[int]:
    if isinstance(counts, list):
        return [int(item) for item in counts]

    values: list[int] = []
    p = 0
    counts = counts or ""
    while p < len(counts):
        x = 0
        k = 0
        more = True
        while more:
            c = ord(counts[p]) - 48
            p += 1
            x |= (c & 0x1F) << (5 * k)
            more = (c & 0x20) != 0
            if not more and (c & 0x10):
                x |= -1 << (5 * (k + 1))
            k += 1
        if len(values) > 2:
            x += values[-2]
        values.append(int(x))
    return values


def rle_to_overlay_png(counts: str | list[int], height: int, width: int) -> bytes:
    decoded = decode_coco_counts(counts)
    alpha = bytearray(width * height)
    flat_index = 0
    foreground = False

    for run_length in decoded:
        run_length = max(0, int(run_length))
        if foreground:
            end = min(flat_index + run_length, width * height)
            for encoded_index in range(flat_index, end):
                y = encoded_index % height
                x = encoded_index // height
                if x < width:
                    alpha[y * width + x] = 150
        flat_index += run_length
        foreground = not foreground

    mask = Image.frombytes("L", (width, height), bytes(alpha))
    overlay = Image.new("RGBA", (width, height), (255, 58, 48, 0))
    overlay.putalpha(mask)
    output = io.BytesIO()
    overlay.save(output, format="PNG")
    return output.getvalue()


class ImageResolver:
    def __init__(self, image_root: Path):
        self.image_root = image_root.resolve()
        self._indexed = False
        self._rel_to_path: dict[str, Path] = {}
        self._basename_to_paths: dict[str, list[Path]] = {}
        self._cache: dict[str, tuple[str, Path | None, str | None]] = {}

    def resolve(self, file_name: str | None) -> tuple[str, Path | None, str | None]:
        rel_name = normalize_relpath(file_name)
        if not rel_name:
            return ("missing", None, "No file_name is present for this image.")
        if rel_name in self._cache:
            return self._cache[rel_name]

        exact = (self.image_root / rel_name).resolve()
        if self._is_safe(exact) and exact.is_file():
            result = ("exact", exact, None)
            self._cache[rel_name] = result
            return result

        images_exact = (self.image_root / "images" / rel_name).resolve()
        if self._is_safe(images_exact) and images_exact.is_file():
            result = ("exact", images_exact, None)
            self._cache[rel_name] = result
            return result

        self._build_index()
        lowered = rel_name.lower()

        suffix_matches = [
            path for rel, path in self._rel_to_path.items() if rel == lowered or rel.endswith("/" + lowered)
        ]
        if len(suffix_matches) == 1:
            result = ("suffix", suffix_matches[0], None)
            self._cache[rel_name] = result
            return result
        if len(suffix_matches) > 1:
            result = (
                "ambiguous",
                None,
                f"{len(suffix_matches)} files end with {rel_name}; choose a more specific image root.",
            )
            self._cache[rel_name] = result
            return result

        basename = posixpath.basename(lowered)
        basename_matches = self._basename_to_paths.get(basename, [])
        if len(basename_matches) == 1:
            result = ("basename", basename_matches[0], None)
            self._cache[rel_name] = result
            return result
        if len(basename_matches) > 1:
            result = (
                "ambiguous",
                None,
                f"{len(basename_matches)} files are named {basename}; preserve folders or choose a more specific root.",
            )
            self._cache[rel_name] = result
            return result

        result = ("missing", None, f"No image found for {rel_name} under {self.image_root}.")
        self._cache[rel_name] = result
        return result

    def _build_index(self) -> None:
        if self._indexed or not self.image_root.exists():
            self._indexed = True
            return
        for root, _, files in os.walk(self.image_root):
            root_path = Path(root)
            for name in files:
                path = root_path / name
                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                rel = normalize_relpath(str(path.relative_to(self.image_root))).lower()
                self._rel_to_path[rel] = path
                self._basename_to_paths.setdefault(path.name.lower(), []).append(path)
        self._indexed = True

    def _is_safe(self, path: Path) -> bool:
        try:
            path.relative_to(self.image_root)
            return True
        except ValueError:
            return False


class MaskDataset:
    def __init__(
        self,
        parquet_path: Path,
        image_root: Path,
        decisions_path: Path,
        exports_dir: Path,
        columns: ColumnConfig | None = None,
        mode: str = "review",
        read_only: bool = False,
        comparison_parquet_path: Path | None = None,
    ):
        self.parquet_path = parquet_path.resolve()
        self.image_root = image_root.resolve()
        self.decisions_path = decisions_path
        self.exports_dir = exports_dir
        self.export_path = self.exports_dir / "updated_masks.parquet"
        self.bundle_path = self.exports_dir / "review_outputs.zip"
        self.parquet = pq.ParquetFile(self.parquet_path)
        self.columns = columns or ColumnConfig()
        self.mode = mode
        self.read_only = read_only
        self.comparison_parquet_path = comparison_parquet_path.resolve() if comparison_parquet_path else None
        self.diff_counts: dict[str, int] | None = None
        self.records: list[dict[str, Any]] = []
        self.images: list[dict[str, Any]] = []
        self.records_by_key: dict[str, dict[str, Any]] = {}
        self.resolver = ImageResolver(self.image_root)
        self.decisions = self._load_decisions()
        self._build_index()

    def _build_index(self) -> None:
        self._set_records(self._read_records())

    def _read_records(self) -> list[dict[str, Any]]:
        available = set(self.parquet.schema_arrow.names)
        self._validate_required_columns(available)
        canonical_to_source = self.columns.canonical_to_source()
        source_to_canonical = {
            source: canonical for canonical, source in canonical_to_source.items() if source in available
        }
        columns = list(dict.fromkeys(source_to_canonical.keys()))
        row_offset = 0
        records: list[dict[str, Any]] = []

        for group_index in range(self.parquet.metadata.num_row_groups):
            table = self.parquet.read_row_group(group_index, columns=columns)
            rows = table.to_pylist()
            for local_index, row in enumerate(rows):
                record = {
                    canonical: jsonable(row.get(source))
                    for source, canonical in source_to_canonical.items()
                }
                record["row_index"] = row_offset + local_index
                record["file_name"] = normalize_relpath(record.get("file_name"))
                record["key"] = mask_key(record)
                records.append(record)
            row_offset += self.parquet.metadata.row_group(group_index).num_rows
        return records

    def _set_records(self, records: list[dict[str, Any]]) -> None:
        image_lookup: dict[tuple[Any, Any], int] = {}
        self.records = []
        self.images = []
        self.records_by_key = {}

        for record in records:
            record = dict(record)
            record["file_name"] = normalize_relpath(record.get("file_name"))
            record["key"] = record.get("key") or mask_key(record)
            image_group = (record.get("image_id"), record.get("file_name"))
            image_index = image_lookup.get(image_group)
            if image_index is None:
                image_index = len(self.images)
                image_lookup[image_group] = image_index
                self.images.append(
                    {
                        "image_index": image_index,
                        "image_id": record.get("image_id"),
                        "file_name": record.get("file_name"),
                        "image_width": record.get("image_width"),
                        "image_height": record.get("image_height"),
                        "mask_keys": [],
                    }
                )

            record["image_index"] = image_index
            record["mask_index"] = len(self.images[image_index]["mask_keys"])
            self.images[image_index]["mask_keys"].append(record["key"])
            self.records.append(record)
            self.records_by_key[record["key"]] = record

    def _validate_required_columns(self, available: set[str]) -> None:
        missing = []
        if self.columns.mask_rle_counts not in available:
            missing.append(f"mask RLE column '{self.columns.mask_rle_counts}'")
        has_mask_dimensions = self.columns.mask_rle_height in available and self.columns.mask_rle_width in available
        has_image_dimensions = self.columns.image_height in available and self.columns.image_width in available
        if not has_mask_dimensions and not has_image_dimensions:
            missing.append(
                "either mask dimension columns "
                f"'{self.columns.mask_rle_height}'/'{self.columns.mask_rle_width}' "
                "or image dimension columns "
                f"'{self.columns.image_height}'/'{self.columns.image_width}'"
            )
        if missing:
            raise ValueError("Missing required parquet columns: " + "; ".join(missing))

    def _load_decisions(self) -> dict[str, Any]:
        if self.read_only:
            return {
                "source_parquet": str(self.parquet_path),
                "updated_at": None,
                "cursor": {"image_index": 0, "mask_index": 0},
                "decisions": {},
            }
        if self.decisions_path.exists():
            with self.decisions_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            data.setdefault("source_parquet", str(self.parquet_path))
            data.setdefault("cursor", {"image_index": 0, "mask_index": 0})
            data.setdefault("decisions", {})
            return data
        return {
            "source_parquet": str(self.parquet_path),
            "updated_at": None,
            "cursor": {"image_index": 0, "mask_index": 0},
                "decisions": {},
        }

    def apply_diff(self, exported_dataset: "MaskDataset") -> None:
        original_by_key = {record["key"]: record for record in self.records}
        exported_by_key = {record["key"]: record for record in exported_dataset.records}
        kept_keys = original_by_key.keys() & exported_by_key.keys()
        removed_keys = original_by_key.keys() - exported_by_key.keys()
        added_keys = exported_by_key.keys() - original_by_key.keys()
        removed_records: list[dict[str, Any]] = []
        added_records: list[dict[str, Any]] = []
        kept_records: list[dict[str, Any]] = []

        for record in self.records:
            diff_record = dict(record)
            diff_record["diff_status"] = "kept" if record["key"] in kept_keys else "removed"
            diff_record["diff_source"] = "original"
            if diff_record["diff_status"] == "removed":
                removed_records.append(diff_record)
            else:
                kept_records.append(diff_record)

        for record in exported_dataset.records:
            if record["key"] not in added_keys:
                continue
            diff_record = dict(record)
            diff_record["diff_status"] = "added"
            diff_record["diff_source"] = "exported"
            added_records.append(diff_record)

        records = removed_records + added_records + kept_records

        self.mode = "diff"
        self.read_only = True
        self.comparison_parquet_path = exported_dataset.parquet_path
        self.diff_counts = {
            "kept": len(kept_keys),
            "removed": len(removed_keys),
            "added": len(added_keys),
        }
        self.decisions = {
            "source_parquet": str(self.parquet_path),
            "updated_at": None,
            "cursor": {"image_index": 0, "mask_index": 0},
            "decisions": {},
        }
        self._set_records(records)

    def state(self) -> dict[str, Any]:
        accepted = sum(1 for item in self.decisions["decisions"].values() if item.get("decision") == "accepted")
        deleted = sum(1 for item in self.decisions["decisions"].values() if item.get("decision") == "deleted")
        return {
            "mode": self.mode,
            "read_only": self.read_only,
            "source_parquet": str(self.parquet_path),
            "comparison_parquet": str(self.comparison_parquet_path) if self.comparison_parquet_path else None,
            "image_root": str(self.image_root),
            "decisions_path": str(self.decisions_path),
            "export_path": str(self.export_path),
            "bundle_path": str(self.bundle_path),
            "columns": self.columns.canonical_to_source(),
            "rows": len(self.records),
            "images": len(self.images),
            "row_groups": self.parquet.metadata.num_row_groups,
            "cursor": self.decisions.get("cursor", {"image_index": 0, "mask_index": 0}),
            "decision_counts": {
                "accepted": accepted,
                "deleted": deleted,
                "undecided": max(0, len(self.records) - accepted - deleted),
            },
            "diff_counts": self.diff_counts,
        }

    def mask_payload(self, image_index: int, mask_index: int) -> dict[str, Any]:
        if image_index < 0 or image_index >= len(self.images):
            raise HTTPException(status_code=404, detail="Image index is out of range.")
        image = self.images[image_index]
        if mask_index < 0 or mask_index >= len(image["mask_keys"]):
            raise HTTPException(status_code=404, detail="Mask index is out of range for this image.")

        key = image["mask_keys"][mask_index]
        record = self.records_by_key[key]
        status, path, message = self.resolver.resolve(image.get("file_name"))
        decision = self.decisions["decisions"].get(key)
        return {
            "image": {
                "image_index": image_index,
                "image_count": len(self.images),
                "image_id": image.get("image_id"),
                "file_name": image.get("file_name"),
                "image_width": image.get("image_width"),
                "image_height": image.get("image_height"),
                "mask_count": len(image["mask_keys"]),
                "image_url": f"/api/image-file/{image_index}" if path else None,
                "image_status": status,
                "image_message": message,
            },
            "mask": {
                "key": key,
                "mask_index": mask_index,
                "row_index": record.get("row_index"),
                "overlay_url": f"/api/mask-overlay/{key}.png",
                "mask_rle_height": record.get("mask_rle_height"),
                "mask_rle_width": record.get("mask_rle_width"),
                "mask_score": record.get("mask_score"),
                "bbox": record.get("bbox"),
                "label": record.get("label"),
                "species": record.get("species"),
                "common_name": record.get("common_name"),
                "category": record.get("category"),
                "prompt_class": record.get("prompt_class"),
                "diff_status": record.get("diff_status"),
                "diff_source": record.get("diff_source"),
                "decision": decision,
            },
        }

    def image_path(self, image_index: int) -> Path:
        if image_index < 0 or image_index >= len(self.images):
            raise HTTPException(status_code=404, detail="Image index is out of range.")
        status, path, message = self.resolver.resolve(self.images[image_index].get("file_name"))
        if path is None:
            raise HTTPException(status_code=404, detail=message or f"Image is {status}.")
        return path

    def overlay_png(self, key: str) -> bytes:
        record = self.records_by_key.get(key)
        if record is None:
            raise HTTPException(status_code=404, detail="Mask key was not found.")
        counts = record.get("mask_rle_counts")
        height = int(record.get("mask_rle_height") or record.get("image_height") or 0)
        width = int(record.get("mask_rle_width") or record.get("image_width") or 0)
        if not counts or height <= 0 or width <= 0:
            raise HTTPException(status_code=404, detail="Mask RLE or dimensions are missing.")
        return rle_to_overlay_png(counts, height, width)

    def set_decision(self, request: DecisionRequest) -> dict[str, Any]:
        if self.read_only:
            raise HTTPException(status_code=400, detail="This mode is read-only.")
        if request.decision not in {"accepted", "deleted"}:
            raise HTTPException(status_code=400, detail="Decision must be accepted or deleted.")
        record = self.records_by_key.get(request.key)
        if record is None:
            raise HTTPException(status_code=404, detail="Mask key was not found.")
        entry = {
            "decision": request.decision,
            "decided_at": utc_now(),
            "row_index": record.get("row_index"),
            "image_index": request.image_index,
            "mask_index": request.mask_index,
            "image_id": record.get("image_id"),
            "file_name": record.get("file_name"),
            "mask_score": record.get("mask_score"),
            "bbox": record.get("bbox"),
            "label": record.get("label"),
            "species": record.get("species"),
            "common_name": record.get("common_name"),
        }
        self.decisions["decisions"][request.key] = entry
        self.decisions["cursor"] = {"image_index": request.image_index, "mask_index": request.mask_index}
        return entry

    def save(self, image_index: int, mask_index: int) -> Path:
        if self.read_only:
            raise HTTPException(status_code=400, detail="This mode is read-only.")
        self.decisions["source_parquet"] = str(self.parquet_path)
        self.decisions["updated_at"] = utc_now()
        self.decisions["cursor"] = {"image_index": image_index, "mask_index": mask_index}
        self.decisions_path.parent.mkdir(parents=True, exist_ok=True)
        with self.decisions_path.open("w", encoding="utf-8") as handle:
            json.dump(self.decisions, handle, indent=2, sort_keys=True)
            handle.write("\n")
        return self.decisions_path

    def cursor_values(self, request: SaveRequest | None = None) -> tuple[int, int]:
        if request is not None:
            return request.image_index, request.mask_index
        cursor = self.decisions.get("cursor", {"image_index": 0, "mask_index": 0})
        return int(cursor.get("image_index", 0)), int(cursor.get("mask_index", 0))

    def export_parquet(self, image_index: int | None = None, mask_index: int | None = None) -> Path:
        if self.read_only:
            raise HTTPException(status_code=400, detail="This mode is read-only.")
        if image_index is not None and mask_index is not None:
            self.save(image_index, mask_index)
        deleted_rows = {
            int(entry["row_index"])
            for entry in self.decisions["decisions"].values()
            if entry.get("decision") == "deleted" and entry.get("row_index") is not None
        }
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        writer: pq.ParquetWriter | None = None
        row_offset = 0
        try:
            for group_index in range(self.parquet.metadata.num_row_groups):
                table = self.parquet.read_row_group(group_index)
                row_count = table.num_rows
                keep = [row_offset + index not in deleted_rows for index in range(row_count)]
                if not all(keep):
                    table = table.filter(pa.array(keep))
                if writer is None:
                    writer = pq.ParquetWriter(self.export_path, table.schema)
                if table.num_rows:
                    writer.write_table(table)
                row_offset += row_count
            if writer is None:
                empty = self.parquet.read_row_group(0).slice(0, 0)
                writer = pq.ParquetWriter(self.export_path, empty.schema)
        finally:
            if writer is not None:
                writer.close()
        return self.export_path

    def export_bundle(self, image_index: int, mask_index: int) -> tuple[Path, Path, Path]:
        parquet_path = self.export_parquet(image_index, mask_index)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(self.bundle_path, "w", compression=zipfile.ZIP_STORED) as bundle:
            bundle.write(self.decisions_path, arcname=self.decisions_path.name)
            bundle.write(parquet_path, arcname=parquet_path.name)
        return self.decisions_path, parquet_path, self.bundle_path


def create_app(dataset: MaskDataset) -> FastAPI:
    app = FastAPI(title="ConCor Wildlife Verification Interface")
    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @app.get("/api/state")
    def state() -> dict[str, Any]:
        return dataset.state()

    @app.get("/api/mask")
    def mask(image_index: int = 0, mask_index: int = 0) -> dict[str, Any]:
        return dataset.mask_payload(image_index, mask_index)

    @app.get("/api/image-file/{image_index}")
    def image_file(image_index: int) -> FileResponse:
        return FileResponse(dataset.image_path(image_index))

    @app.get("/api/mask-overlay/{key}.png")
    def mask_overlay(key: str) -> StreamingResponse:
        return StreamingResponse(io.BytesIO(dataset.overlay_png(key)), media_type="image/png")

    @app.post("/api/decision")
    def decision(request: DecisionRequest) -> dict[str, Any]:
        return dataset.set_decision(request)

    @app.post("/api/save")
    def save(request: SaveRequest) -> dict[str, Any]:
        path = dataset.save(request.image_index, request.mask_index)
        return {"saved": True, "path": str(path), "state": dataset.state()}

    @app.get("/api/download/json")
    def download_json() -> FileResponse:
        if dataset.read_only:
            raise HTTPException(status_code=400, detail="This mode does not have decisions JSON to download.")
        image_index, mask_index = dataset.cursor_values()
        path = dataset.save(image_index, mask_index)
        return FileResponse(path, filename=path.name, media_type="application/json")

    @app.post("/api/export")
    def export(request: SaveRequest | None = Body(default=None)) -> dict[str, Any]:
        image_index, mask_index = dataset.cursor_values(request)
        decisions_path, parquet_path, bundle_path = dataset.export_bundle(image_index, mask_index)
        return {
            "exported": True,
            "decisions_path": str(decisions_path),
            "parquet_path": str(parquet_path),
            "bundle_path": str(bundle_path),
            "download_url": "/api/download/bundle",
            "state": dataset.state(),
        }

    @app.get("/api/download/parquet")
    def download_parquet() -> FileResponse:
        image_index, mask_index = dataset.cursor_values()
        _, _, path = dataset.export_bundle(image_index, mask_index)
        return FileResponse(path, filename=path.name, media_type="application/zip")

    @app.get("/api/download/bundle")
    def download_bundle() -> FileResponse:
        if dataset.read_only:
            raise HTTPException(status_code=400, detail="This mode does not export review outputs.")
        if not dataset.bundle_path.exists():
            image_index, mask_index = dataset.cursor_values()
            dataset.export_bundle(image_index, mask_index)
        return FileResponse(dataset.bundle_path, filename=dataset.bundle_path.name, media_type="application/zip")

    @app.exception_handler(HTTPException)
    def http_exception_handler(_, exc: HTTPException) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Review wildlife masks from a parquet file.")
    parser.add_argument("--parquet", default=None, help="Editable review parquet path. Defaults to masks.parquet.")
    parser.add_argument("--original-parquet", default=None, help="Original parquet for read-only viewer or diff mode.")
    parser.add_argument("--exported-parquet", default=None, help="Exported parquet for read-only viewer or diff mode.")
    parser.add_argument("--image-root", default="data/images", help="Root folder containing unpacked images.")
    parser.add_argument("--decisions", default="edits/decisions.json", help="Path to the decisions JSON file.")
    parser.add_argument("--exports-dir", default="exports", help="Folder for exported parquet files.")
    parser.add_argument("--file-name-column", default="file_name", help="Column containing image paths.")
    parser.add_argument("--image-id-column", default="image_id", help="Column identifying image groups.")
    parser.add_argument("--mask-rle-column", default="mask_rle_counts", help="Column containing COCO-style RLE masks.")
    parser.add_argument("--mask-height-column", default="mask_rle_height", help="Column containing mask RLE height.")
    parser.add_argument("--mask-width-column", default="mask_rle_width", help="Column containing mask RLE width.")
    parser.add_argument("--image-height-column", default="image_height", help="Fallback image height column.")
    parser.add_argument("--image-width-column", default="image_width", help="Fallback image width column.")
    parser.add_argument("--mask-score-column", default="mask_score", help="Optional mask score column.")
    parser.add_argument("--bbox-column", default="bbox", help="Optional bbox column.")
    parser.add_argument("--label-column", default="label", help="Optional display label column.")
    parser.add_argument("--species-column", default="species", help="Optional species column.")
    parser.add_argument("--common-name-column", default="common_name", help="Optional common name column.")
    parser.add_argument("--host", default="127.0.0.1", help="Host for the local web server.")
    parser.add_argument("--port", type=int, default=8000, help="Port for the local web server.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    columns = ColumnConfig(
        image_id=args.image_id_column,
        file_name=args.file_name_column,
        image_width=args.image_width_column,
        image_height=args.image_height_column,
        mask_rle_counts=args.mask_rle_column,
        mask_rle_height=args.mask_height_column,
        mask_rle_width=args.mask_width_column,
        mask_score=args.mask_score_column,
        bbox=args.bbox_column,
        label=args.label_column,
        species=args.species_column,
        common_name=args.common_name_column,
    )

    if args.original_parquet and args.exported_parquet:
        exported_dataset = MaskDataset(
            parquet_path=Path(args.exported_parquet),
            image_root=Path(args.image_root),
            decisions_path=Path(args.decisions),
            exports_dir=Path(args.exports_dir),
            columns=columns,
            mode="viewer",
            read_only=True,
        )
        dataset = MaskDataset(
            parquet_path=Path(args.original_parquet),
            image_root=Path(args.image_root),
            decisions_path=Path(args.decisions),
            exports_dir=Path(args.exports_dir),
            columns=columns,
            mode="diff",
            read_only=True,
            comparison_parquet_path=Path(args.exported_parquet),
        )
        dataset.apply_diff(exported_dataset)
    elif args.original_parquet or args.exported_parquet:
        dataset = MaskDataset(
            parquet_path=Path(args.original_parquet or args.exported_parquet),
            image_root=Path(args.image_root),
            decisions_path=Path(args.decisions),
            exports_dir=Path(args.exports_dir),
            columns=columns,
            mode="viewer",
            read_only=True,
        )
    else:
        dataset = MaskDataset(
            parquet_path=Path(args.parquet or "masks.parquet"),
            image_root=Path(args.image_root),
            decisions_path=Path(args.decisions),
            exports_dir=Path(args.exports_dir),
            columns=columns,
            mode="review",
            read_only=False,
        )
    app = create_app(dataset)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
