"""Reproducible, source-preserving ingestion for the public heart datasets."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import zipfile

import pandas as pd

from .config import DATA_PATH, PROJECT_ROOT

RAW_ROOT = PROJECT_ROOT / "data" / "raw"
SOURCE_METADATA_PATH = PROJECT_ROOT / "data" / "source_metadata.json"
UCI_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
    "exang", "oldpeak", "slope", "ca", "thal", "target",
]

SOURCE_ARCHIVES = {
    "uci_heart_disease": {
        "url": "https://archive.ics.uci.edu/static/public/45/heart+disease.zip",
        "archive": RAW_ROOT / "uci_heart_disease" / "heart_disease.zip",
        "members": {
            "cleveland": "processed.cleveland.data",
            "hungarian": "processed.hungarian.data",
            "switzerland": "processed.switzerland.data",
            "long_beach_va": "processed.va.data",
        },
        "repository_url": "https://archive.ics.uci.edu/dataset/45/heart+disease",
        "doi": "10.24432/C52P4X",
    },
    "uci_statlog_heart": {
        "url": "https://archive.ics.uci.edu/static/public/145/statlog+heart.zip",
        "archive": RAW_ROOT / "uci_statlog_heart" / "statlog_heart.zip",
        "members": {"statlog": "heart.dat"},
        "repository_url": "https://archive.ics.uci.edu/dataset/145/statlog+heart",
        "doi": "10.24432/C57303",
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _update_source_metadata(source_name: str, archive_path: Path) -> None:
    metadata = json.loads(SOURCE_METADATA_PATH.read_text()) if SOURCE_METADATA_PATH.exists() else {}
    source = SOURCE_ARCHIVES[source_name]
    metadata[source_name] = {
        "repository_url": source["repository_url"],
        "download_url": source["url"],
        "doi": source["doi"],
        "archive_path": archive_path.relative_to(PROJECT_ROOT).as_posix(),
        "sha256": _sha256(archive_path),
        "downloaded_at_utc": datetime.fromtimestamp(
            archive_path.stat().st_mtime, timezone.utc
        ).isoformat(),
        "license": (
            "The UCI dataset API metadata inspected for this project did not specify "
            "a dataset-specific license. Consult the UCI repository and original "
            "dataset documentation before redistribution."
        ),
    }
    SOURCE_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def ensure_source_archives() -> dict[str, Path]:
    """Download missing official archives and preserve their bytes unchanged."""
    archives = {}
    for source_name, source in SOURCE_ARCHIVES.items():
        archive_path = source["archive"]
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        if not archive_path.exists():
            with urlopen(source["url"], timeout=45) as response:
                payload = response.read()
            if not payload.startswith(b"PK"):
                raise ValueError(f"UCI returned a non-ZIP response for {source_name}")
            archive_path.write_bytes(payload)
        _update_source_metadata(source_name, archive_path)
        archives[source_name] = archive_path
    return archives


def _preserve_member(archive: Path, member: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        with zipfile.ZipFile(archive) as source:
            data = source.read(member)
        destination.write_bytes(data)
    return destination


def ingest_local_cleveland(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Read the project-provided Cleveland-format CSV without altering it."""
    from .data_sources.local_cleveland import load
    return load(path)


def ingest_uci_heart_disease(site: str) -> pd.DataFrame:
    """Ingest one of the four original, processed UCI Heart Disease site files."""
    from .data_sources.uci_heart_disease import load_site
    return load_site(site)


def ingest_statlog_heart() -> pd.DataFrame:
    """Ingest the UCI Statlog dataset while preserving its original heart.dat."""
    from .data_sources.uci_statlog_heart import load
    return load()


def ingest_all() -> dict[str, pd.DataFrame]:
    """Load project Cleveland, all UCI sites, and Statlog."""
    result = {"existing_cleveland": ingest_local_cleveland()}
    result.update({
        site: ingest_uci_heart_disease(site)
        for site in SOURCE_ARCHIVES["uci_heart_disease"]["members"]
    })
    result["statlog"] = ingest_statlog_heart()
    return result
