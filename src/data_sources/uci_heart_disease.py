"""Reader for the four processed UCI Heart Disease site files."""

import pandas as pd

from ..data_ingestion import (
    RAW_ROOT, SOURCE_ARCHIVES, UCI_COLUMNS, _preserve_member, ensure_source_archives,
)


def load_site(site: str) -> pd.DataFrame:
    if site not in SOURCE_ARCHIVES["uci_heart_disease"]["members"]:
        raise ValueError(f"Unknown UCI Heart Disease site: {site}")
    archive = ensure_source_archives()["uci_heart_disease"]
    member = SOURCE_ARCHIVES["uci_heart_disease"]["members"][site]
    original = _preserve_member(
        archive, member, RAW_ROOT / "uci_heart_disease" / "original_files" / member
    )
    frame = pd.read_csv(
        original, header=None, names=UCI_COLUMNS, na_values=["?", "NaN"],
        skipinitialspace=True,
    )
    frame["source"] = "uci_heart_disease"
    frame["site"] = site
    frame["source_target_encoding"] = "original num: 0=absence, 1-4=presence"
    return frame
