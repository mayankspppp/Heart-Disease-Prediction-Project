"""Reader for the UCI Statlog Heart dataset."""

import pandas as pd

from ..data_ingestion import (
    RAW_ROOT, SOURCE_ARCHIVES, UCI_COLUMNS, _preserve_member, ensure_source_archives,
)


def load() -> pd.DataFrame:
    archive = ensure_source_archives()["uci_statlog_heart"]
    member = SOURCE_ARCHIVES["uci_statlog_heart"]["members"]["statlog"]
    original = _preserve_member(
        archive, member, RAW_ROOT / "uci_statlog_heart" / "original_files" / member
    )
    frame = pd.read_csv(original, sep=r"\s+", header=None, names=UCI_COLUMNS)
    frame["source"] = "uci_statlog_heart"
    frame["site"] = "Statlog"
    frame["source_target_encoding"] = "original target: 1=absence, 2=presence"
    return frame
