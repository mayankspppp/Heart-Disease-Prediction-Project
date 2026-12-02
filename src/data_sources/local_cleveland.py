"""Reader for the project-provided Cleveland-format CSV."""

from pathlib import Path
import pandas as pd

from ..config import DATA_PATH


def load(path: str | Path = DATA_PATH) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["source"] = "existing_cleveland"
    frame["site"] = "Cleveland (project-provided CSV)"
    frame["source_target_encoding"] = (
        "project labels: 1=UCI absence, 0=UCI disease present; harmonized in memory"
    )
    return frame
