"""Shared paths and local data preparation for the MGTAB experiments."""

from pathlib import Path
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data/processed"
PHASE2 = ROOT / "phase2_graph_analysis"
PHASE4 = ROOT / "phase4_outputs"
FILES = (
    "nodes.csv",
    "edges.csv",
    "features.npy",
    "splits.npz",
    "train_labels.csv",
    "val_labels.csv",
)


def graph_features_path():
    """Use a freshly computed Phase 2 export when available."""
    generated = PHASE2 / "outputs/graph_features.csv"
    return generated if generated.is_file() else PHASE2 / "graph_features.csv"


def processed_dir():
    """Prefer Phase 1 output. Never mix a partial export with the bundled files."""
    if any((PROCESSED / name).exists() for name in FILES):
        missing = [name for name in FILES if not (PROCESSED / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Incomplete Phase 1 export: {missing}")
        return PROCESSED
    folder = ROOT / ".cache/processed"
    with ZipFile(ROOT / "MGTAB_Processed.zip") as archive:
        for name in FILES:
            archive.extract(name, folder)
    return folder


def test_answers(ids, path=ROOT / "data/evaluation/test_labels.csv"):
    """Read private answers only on explicit request, in prediction order."""
    table = pd.read_csv(path).set_index("Id")
    if not table.index.is_unique or set(table.index) != set(ids):
        raise ValueError("Expected exactly one label for every test account")
    if not table.Label.isin([0, 1]).all():
        raise ValueError("Test labels must be binary")
    return table.loc[ids, "Label"].to_numpy(dtype=int)


if __name__ == "__main__":
    print(processed_dir())
