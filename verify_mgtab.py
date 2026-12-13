"""Recreate private answers from the official MGTAB archive after checking account alignment."""

import hashlib
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from project_data import processed_dir


def verify(archive):
    folder = processed_dir()
    print("SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    with zipfile.ZipFile(archive) as z:

        def tensor(key):
            return torch.load(
                io.BytesIO(z.read("MGTAB/" + key + ".pt")), map_location="cpu", weights_only=True
            ).numpy()

        y = tensor("labels_bot").reshape(-1)
        assert np.array_equal(tensor("features"), np.load(folder / "features.npy"))
        e = tensor("edge_index")[:, tensor("edge_type").reshape(-1) == 0].T
        assert np.array_equal(e, pd.read_csv(folder / "edges.csv")[["Source", "Target"]].values)
        assert set(np.unique(y)) == {0, 1}
        ids = np.arange(len(y))
        train, other = train_test_split(ids, test_size=0.4, stratify=y, random_state=42)
        val, test = train_test_split(other, test_size=0.75, stratify=y[other], random_state=42)
        split = np.load(folder / "splits.npz")
        for k, a in [("train", train), ("val", val), ("test", test)]:
            assert np.array_equal(a, split[k + "_ids"])
            if k != "test":
                assert np.array_equal(
                    y[a],
                    pd.read_csv(folder / (k + "_labels.csv"))
                    .set_index("Id")
                    .loc[a, "Label"]
                    .values,
                )
            print(k, len(a), np.bincount(y[a].astype(int)))
        target = Path("data/evaluation/test_labels.csv")
        target.parent.mkdir(exist_ok=True, parents=True)
        result = pd.DataFrame({"Id": test, "Label": y[test].astype(int)})
        if target.exists():
            assert result.equals(pd.read_csv(target))
        else:
            result.to_csv(target, index=False)
        print("Matched tensors, edges, split IDs and training/validation labels.")


if __name__ == "__main__":
    verify(Path(sys.argv[1] if len(sys.argv) > 1 else "MGTAB.zip"))
