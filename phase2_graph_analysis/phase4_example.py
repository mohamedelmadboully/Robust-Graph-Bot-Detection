"""Create local Phase 4 graph variants and matching Phase 6 inputs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phase2_graph_analysis import graph_analysis as ga
from project_data import PHASE4, graph_features_path, processed_dir


def perturb(nodes, edges, frac, rng):
    """Remove frac*m random edges and add the same number of random new edges."""
    m = len(edges)
    k = int(frac * m)
    if not 0 < frac < 1 or k < 1 or k > len(nodes) * (len(nodes) - 1) - m:
        raise ValueError("Graph cannot support this many distinct edge replacements")
    edges = edges.reset_index(drop=True)
    drop = rng.choice(m, k, replace=False)
    kept = edges.drop(index=drop).copy()
    kept["change"] = "kept"
    existing = set(zip(edges.Source, edges.Target))
    ids = nodes.Id.values
    new = []
    while len(new) < k:
        a, b = rng.choice(ids, 2, replace=False)
        if (a, b) not in existing:
            existing.add((a, b))
            new.append((a, b, "Directed", 1.0, "added"))
    added = pd.DataFrame(new, columns=["Source", "Target", "Type", "Weight", "change"])
    removed = edges.loc[drop].copy()
    removed["change"] = "removed"
    return pd.concat([kept, added], ignore_index=True), removed, len(added), len(drop)


def main():
    folder = processed_dir()
    nodes, edges = ga.load_nodes_edges(folder)
    labels = ga.load_known_labels(folder)
    original = pd.read_csv(graph_features_path())
    PHASE4.mkdir(parents=True, exist_ok=True)
    viz_ids = ga.pick_viz_nodes(original)
    _, undirected = ga.build_graphs(nodes, edges)
    layout = ga.compute_layout(undirected, viz_ids, PHASE4 / "layout_positions.csv")
    ga.export_gephi(nodes, edges, original, PHASE4, "original", viz_ids, layout, labels)

    for percent in (1, 5, 10):
        tag = f"{percent}pct"
        rng = np.random.default_rng(ga.SEED)
        active, removed, added_count, removed_count = perturb(nodes, edges, percent / 100, rng)
        features, _ = ga.compute_graph_features(nodes, active)
        active.to_csv(PHASE4 / f"edges_{tag}.csv", index=False)
        features.to_csv(PHASE4 / f"graph_features_{tag}.csv", index=False)
        removed.to_csv(PHASE4 / f"removed_{tag}.csv", index=False)
        ga.export_gephi(
            nodes,
            active,
            features,
            PHASE4,
            tag,
            viz_ids,
            layout,
            known_labels=labels,
            extra_edge_cols=["change"],
        )
        print(f"{tag}: added {added_count}, removed {removed_count}")


if __name__ == "__main__":
    main()
