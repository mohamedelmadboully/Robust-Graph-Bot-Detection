"""How Sama (Phase 4) re-uses Phase 2 code on a perturbed edge list. No labels involved in features."""
import numpy as np, pandas as pd
import graph_analysis as ga

nodes, edges = ga.load_nodes_edges()
rng = np.random.default_rng(42)

def perturb(edges, frac, rng):
    """Remove frac*m random edges and add the same number of random new edges."""
    m = len(edges); k = int(frac * m)
    drop = rng.choice(m, k, replace=False)
    kept = edges.drop(index=drop).copy(); kept["change"] = "kept"
    existing = set(zip(edges.Source, edges.Target)); ids = nodes.Id.values; new = []
    while len(new) < k:
        a, b = rng.choice(ids, 2, replace=False)
        if (a, b) not in existing:
            existing.add((a, b)); new.append((a, b, "Directed", 1.0, "added"))
    added = pd.DataFrame(new, columns=["Source", "Target", "Type", "Weight", "change"])
    removed = edges.loc[drop].copy(); removed["change"] = "removed"
    return pd.concat([kept, added], ignore_index=True), removed, len(added), len(drop)

edges_p, removed, n_add, n_del = perturb(edges, 0.05, rng)
feats_p, info_p = ga.compute_graph_features(nodes, edges_p[["Source", "Target", "Type", "Weight"]])
feats_p.to_csv("outputs/graph_features_perturbed_5pct.csv", index=False)

# Same visual subset + same fixed layout as the original -> comparable Gephi pictures
viz_ids = pd.read_csv("outputs/viz_node_ids.csv")["Id"].tolist()
layout = ga.compute_layout(None, viz_ids, "outputs/layout_positions.csv")   # loads cached coords
# show removed edges too (in red) by appending them with change="removed"
edges_vis = pd.concat([edges_p, removed], ignore_index=True)
ga.export_gephi(nodes, edges_vis, feats_p, "outputs", "perturbed_5pct", viz_ids, layout,
                known_labels=ga.load_known_labels(), extra_edge_cols=["change"])
print(f"added={n_add}, removed={n_del}")
