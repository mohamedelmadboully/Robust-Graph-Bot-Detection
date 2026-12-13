import json
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DATA_DIR = None
OUT_DIR = Path(__file__).resolve().parent / "outputs"

NODE_ID_COL = "Id"
SRC_COL, DST_COL = "Source", "Target"
WEIGHT_COL = "Weight"
LABEL_COL = "Label"

PAGERANK_ON_DIRECTED = True
SEED = 42
BETWEENNESS_K = 500
LOUVAIN_RESOLUTION = 1.0
VIZ_TOP_HUBS = 400
VIZ_RANDOM_N = 2000
LAYOUT_ITERATIONS = 60

MODEL_FEATURE_COLS = [
    "in_degree", "out_degree", "total_degree", "undirected_degree",
    "reciprocal_degree", "pagerank", "betweenness", "closeness",
    "clustering", "avg_neighbor_degree", "component_size",
    "community_size", "is_isolated",
]


def load_nodes_edges(data_dir=DATA_DIR):
    if data_dir is None:
        from project_data import processed_dir
        data_dir = processed_dir()
    nodes = pd.read_csv(os.path.join(data_dir, "nodes.csv"))
    edges = pd.read_csv(os.path.join(data_dir, "edges.csv"))
    return clean_edges(nodes, edges)


def clean_edges(nodes_df, edges_df):
    ids = set(nodes_df[NODE_ID_COL])
    e = edges_df[edges_df[SRC_COL].isin(ids) & edges_df[DST_COL].isin(ids)]
    e = e[e[SRC_COL] != e[DST_COL]].drop_duplicates([SRC_COL, DST_COL]).reset_index(drop=True)
    return nodes_df, e


def build_graphs(nodes_df, edges_df):
    D = nx.DiGraph()
    D.add_nodes_from(nodes_df[NODE_ID_COL].tolist())
    if WEIGHT_COL and WEIGHT_COL in edges_df.columns:
        D.add_weighted_edges_from(zip(edges_df[SRC_COL], edges_df[DST_COL], edges_df[WEIGHT_COL]))
    else:
        D.add_edges_from(zip(edges_df[SRC_COL], edges_df[DST_COL]))
    return D, D.to_undirected(reciprocal=False)


def closeness_fast(U, node_order, chunk=400):
    n = len(node_order)
    idx = {v: i for i, v in enumerate(node_order)}
    rows, cols = [], []
    for a, b in U.edges():
        rows += [idx[a], idx[b]]
        cols += [idx[b], idx[a]]
    A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    out = np.zeros(n)
    for s in range(0, n, chunk):
        ind = np.arange(s, min(s + chunk, n))
        d = dijkstra(A, directed=False, unweighted=True, indices=ind)
        reach = np.isfinite(d)
        r = reach.sum(axis=1)
        tot = np.where(reach, d, 0).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[ind] = np.where(tot > 0, ((r - 1) / (n - 1)) * ((r - 1) / tot), 0.0)
    return pd.Series(out, index=node_order)


def detect_communities(U, seed=SEED, resolution=LOUVAIN_RESOLUTION):
    if not U.number_of_edges():
        return [{node} for node in U], 0.0
    comms = sorted(nx.community.louvain_communities(U, seed=seed, resolution=resolution), key=len, reverse=True)
    return comms, nx.community.modularity(U, comms, resolution=resolution)


def compute_graph_features(nodes_df, edges_df, seed=SEED, betweenness_k=BETWEENNESS_K, verbose=True):
    t0 = time.time()
    log = (lambda m: print(f"  [{time.time() - t0:6.1f}s] {m}")) if verbose else (lambda m: None)

    nodes_df, edges_df = clean_edges(nodes_df, edges_df)
    node_order = nodes_df[NODE_ID_COL].tolist()
    D, U = build_graphs(nodes_df, edges_df)
    log(f"graph built: N={D.number_of_nodes()}, directed={D.number_of_edges()}, undirected={U.number_of_edges()}")

    f = pd.DataFrame(index=node_order)
    f["in_degree"] = pd.Series(dict(D.in_degree()))
    f["out_degree"] = pd.Series(dict(D.out_degree()))
    f["total_degree"] = f["in_degree"] + f["out_degree"]
    f["undirected_degree"] = pd.Series(dict(U.degree()))
    f["reciprocal_degree"] = f["in_degree"] + f["out_degree"] - f["undirected_degree"]

    pr_graph = D if PAGERANK_ON_DIRECTED else U
    f["pagerank"] = pd.Series(nx.pagerank(pr_graph, alpha=0.85, weight=WEIGHT_COL or None))

    if betweenness_k is not None and betweenness_k >= len(U):
        betweenness_k = None
    f["betweenness"] = pd.Series(nx.betweenness_centrality(U, k=betweenness_k, normalized=True, seed=seed))
    f["closeness"] = closeness_fast(U, node_order)
    f["clustering"] = pd.Series(nx.clustering(U))
    f["avg_neighbor_degree"] = pd.Series(nx.average_neighbor_degree(U)).fillna(0.0)

    wcc = sorted(nx.connected_components(U), key=len, reverse=True)
    f["component_size"] = pd.Series({v: len(c) for c in wcc for v in c})
    f["is_isolated"] = (f["undirected_degree"] == 0).astype(int)

    comms, modularity = detect_communities(U, seed=seed)
    f["community_id"] = pd.Series({v: i for i, c in enumerate(comms) for v in c})
    f["community_size"] = pd.Series({v: len(c) for c in comms for v in c})
    log(f"done: {len(comms)} communities, modularity={modularity:.4f}")

    f = f.reset_index().rename(columns={"index": NODE_ID_COL})
    f[NODE_ID_COL] = f[NODE_ID_COL].astype(int)
    return f, {"D": D, "U": U, "wcc": wcc, "communities": comms, "modularity": modularity}


def load_known_labels(data_dir=DATA_DIR):
    if data_dir is None:
        from project_data import processed_dir
        data_dir = processed_dir()
    tr = pd.read_csv(os.path.join(data_dir, "train_labels.csv")).assign(split="train")
    va = pd.read_csv(os.path.join(data_dir, "val_labels.csv")).assign(split="val")
    return pd.concat([tr, va], ignore_index=True)


def summarize_graph(nodes_df, edges_df, features_df, info, known_labels=None):
    D, U, wcc, comms = info["D"], info["U"], info["wcc"], info["communities"]
    n, m = D.number_of_nodes(), D.number_of_edges()
    giant = U.subgraph(wcc[0])
    scc = sorted(nx.strongly_connected_components(D), key=len, reverse=True)

    start = next(iter(wcc[0]))
    far = max(nx.single_source_shortest_path_length(giant, start).items(), key=lambda kv: kv[1])[0]
    diam = max(nx.single_source_shortest_path_length(giant, far).values())

    s = {
        "nodes": n,
        "directed_edges": m,
        "undirected_ties": U.number_of_edges(),
        "mutual_follow_pairs": int(features_df["reciprocal_degree"].sum() // 2),
        "reciprocity": round(nx.reciprocity(D), 4) if m else None,
        "density_directed": nx.density(D),
        "density_undirected": nx.density(U),
        "isolated_nodes": int(features_df["is_isolated"].sum()),
        "weakly_connected_components": len(wcc),
        "giant_wcc_size": len(wcc[0]),
        "giant_wcc_share": round(len(wcc[0]) / n, 4),
        "strongly_connected_components": len(scc),
        "giant_scc_size": len(scc[0]),
        "mean_in_degree": float(features_df["in_degree"].mean()),
        "max_in_degree": int(features_df["in_degree"].max()),
        "max_out_degree": int(features_df["out_degree"].max()),
        "median_total_degree": float(features_df["total_degree"].median()),
        "avg_clustering": float(features_df["clustering"].mean()),
        "transitivity": nx.transitivity(U),
        "degree_assortativity": nx.degree_assortativity_coefficient(U) if len({d for _, d in U.degree() if d}) > 1 else None,
        "giant_wcc_diameter_approx": diam,
        "num_communities": len(comms),
        "modularity": info["modularity"],
        "largest_community_sizes": [len(c) for c in comms[:10]],
        "singleton_communities": int(sum(len(c) == 1 for c in comms)),
        "betweenness_note": "approximate" if BETWEENNESS_K else "exact",
    }

    if known_labels is not None:
        lab = known_labels.set_index(NODE_ID_COL)[LABEL_COL]
        e = edges_df[edges_df[SRC_COL].isin(lab.index) & edges_df[DST_COL].isin(lab.index)]
        a, b = lab.loc[e[SRC_COL]].values, lab.loc[e[DST_COL]].values
        p = float(lab.mean())
        s.update({
            "labelled_nodes_used_for_description": int(len(lab)),
            "bot_share_in_labelled": round(p, 4),
            "edges_between_labelled_nodes": int(len(e)),
            "share_edges_bot_to_bot": round(float(((a == 1) & (b == 1)).mean()), 4),
            "share_edges_human_to_human": round(float(((a == 0) & (b == 0)).mean()), 4),
            "share_edges_mixed": round(float((a != b).mean()), 4),
            "expected_mixed_share_if_random": round(2 * p * (1 - p), 4),
        })

    rows = []
    for i, c in enumerate(comms[:30]):
        row = {
            "community_id": i,
            "size": len(c),
            "avg_total_degree": float(features_df.loc[features_df[NODE_ID_COL].isin(c), "total_degree"].mean()),
        }
        if known_labels is not None:
            l = lab.reindex(list(c)).dropna()
            row["labelled_nodes"] = int(len(l))
            row["bot_rate_among_labelled"] = round(float(l.mean()), 4) if len(l) else None
        rows.append(row)
    return s, pd.DataFrame(rows)


def write_summary(s, comm_df, out_dir):
    with open(os.path.join(out_dir, "graph_summary.json"), "w") as fh:
        json.dump(s, fh, indent=2, default=float)
    comm_df.to_csv(os.path.join(out_dir, "community_summary.csv"), index=False)
    lines = ["# Graph summary (MGTAB - Followers graph)\n", "| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {round(v, 6) if isinstance(v, float) else v} |" for k, v in s.items()]
    lines += ["", "## Top communities", "", comm_df.head(15).to_markdown(index=False)]
    with open(os.path.join(out_dir, "graph_summary.md"), "w") as fh:
        fh.write("\n".join(lines))


def plot_distributions(features_df, out_dir, tag="original"):
    _, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, col in zip(ax[:2], ["in_degree", "out_degree"]):
        vc = features_df[col].value_counts().sort_index()
        a.loglog(vc.index[vc.index > 0], vc.values[vc.index > 0], ".", alpha=0.7)
        a.set_title(f"{col} distribution (log-log)")
        a.set_xlabel(col)
        a.set_ylabel("#nodes")
    sizes = features_df.groupby("community_id")["community_size"].first().sort_values(ascending=False).values
    ax[2].bar(range(min(20, len(sizes))), sizes[:20])
    ax[2].set_title("Top-20 community sizes")
    ax[2].set_xlabel("community rank")
    ax[2].set_ylabel("#nodes")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"distributions_{tag}.png"), dpi=200)
    plt.close()


def pick_viz_nodes(features_df, top_hubs=VIZ_TOP_HUBS, n_random=VIZ_RANDOM_N, seed=SEED):
    hubs = features_df.nlargest(top_hubs, "total_degree")[NODE_ID_COL].tolist()
    rest = features_df[(~features_df[NODE_ID_COL].isin(hubs)) & (features_df["is_isolated"] == 0)]
    return hubs + rest.sample(n=min(n_random, len(rest)), random_state=seed)[NODE_ID_COL].tolist()


def compute_layout(U, viz_ids, path, seed=SEED, iterations=LAYOUT_ITERATIONS):
    if os.path.exists(path):
        pos = pd.read_csv(path).set_index(NODE_ID_COL)
        if set(pos.index) == set(viz_ids):
            return {int(i): (r.x, r.y) for i, r in pos.iterrows()}
    sub = U.subgraph(viz_ids)
    pos = nx.spring_layout(sub, seed=seed, iterations=iterations, k=1.5 / np.sqrt(max(len(sub), 1)))
    pd.DataFrame([{NODE_ID_COL: n, "x": float(p[0]), "y": float(p[1])} for n, p in pos.items()]).to_csv(path, index=False)
    return {int(n): (float(p[0]), float(p[1])) for n, p in pos.items()}


def export_gephi(nodes_df, edges_df, features_df, out_dir, tag, viz_ids, layout, known_labels=None, extra_edge_cols=None):
    os.makedirs(out_dir, exist_ok=True)
    vid = set(viz_ids)
    nd = features_df[features_df[NODE_ID_COL].isin(vid)].copy()
    nd["Label"] = nd[NODE_ID_COL].astype(str)

    if known_labels is not None:
        kl = known_labels.set_index(NODE_ID_COL)
        nd["split"] = nd[NODE_ID_COL].map(kl["split"]).fillna("test_or_unlabelled")
        nd["bot_label"] = nd[NODE_ID_COL].map(kl[LABEL_COL]).map({1: "bot", 0: "human"}).fillna("unknown")
    cols = ["Id", "Label"] + [c for c in nd.columns if c not in ("Id", "Label")]
    nd[cols].to_csv(os.path.join(out_dir, f"gephi_nodes_{tag}.csv"), index=False)

    ed_out = edges_df[edges_df[SRC_COL].isin(vid) & edges_df[DST_COL].isin(vid)].rename(
        columns={SRC_COL: "Source", DST_COL: "Target"}
    ).copy()
    if "Type" not in ed_out.columns:
        ed_out["Type"] = "Directed"
    if WEIGHT_COL not in ed_out.columns:
        ed_out["Weight"] = 1.0
    keep = ["Source", "Target", "Type", "Weight"] + (extra_edge_cols or [])
    ed_out[keep].to_csv(os.path.join(out_dir, f"gephi_edges_{tag}.csv"), index=False)

    G = nx.DiGraph()
    for _, r in nd.iterrows():
        nid = int(r[NODE_ID_COL])
        attrs = {c: (r[c].item() if hasattr(r[c], "item") else r[c]) for c in nd.columns if c != NODE_ID_COL}
        x, y = layout.get(nid, (0.0, 0.0))
        attrs["viz"] = {"position": {"x": float(x) * 1000, "y": float(y) * 1000, "z": 0.0}}
        G.add_node(nid, **attrs)
    for _, r in ed_out.iterrows():
        a = {"weight": float(r["Weight"]), **{c: str(r[c]) for c in (extra_edge_cols or [])}}
        G.add_edge(int(r["Source"]), int(r["Target"]), **a)
    nx.write_gexf(G, os.path.join(out_dir, f"graph_{tag}.gexf"))
    return len(nd), len(ed_out)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    from project_data import processed_dir

    folder = processed_dir()
    nodes_df, edges_df = load_nodes_edges(folder)
    print(f"nodes={len(nodes_df)} edges={len(edges_df)}")

    feats, info = compute_graph_features(nodes_df, edges_df)
    feats.to_csv(os.path.join(OUT_DIR, "graph_features.csv"), index=False)

    known = load_known_labels(folder)
    summary, comm_df = summarize_graph(nodes_df, edges_df, feats, info, known)
    write_summary(summary, comm_df, OUT_DIR)
    plot_distributions(feats, OUT_DIR)

    viz_ids = pick_viz_nodes(feats)
    pd.Series(viz_ids, name=NODE_ID_COL).to_csv(os.path.join(OUT_DIR, "viz_node_ids.csv"), index=False)
    layout = compute_layout(info["U"], viz_ids, os.path.join(OUT_DIR, "layout_positions.csv"))
    n_v, e_v = export_gephi(nodes_df, edges_df, feats, OUT_DIR, "original", viz_ids, layout, known)
    print(f"Gephi export: {n_v} nodes, {e_v} edges -> {OUT_DIR}")


if __name__ == "__main__":
    main()
