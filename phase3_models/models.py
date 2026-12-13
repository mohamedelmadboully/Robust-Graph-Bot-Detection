import copy
import os
import random

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

SEED = 42

GRAPH_FEATURE_COLS = [
    "in_degree", "out_degree", "total_degree", "undirected_degree",
    "reciprocal_degree", "pagerank", "betweenness", "closeness",
    "clustering", "avg_neighbor_degree", "component_size",
    "community_size", "is_isolated",
]

SKEWED_GRAPH_COLS = [
    "in_degree", "out_degree", "total_degree", "undirected_degree",
    "reciprocal_degree", "pagerank", "betweenness", "avg_neighbor_degree",
    "component_size", "community_size",
]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_processed_data(data_dir, graph_features_path=None):
    nodes_df = pd.read_csv(os.path.join(data_dir, "nodes.csv"))
    edges_df = pd.read_csv(os.path.join(data_dir, "edges.csv"))
    node_features = np.load(os.path.join(data_dir, "features.npy")).astype(np.float32)

    with np.load(os.path.join(data_dir, "splits.npz")) as splits:
        train_ids, val_ids, test_ids = splits["train_ids"], splits["val_ids"], splits["test_ids"]

    def read_labels(split, ids):
        labels = pd.read_csv(os.path.join(data_dir, f"{split}_labels.csv")).set_index("Id")
        return labels.loc[ids, "Label"].to_numpy(dtype=np.int64, copy=True)

    graph_df = pd.read_csv(graph_features_path) if graph_features_path is not None else None
    return {
        "nodes_df": nodes_df,
        "edges_df": edges_df,
        "node_features": node_features,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "train_labels": read_labels("train", train_ids),
        "val_labels": read_labels("val", val_ids),
        "graph_features_df": graph_df,
    }


def compute_metrics(y_true, y_pred, y_prob=None):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())

    metrics = {
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "support_human": int((y_true == 0).sum()),
        "support_bot": int((y_true == 1).sum()),
    }
    if y_prob is not None and len(np.unique(y_true)) == 2:
        y_prob = np.asarray(y_prob, dtype=np.float64)
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
    return metrics


def _extract_graph_matrix(graph_features_df, node_ids, feature_cols=GRAPH_FEATURE_COLS, use_log1p=False):
    df = graph_features_df.set_index("Id").loc[node_ids, feature_cols].copy()
    if use_log1p:
        for col in SKEWED_GRAPH_COLS:
            if col in df.columns:
                df[col] = np.log1p(np.clip(df[col].to_numpy(dtype=np.float64), 0.0, None))
    return df.to_numpy(dtype=np.float64)


def train_lr(
    graph_features_df,
    train_ids,
    train_labels,
    C=1.0,
    class_weight="balanced",
    use_log1p=True,
    max_iter=2000,
    seed=SEED,
    feature_cols=GRAPH_FEATURE_COLS,
    sample_weight=None,
    threshold=0.5,
):
    X_train_raw = _extract_graph_matrix(graph_features_df, train_ids, feature_cols, use_log1p=use_log1p)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)

    model = LogisticRegression(
        C=C, class_weight=class_weight, max_iter=max_iter, random_state=seed, solver="lbfgs"
    )
    model.fit(X_train, train_labels, sample_weight=sample_weight)

    return {
        "model": model,
        "scaler": scaler,
        "feature_cols": list(feature_cols),
        "use_log1p": bool(use_log1p),
        "threshold": float(threshold),
        "hyperparams": {
            "C": float(C),
            "class_weight": class_weight,
            "use_log1p": bool(use_log1p),
            "max_iter": int(max_iter),
            "seed": int(seed),
            "threshold": float(threshold),
        },
    }


def predict_lr(bundle, graph_features_df, node_ids):
    X_raw = _extract_graph_matrix(
        graph_features_df, node_ids, bundle["feature_cols"], use_log1p=bundle["use_log1p"]
    )
    probs = bundle["model"].predict_proba(bundle["scaler"].transform(X_raw))[:, 1]
    preds = (probs >= bundle.get("threshold", 0.5)).astype(np.int64)
    return preds, probs


def evaluate_lr(bundle, graph_features_df, eval_ids, eval_labels):
    preds, probs = predict_lr(bundle, graph_features_df, eval_ids)
    return compute_metrics(eval_labels, preds, probs), preds, probs


def tune_lr(graph_features_df, train_ids, train_labels, val_ids, val_labels, seed=SEED):
    rows, best_f1, best_bundle, best_metrics = [], -1.0, None, None
    for use_log1p in (False, True):
        for class_weight in (None, "balanced"):
            for C in (0.01, 0.1, 1.0, 10.0, 100.0):
                bundle = train_lr(
                    graph_features_df, train_ids, train_labels,
                    C=C, class_weight=class_weight, use_log1p=use_log1p, seed=seed,
                )
                metrics, _, _ = evaluate_lr(bundle, graph_features_df, val_ids, val_labels)
                rows.append({
                    "use_log1p": use_log1p,
                    "class_weight": str(class_weight),
                    "C": C,
                    "val_precision": metrics["precision"],
                    "val_recall": metrics["recall"],
                    "val_f1": metrics["f1"],
                    "val_accuracy": metrics["accuracy"],
                    "val_roc_auc": metrics.get("roc_auc", np.nan),
                })
                if metrics["f1"] > best_f1:
                    best_f1, best_bundle, best_metrics = metrics["f1"], bundle, metrics

    results_df = pd.DataFrame(rows).sort_values("val_f1", ascending=False).reset_index(drop=True)
    return best_bundle, best_metrics, results_df


def save_lr_bundle(bundle, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump(bundle, path)


def load_lr_bundle(path):
    return joblib.load(path)


def build_normalized_adjacency(num_nodes, edges_df, src_col="Source", dst_col="Target", undirected=True):
    src = edges_df[src_col].to_numpy(dtype=np.int64)
    dst = edges_df[dst_col].to_numpy(dtype=np.int64)
    valid = (src >= 0) & (src < num_nodes) & (dst >= 0) & (dst < num_nodes) & (src != dst)
    src, dst = src[valid], dst[valid]

    rows = np.concatenate([src, dst]) if undirected else src
    cols = np.concatenate([dst, src]) if undirected else dst

    adj = sp.coo_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(num_nodes, num_nodes),
        dtype=np.float32,
    ).tocsr()
    adj.data[:] = 1.0

    adj_tilde = adj + sp.eye(num_nodes, dtype=np.float32, format="csr")
    deg_inv_sqrt = np.power(np.asarray(adj_tilde.sum(axis=1)).ravel(), -0.5)
    d_mat = sp.diags(deg_inv_sqrt)
    norm_adj = (d_mat @ adj_tilde @ d_mat).tocoo()

    indices = torch.from_numpy(np.vstack((norm_adj.row, norm_adj.col)).astype(np.int64))
    values = torch.from_numpy(norm_adj.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, size=(num_nodes, num_nodes)).coalesce()


class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x, adj):
        return torch.sparse.mm(adj, self.linear(x))


class TwoLayerGCN(nn.Module):
    def __init__(self, in_features, hidden_dim=64, dropout=0.5):
        super().__init__()
        self.gc1 = GraphConvolution(in_features, hidden_dim)
        self.gc2 = GraphConvolution(hidden_dim, 1)
        self.dropout = float(dropout)

    def forward(self, x, adj):
        h = F.dropout(F.relu(self.gc1(x, adj)), p=self.dropout, training=self.training)
        return self.gc2(h, adj).squeeze(-1)


def train_gcn(
    node_features,
    edges_df,
    train_ids,
    train_labels,
    val_ids,
    val_labels,
    hidden_dim=64,
    dropout=0.5,
    lr=0.01,
    weight_decay=5e-4,
    epochs=300,
    patience=40,
    use_pos_weight=True,
    seed=SEED,
    sample_weight=None,
    threshold=0.5,
    use_csr=False,
    verbose=False,
):
    set_seed(seed)
    num_nodes, in_dim = node_features.shape

    scaler = StandardScaler().fit(node_features[train_ids])
    x_tensor = torch.from_numpy(scaler.transform(node_features).astype(np.float32))
    adj_tensor = build_normalized_adjacency(num_nodes, edges_df, undirected=True)
    if use_csr:
        adj_tensor = adj_tensor.to_sparse_csr()

    train_idx = torch.as_tensor(train_ids, dtype=torch.long)
    val_idx = torch.as_tensor(val_ids, dtype=torch.long)
    y_train_t = torch.tensor(train_labels, dtype=torch.float32)
    y_val_t = torch.tensor(val_labels, dtype=torch.float32)
    sw_t = torch.as_tensor(sample_weight, dtype=torch.float32) if sample_weight is not None else None

    pos_weight = None
    if use_pos_weight:
        n_pos = float((train_labels == 1).sum())
        n_neg = float((train_labels == 0).sum())
        pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32)

    model = TwoLayerGCN(in_dim, hidden_dim=hidden_dim, dropout=dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_f1, best_state, best_epoch, no_improve = -1.0, None, 0, 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        train_logits = model(x_tensor, adj_tensor)[train_idx]
        losses = F.binary_cross_entropy_with_logits(
            train_logits, y_train_t, pos_weight=pos_weight, reduction="none"
        )
        loss = (losses * sw_t).sum() / torch.clamp(sw_t.sum(), min=1e-8) if sw_t is not None else losses.mean()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_tensor, adj_tensor)[val_idx]
            val_preds = (torch.sigmoid(val_logits).numpy() >= threshold).astype(np.int64)
            val_f1 = float(f1_score(val_labels, val_preds, pos_label=1, zero_division=0))
            val_loss = float(
                F.binary_cross_entropy_with_logits(val_logits, y_val_t, pos_weight=pos_weight).item()
            )

        history.append({"epoch": epoch, "train_loss": float(loss.item()), "val_loss": val_loss, "val_f1": val_f1})

        if val_f1 > best_val_f1 + 1e-6:
            best_val_f1, best_state, best_epoch, no_improve = val_f1, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            no_improve += 1

        if verbose and (epoch % 25 == 0 or epoch == 1):
            print(f"    epoch {epoch:3d} | train_loss={loss.item():.4f} | val_loss={val_loss:.4f} | val_f1={val_f1:.4f}")

        if no_improve >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return {
        "model": model,
        "scaler": scaler,
        "in_features": int(in_dim),
        "hidden_dim": int(hidden_dim),
        "dropout": float(dropout),
        "threshold": float(threshold),
        "best_epoch": int(best_epoch),
        "best_val_f1": float(best_val_f1),
        "history": history,
        "hyperparams": {
            "hidden_dim": int(hidden_dim),
            "dropout": float(dropout),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "epochs": int(epochs),
            "patience": int(patience),
            "use_pos_weight": bool(use_pos_weight),
            "seed": int(seed),
            "threshold": float(threshold),
        },
    }


def predict_gcn(bundle, node_features, edges_df, node_ids):
    model = bundle["model"]
    model.eval()
    x_tensor = torch.from_numpy(bundle["scaler"].transform(node_features).astype(np.float32))
    adj_tensor = build_normalized_adjacency(node_features.shape[0], edges_df, undirected=True)

    with torch.no_grad():
        logits = model(x_tensor, adj_tensor)
        probs = torch.sigmoid(logits[torch.as_tensor(node_ids, dtype=torch.long)]).numpy()
    preds = (probs >= bundle.get("threshold", 0.5)).astype(np.int64)
    return preds, probs


def evaluate_gcn(bundle, node_features, edges_df, eval_ids, eval_labels):
    preds, probs = predict_gcn(bundle, node_features, edges_df, eval_ids)
    return compute_metrics(eval_labels, preds, probs), preds, probs


def tune_gcn(node_features, edges_df, train_ids, train_labels, val_ids, val_labels, seed=SEED):
    configs = [
        {"hidden_dim": h, "dropout": d, "lr": lr, "weight_decay": wd, "use_pos_weight": pw}
        for d, lr, wd in ((0.5, 0.01, 5e-4), (0.3, 0.005, 1e-3))
        for h in (64, 128)
        for pw in (False, True)
    ]

    rows, best_f1, best_bundle, best_metrics = [], -1.0, None, None
    for cfg in configs:
        bundle = train_gcn(
            node_features, edges_df, train_ids, train_labels, val_ids, val_labels, seed=seed, **cfg
        )
        metrics, _, _ = evaluate_gcn(bundle, node_features, edges_df, val_ids, val_labels)
        rows.append({
            **cfg,
            "best_epoch": bundle["best_epoch"],
            "val_precision": metrics["precision"],
            "val_recall": metrics["recall"],
            "val_f1": metrics["f1"],
            "val_accuracy": metrics["accuracy"],
            "val_roc_auc": metrics.get("roc_auc", np.nan),
        })
        if metrics["f1"] > best_f1:
            best_f1, best_bundle, best_metrics = metrics["f1"], bundle, metrics

    results_df = pd.DataFrame(rows).sort_values("val_f1", ascending=False).reset_index(drop=True)
    return best_bundle, best_metrics, results_df


def save_gcn_bundle(bundle, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "state_dict": bundle["model"].state_dict(),
        "scaler_mean": bundle["scaler"].mean_,
        "scaler_scale": bundle["scaler"].scale_,
        "scaler_var": bundle["scaler"].var_,
        "scaler_n_samples_seen": bundle["scaler"].n_samples_seen_,
        "in_features": bundle["in_features"],
        "hidden_dim": bundle["hidden_dim"],
        "dropout": bundle["dropout"],
        "threshold": bundle["threshold"],
        "best_epoch": bundle["best_epoch"],
        "best_val_f1": bundle["best_val_f1"],
        "hyperparams": bundle["hyperparams"],
        "history": bundle["history"],
    }
    torch.save(payload, path)


def load_gcn_bundle(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = TwoLayerGCN(payload["in_features"], payload["hidden_dim"], payload["dropout"])
    model.load_state_dict(payload["state_dict"])
    model.eval()

    scaler = StandardScaler()
    scaler.mean_ = payload["scaler_mean"]
    scaler.n_features_in_ = len(scaler.mean_)
    scaler.scale_ = payload["scaler_scale"]
    scaler.var_ = payload["scaler_var"]
    scaler.n_samples_seen_ = payload["scaler_n_samples_seen"]

    return {
        "model": model,
        "scaler": scaler,
        "in_features": payload["in_features"],
        "hidden_dim": payload["hidden_dim"],
        "dropout": payload["dropout"],
        "threshold": payload["threshold"],
        "best_epoch": payload["best_epoch"],
        "best_val_f1": payload["best_val_f1"],
        "hyperparams": payload["hyperparams"],
        "history": payload.get("history", []),
    }
