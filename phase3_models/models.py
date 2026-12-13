"""
Phase 3 - Bot Detection Models (Rashad Sameh)
Project: Robust Graph-Based Bot Detection in Social Networks (MGTAB, Followers graph)

What this module gives the team (Phase 3, Phase 4, Phase 5, Phase 6)
--------------------------------------------------------------------
1. Reusable Logistic Regression pipeline on Phase 2 Graph Features:
   - train_lr(...)       -> fits StandardScaler on train_ids ONLY + trains LogisticRegression
   - tune_lr(...)        -> tunes C, class_weight, and log1p preprocessing on val_ids ONLY
   - predict_lr(...)     -> returns (y_pred, y_prob) for given node IDs using frozen bundle
   - evaluate_lr(...)    -> computes Precision, Recall, F1, Confusion Matrix (Phase 4 calls this)
   - save_lr_bundle(...) / load_lr_bundle(...)

2. Reusable 2-Layer GCN (Pure PyTorch, Kipf & Welling normalized adjacency) on Node Features + Graph:
   - build_normalized_adjacency(...) -> builds D^{-1/2} (A_sym + I) D^{-1/2} sparse tensor
   - train_gcn(...)      -> fits StandardScaler on train_ids ONLY + trains GCN with early stopping on val_ids
   - tune_gcn(...)       -> tunes hidden_dim, dropout, lr, weight_decay, pos_weight on val_ids ONLY
   - predict_gcn(...)    -> returns (y_pred, y_prob) for given node IDs using frozen bundle + given edges
   - evaluate_gcn(...)   -> computes Precision, Recall, F1, Confusion Matrix (Phase 4 calls this)
   - save_gcn_bundle(...) / load_gcn_bundle(...)

3. Shared Evaluation Utilities:
   - compute_metrics(y_true, y_pred, y_prob=None)
   - load_processed_data(data_dir, graph_features_path)

LEAKAGE RULES ENFORCED:
- All scalers are fit strictly on train_ids.
- Hyperparameters and early stopping use val_ids ONLY.
- Test labels are never read or used anywhere during training or tuning.
- Both train_lr and train_gcn accept optional `sample_weight` so Phase 6 (Defense) can reweight
  or exclude suspected noisy training labels directly.
"""

from __future__ import annotations

import copy
import os
import random
from typing import Any, Dict, Iterable, List, Optional, Tuple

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

# =====================================================================
# CONSTANTS
# =====================================================================
SEED = 42

# Exact 13 numeric graph features exported by Phase 2 (Daniel Antoun).
# `community_id` is intentionally excluded because it is an arbitrary categorical index.
GRAPH_FEATURE_COLS: List[str] = [
    "in_degree",
    "out_degree",
    "total_degree",
    "undirected_degree",
    "reciprocal_degree",
    "pagerank",
    "betweenness",
    "closeness",
    "clustering",
    "avg_neighbor_degree",
    "component_size",
    "community_size",
    "is_isolated",
]

# Non-negative heavy-tailed graph features eligible for log1p compression
SKEWED_GRAPH_COLS: List[str] = [
    "in_degree",
    "out_degree",
    "total_degree",
    "undirected_degree",
    "reciprocal_degree",
    "pagerank",
    "betweenness",
    "avg_neighbor_degree",
    "component_size",
    "community_size",
]


def set_seed(seed: int = SEED) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =====================================================================
# DATA LOADING
# =====================================================================
def load_processed_data(
    data_dir: str,
    graph_features_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Load Phase 1 processed files (read-only) and optionally Phase 2 graph_features.csv.

    Returns a dict with:
      nodes_df, edges_df, node_features (N, 788),
      train_ids, val_ids, test_ids,
      train_labels (aligned to train_ids), val_labels (aligned to val_ids),
      graph_features_df (if graph_features_path is provided)
    """
    nodes_df = pd.read_csv(os.path.join(data_dir, "nodes.csv"))
    edges_df = pd.read_csv(os.path.join(data_dir, "edges.csv"))
    node_features = np.load(os.path.join(data_dir, "features.npy")).astype(np.float32)

    splits = np.load(os.path.join(data_dir, "splits.npz"))
    train_ids = splits["train_ids"].astype(int)
    val_ids = splits["val_ids"].astype(int)
    test_ids = splits["test_ids"].astype(int)

    tr_df = pd.read_csv(os.path.join(data_dir, "train_labels.csv")).set_index("Id")
    va_df = pd.read_csv(os.path.join(data_dir, "val_labels.csv")).set_index("Id")

    train_labels = tr_df.loc[train_ids, "Label"].to_numpy(dtype=np.int64)
    val_labels = va_df.loc[val_ids, "Label"].to_numpy(dtype=np.int64)

    out: Dict[str, Any] = {
        "nodes_df": nodes_df,
        "edges_df": edges_df,
        "node_features": node_features,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "train_labels": train_labels,
        "val_labels": val_labels,
        "graph_features_df": None,
    }
    if graph_features_path is not None:
        out["graph_features_df"] = pd.read_csv(graph_features_path)
    return out


# =====================================================================
# SHARED EVALUATION METRICS
# =====================================================================
def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Compute standard binary classification metrics (positive class = 1 = Bot).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    metrics: Dict[str, Any] = {
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "support_human": int((y_true == 0).sum()),
        "support_bot": int((y_true == 1).sum()),
    }
    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=np.float64)
        if len(np.unique(y_true)) == 2:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
            metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
    return metrics


# =====================================================================
# MODEL 1: LOGISTIC REGRESSION ON GRAPH FEATURES
# =====================================================================
def _extract_graph_matrix(
    graph_features_df: pd.DataFrame,
    node_ids: np.ndarray,
    feature_cols: List[str] = GRAPH_FEATURE_COLS,
    use_log1p: bool = False,
) -> np.ndarray:
    """Align graph features by node Id and optionally apply log1p to skewed non-negative columns."""
    df = graph_features_df.set_index("Id").loc[node_ids, feature_cols].copy()
    if use_log1p:
        for col in SKEWED_GRAPH_COLS:
            if col in df.columns:
                df[col] = np.log1p(np.clip(df[col].to_numpy(dtype=np.float64), a_min=0.0, a_max=None))
    return df.to_numpy(dtype=np.float64)


def train_lr(
    graph_features_df: pd.DataFrame,
    train_ids: np.ndarray,
    train_labels: np.ndarray,
    C: float = 1.0,
    class_weight: Optional[Any] = "balanced",
    use_log1p: bool = True,
    max_iter: int = 2000,
    seed: int = SEED,
    feature_cols: List[str] = GRAPH_FEATURE_COLS,
    sample_weight: Optional[np.ndarray] = None,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Fit StandardScaler strictly on train_ids and train Logistic Regression.
    Returns a self-contained bundle dict ready for saving or Phase 4/5/6 evaluation.
    """
    X_train_raw = _extract_graph_matrix(graph_features_df, train_ids, feature_cols, use_log1p=use_log1p)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)

    model = LogisticRegression(
        C=C,
        class_weight=class_weight,
        max_iter=max_iter,
        random_state=seed,
        solver="lbfgs",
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


def predict_lr(
    bundle: Dict[str, Any],
    graph_features_df: pd.DataFrame,
    node_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict binary labels and bot probabilities using a frozen LR bundle."""
    X_raw = _extract_graph_matrix(
        graph_features_df,
        node_ids,
        feature_cols=bundle["feature_cols"],
        use_log1p=bundle["use_log1p"],
    )
    X = bundle["scaler"].transform(X_raw)
    probs = bundle["model"].predict_proba(X)[:, 1]
    preds = (probs >= bundle.get("threshold", 0.5)).astype(np.int64)
    return preds, probs


def evaluate_lr(
    bundle: Dict[str, Any],
    graph_features_df: pd.DataFrame,
    eval_ids: np.ndarray,
    eval_labels: np.ndarray,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate a frozen LR bundle on given node IDs and labels."""
    preds, probs = predict_lr(bundle, graph_features_df, eval_ids)
    metrics = compute_metrics(eval_labels, preds, probs)
    return metrics, preds, probs


def tune_lr(
    graph_features_df: pd.DataFrame,
    train_ids: np.ndarray,
    train_labels: np.ndarray,
    val_ids: np.ndarray,
    val_labels: np.ndarray,
    seed: int = SEED,
) -> Tuple[Dict[str, Any], Dict[str, Any], pd.DataFrame]:
    """
    Grid-search LR hyperparameters strictly on val_ids using Bot F1-score.
    Returns (best_bundle, best_val_metrics, tuning_results_df).
    """
    rows = []
    best_f1 = -1.0
    best_bundle = None
    best_metrics = None

    for use_log1p in [False, True]:
        for class_weight in [None, "balanced"]:
            for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
                bundle = train_lr(
                    graph_features_df=graph_features_df,
                    train_ids=train_ids,
                    train_labels=train_labels,
                    C=C,
                    class_weight=class_weight,
                    use_log1p=use_log1p,
                    seed=seed,
                )
                metrics, _, _ = evaluate_lr(bundle, graph_features_df, val_ids, val_labels)
                rows.append(
                    {
                        "use_log1p": use_log1p,
                        "class_weight": str(class_weight),
                        "C": C,
                        "val_precision": metrics["precision"],
                        "val_recall": metrics["recall"],
                        "val_f1": metrics["f1"],
                        "val_accuracy": metrics["accuracy"],
                        "val_roc_auc": metrics.get("roc_auc", np.nan),
                    }
                )
                if metrics["f1"] > best_f1:
                    best_f1 = metrics["f1"]
                    best_bundle = bundle
                    best_metrics = metrics

    results_df = pd.DataFrame(rows).sort_values("val_f1", ascending=False).reset_index(drop=True)
    assert best_bundle is not None and best_metrics is not None
    return best_bundle, best_metrics, results_df


def save_lr_bundle(bundle: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump(bundle, path)


def load_lr_bundle(path: str) -> Dict[str, Any]:
    return joblib.load(path)


# =====================================================================
# MODEL 2: 2-LAYER GCN (PURE PYTORCH, KIPF & WELLING NORMALIZATION)
# =====================================================================
def build_normalized_adjacency(
    num_nodes: int,
    edges_df: pd.DataFrame,
    src_col: str = "Source",
    dst_col: str = "Target",
    undirected: bool = True,
) -> torch.Tensor:
    """
    Build symmetric normalized adjacency matrix:
        A_hat = D^{-1/2} (A + I) D^{-1/2}
    as a coalesced PyTorch sparse COO tensor of shape (num_nodes, num_nodes).

    Self-loops ensure isolated nodes still retain their own node features during
    graph convolution without division-by-zero.
    """
    src = edges_df[src_col].to_numpy(dtype=np.int64)
    dst = edges_df[dst_col].to_numpy(dtype=np.int64)

    # Filter out-of-range edges and existing self-loops (we add self-loops uniformly below)
    valid = (src >= 0) & (src < num_nodes) & (dst >= 0) & (dst < num_nodes) & (src != dst)
    src, dst = src[valid], dst[valid]

    if undirected:
        rows = np.concatenate([src, dst])
        cols = np.concatenate([dst, src])
    else:
        rows, cols = src, dst

    # Deduplicate edges via scipy sparse binary adjacency
    adj = sp.coo_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(num_nodes, num_nodes),
        dtype=np.float32,
    ).tocsr()
    adj.data[:] = 1.0

    # Add self-loops: A_tilde = A + I
    adj_tilde = adj + sp.eye(num_nodes, dtype=np.float32, format="csr")

    # D_tilde^{-1/2}
    deg = np.asarray(adj_tilde.sum(axis=1)).ravel()
    deg_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
    deg_inv_sqrt[deg <= 0] = 0.0
    d_mat = sp.diags(deg_inv_sqrt)

    norm_adj = (d_mat @ adj_tilde @ d_mat).tocoo()
    indices = torch.from_numpy(np.vstack((norm_adj.row, norm_adj.col)).astype(np.int64))
    values = torch.from_numpy(norm_adj.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, size=(num_nodes, num_nodes)).coalesce()


class GraphConvolution(nn.Module):
    """Single Kipf & Welling (2017) GCN layer: H' = A_hat @ (H @ W) + b."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        support = self.linear(x)
        return torch.sparse.mm(adj, support)


class TwoLayerGCN(nn.Module):
    """2-Layer GCN for binary node classification (outputs raw logits of shape (N,))."""

    def __init__(self, in_features: int, hidden_dim: int = 64, dropout: float = 0.5) -> None:
        super().__init__()
        self.gc1 = GraphConvolution(in_features, hidden_dim)
        self.gc2 = GraphConvolution(hidden_dim, 1)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = self.gc1(x, adj)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        logits = self.gc2(h, adj).squeeze(-1)
        return logits


def train_gcn(
    node_features: np.ndarray,
    edges_df: pd.DataFrame,
    train_ids: np.ndarray,
    train_labels: np.ndarray,
    val_ids: np.ndarray,
    val_labels: np.ndarray,
    hidden_dim: int = 64,
    dropout: float = 0.5,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    epochs: int = 300,
    patience: int = 40,
    use_pos_weight: bool = True,
    seed: int = SEED,
    sample_weight: Optional[np.ndarray] = None,
    threshold: float = 0.5,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Train a 2-layer GCN on node_features + graph structure.
    - StandardScaler is fit strictly on train_ids.
    - Loss is computed strictly on train_ids.
    - Early stopping selects the epoch with best F1-score on val_ids.
    - Optional `sample_weight` (aligned to train_ids) supports Phase 6 defense.
    """
    set_seed(seed)
    num_nodes, in_dim = node_features.shape

    # Fit scaler strictly on training nodes (zero leakage)
    scaler = StandardScaler()
    scaler.fit(node_features[train_ids])
    X_scaled = scaler.transform(node_features).astype(np.float32)

    x_tensor = torch.from_numpy(X_scaled)
    adj_tensor = build_normalized_adjacency(num_nodes, edges_df, undirected=True)

    train_idx = torch.as_tensor(train_ids, dtype=torch.long)
    val_idx = torch.as_tensor(val_ids, dtype=torch.long)
    y_train_t = torch.as_tensor(train_labels, dtype=torch.float32)

    if sample_weight is not None:
        sw_t = torch.as_tensor(sample_weight, dtype=torch.float32)
    else:
        sw_t = None

    if use_pos_weight:
        n_pos = float((train_labels == 1).sum())
        n_neg = float((train_labels == 0).sum())
        pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32)
    else:
        pos_weight = None

    model = TwoLayerGCN(in_features=in_dim, hidden_dim=hidden_dim, dropout=dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x_tensor, adj_tensor)
        train_logits = logits[train_idx]

        per_sample_loss = F.binary_cross_entropy_with_logits(
            train_logits, y_train_t, pos_weight=pos_weight, reduction="none"
        )
        if sw_t is not None:
            loss = (per_sample_loss * sw_t).sum() / torch.clamp(sw_t.sum(), min=1e-8)
        else:
            loss = per_sample_loss.mean()

        loss.backward()
        optimizer.step()

        # Validation step (no grad, labels never enter loss)
        model.eval()
        with torch.no_grad():
            val_logits = model(x_tensor, adj_tensor)[val_idx]
            val_probs = torch.sigmoid(val_logits).numpy()
            val_preds = (val_probs >= threshold).astype(np.int64)
            val_f1 = float(f1_score(val_labels, val_preds, pos_label=1, zero_division=0))
            val_loss = float(
                F.binary_cross_entropy_with_logits(
                    val_logits,
                    torch.as_tensor(val_labels, dtype=torch.float32),
                    pos_weight=pos_weight,
                ).item()
            )

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(loss.item()),
                "val_loss": val_loss,
                "val_f1": val_f1,
            }
        )

        if val_f1 > best_val_f1 + 1e-6:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if verbose and (epoch % 25 == 0 or epoch == 1):
            print(f"    epoch {epoch:3d} | train_loss={loss.item():.4f} | val_loss={val_loss:.4f} | val_f1={val_f1:.4f}")

        if epochs_no_improve >= patience:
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


def predict_gcn(
    bundle: Dict[str, Any],
    node_features: np.ndarray,
    edges_df: pd.DataFrame,
    node_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference with a frozen GCN bundle on (possibly perturbed) edges_df."""
    model: TwoLayerGCN = bundle["model"]
    scaler: StandardScaler = bundle["scaler"]
    model.eval()

    X_scaled = scaler.transform(node_features).astype(np.float32)
    x_tensor = torch.from_numpy(X_scaled)
    adj_tensor = build_normalized_adjacency(node_features.shape[0], edges_df, undirected=True)

    with torch.no_grad():
        logits = model(x_tensor, adj_tensor)
        probs = torch.sigmoid(logits[torch.as_tensor(node_ids, dtype=torch.long)]).numpy()
    preds = (probs >= bundle.get("threshold", 0.5)).astype(np.int64)
    return preds, probs


def evaluate_gcn(
    bundle: Dict[str, Any],
    node_features: np.ndarray,
    edges_df: pd.DataFrame,
    eval_ids: np.ndarray,
    eval_labels: np.ndarray,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate a frozen GCN bundle on given edges, node IDs, and labels."""
    preds, probs = predict_gcn(bundle, node_features, edges_df, eval_ids)
    metrics = compute_metrics(eval_labels, preds, probs)
    return metrics, preds, probs


def tune_gcn(
    node_features: np.ndarray,
    edges_df: pd.DataFrame,
    train_ids: np.ndarray,
    train_labels: np.ndarray,
    val_ids: np.ndarray,
    val_labels: np.ndarray,
    seed: int = SEED,
) -> Tuple[Dict[str, Any], Dict[str, Any], pd.DataFrame]:
    """
    Tune GCN hyperparameters strictly on val_ids using Bot F1-score.
    Returns (best_bundle, best_val_metrics, tuning_results_df).
    """
    configs = [
        {"hidden_dim": 64, "dropout": 0.5, "lr": 0.01, "weight_decay": 5e-4, "use_pos_weight": False},
        {"hidden_dim": 64, "dropout": 0.5, "lr": 0.01, "weight_decay": 5e-4, "use_pos_weight": True},
        {"hidden_dim": 128, "dropout": 0.5, "lr": 0.01, "weight_decay": 5e-4, "use_pos_weight": False},
        {"hidden_dim": 128, "dropout": 0.5, "lr": 0.01, "weight_decay": 5e-4, "use_pos_weight": True},
        {"hidden_dim": 128, "dropout": 0.3, "lr": 0.005, "weight_decay": 1e-3, "use_pos_weight": True},
        {"hidden_dim": 128, "dropout": 0.3, "lr": 0.005, "weight_decay": 1e-3, "use_pos_weight": False},
        {"hidden_dim": 64, "dropout": 0.3, "lr": 0.005, "weight_decay": 1e-3, "use_pos_weight": True},
        {"hidden_dim": 64, "dropout": 0.3, "lr": 0.005, "weight_decay": 1e-3, "use_pos_weight": False},
    ]

    rows = []
    best_f1 = -1.0
    best_bundle = None
    best_metrics = None

    for cfg in configs:
        bundle = train_gcn(
            node_features=node_features,
            edges_df=edges_df,
            train_ids=train_ids,
            train_labels=train_labels,
            val_ids=val_ids,
            val_labels=val_labels,
            seed=seed,
            **cfg,
        )
        metrics, _, _ = evaluate_gcn(bundle, node_features, edges_df, val_ids, val_labels)
        rows.append(
            {
                **cfg,
                "best_epoch": bundle["best_epoch"],
                "val_precision": metrics["precision"],
                "val_recall": metrics["recall"],
                "val_f1": metrics["f1"],
                "val_accuracy": metrics["accuracy"],
                "val_roc_auc": metrics.get("roc_auc", np.nan),
            }
        )
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_bundle = bundle
            best_metrics = metrics

    results_df = pd.DataFrame(rows).sort_values("val_f1", ascending=False).reset_index(drop=True)
    assert best_bundle is not None and best_metrics is not None
    return best_bundle, best_metrics, results_df


def save_gcn_bundle(bundle: Dict[str, Any], path: str) -> None:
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


def load_gcn_bundle(path: str) -> Dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = TwoLayerGCN(
        in_features=payload["in_features"],
        hidden_dim=payload["hidden_dim"],
        dropout=payload["dropout"],
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()

    scaler = StandardScaler()
    scaler.mean_ = payload["scaler_mean"]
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
