"""
Drop-in usage examples for Phases 4, 5, and 6 reusing Phase 3 frozen models & training functions.
Do NOT run directly without pointing paths to your local processed data and perturbed/poisoned inputs.
"""

import numpy as np
import pandas as pd

from models import (
    SEED,
    evaluate_gcn,
    evaluate_lr,
    load_gcn_bundle,
    load_lr_bundle,
    load_processed_data,
    train_gcn,
    train_lr,
)


def example_phase4_structural_robustness(
    data_dir: str,
    perturbed_graph_features_csv: str,
    perturbed_edges_df: pd.DataFrame,
    eval_ids: np.ndarray,
    eval_labels: np.ndarray,
):
    """Phase 4 (Sama): Load FROZEN Phase 3 models (no retraining) and evaluate on perturbed graph."""
    data = load_processed_data(data_dir)
    gf_perturbed = pd.read_csv(perturbed_graph_features_csv)

    lr_bundle = load_lr_bundle("outputs/lr_bundle.joblib")
    gcn_bundle = load_gcn_bundle("outputs/gcn_bundle.pt")

    lr_metrics, lr_preds, lr_probs = evaluate_lr(lr_bundle, gf_perturbed, eval_ids, eval_labels)
    gcn_metrics, gcn_preds, gcn_probs = evaluate_gcn(
        gcn_bundle, data["node_features"], perturbed_edges_df, eval_ids, eval_labels
    )
    return lr_metrics, gcn_metrics


def example_phase5_label_poisoning(
    data_dir: str,
    graph_features_csv: str,
    poisoned_train_labels: np.ndarray,
    eval_ids: np.ndarray,
    eval_labels: np.ndarray,
):
    """Phase 5 (Youssef): Retrain both models on poisoned training labels using fixed Phase 3 hyperparams."""
    data = load_processed_data(data_dir, graph_features_csv)

    # Fixed hyperparameters from Phase 3 clean tuning
    lr_bundle = train_lr(
        graph_features_df=data["graph_features_df"],
        train_ids=data["train_ids"],
        train_labels=poisoned_train_labels,
        C=0.1,
        class_weight="balanced",
        use_log1p=True,
        seed=SEED,
    )
    gcn_bundle = train_gcn(
        node_features=data["node_features"],
        edges_df=data["edges_df"],
        train_ids=data["train_ids"],
        train_labels=poisoned_train_labels,
        val_ids=data["val_ids"],
        val_labels=data["val_labels"],
        hidden_dim=128,
        dropout=0.3,
        lr=0.005,
        weight_decay=0.001,
        use_pos_weight=True,
        seed=SEED,
    )

    lr_metrics, _, _ = evaluate_lr(lr_bundle, data["graph_features_df"], eval_ids, eval_labels)
    gcn_metrics, _, _ = evaluate_gcn(gcn_bundle, data["node_features"], data["edges_df"], eval_ids, eval_labels)
    return lr_metrics, gcn_metrics


def example_phase6_defense_reweighted(
    data_dir: str,
    graph_features_csv: str,
    train_labels: np.ndarray,
    sample_weights: np.ndarray,
    eval_ids: np.ndarray,
    eval_labels: np.ndarray,
):
    """Phase 6 (Mohamed Yahia): Retrain with Out-of-Fold Training Label Validation sample weights."""
    data = load_processed_data(data_dir, graph_features_csv)

    lr_bundle = train_lr(
        graph_features_df=data["graph_features_df"],
        train_ids=data["train_ids"],
        train_labels=train_labels,
        C=0.1,
        class_weight="balanced",
        use_log1p=True,
        sample_weight=sample_weights,
        seed=SEED,
    )
    gcn_bundle = train_gcn(
        node_features=data["node_features"],
        edges_df=data["edges_df"],
        train_ids=data["train_ids"],
        train_labels=train_labels,
        val_ids=data["val_ids"],
        val_labels=data["val_labels"],
        hidden_dim=128,
        dropout=0.3,
        lr=0.005,
        weight_decay=0.001,
        use_pos_weight=True,
        sample_weight=sample_weights,
        seed=SEED,
    )

    lr_metrics, _, _ = evaluate_lr(lr_bundle, data["graph_features_df"], eval_ids, eval_labels)
    gcn_metrics, _, _ = evaluate_gcn(gcn_bundle, data["node_features"], data["edges_df"], eval_ids, eval_labels)
    return lr_metrics, gcn_metrics
