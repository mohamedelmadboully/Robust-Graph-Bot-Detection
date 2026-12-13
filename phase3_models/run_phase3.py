"""
Phase 3 - End-to-End Runner (Rashad Sameh)
Trains, tunes (strictly on validation), evaluates, saves, and visualizes:
  1) Logistic Regression on Phase 2 Graph Features
  2) 2-Layer GCN on Phase 1 Node Features + Followers Graph

Usage:
  python run_phase3.py \
      --data-dir ../data/processed \
      --graph-features /path/to/graph_features.csv \
      --out-dir outputs
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models import (
    GRAPH_FEATURE_COLS,
    SEED,
    evaluate_gcn,
    evaluate_lr,
    load_gcn_bundle,
    load_lr_bundle,
    load_processed_data,
    predict_gcn,
    predict_lr,
    save_gcn_bundle,
    save_lr_bundle,
    tune_gcn,
    tune_lr,
)


def plot_confusion_matrices(
    lr_metrics: Dict[str, Any],
    gcn_metrics: Dict[str, Any],
    out_path: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    items = [
        ("Logistic Regression (Graph Features)", np.array(lr_metrics["confusion_matrix"])),
        ("2-Layer GCN (Node Features + Graph)", np.array(gcn_metrics["confusion_matrix"])),
    ]
    labels = ["Human (0)", "Bot (1)"]

    for ax, (title, cm) in zip(axes, items):
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                pct = 100.0 * cm[i, j] / max(cm[i].sum(), 1)
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=10,
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle("Clean Validation Confusion Matrices (n = 1,020)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_model_comparison(
    lr_metrics: Dict[str, Any],
    gcn_metrics: Dict[str, Any],
    out_path: str,
) -> None:
    metric_keys = ["precision", "recall", "f1", "accuracy", "roc_auc"]
    metric_labels = ["Precision", "Recall", "F1-Score", "Accuracy", "ROC-AUC"]
    lr_vals = [lr_metrics.get(k, 0.0) for k in metric_keys]
    gcn_vals = [gcn_metrics.get(k, 0.0) for k in metric_keys]

    x = np.arange(len(metric_keys))
    w = 0.35

    fig, ax = plt.subplots(figsize=(9, 4.5))
    b1 = ax.bar(x - w / 2, lr_vals, w, label="Logistic Regression (Graph Features)", color="#4C78A8")
    b2 = ax.bar(x + w / 2, gcn_vals, w, label="2-Layer GCN (Node Features + Graph)", color="#F58518")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("Score")
    ax.set_title("Clean Validation Performance: Logistic Regression vs. GCN", fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_gcn_curve(history: list, best_epoch: int, out_path: str) -> None:
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(df["epoch"], df["train_loss"], label="Train Loss")
    axes[0].plot(df["epoch"], df["val_loss"], label="Validation Loss")
    axes[0].axvline(best_epoch, color="red", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
    axes[0].set_title("GCN Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(df["epoch"], df["val_f1"], color="#F58518", label="Validation F1 (Bot)")
    axes[1].axvline(best_epoch, color="red", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
    axes[1].set_title("GCN Validation F1-Score")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1-Score")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: Bot Detection Models (LR + GCN)")
    parser.add_argument("--data-dir", default="../data/processed", help="Phase 1 processed data folder")
    parser.add_argument(
        "--graph-features",
        default="../graph_features.csv",
        help="Path to Phase 2 graph_features.csv",
    )
    parser.add_argument("--out-dir", default="outputs", help="Output directory for models, metrics, and plots")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    print("[1/6] Loading Phase 1 processed data & Phase 2 graph features (read-only)...")
    data = load_processed_data(args.data_dir, args.graph_features)
    gf = data["graph_features_df"]
    print(
        f"  Nodes={len(data['nodes_df'])}, Edges={len(data['edges_df'])}, "
        f"NodeFeatures={data['node_features'].shape}, GraphFeatures={gf.shape}"
    )
    print(
        f"  Splits: train={len(data['train_ids'])}, val={len(data['val_ids'])}, test={len(data['test_ids'])}"
    )

    # -----------------------------------------------------------------
    # 2) Logistic Regression
    # -----------------------------------------------------------------
    print("\n[2/6] Tuning & training Logistic Regression (Graph Features)...")
    lr_bundle, lr_val_metrics, lr_tuning_df = tune_lr(
        graph_features_df=gf,
        train_ids=data["train_ids"],
        train_labels=data["train_labels"],
        val_ids=data["val_ids"],
        val_labels=data["val_labels"],
        seed=SEED,
    )
    lr_tuning_df.to_csv(os.path.join(args.out_dir, "lr_tuning.csv"), index=False)
    lr_path = os.path.join(args.out_dir, "lr_bundle.joblib")
    save_lr_bundle(lr_bundle, lr_path)

    # Feature importance (standardized coefficients)
    coefs = lr_bundle["model"].coef_.ravel()
    fi_df = pd.DataFrame(
        {
            "feature": lr_bundle["feature_cols"],
            "coef": coefs,
            "abs_coef": np.abs(coefs),
        }
    ).sort_values("abs_coef", ascending=False)
    fi_df.to_csv(os.path.join(args.out_dir, "lr_feature_importance.csv"), index=False)

    print("  Best LR hyperparams:", lr_bundle["hyperparams"])
    print(
        f"  LR Val -> Precision={lr_val_metrics['precision']:.4f}, "
        f"Recall={lr_val_metrics['recall']:.4f}, F1={lr_val_metrics['f1']:.4f}, "
        f"ROC-AUC={lr_val_metrics['roc_auc']:.4f}"
    )

    # -----------------------------------------------------------------
    # 3) 2-Layer GCN
    # -----------------------------------------------------------------
    print("\n[3/6] Tuning & training 2-Layer GCN (Node Features + Followers Graph)...")
    gcn_bundle, gcn_val_metrics, gcn_tuning_df = tune_gcn(
        node_features=data["node_features"],
        edges_df=data["edges_df"],
        train_ids=data["train_ids"],
        train_labels=data["train_labels"],
        val_ids=data["val_ids"],
        val_labels=data["val_labels"],
        seed=SEED,
    )
    gcn_tuning_df.to_csv(os.path.join(args.out_dir, "gcn_tuning.csv"), index=False)
    gcn_path = os.path.join(args.out_dir, "gcn_bundle.pt")
    save_gcn_bundle(gcn_bundle, gcn_path)

    print("  Best GCN hyperparams:", gcn_bundle["hyperparams"], f"(best_epoch={gcn_bundle['best_epoch']})")
    print(
        f"  GCN Val -> Precision={gcn_val_metrics['precision']:.4f}, "
        f"Recall={gcn_val_metrics['recall']:.4f}, F1={gcn_val_metrics['f1']:.4f}, "
        f"ROC-AUC={gcn_val_metrics['roc_auc']:.4f}"
    )

    # -----------------------------------------------------------------
    # 4) Verify saved bundles reload cleanly (Phase 4 sanity check)
    # -----------------------------------------------------------------
    print("\n[4/6] Verifying saved model bundles reload identically...")
    lr_reloaded = load_lr_bundle(lr_path)
    gcn_reloaded = load_gcn_bundle(gcn_path)

    lr_val_check, lr_val_pred, lr_val_prob = evaluate_lr(lr_reloaded, gf, data["val_ids"], data["val_labels"])
    gcn_val_check, gcn_val_pred, gcn_val_prob = evaluate_gcn(
        gcn_reloaded, data["node_features"], data["edges_df"], data["val_ids"], data["val_labels"]
    )
    assert abs(lr_val_check["f1"] - lr_val_metrics["f1"]) < 1e-12, "LR reload mismatch!"
    assert abs(gcn_val_check["f1"] - gcn_val_metrics["f1"]) < 1e-12, "GCN reload mismatch!"
    print("  Reload verification passed (exact match for both LR and GCN).")

    # Also evaluate on Train split (for overfitting check)
    lr_train_metrics, _, _ = evaluate_lr(lr_reloaded, gf, data["train_ids"], data["train_labels"])
    gcn_train_metrics, _, _ = evaluate_gcn(
        gcn_reloaded, data["node_features"], data["edges_df"], data["train_ids"], data["train_labels"]
    )

    # Generate predictions for hidden test_ids (test labels remain unseen)
    lr_test_pred, lr_test_prob = predict_lr(lr_reloaded, gf, data["test_ids"])
    gcn_test_pred, gcn_test_prob = predict_gcn(gcn_reloaded, data["node_features"], data["edges_df"], data["test_ids"])

    # -----------------------------------------------------------------
    # 5) Save predictions, false positives analysis, and summary tables
    # -----------------------------------------------------------------
    print("\n[5/6] Exporting metrics, predictions, and false-positive analysis...")
    val_pred_df = pd.DataFrame(
        {
            "Id": data["val_ids"],
            "true_label": data["val_labels"],
            "lr_pred": lr_val_pred,
            "lr_prob": np.round(lr_val_prob, 6),
            "gcn_pred": gcn_val_pred,
            "gcn_prob": np.round(gcn_val_prob, 6),
        }
    )
    val_pred_df.to_csv(os.path.join(args.out_dir, "val_predictions.csv"), index=False)

    test_pred_df = pd.DataFrame(
        {
            "Id": data["test_ids"],
            "lr_pred": lr_test_pred,
            "lr_prob": np.round(lr_test_prob, 6),
            "gcn_pred": gcn_test_pred,
            "gcn_prob": np.round(gcn_test_prob, 6),
        }
    )
    test_pred_df.to_csv(os.path.join(args.out_dir, "test_predictions.csv"), index=False)

    # False positives (Human accounts misclassified as Bot)
    fp_df = val_pred_df[
        (val_pred_df["true_label"] == 0) & ((val_pred_df["lr_pred"] == 1) | (val_pred_df["gcn_pred"] == 1))
    ].merge(gf[["Id"] + GRAPH_FEATURE_COLS], on="Id", how="left")
    fp_df.to_csv(os.path.join(args.out_dir, "false_positives_val.csv"), index=False)

    comparison_df = pd.DataFrame(
        [
            {
                "model": "Logistic Regression (Graph Features)",
                "split": "validation_clean",
                "precision": round(lr_val_metrics["precision"], 4),
                "recall": round(lr_val_metrics["recall"], 4),
                "f1": round(lr_val_metrics["f1"], 4),
                "accuracy": round(lr_val_metrics["accuracy"], 4),
                "roc_auc": round(lr_val_metrics["roc_auc"], 4),
                "pr_auc": round(lr_val_metrics["pr_auc"], 4),
                "tn": lr_val_metrics["tn"],
                "fp": lr_val_metrics["fp"],
                "fn": lr_val_metrics["fn"],
                "tp": lr_val_metrics["tp"],
            },
            {
                "model": "2-Layer GCN (Node Features + Graph)",
                "split": "validation_clean",
                "precision": round(gcn_val_metrics["precision"], 4),
                "recall": round(gcn_val_metrics["recall"], 4),
                "f1": round(gcn_val_metrics["f1"], 4),
                "accuracy": round(gcn_val_metrics["accuracy"], 4),
                "roc_auc": round(gcn_val_metrics["roc_auc"], 4),
                "pr_auc": round(gcn_val_metrics["pr_auc"], 4),
                "tn": gcn_val_metrics["tn"],
                "fp": gcn_val_metrics["fp"],
                "fn": gcn_val_metrics["fn"],
                "tp": gcn_val_metrics["tp"],
            },
        ]
    )
    comparison_df.to_csv(os.path.join(args.out_dir, "clean_comparison.csv"), index=False)

    clean_results = {
        "seed": SEED,
        "note": "Test labels are hidden in MGTAB_Processed.zip; clean metrics reported on val_ids (n=1020), and test_predictions.csv is exported for Phase 6.",
        "logistic_regression": {
            "hyperparams": lr_bundle["hyperparams"],
            "train_metrics": lr_train_metrics,
            "val_metrics": lr_val_metrics,
            "test_predicted_bot_rate": float(lr_test_pred.mean()),
        },
        "gcn": {
            "hyperparams": gcn_bundle["hyperparams"],
            "best_epoch": gcn_bundle["best_epoch"],
            "train_metrics": gcn_train_metrics,
            "val_metrics": gcn_val_metrics,
            "test_predicted_bot_rate": float(gcn_test_pred.mean()),
        },
        "false_positives_summary": {
            "lr_fp_count": int(lr_val_metrics["fp"]),
            "gcn_fp_count": int(gcn_val_metrics["fp"]),
            "both_fp_count": int(((val_pred_df["true_label"] == 0) & (val_pred_df["lr_pred"] == 1) & (val_pred_df["gcn_pred"] == 1)).sum()),
        },
    }
    with open(os.path.join(args.out_dir, "clean_results.json"), "w") as fh:
        json.dump(clean_results, fh, indent=2)

    # -----------------------------------------------------------------
    # 6) Plots
    # -----------------------------------------------------------------
    print("\n[6/6] Generating plots...")
    plot_confusion_matrices(lr_val_metrics, gcn_val_metrics, os.path.join(args.out_dir, "confusion_matrices.png"))
    plot_model_comparison(lr_val_metrics, gcn_val_metrics, os.path.join(args.out_dir, "model_comparison.png"))
    plot_gcn_curve(gcn_bundle["history"], gcn_bundle["best_epoch"], os.path.join(args.out_dir, "gcn_training_curve.png"))

    print(f"\nPhase 3 completed in {time.time() - t0:.1f}s. Outputs saved to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
