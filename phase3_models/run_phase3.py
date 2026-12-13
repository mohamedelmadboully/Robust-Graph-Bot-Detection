import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phase3_models.models import (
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
from project_data import ROOT, graph_features_path, processed_dir


def plot_confusion_matrices(lr_metrics, gcn_metrics, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    items = [
        ("Logistic Regression (Graph Features)", np.array(lr_metrics["confusion_matrix"])),
        ("2-Layer GCN (Node Features + Graph)", np.array(gcn_metrics["confusion_matrix"])),
    ]
    for ax, (title, cm) in zip(axes, items):
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Human (0)", "Bot (1)"])
        ax.set_yticklabels(["Human (0)", "Bot (1)"])
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                pct = 100.0 * cm[i, j] / max(cm[i].sum(), 1)
                ax.text(
                    j, i, f"{cm[i, j]}\n({pct:.1f}%)",
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=10, fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.suptitle(f"Clean Validation Confusion Matrices (n = {items[0][1].sum():,})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_model_comparison(lr_metrics, gcn_metrics, out_path):
    keys = ["precision", "recall", "f1", "accuracy", "roc_auc"]
    labels = ["Precision", "Recall", "F1-Score", "Accuracy", "ROC-AUC"]
    x, w = np.arange(len(keys)), 0.35

    fig, ax = plt.subplots(figsize=(9, 4.5))
    b1 = ax.bar(x - w / 2, [lr_metrics.get(k, 0.0) for k in keys], w, label="Logistic Regression (Graph Features)", color="#4C78A8")
    b2 = ax.bar(x + w / 2, [gcn_metrics.get(k, 0.0) for k in keys], w, label="2-Layer GCN (Node Features + Graph)", color="#F58518")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_title("Clean Validation Performance: Logistic Regression vs. GCN", fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_gcn_curve(history, best_epoch, out_path):
    df = pd.DataFrame(history)
    _, axes = plt.subplots(1, 2, figsize=(11, 4))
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


def main():
    parser = argparse.ArgumentParser(description="Phase 3: Bot Detection Models (LR + GCN)")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--graph-features", default=str(graph_features_path()))
    parser.add_argument("--out-dir", default=str(ROOT / "phase3_models/outputs"))
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    data = load_processed_data(args.data_dir or processed_dir(), args.graph_features)
    gf = data["graph_features_df"]

    lr_bundle, lr_val_metrics, lr_tuning_df = tune_lr(
        gf, data["train_ids"], data["train_labels"], data["val_ids"], data["val_labels"], seed=SEED
    )
    lr_tuning_df.to_csv(os.path.join(args.out_dir, "lr_tuning.csv"), index=False)
    lr_path = os.path.join(args.out_dir, "lr_bundle.joblib")
    save_lr_bundle(lr_bundle, lr_path)

    coefs = lr_bundle["model"].coef_.ravel()
    pd.DataFrame({"feature": lr_bundle["feature_cols"], "coef": coefs, "abs_coef": np.abs(coefs)}).sort_values(
        "abs_coef", ascending=False
    ).to_csv(os.path.join(args.out_dir, "lr_feature_importance.csv"), index=False)
    print(f"LR Val F1={lr_val_metrics['f1']:.4f} | hyperparams={lr_bundle['hyperparams']}")

    gcn_bundle, gcn_val_metrics, gcn_tuning_df = tune_gcn(
        data["node_features"], data["edges_df"], data["train_ids"], data["train_labels"],
        data["val_ids"], data["val_labels"], seed=SEED,
    )
    gcn_tuning_df.to_csv(os.path.join(args.out_dir, "gcn_tuning.csv"), index=False)
    gcn_path = os.path.join(args.out_dir, "gcn_bundle.pt")
    save_gcn_bundle(gcn_bundle, gcn_path)
    print(f"GCN Val F1={gcn_val_metrics['f1']:.4f} | best_epoch={gcn_bundle['best_epoch']}")

    lr_reloaded = load_lr_bundle(lr_path)
    gcn_reloaded = load_gcn_bundle(gcn_path)
    _, lr_val_pred, lr_val_prob = evaluate_lr(lr_reloaded, gf, data["val_ids"], data["val_labels"])
    _, gcn_val_pred, gcn_val_prob = evaluate_gcn(
        gcn_reloaded, data["node_features"], data["edges_df"], data["val_ids"], data["val_labels"]
    )
    lr_train_metrics, _, _ = evaluate_lr(lr_reloaded, gf, data["train_ids"], data["train_labels"])
    gcn_train_metrics, _, _ = evaluate_gcn(
        gcn_reloaded, data["node_features"], data["edges_df"], data["train_ids"], data["train_labels"]
    )
    lr_test_pred, lr_test_prob = predict_lr(lr_reloaded, gf, data["test_ids"])
    gcn_test_pred, gcn_test_prob = predict_gcn(gcn_reloaded, data["node_features"], data["edges_df"], data["test_ids"])

    val_pred_df = pd.DataFrame({
        "Id": data["val_ids"],
        "true_label": data["val_labels"],
        "lr_pred": lr_val_pred, "lr_prob": np.round(lr_val_prob, 6),
        "gcn_pred": gcn_val_pred, "gcn_prob": np.round(gcn_val_prob, 6),
    })
    val_pred_df.to_csv(os.path.join(args.out_dir, "val_predictions.csv"), index=False)

    pd.DataFrame({
        "Id": data["test_ids"],
        "lr_pred": lr_test_pred, "lr_prob": np.round(lr_test_prob, 6),
        "gcn_pred": gcn_test_pred, "gcn_prob": np.round(gcn_test_prob, 6),
    }).to_csv(os.path.join(args.out_dir, "test_predictions.csv"), index=False)

    fp_df = val_pred_df[
        (val_pred_df["true_label"] == 0) & ((val_pred_df["lr_pred"] == 1) | (val_pred_df["gcn_pred"] == 1))
    ].merge(gf[["Id"] + GRAPH_FEATURE_COLS], on="Id", how="left")
    fp_df.to_csv(os.path.join(args.out_dir, "false_positives_val.csv"), index=False)

    def row(name, m):
        return {
            "model": name, "split": "validation_clean",
            **{k: round(m[k], 4) for k in ("precision", "recall", "f1", "accuracy", "roc_auc", "pr_auc")},
            **{k: m[k] for k in ("tn", "fp", "fn", "tp")},
        }

    pd.DataFrame([
        row("Logistic Regression (Graph Features)", lr_val_metrics),
        row("2-Layer GCN (Node Features + Graph)", gcn_val_metrics),
    ]).to_csv(os.path.join(args.out_dir, "clean_comparison.csv"), index=False)

    clean_results = {
        "seed": SEED,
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

    plot_confusion_matrices(lr_val_metrics, gcn_val_metrics, os.path.join(args.out_dir, "confusion_matrices.png"))
    plot_model_comparison(lr_val_metrics, gcn_val_metrics, os.path.join(args.out_dir, "model_comparison.png"))
    plot_gcn_curve(gcn_bundle["history"], gcn_bundle["best_epoch"], os.path.join(args.out_dir, "gcn_training_curve.png"))
    print(f"Done in {time.time() - t0:.1f}s -> {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
