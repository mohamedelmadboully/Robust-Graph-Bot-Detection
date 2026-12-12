# Phase 3 — Bot Detection Models (Clean Baseline & GCN)

**Author:** Rashad Sameh  
**Project:** Robust Graph-Based Bot Detection in Social Networks (MGTAB — Followers Graph)  
**Inputs (Read-Only):**
- Phase 1 (`data/processed/`): `nodes.csv` (10,199 nodes), `edges.csv` (308,120 directed Followers edges), `features.npy` (`10,199 × 788` float32 node features), `splits.npz` (`6,119` train / `1,020` val / `3,060` test), `train_labels.csv`, `val_labels.csv`.
- Phase 2: `graph_features.csv` (`10,199 × 15`; using the 13 numeric columns in `GRAPH_FEATURE_COLS`, excluding `Id` and categorical `community_id`).

---

## 1. Methodology & Anti-Leakage Protocol

To ensure fair comparison and strict scientific rigor across Phases 3–6, the following rules were enforced in `models.py`:

1. **Fixed Split & Hidden Test Labels:** All training uses the fixed `train_ids` (`6,119` accounts; `26.95%` bots). Hyperparameter tuning and early stopping use `val_ids` (`1,020` accounts; `26.96%` bots) exclusively. `test_labels` are absent from `MGTAB_Processed.zip` and are never accessed; predictions on `test_ids` (`3,060` accounts) are exported to `outputs/test_predictions.csv` for Phase 6 evaluation.
2. **Leak-Free Scaling:** Both `StandardScaler` instances (for Logistic Regression and GCN) are fitted **strictly on `train_ids`** and then applied via `.transform()` to validation and test nodes.
3. **Reproducibility:** Global random seed is fixed at `SEED = 42` across Python, NumPy, scikit-learn, and PyTorch.

### Model 1 — Logistic Regression (Graph-Feature Baseline)
- **Inputs:** 13 structural features from Phase 2 (`in_degree`, `out_degree`, `total_degree`, `undirected_degree`, `reciprocal_degree`, `pagerank`, `betweenness`, `closeness`, `clustering`, `avg_neighbor_degree`, `component_size`, `community_size`, `is_isolated`).
- **Preprocessing:** Grid-searched `log1p` compression on heavy-tailed non-negative metrics + `StandardScaler` (fit on `train_ids`).
- **Tuning on Validation (`val_ids`):** Tested `use_log1p ∈ {False, True}`, `class_weight ∈ {None, "balanced"}`, and `C ∈ {0.01, 0.1, 1.0, 10.0, 100.0}`.
- **Selected Configuration:** `C = 0.1`, `class_weight = "balanced"`, `use_log1p = True`, `solver = "lbfgs"`.

### Model 2 — 2-Layer GCN (Node Features + Graph Structure)
- **Architecture:** Pure-PyTorch Kipf & Welling (2017) 2-layer Graph Convolutional Network (`788 → hidden_dim → 1` logit) using symmetric normalized adjacency with self-loops:
  $$\hat{A} = \tilde{D}^{-1/2} (A_{\text{undirected}} + I) \tilde{D}^{-1/2}$$
  Self-loops ensure that the 1,767 isolated nodes preserve their own 788-dimensional account features without division-by-zero.
- **Transductive Training:** Full graph structure enters message passing, while the `BCEWithLogitsLoss` is computed **strictly on `train_ids`**.
- **Tuning on Validation (`val_ids`):** Tested `hidden_dim ∈ {64, 128}`, `dropout ∈ {0.3, 0.5}`, `lr ∈ {0.005, 0.01}`, `weight_decay ∈ {5e-4, 1e-3}`, and `use_pos_weight ∈ {False, True}` with early stopping (`patience = 40`) on Validation Bot F1.
- **Selected Configuration:** `hidden_dim = 128`, `dropout = 0.3`, `lr = 0.005`, `weight_decay = 0.001`, `use_pos_weight = True` (`pos_weight = 2.71`), best epoch = `42`.

---

## 2. Clean Evaluation Results (`val_ids`, n = 1,020)

| Model | Precision (Bot) | Recall (Bot) | F1-Score (Bot) | Accuracy | ROC-AUC | PR-AUC | Confusion Matrix `[TN, FP; FN, TP]` |
|---|---:|---:|---:|---:|---:|---:|---|
| **Logistic Regression** (Graph Features) | 0.4577 | 0.8255 | 0.5888 | 0.6892 | 0.7881 | 0.4965 | `[[476, 269], [48, 227]]` |
| **2-Layer GCN** (Node Features + Graph) | **0.6942** | **0.8255** | **0.7542** | **0.8549** | **0.9018** | **0.7398** | `[[645, 100], [48, 227]]` |

### Generalization Check (Train vs. Validation)
- **Logistic Regression:** Train F1 = `0.5936` vs. Val F1 = `0.5888` (gap = `0.0048`).
- **2-Layer GCN:** Train F1 = `0.7807` vs. Val F1 = `0.7542` (gap = `0.0265`).  
Both models generalize cleanly with minimal overfitting.

### Key Observations
1. **Equal Recall, Major Precision Gain:** Both models detect `227 / 275` validation bots (`82.55%` Recall), but the GCN reduces False Positives by **62.8%** (`269 → 100`), raising Bot F1 by `+0.1654` (`0.5888 → 0.7542`) and ROC-AUC by `+0.1137` (`0.7881 → 0.9018`).
2. **Top Structural Signals (LR Standardized Coefficients):** `out_degree` (`-1.38`), `in_degree` (`+1.22`), `avg_neighbor_degree` (`+1.10`), `undirected_degree` (`-0.75`), and `total_degree` (`-0.68`). Accounts with very low outgoing activity and few connections are strongly associated with the bot class in the Followers graph.

---

## 3. Error Analysis — False Positives & Ethical Limitations

A critical project requirement is examining **human accounts misclassified as bots (False Positives)** and understanding why this occurs:

| Subset of True Humans (`val_ids`, n = 745) | Count | Median `total_degree` | Isolated Rate (`is_isolated = 1`) |
|---|---:|---:|---:|
| **LR False Positives** (Humans flagged as Bot) | 269 | 1.0 | **39.78%** |
| **LR True Negatives** (Humans correctly cleared) | 476 | 43.0 | **0.00%** |
| **GCN False Positives** (Humans flagged as Bot) | 100 | 2.0 | **35.00%** |
| **GCN True Negatives** (Humans correctly cleared) | 645 | 19.0 | **11.16%** |

- **Why False Positives Happen:** Inactive, newly created, or passive human "lurker" accounts have very low degree or are completely isolated in the Followers graph (`1,767` isolated nodes exist overall). Because the Logistic Regression baseline relies *solely* on graph structure, it flags almost every isolated/low-degree human as a bot (`39.8%` of its FPs are isolated vs. `0.0%` of its TNs).
- **Why GCN Helps (But Isn't Immune):** Combining the 788 account features with neighborhood aggregation allows the GCN to distinguish many low-degree humans from bots, cutting FPs from `269` to `100` (`83` of which overlap with LR's FPs). Still, low-activity humans remain the primary source of false positives.
- **Ethical / Operational Caveat:** A `Bot` prediction is a statistical risk signal based on expert-labeled patterns—**not proof of malicious intent**. Automated accounts include benign news feeds, weather alerts, and customer support handles, and false positives can unfairly penalize passive human users if used for automated suspension without human review.

---

## 4. Saved Deliverables & Team Handoff

All artifacts are saved in `phase3_models/` and `phase3_models/outputs/`:
- **Code:** `models.py` (reusable training, inference, evaluation, and save/load API), `run_phase3.py` (end-to-end runner), `team_usage_examples.py` (drop-in examples for Phases 4–6).
- **Saved Frozen Models:** `outputs/lr_bundle.joblib`, `outputs/gcn_bundle.pt` (verified to reload with exact numerical match).
- **Tables & Metrics:** `outputs/clean_results.json`, `outputs/clean_comparison.csv`, `outputs/lr_tuning.csv`, `outputs/gcn_tuning.csv`, `outputs/lr_feature_importance.csv`, `outputs/val_predictions.csv`, `outputs/test_predictions.csv`, `outputs/false_positives_val.csv`.
- **Visualizations:** `outputs/confusion_matrices.png`, `outputs/model_comparison.png`, `outputs/gcn_training_curve.png`.
