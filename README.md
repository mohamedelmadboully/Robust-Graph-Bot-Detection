# Robust Graph-Based Bot Detection

Social Network Computing final project using the MGTAB dataset (Followers graph, 10,199 accounts, 308,120 directed edges).

## Setup

Run commands from the repository root with Python 3.12:

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

## Project Structure

| Phase | Script / Notebook | Output |
| --- | --- | --- |
| 1 | `Robust_Graph_Bot_Detection.ipynb` | Processed dataset archive (`MGTAB_Processed.zip`) and splits |
| 2 | `python -m phase2_graph_analysis.graph_analysis` | Graph statistics, node features, and Gephi exports |
| 3 | `python -m phase3_models.run_phase3` | Tuned Logistic Regression and 2-Layer GCN models (`phase3_models/outputs/`) |
| 4 | `python -m phase2_graph_analysis.phase4_example` | Structural perturbation graphs (1%, 5%, 10%) and Gephi files (`phase4_outputs/`) |
| 5 | `phase5_label_poisoning.ipynb` | Label poisoning variants (5%, 10%, 20%) and validation metrics (`outputs_val/`) |
| 6 | `Phase6_Defense.ipynb` | Out-of-fold label weighting defense and test evaluation (`phase6_outputs/test/`) |

## Report and Results

- **Report**: [SNC_Report/main.pdf](SNC_Report/main.pdf) (source in `SNC_Report/main.tex`, builds with XeLaTeX or `tectonic SNC_Report/main.tex`).
- **Test results**: `phase6_outputs/test/comparison.csv` and `phase6_outputs/test/runs.csv` (140 paired runs across 2 models, 7 conditions, 5 seeds).
- **Gephi views**: `phase4_outputs/` contains the `.gexf` files and fixed-position PNG renders. To re-render the PNGs with Gephi Toolkit 0.10.1 (`gephi.jar` in root):
  ```bash
  javac -proc:none -cp gephi.jar GephiViews.java
  java -cp "gephi.jar;." GephiViews original 1pct 5pct 10pct
  ```
- **Private test labels**: Download the MGTAB ZIP from [GraphDetec/MGTAB](https://github.com/GraphDetec/MGTAB) and run `python verify_mgtab.py MGTAB.zip` to generate `data/evaluation/test_labels.csv` locally. Then set `FINAL = True` in `Phase6_Defense.ipynb` to reproduce the test evaluation.
