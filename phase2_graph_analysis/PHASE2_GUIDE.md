# Phase 2 – Graph Analysis & Gephi (Daniel Antoun)

## 0. Schema found in the uploaded files
| File | Columns | Notes |
|---|---|---|
| nodes.csv | `Id` | 10,199 nodes, IDs 0..10198, no labels inside |
| edges.csv | `Source, Target, Type, Weight` | 308,120 rows, all `Directed`, Weight = 1.0, no duplicates, no self-loops, all IDs valid |
| train_labels.csv / val_labels.csv | `Id, Label` | 1 = bot, 0 = human. Test labels are NOT provided (hidden) |
| splits.npz | `train_ids, val_ids, test_ids` | 6119 / 1020 / 3060 |
| features.npy | 10199 x 788 | node features (Phase 3, not used here) |

**Assumptions (editable at the top of `graph_analysis.py`)**
* Edge = `Source -> Target`, read as "Source follows Target" (verify with Phase 1 / MGTAB docs).
* Degree + PageRank use the **directed** graph. Betweenness, closeness, clustering, communities use the **undirected projection** (a tie in either direction = one tie).
* 1,767 nodes have no edges at all; they are kept (features = 0) so Phase 3 gets a row for every account.

## 1. Concepts in simple words
* **Density** – share of possible links that exist. Low = sparse network.
* **Connected component** – a group where everyone can reach everyone. *Weak* ignores direction; *strong* follows it. Isolated nodes are components of size 1.
* **Degree** – number of links. In-degree = followers, out-degree = accounts followed.
* **PageRank** – importance based on being followed by important accounts.
* **Betweenness** – how often an account sits on shortest paths between others (a "bridge"). Approximated with k=500 sampled sources for speed.
* **Closeness** – how near an account is to everyone else (Wasserman–Faust version, valid for disconnected graphs).
* **Clustering coefficient** – how many of my neighbours also know each other (tight clique = high).
* **Community / Louvain** – groups with many internal links and few outside links. **Modularity** (0–1) measures how good that split is; > 0.3 is meaningful.

## 2. Files
| File | Purpose |
|---|---|
| `graph_analysis.py` | everything; `compute_graph_features(nodes_df, edges_df)` is the reusable function |
| `phase4_example.py` | shows Sama how to perturb edges, recompute features, export Gephi files |
| `outputs/graph_features.csv` | **for Phase 3** – one row per node. Use `MODEL_FEATURE_COLS` from the script as LR inputs (`community_id` is an arbitrary label – do not use it as a number) |
| `outputs/graph_summary.md/.json`, `community_summary.csv` | graph + community statistics for the report |
| `outputs/distributions_original.png` | degree / community-size plots |
| `outputs/gephi_nodes_original.csv`, `gephi_edges_original.csv`, `graph_original.gexf` | Gephi inputs (2,400-node visual subset, fixed positions) |
| `outputs/viz_node_ids.csv`, `layout_positions.csv` | the fixed node subset + coordinates that Phase 4 must reuse |

Run: `pip install pandas numpy networkx scipy matplotlib tabulate` then put nodes.csv, edges.csv, train_labels.csv, val_labels.csv next to the script and run `python graph_analysis.py` (~2 min).

## 3. Gephi step by step
Gephi 0.10.x. The GEXF route is recommended because it carries the **fixed x/y positions**.

1. **File > Open** `graph_original.gexf`. Import report: Graph Type = *Directed*, then OK (new workspace).
2. **Do NOT run a layout** (positions are already fixed – this is what makes before/after comparable). If you prefer your own layout: run *ForceAtlas 2* once (Scaling 10, Gravity 1, Prevent Overlap, ~60 s) on the original, then keep that workspace and never re-run layout.
3. **Appearance > Nodes > Color > Partition**: choose `community_id` (Palette > Generate, uncheck "Limit number of colors", seed fixed, **Save the palette** via Palette > Save). Second view: partition `bot_label` (bot = red, human = blue, unknown = grey).
4. **Appearance > Nodes > Size > Ranking**: attribute `pagerank` (or `total_degree`), Min 4 – Max 30. Write the same Min/Max in the report.
5. **Edges**: color grey, opacity ~15 %, Weight scale 0.1. Bottom bar: turn on "Show node labels" = off.
6. **Statistics tab** (optional, to show Gephi agrees): Run Average Degree, Modularity (resolution 1.0), Connected Components, PageRank. Report Gephi's modularity next to Python's (they can differ slightly).
7. **Data Laboratory** to inspect/export tables (nodes table already holds all computed features).
8. **Preview tab**: Presets "Default", Edge thickness 0.5, Edge opacity 20, Node border 0, Show Labels off, Background white. Click **Refresh**, then **Export: SVG/PDF/PNG** (PNG: Width 4000, Height 4000 via the Export dialog Options).
9. **File > Save as** `phase2_original.gephi`; **File > Export > Graph file** (GEXF) of the Gephi-processed graph.

### Keeping Phase 4 comparable
* Same `viz_node_ids.csv` + `layout_positions.csv` (generated once; `export_gephi()` reads the cached coordinates).
* Open `graph_perturbed_*.gexf` in the same Gephi window **in a new workspace** and re-apply: same palette file, same size ranking (`pagerank`, 4–30), same Preview preset, same export resolution.
* Color Phase 4 edges by the `change` attribute: Appearance > Edges > Color > Partition > `change` (kept = grey, added = green, removed = red).
* Because the communities are recomputed on the perturbed graph, community IDs are numbered by size. Colors can swap between before/after – color the perturbed graph by the **original** community instead if you want to show node migration (add `orig_community` column).

## 4. Findings worth putting in the report (train+val labels, descriptive only)
* 10,199 nodes, 308,120 directed edges (231,829 undirected ties), density 0.0030, reciprocity 0.495.
* 1,767 isolated nodes; giant weak component = 8,398 nodes (82.3 %); diameter ≈ 9.
* Louvain: 1,791 groups, modularity 0.561; 4 big communities (4,334 / 1,990 / 1,097 / 850) + tiny ones (almost all are isolated nodes).
* **Bots look structurally different**: labelled bots have median total degree 2 vs 15 for humans, median out-degree 0 vs 6, and 28 % of them are isolated vs 13 %. Bot-to-bot edges are only 0.09 % of labelled edges.
* Consequence for Phase 3/4: degree-type features may be very strong and, for the same reason, random edge changes that connect isolated accounts can change predictions. In our 5 % perturbation test the number of communities fell from 1,791 to 111, because random added edges link isolated nodes.
* Caveat: "bot" = expert label, not proof of malicious behaviour; isolated humans (lurkers) may look like bots to a structure-only model.
