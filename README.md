# LOGIC2 v12

Cluster-level C2 traffic detection with dual-view spatiotemporal modeling.

## Overview

LOGIC2 detects command-and-control (C2) traffic at the **flow-cluster** level. One CSV file is one flow cluster (a bag of flows). The model performs multiple-instance learning (MIL) over flow instances, and jointly learns two complementary views of each cluster: a **temporal view** of the flow sequence and a **structural view** of the flow-relation graph. A 66-dimensional cluster behavioral feature vector is also fed in as context.

- **Temporal view (sequence branch)**: 1D CNN + sinusoidal positional encoding + Transformer + mean/max pooling, capturing the ordering and burst patterns of the logical flow sequence.
- **Structural view (graph branch)**: GATv2 over the flow-relation graph, with self-loops so single-flow clusters still propagate information.
- **Cluster context**: 66 behavioral statistics (direction, payload, timing, flow structure only; no ports, protocols, or filenames) to avoid metadata shortcuts.
- **Small-cluster branch (v12)**: an auxiliary MLP for clusters with `<= k` flows, with its own group-supervised loss. Its fusion weight is tuned on the validation set, never on the test set.

`run_logic2_v12.py` reproduces the v12 experiments (single split or K-fold cross-validation), including validation-set Platt calibration, threshold sweep, and session-weighted metrics.

## Requirements

- Python 3.8+
- `torch`, `torch-geometric` (PyG), `scikit-learn`, `numpy`, `pandas`

```bash
pip install torch torch-geometric scikit-learn numpy pandas
```

On some Windows setups, `numpy` and `pandas` must be imported before `torch_geometric` to avoid a `WinError 6714` during import; the script already does this, please keep it.

## Data format

Provide two directories, one for C2 clusters and one for benign clusters. Each directory contains one CSV per flow cluster (subdirectories are scanned recursively). Required columns:

`Source IP`, `Destination IP`, `Destination Port`, `Session ID`, `Length`, `Timestamp`, `Session Duration`

The protocol label is inferred from the filename suffix (`_http.csv`, `_tcp.csv`, `_tls1.0.csv`, ...). By default each CSV is truncated to at most 50 sessions and each session to at most 100 records (`--max-session`, `--max-records`). Parsed clusters are cached under `--cache-dir` to speed up repeated runs; use `--no-cache` to disable.

## Quick start

The default paths in the script point to the author's local machine. Override them for your own data:

```bash
python run_logic2_v12.py \
  --c2 /path/to/CSV_MTA_clusters \
  --benign /path/to/CSV_Stratosphere_clusters/2017-04-18 \
  --outdir ./results
```

K-fold cross-validation (5 folds, stratified):

```bash
python run_logic2_v12.py --c2 ... --benign ... --outdir ./results --cv 5
```

A held-out benign day can be appended to the test set only (for cross-day generalization) with `--benign-extra /path/to/another_benign_dir`.

## Key arguments

| Argument                         | Default                | Description                                                  |
| -------------------------------- | ---------------------- | ------------------------------------------------------------ |
| `--c2`, `--benign`               | (author's local paths) | C2 / benign cluster directories                              |
| `--outdir`                       | (author's local path)  | Directory for JSON results                                   |
| `--cache-dir`                    | (author's local path)  | Parsed-cluster cache directory                               |
| `--max-session`, `--max-records` | 50, 100                | Per-CSV / per-session truncation                             |
| `--pool`                         | `mean`                 | MIL pooling: `mean`, `max`, `topk`, `attention`, `lse`, `noisy_or` |
| `--cv`                           | 0                      | `0` = single split; `>1` = K-fold stratified CV              |
| `--calib`                        | `platt`                | Validation-set Platt scaling (`none` to disable)             |
| `--expert-k`                     | 2                      | Threshold `k` for the small-cluster branch (`<= k` flows)    |
| `--no-expert`                    | off                    | Disable the small-cluster branch (falls back to v11)         |
| `--epochs`, `--batch`, `--lr`    | 80, 32, 1e-3           | Training hyperparameters                                     |
| `--seed`                         | 42                     | Random seed                                                  |

Run `python run_logic2_v12.py --help` for the full list.

## Output

- `v12_summary*.json`: configuration, validation AUC/F1, test metrics at the tuned threshold and at 0.5, session-weighted metrics, and the small-cluster branch fusion weight.
- `v12_cluster_preds*.json`: per-cluster label, probability, and prediction (single-split mode only).

## Notes

All metrics are computed at the **cluster** level (one CSV = one sample). The test set is never used for threshold tuning or branch fusion; those are fit on the validation split only.
