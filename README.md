<div align="center">

# DyHist

### Query-Aware Historical Dynamics Modeling for Temporal Knowledge Graph Extrapolation

**Findings of EMNLP 2026**

[Method](#method-at-a-glance) | [Results](#results) | [Installation](#installation) | [Evaluation](#evaluate-the-released-model) | [Training](#train-from-scratch)

</div>

DyHist predicts future facts in temporal knowledge graphs by distinguishing
**what changed recently** from **what remains reliable in longer history**.
Instead of compressing all historical snapshots into one state, DyHist selects
query-relevant recent and medium-range evidence, models their deviation, and
calibrates candidate scores with a relation-aware dynamic historical prior.

<p align="center">
  <img src="assets/motivation.png" width="96%" alt="Motivation for separating recent evidence and medium-range context">
</p>

For a future query such as `(Iran, Engage in diplomatic cooperation, ?, t)`,
recent snapshots and earlier context can point to different candidates. Treating
them uniformly can overemphasize a newly frequent entity or suppress a stable,
query-relevant pattern. DyHist assigns these signals different roles.

## Method at a glance

<p align="center">
  <img src="assets/framework.png" width="98%" alt="DyHist architecture">
</p>

Given historical snapshots before query time `t`, DyHist follows five stages:

1. **Temporal graph encoding.** An RGCN-GRU encoder produces evolving entity
   states for each snapshot. The query representation is constructed from the
   subject and relation embeddings.
2. **Query-aware snapshot description.** Each candidate snapshot receives a
   compact descriptor covering query relevance, temporal lag, local variation,
   consistency with the latest state, and relation-context relevance.
3. **Policy-based dual-window selection.** Two role-specific policies select a
   recent window for near-query dynamics and a medium window for earlier
   contextual evidence. Query-guided temporal aggregation summarizes each
   window, followed by gated fusion.
4. **Fast-slow residual injection.** DyHist explicitly computes the deviation
   between short-term evidence and the fused historical context, then injects
   this residual through a learned gate. This preserves useful local changes
   without discarding the stable context.
5. **Dynamic historical prior.** Time-decayed subject-relation recurrence,
   recent support trends, and a learnable relation-specific strength form a
   candidate-level bias. The bias calibrates decoder logits rather than acting
   as a hard copy rule.

The central computations are:

```text
h_local = gate(h_recent, h_medium)
delta   = h_short - h_local
h_final = h_local + sigmoid_gate(h_local, delta) * delta

support(o) = sum_tau exp(-gamma * (t - tau)) * I[(s, r, o) in G_tau]
bias(o)    = beta_r * [log(1 + support(o)) + rho * recent_trend(o)]
score(o)   = neural_logit(o) + bias(o)
```

Training combines timestamp-level entity prediction with policy-gradient
learning for the dual-window selector. During inference, top-ranked snapshots
are selected deterministically.

## Results

Time-aware filtered results reported in the paper (`%`):

| Dataset | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| ICEWS14 | **54.03** | **43.25** | **60.01** | **74.49** |
| ICEWS18 | **40.30** | **28.85** | **45.59** | **62.59** |
| ICEWS05-15 | **61.07** | **50.46** | **67.67** | **81.10** |
| GDELT | **25.53** | **16.16** | **28.08** | **45.19** |

This repository currently includes the ICEWS14 checkpoint and its exact
evaluation record. The stored run gives MRR `0.5403415561`, Hits@1
`0.4325057864`, Hits@3 `0.6001899838`, and Hits@10 `0.7449464202`.

## Repository layout

```text
assets/                  Paper figures used in this README
checkpoints/             Released ICEWS14 checkpoint
configs/                 Exact architecture and hyperparameters
data/                    Local dataset mount point (data not included)
results/                 Reference evaluation record
scripts/                 Training and evaluation entry points
src/                     DyHist model and training program
rgcn/                    Relational graph layers and utilities
```

## Installation

DyHist requires Python 3.9+, PyTorch, and a DGL build compatible with the
installed PyTorch/CUDA version.

```bash
git clone https://github.com/AONE-NLP/DyHist.git
cd DyHist
pip install -r requirements.txt
```

## Data

Raw datasets and generated history caches are not redistributed. Point
`DATA_ROOT` to a directory with the following layout:

```text
DATA_ROOT/ICEWS14/
  train.txt
  valid.txt
  test.txt
  stat.txt
  e-w-graph.txt
  his_graph_inv/
```

Each fact file contains integer-ID quadruples in the form
`(subject, relation, object, timestamp)`. The same layout can be used for
`ICEWS18`, `ICEWS05-15`, and `GDELT`.

## Evaluate the released model

```bash
DATA_ROOT=/path/to/data \
GPU_ID=0 \
bash scripts/evaluate_icews14_5403.sh
```

The script loads `checkpoints/dyhist_icews14_5403.pt` and writes a fresh JSONL
record under `outputs/ICEWS14/`.

## Train from scratch

```bash
DATA_ROOT=/path/to/data \
GPU_ID=0 \
bash scripts/train.sh ICEWS14
```

The release preset uses Adam for up to 80 epochs and selects the checkpoint
with the best validation MRR. Principal settings are:

| Setting | Value |
| --- | --- |
| Embedding / hidden dimension | 200 |
| RGCN layers / bases | 2 / 100 |
| Local history length | 10 |
| Recent / medium / fast windows | 3 / 3 / 2 |
| Learning rate | 0.001 |
| Dropout | 0.2 |
| Policy loss weight / temperature | 0.01 / 0.7 |
| Prior strength / decay / trend | 0.11 / 0.15 / 0.6 |
| Random seed | 3407 |

Training results can vary slightly across PyTorch, DGL, CUDA, and GPU versions.
The released checkpoint is provided for direct verification of the ICEWS14
result.

## Citation

Citation metadata will be updated when the Findings of EMNLP 2026 proceedings
become available.

```bibtex
@inproceedings{dyhist2026,
  title     = {DyHist: Query-Aware Historical Dynamics Modeling for Temporal Knowledge Graph Extrapolation},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  year      = {2026}
}
```
