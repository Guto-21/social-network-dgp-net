# DGP-Net: Dynamic Graph-Coupled Propagation Network for Negative Information Governance

This repository contains the public version of an undergraduate research project on social-network negative information detection and intervention. The project builds an end-to-end pipeline that combines LLM-based fine-grained emotion extraction, dynamic graph neural networks, and recommendation-based intervention.

> Full raw social-media data, processed graph tensors, model checkpoints, complete training histories, and API keys are not included because of privacy, licensing, and file-size considerations.

## Project Overview

Negative information on social media can spread rapidly through reposting chains and user interactions. A pure text classifier may miss propagation patterns, while a pure graph model may ignore psychological signals contained in short posts. This project proposes **DGP-Net**, a dynamic graph-coupled framework that jointly models:

- post-level text and emotion signals;
- user profile and engagement features;
- parent-child repost relations and propagation topology;
- intervention decisions for high-risk nodes.

The system has two layers:

1. **Detection layer**: identify high-risk negative information nodes using user/profile features, LLM-generated nine-dimensional emotion vectors, and graph propagation structure.
2. **Intervention layer**: trigger intervention for high-risk nodes and recommend positive content through vector inversion, item-based collaborative filtering, and DQN-based action selection.

## Data Structure

The original dataset is organized by propagation events.

```text
data/raw/
├── events.txt
└── posts/
    ├── <event_id>.json
    └── ...
```

### `events.txt`

Each line represents an event-level propagation graph:

```text
eid:<event_id>    label:<0_or_1>    <post_id_1> <post_id_2> ...
```

- `eid`: event ID;
- `label`: event-level label;
- the post ID list: nodes belonging to the propagation event.

### `posts/*.json`

Each post object contains text, user profile fields, engagement statistics, timestamps, and repost parent-child relations. Key fields include:

```text
id, uid, text, original_text, parent, reposts_count, comments_count,
attitudes_count, followers_count, friends_count, verified, gender, t
```

The `parent` field is used to construct directed propagation edges.

### `interim/llm_emotions.json`

The LLM emotion cache maps each post ID to a nine-dimensional emotion vector:

```text
anxiety, depression, anger, fear, sadness, disgust, shame, envy, fatigue
```

In the original runtime output, this file was stored as a post-ID-to-serialized-JSON mapping. The public repository provides anonymized examples under `sample_data/interim/`.

## Method

```text
Raw event and post JSON files
        ↓
Parse text, user profile, and parent-child repost relation
        ↓
Generate or load LLM-based nine-dimensional emotion vectors
        ↓
Build event-level propagation graphs
        ↓
Train DGP-Net for negative propagation risk detection
        ↓
Select high-risk nodes
        ↓
Recommend positive content and choose intervention action
```

### DGP-Net Architecture

DGP-Net combines:

- **BiGCN** for bidirectional propagation modeling;
- **GAT / GraphSAGE** for neighborhood aggregation;
- **MLP classifier** for node-level negative propagation probability;
- **ablation switches** for testing BiGCN, attention, and emotion features.

### Intervention Module

The intervention module includes:

- threshold calculation based on predicted risk and node influence;
- emotion-vector inversion to search for counter-emotional positive content;
- item-based collaborative filtering for candidate item retrieval;
- DQN action selection for intervention strategy choice.

## Repository Structure

```text
.
├── main.py                    # End-to-end entry point
├── train.py                   # DGP-Net training loop
├── evaluate.py                # Evaluation and intervention pipeline
├── run_ablation.py            # Ablation experiments
├── requirements.txt
├── config/
│   ├── experiments.yaml       # Model, training, data, and intervention settings
│   └── .env.example           # API-key template; do not commit real keys
├── prompts/                   # LLM emotion scoring prompts
├── src/
│   ├── data_process/          # JSON parsing, LLM emotion extraction, graph building
│   ├── models/                # DGP-Net and baseline models
│   ├── intervention/          # Threshold, vector inversion, ItemCF, DQN
│   └── utils/                 # Logging, metrics, LLM response parser
├── sample_data/               # Synthetic sample data for format demonstration
├── results/                   # Lightweight public result summaries
├── docs/                      # Project notes and data documentation
├── data/                      # Local data directory, ignored by Git
└── checkpoints/               # Local checkpoints, ignored by Git
```

## Reported Results

The final report records the following dataset and performance summary:

| Item | Value |
|---|---:|
| Propagation graphs | 150 |
| Raw posts | 126,706 |
| Valid samples | 126,447 |
| Reported Accuracy | 0.9576 |
| Reported AUC | 0.88 |
| Reported AP | 0.9928 |
| Average predicted negative probability of targeted high-risk nodes | 0.9999 |

A lightweight summary is stored in `results/metrics_summary.json`.

## Ablation Results

The original `results/ablation/` directory contained five model variants:

```text
DGP-Net_Full
w_o_BiGCN
w_o_GAT
w_o_Emotion
Baseline_(GCN+SAGE)
```

The public repository excludes per-variant `.pt` checkpoints and full training logs, but keeps `results/ablation/ablation_summary.json` and `results/ablation/ablation_summary.csv`.

| Variant | AUC | AP | Loss |
|---|---:|---:|---:|
| DGP-Net Full | 0.7074 | 0.9889 | 0.0133 |
| w/o BiGCN | 0.7775 | 0.9916 | 0.0133 |
| w/o GAT | 0.8637 | 0.9949 | 0.0134 |
| w/o Emotion | 0.7467 | 0.9906 | 0.0133 |
| Baseline (GCN+SAGE) | 0.7821 | 0.9916 | 0.0116 |

These results should be interpreted as model diagnostics rather than a simple ranking. In the current split, some simplified variants outperform the full model on AUC, while all variants maintain high AP under the imbalanced test setting. This suggests that the framework is useful for high-risk-node screening, but module contributions remain sensitive to graph construction and data split.

## Intervention Output

The public repository keeps a small sample intervention log:

```text
results/samples/intervention_log_sample.csv
```

Each row contains:

```text
graph_idx, node_idx, prob, recommended_items, scores, dqn_action
```

In the prototype, high-risk nodes often receive predicted negative propagation probabilities close to 0.9999. Recommendation scores in the sample log are mainly used to demonstrate the pipeline, and future work should improve positive-item representations and content-level similarity scoring.

## Installation

```bash
pip install -r requirements.txt
```

PyTorch Geometric may require installation commands specific to your CUDA and PyTorch versions. Please follow the official PyTorch Geometric installation guide when necessary.

## Usage

Run the full pipeline:

```bash
python main.py
```

Skip data processing when processed graphs already exist:

```bash
python main.py --skip-data
```

Run ablation experiments:

```bash
python main.py --ablation
```

Evaluate a trained model:

```bash
python main.py --eval-only
```

## Data and Checkpoint Availability

The following files are intentionally excluded from this public version:

- full raw social-media text data;
- real user IDs, locations, profile fields, and repost chains;
- full LLM emotion cache;
- processed graph tensors;
- model checkpoints such as `dgp_net_best.pt`;
- detailed runtime logs.

Only synthetic samples, source code, prompts, configuration files, documentation, and lightweight summary metrics are included.

## Academic Use

This repository is for academic portfolio and research demonstration purposes only. It should not be used as an automated moderation system without human review, dataset auditing, and deployment-specific safety checks.
