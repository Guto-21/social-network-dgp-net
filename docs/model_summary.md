# Model summary

## Problem setting

The project studies node-level negative information detection in social media propagation graphs. Each event is represented as a propagation graph. Each node contains text-derived emotion features and user/profile features. The model outputs the probability that a node is associated with high-risk negative propagation.

## DGP-Net

DGP-Net integrates three sources of information:

1. text-level psychological signals extracted by LLMs;
2. user profile and engagement features;
3. propagation topology captured by graph neural networks.

## Ablation design

The ablation experiments compare:

| Variant | Description |
|---|---|
| DGP-Net Full | Full model with BiGCN, GAT, and emotion features |
| w/o BiGCN | Removes bidirectional graph convolution |
| w/o GAT | Replaces graph attention with simpler aggregation |
| w/o Emotion | Masks nine-dimensional emotion features |
| Baseline | Simplified GCN/SAGE model |

## Intervention system

The intervention module first identifies high-risk nodes. It then constructs an opposite-direction positive emotion target through vector inversion and recommends positive content using ItemCF and DQN policy optimization.
