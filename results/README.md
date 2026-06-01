# Results Directory

This public version keeps only lightweight result summaries and sample logs.

## Included files

```text
results/
├── metrics_summary.json
├── ablation/
│   ├── ablation_summary.json
│   └── ablation_summary.csv
├── figures/
│   ├── ablation_auc_ap.png
│   └── ablation_loss.png
└── samples/
    ├── training_history_sample.json
    └── intervention_log_sample.csv
```

## Excluded files

The original project output also contained per-variant model checkpoints and full training histories:

```text
results/ablation/<variant>/dgp_net_best.pt
results/ablation/<variant>/training_history.json
```

These files are excluded from the public repository because they are large runtime artifacts. The summary files above are sufficient to understand the experimental design and reported metrics.

## Interpretation note

The ablation results should be read as model diagnostics rather than a simple ranking. In the current split, some simplified variants report higher AUC than the full model, while all variants maintain high AP under the imbalanced test setting. This suggests that the system is more suitable for high-risk-node screening and research demonstration than direct automated moderation.
