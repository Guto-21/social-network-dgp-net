# Results Summary

The original experiment output contained ablation folders for five model variants:

```text
DGP-Net_Full
w_o_BiGCN
w_o_GAT
w_o_Emotion
Baseline_(GCN+SAGE)
```

Each variant originally included a model checkpoint (`dgp_net_best.pt`) and a full training log (`training_history.json`). These files are excluded from the public repository.

## Ablation summary

The public repository keeps the final ablation summary in both JSON and CSV format.

| Variant | BiGCN | GAT | Emotion | AUC | AP | Loss |
|---|---:|---:|---:|---:|---:|---:|
| DGP-Net Full | Yes | Yes | Yes | 0.7074 | 0.9889 | 0.0133 |
| w/o BiGCN | No | Yes | Yes | 0.7775 | 0.9916 | 0.0133 |
| w/o GAT | Yes | No | Yes | 0.8637 | 0.9949 | 0.0134 |
| w/o Emotion | Yes | Yes | No | 0.7467 | 0.9906 | 0.0133 |
| Baseline (GCN+SAGE) | No | No | No | 0.7821 | 0.9916 | 0.0116 |

These results show that the model can maintain high AP under an imbalanced high-risk-node screening setting. However, the full model is not uniformly best on every metric in this split. The ablation results should therefore be interpreted as evidence for model diagnostics and sensitivity analysis, not as a universal claim that more complex architecture always dominates.

## Intervention log

The intervention module records high-risk nodes and the corresponding recommendation actions:

```text
graph_idx,node_idx,prob,recommended_items,scores,dqn_action
0,0,0.999918,"[0, 1, 2, 3, 4]","[0.0, 0.0, 0.0, 0.0, 0.0]",4
```

Field meanings:

- `graph_idx`: propagation graph index;
- `node_idx`: node index within the graph;
- `prob`: predicted negative propagation probability;
- `recommended_items`: candidate positive-content item IDs;
- `scores`: item similarity / recommendation scores;
- `dqn_action`: final intervention action chosen by the DQN module.

In the current prototype, recommendation scores in the sample log are mainly used to demonstrate the intervention pipeline. Future versions should improve positive item representations and content-level similarity scoring.
