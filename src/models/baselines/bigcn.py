"""
models/baselines/bigcn.py
BiGCN 基线模型（原版，不含九维情感特征）
用于消融实验对比
参考：Bian et al., "Rumor Detection on Social Media with Bi-Directional Graph Convolutional Networks"
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data


class BiGCN_Baseline(nn.Module):
    """
    原版 BiGCN 基线（无情感特征增强）。
    仅使用传播图拓扑进行谣言检测。
    """
    def __init__(self, input_dim: int = 128, hidden_dim: int = 128, dropout: float = 0.5):
        super().__init__()
        self.gcn_fwd1 = GCNConv(input_dim, hidden_dim)
        self.gcn_bwd1 = GCNConv(input_dim, hidden_dim)
        self.gcn_fwd2 = GCNConv(hidden_dim * 2, hidden_dim)
        self.gcn_bwd2 = GCNConv(hidden_dim * 2, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, data: Data) -> torch.Tensor:
        x = data.x
        edge_index = data.edge_index
        edge_index_bwd = edge_index[[1, 0], :]
        
        # 第一层
        h_fwd = F.relu(self.gcn_fwd1(x, edge_index))
        h_bwd = F.relu(self.gcn_bwd1(x, edge_index_bwd))
        h1 = torch.cat([h_fwd, h_bwd], dim=-1)
        h1 = self.dropout(h1)
        
        # 第二层
        h_fwd2 = F.relu(self.gcn_fwd2(h1, edge_index))
        h_bwd2 = F.relu(self.gcn_bwd2(h1, edge_index_bwd))
        h2 = torch.cat([h_fwd2, h_bwd2], dim=-1)
        
        return self.classifier(h2)
