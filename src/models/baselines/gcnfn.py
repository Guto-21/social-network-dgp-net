"""
models/baselines/gcnfn.py
GCN-FN 基线（Graph Convolutional Networks for Fake News Detection）
用于消融实验对比
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data


class GCNFN_Baseline(nn.Module):
    """
    GCN-FN：标准 GCN + 全图池化 + 分类头
    """
    def __init__(self, input_dim: int = 128, hidden_dim: int = 128, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, data: Data) -> torch.Tensor:
        x, edge_index = data.x, data.edge_index
        
        x = F.relu(self.conv1(x, edge_index))
        x = self.dropout(x)
        x = F.relu(self.conv2(x, edge_index))
        
        return self.classifier(x)
