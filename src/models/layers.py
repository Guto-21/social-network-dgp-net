"""
models/layers.py
算子库：手写 BiGCN、GAT/GraphSAGE 组件

核心公式：
- BiGCN: 分别在顺向图 A_fwd 和逆向图 A_bwd 上做 GCN，拼接结果
- GAT: 注意力系数 a_ij = softmax(LeakyReLU(a^T [Whi || Whj]))
- GraphSAGE: h_v = σ(W · MEAN([h_v] ∪ {h_u, u∈N(v)}))
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, SAGEConv, GCNConv
from torch_geometric.utils import add_self_loops, degree
from typing import Optional


class BiGCN_Layer(nn.Module):
    """
    双向图卷积网络层。
    同时学习顺向传播路径（谣言蔓延）和逆向路径（辟谣回溯）的特征。
    
    forward graph: 原始传播方向（parent -> child）
    backward graph: 反向（child -> parent）
    """
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.5):
        super().__init__()
        self.gcn_fwd = GCNConv(in_channels, out_channels, add_self_loops=True)
        self.gcn_bwd = GCNConv(in_channels, out_channels, add_self_loops=True)
        self.linear_merge = nn.Linear(out_channels * 2, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_channels)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [N, in_channels]
            edge_index: [2, E]，顺向传播边
            
        Returns:
            H_bi: [N, out_channels]
        """
        # 顺向图
        h_fwd = self.gcn_fwd(x, edge_index)
        h_fwd = F.relu(h_fwd)
        
        # 反向图：交换 edge_index 的行
        edge_index_bwd = edge_index[[1, 0], :]
        h_bwd = self.gcn_bwd(x, edge_index_bwd)
        h_bwd = F.relu(h_bwd)
        
        # 拼接后融合
        h_cat = torch.cat([h_fwd, h_bwd], dim=-1)  # [N, 2 * out_channels]
        h_bi = self.linear_merge(h_cat)              # [N, out_channels]
        h_bi = self.norm(F.relu(h_bi))
        h_bi = self.dropout(h_bi)
        
        return h_bi


class GAT_Layer(nn.Module):
    """
    图注意力网络层（Graph Attention Network）。
    通过注意力机制自适应地聚合邻居特征。
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 4,
        dropout: float = 0.5,
        concat: bool = True,
    ):
        super().__init__()
        self.heads = heads
        self.concat = concat
        
        self.gat = GATConv(
            in_channels,
            out_channels // heads if concat else out_channels,
            heads=heads,
            dropout=dropout,
            concat=concat,
        )
        self.norm = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Returns:
            H_gat: [N, out_channels]
        """
        h = self.gat(x, edge_index)
        h = F.elu(h)
        h = self.norm(h)
        h = self.dropout(h)
        return h


class GraphSAGE_Layer(nn.Module):
    """
    GraphSAGE 层：通过采样和聚合邻居信息生成节点嵌入。
    适合大图归纳式学习。
    """
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.5):
        super().__init__()
        self.sage = SAGEConv(in_channels, out_channels, normalize=True)
        self.norm = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Returns:
            H_sage: [N, out_channels]
        """
        h = self.sage(x, edge_index)
        h = F.relu(h)
        h = self.norm(h)
        h = self.dropout(h)
        return h


class GAT_SAGE_Layer(nn.Module):
    """
    可切换的 GAT/GraphSAGE 层（消融实验用）。
    通过 use_gat 参数控制使用哪种聚合方式。
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_gat: bool = True,
        heads: int = 4,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.use_gat = use_gat
        if use_gat:
            self.layer = GAT_Layer(in_channels, out_channels, heads=heads, dropout=dropout)
        else:
            self.layer = GraphSAGE_Layer(in_channels, out_channels, dropout=dropout)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.layer(x, edge_index)
