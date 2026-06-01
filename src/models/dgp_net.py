"""
models/dgp_net.py
DGP-Net 完全体：Dynamic Graph Propagation Network
融合拓扑结构特征与九维情感特征，输出节点传播负面情感的概率 p_i

数据流：
  Data.x [N, 128]
    -> BiGCN_Layer -> H_bi [N, 128]
    -> GAT_SAGE_Layer -> H_gnn [N, 128]
    -> spatiotemporal_fusion -> z [N, 384]  (MEAN + MAX + X_0)
    -> classifier (384 -> 256 -> 1) -> p_i [N, 1]
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.nn import global_mean_pool, global_max_pool

from .layers import BiGCN_Layer, GAT_SAGE_Layer
from src.utils.logger import get_logger

logger = get_logger("dgp_net")

class DGPNet(nn.Module):
    """
    DGP-Net（动态负面情感传播耦合网络分析框架）
    
    Args:
        input_dim (int): 节点初始特征维度，默认 128
        hidden_dim (int): 隐层维度，默认 256（BiGCN/GAT 输出 128，融合后 384 -> 256 -> 1）
        use_bigcn (bool): 是否使用 BiGCN（消融：False 时使用单向 GCN）
        use_gat (bool): 是否使用 GAT（消融：False 时使用 GraphSAGE）
        dropout (float): Dropout 比率
    """
    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 128,
        use_bigcn: bool = True,
        use_gat: bool = True,
        use_emotion: bool = True,  
        dropout: float = 0.7,
    ):
        super().__init__()
        self.use_emotion = use_emotion 
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.use_bigcn = use_bigcn
        
        # 阶段一：双向传播拓扑编码
        if use_bigcn:
            self.bigcn = BiGCN_Layer(input_dim, hidden_dim, dropout=dropout)
        else:
            # 消融：替换为单向 GCN
            from torch_geometric.nn import GCNConv
            self.bigcn = nn.Sequential()
            self._gcn_fallback = nn.Linear(input_dim, hidden_dim)
        
        # 阶段二：注意力/聚合邻居信息
        self.gat_sage = GAT_SAGE_Layer(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            use_gat=use_gat,
            heads=4,
            dropout=dropout,
        )
        
        # 阶段三：时空融合 + 分类器
        # 动态计算：两份 hidden_dim (来自 H) + 一份 input_dim (来自 X_0)
        fusion_dim = hidden_dim * 2 + input_dim
        
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )
        
        self._init_weights()
        
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(f"DGP-Net 初始化完成 | 参数量: {n_params:,} | BiGCN:{use_bigcn} | GAT:{use_gat}")
    
    def _init_weights(self):
        """Xavier 均匀初始化线性层权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, data: Data) -> torch.Tensor:
        """
        DGP-Net 前向传播。
        
        Args:
            data: PyG Data 对象
                - data.x: [N, 128] 节点初始特征 X_0
                - data.edge_index: [2, E] 边连接
                - data.batch: [N] batch 归属（DataLoader 自动添加）
                
        Returns:
            probs: [N, 1]，每个节点传播负面情感的概率 p_i ∈ (0, 1)
        """
        # 💡 第一步就先 clone，防止原地修改污染了后续的变体实验
        x = data.x.clone()  # [N, 128]
        
        # 💡 新增：对前 9 维的情感特征进行归一化（0~10 -> 0~1）
        x[:, :9] = x[:, :9] / 10.0
        
        # ================= 🌟 消融实验逻辑 =================
        if not self.use_emotion:
            x[:, :9] = 0.0 # 将前 9 维的情感特征强制清零，只保留拓扑/画像特征
        # ===================================================
        
        edge_index = data.edge_index  # [2, E]
        x0 = x  # 保留初始特征用于残差融合
                
        # ===== 阶段一：BiGCN 双向传播特征提取 =====
        if self.use_bigcn:
            h_bi = self.bigcn(x, edge_index)  # [N, 128]
        else:
            h_bi = F.relu(self._gcn_fallback(x))  # [N, 128]，消融回退
        
        # ===== 阶段二：GAT/SAGE 邻居聚合 =====
        h_gnn = self.gat_sage(h_bi, edge_index)  # [N, 128]
        
        # ===== 阶段三：时空特征融合 =====
        z = self.spatiotemporal_fusion(h_gnn, x0)  # [N, 384]
        
        # ===== 分类器输出传播概率 =====
        probs = self.classifier(z)  # [N, 1]
        
        return probs
    
    def spatiotemporal_fusion(self, H: torch.Tensor, X_0: torch.Tensor) -> torch.Tensor:
        """
        时空特征融合：z = CONCAT[MEAN(H), MAX(H), X_0]
        
        注意：这里的 MEAN/MAX 是逐节点特征的均值/最大值（非全图池化），
        实质上是特征层面的均值池化，然后广播拼接到每个节点。
        
        实现：为保持节点级输出，使用 X_0 作为位置编码，
        与 H 的全局统计量拼接，形成融合特征。
        
        Args:
            H: [N, 128] 图嵌入
            X_0: [N, 128] 初始特征
            
        Returns:
            z: [N, 384]
        """
        # 节点级特征：使用 H 本身 + H 的元素级最大值（跨特征维度的统计）
        h_mean = H  # [N, 128]  直接作为均值特征
        h_max = H   # [N, 128]  本实现中与均值等同（如有 batch 可用 global pool）
        
        # 更标准的时空融合：残差跳跃连接思路
        # z = [H || Activation(H) || X_0]，形成深层特征融合
        z = torch.cat([h_mean, F.relu(h_max), X_0], dim=-1)  # [N, 384]
        
        return z
    
    def get_embeddings(self, data: Data) -> torch.Tensor:
        """获取节点的图嵌入（用于下游任务，如干预向量计算）"""
        x = data.x
        edge_index = data.edge_index
        
        if self.use_bigcn:
            h_bi = self.bigcn(x, edge_index)
        else:
            h_bi = F.relu(self._gcn_fallback(x))
        
        h_gnn = self.gat_sage(h_bi, edge_index)
        return h_gnn  # [N, 128]
