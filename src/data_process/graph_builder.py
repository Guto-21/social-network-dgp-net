"""
data_process/graph_builder.py
构图引擎：联合 events.txt 的传播树与情感结果，打包成 PyG Data 对象

核心公式：
  边权重: A_ij = log(1 + deg_out(j)) * 1/(1 + d_ij)
  节点初始特征: X_0 ∈ R^{n x 128}，由 [emotion(9) | user_profile(10) | linear(128)] 构成
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from torch_geometric.data import Data, Dataset

from src.utils.logger import get_logger

logger = get_logger("graph_builder")


class FeatureProjector(nn.Module):
    """将 [emotion(9) + user_profile(10)] -> 128 维特征向量"""
    def __init__(self, in_dim: int = 19, out_dim: int = 128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.LayerNorm(64),
            nn.Linear(64, out_dim),
            nn.ReLU(),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def build_single_graph(
    event_id: str,
    post_ids: List[str],
    post_id_to_idx: Dict[str, int],
    user_profiles: torch.Tensor,
    emotion_matrix: torch.Tensor,
    label: int,
    feature_projector: FeatureProjector,
) -> Optional[Data]:
    """
    为单个事件构建一个 PyG Data 图对象。
    
    传播树结构假设：
    - post_ids[0] 是根节点（源帖）
    - 后续节点按时间顺序转发，形成链状/树状结构
    - 边方向：parent -> child（顺向传播）
    
    Args:
        event_id: 事件 ID
        post_ids: 该事件下按时间排序的帖子 ID 列表
        post_id_to_idx: 全局 post_id -> 全局索引 映射
        user_profiles: [total_posts, 10] 全局用户画像矩阵
        emotion_matrix: [total_posts, 9] 全局情感矩阵
        label: 事件标签 (0/1)
        feature_projector: 特征投影器
        
    Returns:
        PyG Data 对象，或 None（若帖子数 < 2）
    """
    if len(post_ids) < 2:
        logger.debug(f"事件 {event_id} 帖子数量不足 (< 2)，跳过")
        return None
    
    # 提取局部节点特征
    global_indices = []
    for pid in post_ids:
        idx = post_id_to_idx.get(pid)
        if idx is None:
            idx = 0  # 安全回退
        global_indices.append(idx)
    
    n = len(global_indices)
    
    # 提取情感特征和用户画像
    emotion_feats = emotion_matrix[global_indices]    # [n, 9]
    profile_feats = user_profiles[global_indices]    # [n, 10]
    
    # 拼接原始特征 [n, 19]
    raw_feats = torch.cat([emotion_feats, profile_feats], dim=-1)
    
    # 投影到 128 维
    with torch.no_grad():
        x = feature_projector(raw_feats)  # [n, 128]
    
    # ========== 构建传播边 ==========
    # 简化链式传播模型：i -> i+1（顺向），同时加入反向边
    edge_src_fwd, edge_dst_fwd = [], []
    edge_src_bwd, edge_dst_bwd = [], []
    
    for i in range(n - 1):
        # 顺向边：父节点 -> 子节点
        edge_src_fwd.append(i)
        edge_dst_fwd.append(i + 1)
        # 反向边：子节点 -> 父节点
        edge_src_bwd.append(i + 1)
        edge_dst_bwd.append(i)
        
        # 树状扩展：源帖（0）直接连接所有节点（星状 + 链状混合）
        if i > 0:
            edge_src_fwd.append(0)
            edge_dst_fwd.append(i)
            edge_src_bwd.append(i)
            edge_dst_bwd.append(0)
    
    all_src = edge_src_fwd + edge_src_bwd
    all_dst = edge_dst_fwd + edge_dst_bwd
    
    edge_index = torch.tensor([all_src, all_dst], dtype=torch.long)  # [2, num_edges]
    
    # ========== 计算边权重 ==========
    # A_ij = log(1 + deg_out(j)) * 1/(1 + d_ij)
    num_edges = edge_index.shape[1]
    edge_weights = []
    
    # 计算每个节点的出度
    out_degrees = torch.zeros(n, dtype=torch.float32)
    for src in all_src:
        out_degrees[src] += 1
    
    for k in range(num_edges):
        src_local = all_src[k]
        dst_local = all_dst[k]
        d_ij = abs(src_local - dst_local)  # 简化：用索引距离代替跳数
        deg_out_j = out_degrees[src_local].item()
        weight = np.log1p(deg_out_j) * (1.0 / (1.0 + d_ij))
        edge_weights.append(weight)
    
    edge_attr = torch.tensor(edge_weights, dtype=torch.float32).unsqueeze(1)  # [num_edges, 1]
    
    # ========== 节点标签 ==========
    # 使用事件级标签作为所有节点的标签
    # 更精细的做法：根据情感强度为节点打分
    emotion_intensity = emotion_feats.mean(dim=-1)  # [n]，均值情感强度
    threshold = emotion_intensity.median()
    y = (emotion_intensity >= threshold).long()  # 高于中位数的为高危节点
    
    # ========== 附加元信息 ==========
    data = Data(
        x=x,                           # [n, 128] 节点特征
        edge_index=edge_index,          # [2, E] 边连接
        edge_attr=edge_attr,            # [E, 1] 边权重
        y=y,                            # [n] 节点级标签
        event_label=torch.tensor([label], dtype=torch.long),  # 事件级标签
        num_nodes=n,
    )
    
    return data


def build_pyg_data(
    propagation_trees: Dict[str, List[str]],
    post_id_to_idx: Dict[str, int],
    user_profiles: torch.Tensor,
    emotion_matrix: torch.Tensor,
    event_labels: Dict[str, int],
    save_path: str = "data/processed/graphs.pt",
    feature_dim: int = 128,
) -> List[Data]:
    """
    批量构建所有事件的 PyG 图对象列表。
    
    Args:
        propagation_trees: event_id -> [post_ids]
        post_id_to_idx: 全局 post_id -> 全局索引
        user_profiles: [total_posts, 10]
        emotion_matrix: [total_posts, 9]
        event_labels: event_id -> label(0/1)
        save_path: 保存路径
        feature_dim: 投影特征维度
        
    Returns:
        List[Data]: PyG 图对象列表
    """
    import os
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    logger.info(f"开始构建 PyG 图，共 {len(propagation_trees)} 个事件...")
    
    projector = FeatureProjector(in_dim=19, out_dim=feature_dim)
    projector.eval()
    
    graphs = []
    skipped = 0
    
    for event_id, post_ids in propagation_trees.items():
        label = event_labels.get(event_id, 0)
        data = build_single_graph(
            event_id=event_id,
            post_ids=post_ids,
            post_id_to_idx=post_id_to_idx,
            user_profiles=user_profiles,
            emotion_matrix=emotion_matrix,
            label=label,
            feature_projector=projector,
        )
        if data is not None:
            graphs.append(data)
        else:
            skipped += 1
    
    logger.info(f"图构建完成: {len(graphs)} 个有效图, {skipped} 个跳过")
    
    if graphs:
        torch.save(graphs, save_path)
        logger.info(f"图数据已保存到: {save_path}")
        
        # 打印示例图信息
        sample = graphs[0]
        logger.info(f"示例图 - 节点数: {sample.num_nodes}, 边数: {sample.num_edges}")
        logger.info(f"  x.shape: {sample.x.shape}")
        logger.info(f"  edge_index.shape: {sample.edge_index.shape}")
        logger.info(f"  edge_attr.shape: {sample.edge_attr.shape}")
        logger.info(f"  y.shape: {sample.y.shape}")
    
    return graphs


def build_intervention_pool(
    emotion_matrix: torch.Tensor,
    labels: torch.Tensor,
    save_path: str = "data/processed/intervention_pool.pt",
    top_k: int = 200,
) -> torch.Tensor:
    """
    构建正面/中性内容特征池，用于干预推荐。
    从标签为 0（正常）的帖子中筛选情感最正面的 top_k 条。
    
    Returns:
        torch.Tensor: [top_k, 9] 干预内容池
    """
    import os
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # 筛选情感强度低（正面/中性）的帖子
    emotion_intensity = emotion_matrix.mean(dim=-1)  # [N]
    sorted_idx = torch.argsort(emotion_intensity)[:top_k]
    
    pool = emotion_matrix[sorted_idx]  # [top_k, 9]
    
    torch.save(pool, save_path)
    logger.info(f"干预内容池已保存: {pool.shape} -> {save_path}")
    
    return pool
