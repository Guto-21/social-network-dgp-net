"""
intervention/threshold_calc.py
动态干预阈值计算器

公式：threshold = base_threshold - influence_weight * sigmoid(S_i)
影响力越大的用户，干预阈值越严格（越低），意味着更容易被触发干预。
"""
import torch
import numpy as np
from typing import Tuple
from torch_geometric.data import Data


def compute_influence_score(data: Data, node_idx: int) -> float:
    """
    计算节点的影响力得分 S_i（基于度中心性）。
    
    S_i = (out_degree + in_degree) / (2 * (N - 1))，归一化到 [0, 1]
    
    Args:
        data: PyG Data 对象
        node_idx: 目标节点的局部索引
        
    Returns:
        float: 归一化影响力得分 S_i ∈ [0, 1]
    """
    edge_index = data.edge_index
    n = data.num_nodes
    
    if n <= 1:
        return 0.0
    
    # 计算出度和入度
    out_mask = edge_index[0] == node_idx
    in_mask = edge_index[1] == node_idx
    
    out_degree = out_mask.sum().item()
    in_degree = in_mask.sum().item()
    
    # 归一化度中心性
    s_i = (out_degree + in_degree) / (2.0 * max(n - 1, 1))
    return min(1.0, float(s_i))


def get_threshold(
    s_i: float,
    p_spread: float,
    base_threshold: float = 0.5,
    influence_weight: float = 0.3,
) -> Tuple[float, bool]:
    """
    计算动态干预阈值并判断是否触发干预。
    
    threshold = base_threshold - influence_weight * sigmoid(s_i * 5)
    
    影响力越大（s_i 越高）→ sigmoid 值越大 → threshold 越低 → 越容易触发干预
    
    Args:
        s_i (float): 用户影响力得分 [0, 1]
        p_spread (float): 模型预测的传播概率 [0, 1]
        base_threshold (float): 基础阈值
        influence_weight (float): 影响力调节权重
        
    Returns:
        (threshold, is_trigger): 动态阈值 和 是否需要干预的布尔值
    """
    # 影响力调节因子：大 V 用户更严格
    sigmoid_factor = 1.0 / (1.0 + np.exp(-s_i * 5))
    threshold = base_threshold - influence_weight * sigmoid_factor
    threshold = max(0.1, min(0.9, threshold))  # 边界保护
    
    is_trigger = bool(p_spread >= threshold)
    
    return threshold, is_trigger


def batch_get_threshold(
    data: Data,
    probs: torch.Tensor,
    base_threshold: float = 0.5,
    influence_weight: float = 0.3,
) -> torch.Tensor:
    """
    批量计算所有节点的干预触发状态。
    
    Args:
        data: PyG Data 对象
        probs: [N, 1] 或 [N] 传播概率
        
    Returns:
        torch.BoolTensor: [N]，True 表示需要干预
    """
    
    probs_flat = probs.squeeze().detach().cpu().numpy()
    n = data.num_nodes
    
    # 向量化计算所有节点的影响力得分
    edge_index = data.edge_index.cpu().numpy()
    out_degree = np.bincount(edge_index[0], minlength=n)
    in_degree = np.bincount(edge_index[1], minlength=n)
    s_i = (out_degree + in_degree) / (2.0 * max(n - 1, 1))
    s_i = np.clip(s_i, 0.0, 1.0)
    
    # 向量化计算动态阈值
    sigmoid_factor = 1.0 / (1.0 + np.exp(-s_i * 5))
    thresholds = base_threshold - influence_weight * sigmoid_factor
    thresholds = np.clip(thresholds, 0.1, 0.9)
    
    # 向量化判断是否触发干预
    probs_padded = np.pad(probs_flat, (0, max(0, n - len(probs_flat))), mode='constant')
    is_trigger = probs_padded[:n] >= thresholds
    
    return torch.tensor(is_trigger, dtype=torch.bool)