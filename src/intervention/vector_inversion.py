"""
intervention/vector_inversion.py
对抗特征生成与皮尔逊相似度匹配

核心思路：
  对高危用户的负面情感向量取反，找到与"反情绪"最相近的正面内容，
  实现情绪对冲干预。

取反公式：user_inv = 10 - user_vector（值域 [0,10] 翻转）
皮尔逊系数：sim(i,j) = cov(x,y) / (std(x) * std(y))
"""
import torch
import numpy as np
from typing import List, Tuple


def invert_emotion_vector(user_vector: torch.Tensor) -> torch.Tensor:
    """
    对九维情感向量进行取反操作。
    将高分负面情感映射为低分（寻找能够对冲的正面内容）。
    
    Args:
        user_vector: [9] 或 [1, 9] 用户情感向量，值域 [0, 10]
        
    Returns:
        inverted: [9] 取反后的向量
    """
    v = user_vector.squeeze()
    inverted = 10.0 - v
    return torch.clamp(inverted, 0.0, 10.0)


def pearson_similarity(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    计算向量 x 与矩阵 y 每一行之间的皮尔逊相关系数。
    
    Args:
        x: [D] 查询向量
        y: [N, D] 候选矩阵
        
    Returns:
        sim: [N] 相似度分数，值域 [-1, 1]
    """
    x = x.float()
    y = y.float()
    
    # x 归一化
    x_centered = x - x.mean()
    x_std = x.std(unbiased=False) + 1e-8
    x_norm = x_centered / x_std  # [D]
    
    # y 每行归一化
    y_mean = y.mean(dim=-1, keepdim=True)  # [N, 1]
    y_std = y.std(dim=-1, unbiased=False, keepdim=True) + 1e-8  # [N, 1]
    y_norm = (y - y_mean) / y_std  # [N, D]
    
    # 皮尔逊系数 = 归一化后的点积 / D
    sim = torch.matmul(y_norm, x_norm) / x_norm.shape[0]  # [N]
    
    return sim


def invert_and_recommend(
    user_vector: torch.Tensor,
    item_pool: torch.Tensor,
    top_k: int = 5,
) -> Tuple[List[int], torch.Tensor]:
    """
    情感向量取反 + 皮尔逊相似度匹配，输出推荐干预内容 ID 列表。
    
    Args:
        user_vector: [9] 或 [1, 9] 高危用户的情感向量
        item_pool: [M, 9] 干预内容池特征矩阵
        top_k: 推荐数量
        
    Returns:
        recommended_ids: List[int]，在 item_pool 中的索引列表
        similarities: [top_k] 对应的相似度分数
    """
    inverted = invert_emotion_vector(user_vector)  # [9]
    
    sims = pearson_similarity(inverted, item_pool)  # [M]
    
    # 取 top_k 个最高相似度
    k = min(top_k, item_pool.shape[0])
    top_sims, top_indices = torch.topk(sims, k=k)
    
    recommended_ids = top_indices.tolist()
    return recommended_ids, top_sims
