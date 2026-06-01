"""
intervention/item_cf.py
基于物品的协同过滤（ItemCF）推荐器

在向量取反匹配的基础上，结合历史交互记录进一步优化推荐。
若无历史数据，退化为纯相似度排序。
"""
import torch
import numpy as np
from typing import List, Dict, Optional, Tuple
from .vector_inversion import invert_and_recommend, pearson_similarity


class ItemCF:
    """
    基于物品相似度的协同过滤推荐器。
    
    工作流程：
    1. 离线：计算 item_pool 中所有物品对之间的相似度矩阵
    2. 在线：结合用户历史和相似度，生成推荐列表
    """
    
    def __init__(self, item_pool: torch.Tensor, top_k: int = 5):
        """
        Args:
            item_pool: [M, 9] 干预内容池
            top_k: 推荐数量
        """
        self.item_pool = item_pool
        self.top_k = top_k
        self.M = item_pool.shape[0]
        
        # 预计算物品间相似度矩阵 [M, M]
        self.item_sim_matrix = self._compute_item_similarity()
        
        # 用户历史记录：user_id -> {item_id: rating}
        # rating: 1.0=正面反馈, 0.0=无反馈, -1.0=负面反馈
        self.user_history: Dict[str, Dict[int, float]] = {}
    
    def _compute_item_similarity(self) -> torch.Tensor:
        """预计算所有物品对之间的皮尔逊相似度矩阵"""
        pool = self.item_pool.float()
        
        # 逐行归一化
        mean = pool.mean(dim=-1, keepdim=True)
        std = pool.std(dim=-1, unbiased=False, keepdim=True) + 1e-8
        pool_norm = (pool - mean) / std  # [M, 9]
        
        # 相似度矩阵：[M, M]
        sim_matrix = torch.matmul(pool_norm, pool_norm.T) / pool_norm.shape[1]
        
        # 对角线设为 0（物品与自身不参与推荐）
        sim_matrix.fill_diagonal_(0.0)
        return sim_matrix
    
    def record_feedback(self, user_id: str, item_id: int, rating: float):
        """记录用户对推荐内容的反馈"""
        if user_id not in self.user_history:
            self.user_history[user_id] = {}
        self.user_history[user_id][item_id] = rating
    
    def recommend(
        self,
        user_vector: torch.Tensor,
        user_id: Optional[str] = None,
        exclude_seen: bool = True,
    ) -> Tuple[List[int], torch.Tensor]:
        """
        综合向量取反相似度 + ItemCF 协同过滤生成推荐列表。
        
        Args:
            user_vector: [9] 用户情感向量
            user_id: 用户 ID（用于查询历史记录）
            exclude_seen: 是否排除已推荐过的内容
            
        Returns:
            recommended_ids: List[int]
            final_scores: [top_k] 最终打分
        """
        # 1. 基于向量取反的内容相似度得分
        inv_ids, inv_sims = invert_and_recommend(
            user_vector, self.item_pool, top_k=self.M
        )
        
        content_scores = torch.zeros(self.M)
        for idx, sim in zip(inv_ids, inv_sims):
            content_scores[idx] = sim.item()
        
        # 2. 融合 ItemCF 历史信号（如有）
        cf_scores = torch.zeros(self.M)
        if user_id and user_id in self.user_history:
            history = self.user_history[user_id]
            for rated_item, rating in history.items():
                if rating > 0:  # 只用正向反馈
                    # 将已交互物品的相似物品加分
                    cf_scores += rating * self.item_sim_matrix[rated_item]
        
        # 3. 加权融合
        alpha = 0.7  # 内容相似度权重
        beta = 0.3   # 协同过滤权重
        final_scores = alpha * content_scores + beta * cf_scores  # [M]
        
        # 4. 排除已看过的内容
        seen_items = set()
        if exclude_seen and user_id and user_id in self.user_history:
            seen_items = set(self.user_history[user_id].keys())
        
        for item_id in seen_items:
            if item_id < self.M:
                final_scores[item_id] = -999.0
        
        # 5. Top-K 选取
        k = min(self.top_k, self.M)
        top_scores, top_indices = torch.topk(final_scores, k=k)
        
        return top_indices.tolist(), top_scores
