"""
data_process/data_loader.py
数据集划分与 PyG DataLoader 构建
"""
import torch
import random
from typing import List, Tuple
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from src.utils.logger import get_logger

logger = get_logger("data_loader")


def split_dataset(
    graphs: List[Data],
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Data], List[Data], List[Data]]:
    """
    按比例划分数据集为 Train / Val / Test。
    
    Args:
        graphs: PyG Data 对象列表
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        seed: 随机种子
        
    Returns:
        (train_graphs, val_graphs, test_graphs)
    """
    random.seed(seed)
    graphs_shuffled = graphs.copy()
    random.shuffle(graphs_shuffled)
    
    n = len(graphs_shuffled)
    n_test = max(1, int(n * test_ratio))
    n_val = max(1, int(n * val_ratio))
    n_train = n - n_test - n_val
    
    train_graphs = graphs_shuffled[:n_train]
    val_graphs = graphs_shuffled[n_train:n_train + n_val]
    test_graphs = graphs_shuffled[n_train + n_val:]
    
    logger.info(f"数据集划分: Train={len(train_graphs)}, Val={len(val_graphs)}, Test={len(test_graphs)}")
    return train_graphs, val_graphs, test_graphs


def get_dataloaders(
    train_graphs: List[Data],
    val_graphs: List[Data],
    test_graphs: List[Data],
    batch_size: int = 32,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    构建 PyG DataLoader 三元组。
    """
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader


def compute_class_weights(graphs: List[Data], device: torch.device) -> torch.Tensor:
    """
    计算类别权重，用于缓解正负样本不平衡问题。
    采用 inverse frequency 方法。
    """
    all_labels = []
    for g in graphs:
        all_labels.extend(g.y.tolist())
    
    all_labels_t = torch.tensor(all_labels)
    n_pos = (all_labels_t == 1).sum().item()
    n_neg = (all_labels_t == 0).sum().item()
    n_total = len(all_labels_t)
    
    if n_pos == 0 or n_neg == 0:
        logger.warning("数据集中存在单一类别，类别权重设为 [1.0, 1.0]")
        return torch.tensor([1.0, 1.0], device=device)
    
    w_neg = n_total / (2 * n_neg)
    w_pos = n_total / (2 * n_pos)
    
    logger.info(f"类别权重: neg={w_neg:.3f}, pos={w_pos:.3f} (正样本:{n_pos}, 负样本:{n_neg})")
    return torch.tensor([w_neg, w_pos], dtype=torch.float32, device=device)
