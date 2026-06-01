"""
utils/metrics.py
论文评估指标计算器：F1, AUC, AP, Precision, Recall, Accuracy
"""
import torch
import numpy as np
from sklearn.metrics import (
    f1_score, roc_auc_score, average_precision_score,
    precision_score, recall_score, accuracy_score, classification_report
)
from typing import Dict


def compute_metrics(probs: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    """
    计算全套分类指标。
    
    Args:
        probs (torch.Tensor): 模型输出概率，shape [N] 或 [N, 1]
        labels (torch.Tensor): 真实标签，shape [N]，值为 0 或 1
        threshold (float): 二分类阈值
        
    Returns:
        Dict[str, float]: 包含 acc, f1_macro, f1_binary, precision, recall, auc, ap 的字典
    """
    probs = probs.squeeze().detach().cpu().numpy()
    labels = labels.detach().cpu().numpy().astype(int)
    preds = (probs >= threshold).astype(int)
    
    metrics = {}
    
    metrics["acc"] = float(accuracy_score(labels, preds))
    metrics["f1_macro"] = float(f1_score(labels, preds, average="macro", zero_division=0))
    metrics["f1_binary"] = float(f1_score(labels, preds, average="binary", zero_division=0))
    metrics["precision"] = float(precision_score(labels, preds, zero_division=0))
    metrics["recall"] = float(recall_score(labels, preds, zero_division=0))
    
    # AUC 和 AP 需要类别不全为同一类才能计算
    if len(np.unique(labels)) > 1:
        metrics["auc"] = float(roc_auc_score(labels, probs))
        metrics["ap"] = float(average_precision_score(labels, probs))
    else:
        metrics["auc"] = 0.0
        metrics["ap"] = 0.0
    
    return metrics


def format_metrics(metrics: Dict[str, float]) -> str:
    """将指标字典格式化为可打印字符串"""
    parts = [f"{k.upper()}: {v:.4f}" for k, v in metrics.items()]
    return " | ".join(parts)


def print_classification_report(probs: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5):
    """打印详细的分类报告"""
    probs_np = probs.squeeze().detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy().astype(int)
    preds_np = (probs_np >= threshold).astype(int)
    print(classification_report(labels_np, preds_np, target_names=["正常(0)", "高危(1)"], zero_division=0))
