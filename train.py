"""
train.py
核心训练引擎：DGP-Net 完全体训练主循环

功能：
- 加载 PyG 图数据
- 初始化 DGP-Net
- 多轮 epoch 训练，含早停机制
- 实时计算 F1/AUC/AP 等论文指标
- 自动保存最优 checkpoint
"""
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from typing import List, Dict, Tuple, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.dgp_net import DGPNet
from src.data_process.data_loader import split_dataset, get_dataloaders, compute_class_weights
from src.utils.metrics import compute_metrics, format_metrics
from src.utils.logger import get_logger

logger = get_logger("train")


def train_epoch(
    model: DGPNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.BCELoss,
    device: torch.device,
) -> Dict[str, float]:
    """
    单轮训练。
    
    Args:
        model: DGP-Net 实例
        loader: PyG DataLoader
        optimizer: 优化器
        criterion: 加权 BCE 损失
        device: 计算设备
        
    Returns:
        Dict: 包含 loss 和各项指标的字典
    """
    model.train()
    
    total_loss = 0.0
    all_probs = []
    all_labels = []
    
    for batch in loader:
        batch = batch.to(device)
        
        optimizer.zero_grad()
        probs = model(batch)           # [N, 1]
        labels = batch.y.float()       # [N]
        
        # 加权 BCE 损失
        loss = criterion(probs.squeeze(), labels)
        
        loss.backward()
        # 梯度裁剪
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        all_probs.append(torch.sigmoid(probs.squeeze()).detach().cpu())
        all_labels.append(labels.detach().cpu())
    
    all_probs = torch.cat(all_probs)
    all_labels = torch.cat(all_labels)

    metrics = compute_metrics(all_probs, all_labels)
    metrics["loss"] = total_loss / max(len(loader), 1)
    
    return metrics


@torch.no_grad()
def evaluate_epoch(
    model: DGPNet,
    loader: DataLoader,
    criterion: nn.BCELoss,
    device: torch.device,
) -> Dict[str, float]:
    """单轮评估（Val / Test）"""
    model.eval()
    
    total_loss = 0.0
    all_probs = []
    all_labels = []
    
    for batch in loader:
        batch = batch.to(device)
        probs = model(batch)
        labels = batch.y.float()
        
        loss = criterion(probs.squeeze(), labels)
        total_loss += loss.item()
        
        all_probs.append(torch.sigmoid(probs.squeeze()).cpu())
        all_labels.append(labels.cpu())
    
    all_probs = torch.cat(all_probs)
    all_labels = torch.cat(all_labels)
    
    metrics = compute_metrics(all_probs, all_labels)
    metrics["loss"] = total_loss / max(len(loader), 1)
    
    return metrics


def train_model(
    graphs,
    config: Dict,
    save_dir: str = "checkpoints",
    device: Optional[torch.device] = None,
) -> Tuple[DGPNet, Dict]:
    """
    DGP-Net 完整训练流程。
    
    Args:
        graphs: PyG Data 对象列表
        config: 实验配置字典
        save_dir: checkpoint 保存目录
        device: 计算设备
        
    Returns:
        (best_model, best_test_metrics)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    os.makedirs(save_dir, exist_ok=True)
    logger.info(f"使用设备: {device}")
    
    # ===== 数据划分 =====
    train_graphs, val_graphs, test_graphs = split_dataset(
        graphs,
        val_ratio=config.get("val_ratio", 0.1),
        test_ratio=config.get("test_ratio", 0.2),
        seed=config.get("seed", 42),
    )
    
    batch_size = config.get("batch_size", 32)
    train_loader, val_loader, test_loader = get_dataloaders(
        train_graphs, val_graphs, test_graphs, batch_size=batch_size
    )
    
    # ===== 模型初始化 =====
    model = DGPNet(
        input_dim=config.get("input_dim", 128),
        hidden_dim=config.get("hidden_dim", 128),
        use_bigcn=config.get("use_bigcn", True),
        use_gat=config.get("use_gat", True),
        dropout=config.get("dropout", 0.5),
    ).to(device)
    
    # ===== 优化器 =====
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.get("lr", 0.001),
        weight_decay=config.get("weight_decay", 5e-4),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, verbose=True
    )
    
    def focal_loss(logits, targets, alpha=0.05, gamma=2.0):
        """
        Focal Loss for Binary Classification
        logits: 模型的原始输出 (未经过 sigmoid)
        targets: 真实标签 (0 或 1)
        """
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.exp(-bce_loss) # 预测该类的概率
        
        # alpha 权重：少数类(0)设高，多数类(1)设低。你可以根据需要微调 alpha 的值 (比如 0.75 给少数类)
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        
        focal_loss = alpha_t * (1 - pt) ** gamma * bce_loss
        return focal_loss.mean()

    criterion = focal_loss
    
    # ===== 训练循环 =====
    epochs = config.get("epochs", 50)
    patience = config.get("patience", 10)
    best_val_f1 = -1.0
    patience_counter = 0
    best_ckpt_path = os.path.join(save_dir, "dgp_net_best.pt")
    history = {"train": [], "val": []}
    
    logger.info(f"开始训练: {epochs} epochs, batch_size={batch_size}")
    logger.info("=" * 70)
    
    for epoch in range(1, epochs + 1):
        train_metrics = train_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate_epoch(model, val_loader, criterion, device)
        
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)
        
        val_f1 = val_metrics.get("f1_macro", 0.0)
        scheduler.step(val_f1)
        
        # 打印日志
        if epoch % 5 == 0 or epoch == 1:
            logger.info(
                f"Epoch [{epoch:3d}/{epochs}] "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Val F1: {val_f1:.4f} | "
                f"Val AUC: {val_metrics.get('auc', 0):.4f}"
            )
        
        # 早停 & 保存最优
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "config": config,
            }, best_ckpt_path)
            logger.info(f"✓ 保存最优模型 (epoch={epoch}, val_f1={val_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"早停触发：连续 {patience} 个 epoch 无改善")
                break
    
    # ===== 加载最优模型进行测试 =====
    logger.info("\n" + "=" * 70)
    logger.info("加载最优模型进行测试集评估...")
    
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    
    test_metrics = evaluate_epoch(model, test_loader, criterion, device)
    
    logger.info("【测试集结果】")
    logger.info(format_metrics(test_metrics))
    
    from src.utils.metrics import print_classification_report
    
    # 收集测试集所有预测
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            probs = model(batch).squeeze().cpu()
            all_probs.append(probs)
            all_labels.append(batch.y.cpu())
    
    all_probs = torch.cat(all_probs)
    all_labels = torch.cat(all_labels)
    print_classification_report(all_probs, all_labels)
    
    # ================= 🌟 新增：在所有 epoch 结束后保存完整 history =================
    import json
    os.makedirs("results", exist_ok=True)
    
    # 为了消融实验，我们需要区分不同模型的 history，存放在 save_dir 下
    history_path = os.path.join(save_dir, "training_history.json")
    
    with open(history_path, "w", encoding="utf-8") as f:
        # 兼容 Tensor 格式的序列化
        def default_dump(obj):
            if hasattr(obj, "tolist"):
                return obj.tolist()
            return obj
            
        json.dump(history, f, ensure_ascii=False, indent=2, default=default_dump)
        
    logger.info(f"✅ 论文数据：训练过程 (Epoch History) 已保存至 -> {history_path}")
    # ==============================================================================
    
    return model, test_metrics, history