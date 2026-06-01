"""
evaluate.py
测试模型并触发干预系统

功能：
- 加载训练好的 DGP-Net
- 对测试集执行推理
- 识别高危节点，触发干预流水线
- 评估干预效果
"""
import os
import sys
import torch
import torch.nn.functional as F
import pandas as pd
from typing import Dict, List, Optional
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.dgp_net import DGPNet
from src.intervention.threshold_calc import batch_get_threshold
from src.intervention.item_cf import ItemCF
from src.intervention.dqn_optimizer import DQNOptimizer
from src.utils.metrics import compute_metrics, format_metrics, print_classification_report
from src.utils.logger import get_logger

logger = get_logger("evaluate")


def run_intervention_pipeline(
    model: DGPNet,
    graphs,
    intervention_pool: torch.Tensor,
    config: Dict,
    device: torch.device,
    dqn: Optional[DQNOptimizer] = None,
) -> Dict:
    """
    完整干预流水线：推理 → 识别高危 → 推荐内容 → DQN 更新
    
    Args:
        model: 训练好的 DGP-Net
        graphs: 测试图列表
        intervention_pool: [M, 9] 干预内容池
        config: 实验配置
        device: 计算设备
        dqn: DQN 优化器（可选）
        
    Returns:
        intervention_stats: 干预统计信息
    """
    model.eval()
    
    recommender = ItemCF(
        item_pool=intervention_pool,
        top_k=config.get("top_k_recommend", 5),
    )
    
    if dqn is None:
        dqn = DQNOptimizer(
            state_dim=config.get("input_dim", 128),
            action_dim=config.get("action_dim", 10),
            device=device,
        )
    
    total_nodes = 0
    triggered_nodes = 0
    total_dqn_loss = 0.0
    dqn_updates = 0
    all_recommendations = []
    
    logger.info("启动干预流水线...")
    
    for graph_idx, data in enumerate(graphs):
        data = data.to(device)
        
        with torch.no_grad():
            probs = model(data)  # [N, 1]
        
        # 识别高危节点
        trigger_mask = batch_get_threshold(
            data, probs,
            base_threshold=config.get("threshold_base", 0.5),
            influence_weight=config.get("influence_weight", 0.3),
        )  # [N] bool
        
        total_nodes += data.num_nodes
        triggered_count = trigger_mask.sum().item()
        triggered_nodes += triggered_count
        
        if triggered_count == 0:
            continue
        
        # 获取高危节点索引
        high_risk_indices = trigger_mask.nonzero(as_tuple=True)[0].tolist()
        max_process = 50
        nodes_to_process = high_risk_indices[:max_process]
        
        if len(high_risk_indices) > max_process:
            logger.info(f"图 {graph_idx} 包含 {len(high_risk_indices)} 个高危节点，仅截取前 {max_process} 个进行干预模拟...")
        for node_idx in tqdm(nodes_to_process, desc=f"图 {graph_idx} DQN 干预中", leave=False):
            # 提取用户情感特征（取前 9 维对应情感向量）
            node_feat = data.x[node_idx].cpu()  # [128]
            user_emotion = node_feat[:9]        # [9] 近似情感向量
            
            # DQN 选择推荐策略
            action = dqn.select_action(node_feat)
            
            # ItemCF 推荐
            rec_ids, rec_scores = recommender.recommend(
                user_vector=user_emotion,
                user_id=f"graph{graph_idx}_node{node_idx}",
            )
            
            all_recommendations.append({
                "graph_idx": graph_idx,
                "node_idx": node_idx,
                "prob": float(probs[node_idx].item()),
                "recommended_items": rec_ids,
                "scores": rec_scores.tolist(),
                "dqn_action": action,
            })
            
            # 模拟干预效果，更新 DQN
            if rec_ids and action < intervention_pool.shape[0]:
                item_feat = intervention_pool[rec_ids[0]]  # 取最高分推荐
                reward, next_state = dqn.simulate_intervention_episode(node_feat, item_feat)
                
                dqn.store_transition(node_feat, action, reward, next_state)
                dqn_loss = dqn.update_q_network()
                
                if dqn_loss is not None:
                    total_dqn_loss += dqn_loss.item()
                    dqn_updates += 1
    
    avg_dqn_loss = total_dqn_loss / max(dqn_updates, 1)
    trigger_rate = triggered_nodes / max(total_nodes, 1)
    
    stats = {
        "total_nodes": total_nodes,
        "triggered_nodes": triggered_nodes,
        "trigger_rate": trigger_rate,
        "avg_dqn_loss": avg_dqn_loss,
        "dqn_epsilon": dqn.epsilon,
        "total_recommendations": len(all_recommendations),
    }
    
    logger.info(f"干预统计: 触发率={trigger_rate:.2%} ({triggered_nodes}/{total_nodes})")
    logger.info(f"DQN 更新次数: {dqn_updates}, 平均 Loss: {avg_dqn_loss:.4f}")
    if all_recommendations:
        os.makedirs("results", exist_ok=True)  # 确保 results 文件夹存在
        df = pd.DataFrame(all_recommendations)
        save_path = "results/intervention_log.csv"
        # 使用 utf-8-sig 编码，确保用 Excel 打开时中文不乱码
        df.to_csv(save_path, index=False, encoding="utf-8-sig")
        logger.info(f"✅ 论文数据：干预推荐详情已保存至 -> {save_path}")

    return stats, dqn, all_recommendations


def evaluate(
    model_path: str,
    graphs_path: str = "data/processed/graphs.pt",
    pool_path: str = "data/processed/intervention_pool.pt",
    config: Optional[Dict] = None,
    device: Optional[torch.device] = None,
):
    """
    完整评估入口：加载模型 → 评估 → 干预
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if config is None:
        config = {
            "input_dim": 128, "hidden_dim": 128,
            "use_bigcn": True, "use_gat": True, "dropout": 0.5,
            "threshold_base": 0.5, "influence_weight": 0.3,
            "top_k_recommend": 5, "action_dim": 10,
        }
    
    # 加载数据
    logger.info(f"加载图数据: {graphs_path}")
    graphs = torch.load(graphs_path, map_location="cpu")
    
    intervention_pool = None
    if os.path.exists(pool_path):
        intervention_pool = torch.load(pool_path, map_location="cpu")
        logger.info(f"干预内容池: {intervention_pool.shape}")
    else:
        # 生成随机干预池（测试用）
        intervention_pool = torch.rand(100, 9) * 3.0  # 低情感强度的正面内容
        logger.warning("干预内容池不存在，使用随机正面内容池")
    
    # 加载模型
    model = DGPNet(**{k: config[k] for k in ["input_dim", "hidden_dim", "use_bigcn", "use_gat", "dropout"]})
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    logger.info(f"模型加载成功: {model_path}")
    
    # 评估指标
    from torch_geometric.loader import DataLoader
    loader = DataLoader(graphs, batch_size=32, shuffle=False)
    
    all_probs, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            probs = model(batch).squeeze().cpu()
            all_probs.append(probs)
            all_labels.append(batch.y.cpu())
    
    all_probs = torch.cat(all_probs)
    all_labels = torch.cat(all_labels)
    
    import numpy as np
    os.makedirs("results", exist_ok=True)
    np.savez("results/test_predictions.npz", 
             y_true=all_labels.numpy(), 
             y_pred=all_probs.numpy())
    logger.info("✅ 论文数据：测试集真实标签与预测概率已保存至 -> results/test_predictions.npz")

    metrics = compute_metrics(all_probs, all_labels)
    logger.info("【全量评估结果】")
    logger.info(format_metrics(metrics))
    print_classification_report(all_probs, all_labels)
    
    # 干预流水线
    stats, dqn, recommendations = run_intervention_pipeline(
        model=model,
        graphs=graphs,
        intervention_pool=intervention_pool,
        config=config,
        device=device,
    )
    
    return metrics, stats, dqn


if __name__ == "__main__":
    evaluate(
        model_path="checkpoints/dgp_net_best.pt",
    )
