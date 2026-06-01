"""
run_ablation.py
自动化消融实验引擎

读取 config/experiments.yaml，自动运行以下消融对比：
1. DGP-Net Full (BiGCN + GAT + 情感特征)     <- 完全体
2. w/o BiGCN   (单向GCN + GAT + 情感特征)    <- 消融双向
3. w/o GAT     (BiGCN + GraphSAGE + 情感特征) <- 消融注意力
4. w/o Emotion (BiGCN + GAT, 无情感特征)      <- 消融情感
5. w/o Both    (单向GCN + GraphSAGE)          <- 基础基线
"""
import os
import sys
import yaml
import json
import torch
from typing import Dict, List
from copy import deepcopy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train import train_model
from src.utils.logger import get_logger

logger = get_logger("ablation")

ABLATION_VARIANTS = [
    {
        "name": "DGP-Net Full",
        "desc": "完全体（BiGCN + GAT + 九维情感）",
        "overrides": {"use_bigcn": True, "use_gat": True, "use_emotion": True},
    },
    {
        "name": "w/o BiGCN",
        "desc": "去除双向图卷积，替换为单向 GCN",
        "overrides": {"use_bigcn": False, "use_gat": True, "use_emotion": True},
    },
    {
        "name": "w/o GAT",
        "desc": "去除图注意力，替换为 GraphSAGE",
        "overrides": {"use_bigcn": True, "use_gat": False, "use_emotion": True},
    },
    {
        "name": "w/o Emotion",
        "desc": "去除九维情感特征（纯拓扑模型）",
        "overrides": {"use_bigcn": True, "use_gat": True, "use_emotion": False},
    },
    {
        "name": "Baseline (GCN+SAGE)",
        "desc": "基础基线：单向 GCN + GraphSAGE，无情感特征",
        "overrides": {"use_bigcn": False, "use_gat": False, "use_emotion": False},
    },
]


def load_config(config_path: str = "config/experiments.yaml") -> Dict:
    """加载实验配置"""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    
    # 展平配置
    flat = {}
    for section in cfg.values():
        if isinstance(section, dict):
            flat.update(section)
    return flat


def run_ablation(
    graphs,
    config_path: str = "config/experiments.yaml",
    output_dir: str = "results/ablation",  
):
    """
    运行所有消融实验变体并汇总结果。
    
    Args:
        graphs: PyG Data 列表
        config_path: 配置文件路径
        output_dir: 结果保存目录
    """
    os.makedirs(output_dir, exist_ok=True)
    
    base_config = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    all_results = []
    
    logger.info("=" * 70)
    logger.info("🚀 启动消融实验引擎")
    logger.info(f"共 {len(ABLATION_VARIANTS)} 个变体，设备: {device}")
    logger.info("=" * 70)

    logger.info("强制重新从磁盘加载干净的图数据，防止 GPU 显存污染...")
    graphs = torch.load("data/processed/graphs.pt", map_location="cpu")
    
    for i, variant in enumerate(ABLATION_VARIANTS):
        logger.info(f"\n[{i+1}/{len(ABLATION_VARIANTS)}] 变体: {variant['name']}")
        logger.info(f"  描述: {variant['desc']}")
        
        # 合并配置
        exp_config = deepcopy(base_config)
        exp_config.update(variant["overrides"])
        exp_config["epochs"] = min(exp_config.get("epochs", 50), 30)  # 消融加速
        
        save_dir = os.path.join(output_dir, variant["name"].replace("/", "_").replace(" ", "_"))
        
        try:
            model, test_metrics, history = train_model(
                graphs=graphs,
                config=exp_config,
                save_dir=save_dir,
                device=device,
            )
            
            result = {
                "variant": variant["name"],
                "desc": variant["desc"],
                "config": variant["overrides"],
                "test_metrics": test_metrics,
                "status": "success",
            }
            all_results.append(result)
            
            logger.info(f"✓ {variant['name']} 完成: F1={test_metrics.get('f1_macro', 0):.4f}, AUC={test_metrics.get('auc', 0):.4f}")
            
        except Exception as e:
            logger.error(f"✗ {variant['name']} 失败: {e}")
            all_results.append({
                "variant": variant["name"],
                "status": "failed",
                "error": str(e),
            })
    
    # 打印汇总表格
    _print_summary_table(all_results)
    
    # 保存结果
    result_path = os.path.join(output_dir, "ablation_summary.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    logger.info(f"\n消融实验结果已保存: {result_path}")
    
    return all_results


def _print_summary_table(results: List[Dict]):
    """打印消融对比表"""
    logger.info("\n" + "=" * 80)
    logger.info("📊 消融实验汇总表")
    logger.info("=" * 80)
    header = f"{'变体':<25} {'F1-Macro':>10} {'AUC':>8} {'AP':>8} {'Acc':>8}"
    logger.info(header)
    logger.info("-" * 80)
    
    for r in results:
        if r.get("status") == "success":
            m = r.get("test_metrics", {})
            row = (
                f"{r['variant']:<25} "
                f"{m.get('f1_macro', 0):>10.4f} "
                f"{m.get('auc', 0):>8.4f} "
                f"{m.get('ap', 0):>8.4f} "
                f"{m.get('acc', 0):>8.4f}"
            )
        else:
            row = f"{r['variant']:<25} {'FAILED':>10}"
        logger.info(row)
    
    logger.info("=" * 80)
