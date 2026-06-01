"""
main.py
全局入口：串联整个 DGP-Net 系统的一键运行脚本

使用方式：
  python main.py                    # 完整运行（数据处理 + 训练 + 干预）
  python main.py --skip-data        # 跳过数据处理（已有 processed 数据）
  python main.py --ablation         # 额外运行消融实验
  python main.py --eval-only        # 只做评估（需要已训练模型）
"""
import os
import sys
import argparse
import yaml
import torch
from pathlib import Path

# 将项目根目录加入 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils.logger import get_logger

logger = get_logger("main")

def load_env():
    """加载 .env 配置文件"""
    env_path = Path("config/.env")
    if env_path.exists():
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, val = line.split("=", 1)
                    os.environ.setdefault(key.strip(), val.strip())
    logger.info("配置文件加载完成")


def load_config(config_path: str = "config/experiments.yaml") -> dict:
    """加载实验配置，展平为单层字典"""
    if not os.path.exists(config_path):
        logger.warning(f"配置文件不存在: {config_path}，使用默认配置")
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    flat = {}
    for section in cfg.values():
        if isinstance(section, dict):
            flat.update(section)
    return flat


def phase0_build_data(config: dict) -> list:
    """
    阶段零：数据解析与图构建管道
    
    返回 PyG Data 图列表
    """
    logger.info("\n" + "=" * 60)
    logger.info("📦 阶段零：数据解析与特征工程")
    logger.info("=" * 60)
    
    graphs_path = "data/processed/graphs.pt"
    
    # 如果已有处理好的数据，直接加载
    if os.path.exists(graphs_path):
        logger.info(f"检测到已处理图数据，直接加载: {graphs_path}")
        graphs = torch.load(graphs_path, map_location="cpu")
        logger.info(f"加载 {len(graphs)} 个图")
        return graphs
    
    from src.data_process.json_parser import parse_events
    from src.data_process.llm_api_client import extract_and_validate_emotions
    from src.data_process.graph_builder import build_pyg_data, build_intervention_pool
    
    # Step 1: 解析原始数据
    logger.info("Step 1: 解析 events.txt 与 post JSON 文件...")
    propagation_trees, all_texts, user_profiles, event_labels, post_id_to_idx = parse_events(
        events_txt_path="data/raw/events.txt",
        posts_dir="data/raw/posts",
    )
    
    logger.info(f"✓ 解析完成: {len(propagation_trees)} 个事件, {len(all_texts)} 个节点")
    logger.info(f"  user_profiles.shape: {user_profiles.shape}")
    
    # Step 2: LLM 情感提取
    logger.info("\nStep 2: LLM 九维情感提取（支持断点续传）...")
    emotion_matrix = extract_and_validate_emotions(
        texts=all_texts,
        sys_prompt_path="prompts/emotion_system_prompt.txt",
        user_prompt_path="prompts/emotion_user_prompt.txt",
        cache_path="data/interim/llm_emotions.json",
    )
    logger.info(f"✓ 情感矩阵: {emotion_matrix.shape}  值域示例: [{emotion_matrix.min():.2f}, {emotion_matrix.max():.2f}]")
    
    # Step 3: 构建 PyG 图
    logger.info("\nStep 3: 构建 PyG 传播图...")
    graphs = build_pyg_data(
        propagation_trees=propagation_trees,
        post_id_to_idx=post_id_to_idx,
        user_profiles=user_profiles,
        emotion_matrix=emotion_matrix,
        event_labels=event_labels,
        save_path=graphs_path,
        feature_dim=config.get("node_feature_dim", 128),
    )
    
    # Step 4: 构建干预内容池
    logger.info("\nStep 4: 构建干预内容池...")
    build_intervention_pool(
        emotion_matrix=emotion_matrix,
        labels=torch.zeros(len(all_texts)),  # 占位
        save_path="data/processed/intervention_pool.pt",
    )
    
    return graphs


def phase1_2_train(graphs: list, config: dict, device: torch.device):
    """
    阶段一、二：DGP-Net 训练
    """
    logger.info("\n" + "=" * 60)
    logger.info("🧠 阶段一、二：DGP-Net 图神经网络训练")
    logger.info("=" * 60)
    
    from train import train_model
    model, test_metrics, history = train_model(
        graphs=graphs,
        config=config,
        save_dir="checkpoints",
        device=device,
    )
    return model, test_metrics


def phase3_intervention(model, graphs: list, config: dict, device: torch.device):
    """
    阶段三：负面信息干预系统
    """
    logger.info("\n" + "=" * 60)
    logger.info("🛡️  阶段三：负面信息干预与对冲推荐")
    logger.info("=" * 60)
    
    from evaluate import run_intervention_pipeline
    
    pool_path = "data/processed/intervention_pool.pt"
    if os.path.exists(pool_path):
        intervention_pool = torch.load(pool_path, map_location="cpu")
    else:
        logger.warning("干预内容池不存在，使用随机正面内容模拟")
        intervention_pool = torch.rand(100, 9) * 3.0
    
    stats, dqn, recommendations = run_intervention_pipeline(
        model=model,
        graphs=graphs[:20],  # 取前 20 个图做演示干预
        intervention_pool=intervention_pool,
        config=config,
        device=device,
    )
    
    # 打印示例推荐结果
    if recommendations:
        logger.info("\n📋 示例干预推荐（前5条）：")
        for rec in recommendations[:5]:
            logger.info(
                f"  图#{rec['graph_idx']} 节点#{rec['node_idx']} "
                f"| 传播概率: {rec['prob']:.3f} "
                f"| 推荐内容 ID: {rec['recommended_items']}"
            )
    
    return stats, dqn


def main():
    parser = argparse.ArgumentParser(description="DGP-Net 一键运行脚本")
    parser.add_argument("--skip-data", action="store_true", help="跳过数据处理阶段")
    parser.add_argument("--ablation", action="store_true", help="运行消融实验")
    parser.add_argument("--eval-only", action="store_true", help="仅评估（需要已训练模型）")
    parser.add_argument("--device", type=str, default=None, help="指定设备: cpu / cuda / cuda:0")
    args = parser.parse_args()
    
    # ===== 0. 环境与配置加载 =====
    load_env()
    config = load_config("config/experiments.yaml")
    
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"DGP-Net 系统启动 | 设备: {device}")
    logger.info(f"PyTorch: {torch.__version__}")
    
    # ===== 1. 阶段零：数据构建 =====
    if args.eval_only:
        graphs_path = "data/processed/graphs.pt"
        if not os.path.exists(graphs_path):
            logger.error("eval-only 模式需要已处理的图数据，请先运行完整流程")
            sys.exit(1)
        graphs = torch.load(graphs_path, map_location="cpu")
    elif not args.skip_data:
        graphs = phase0_build_data(config)
    else:
        graphs_path = "data/processed/graphs.pt"
        if os.path.exists(graphs_path):
            graphs = torch.load(graphs_path, map_location="cpu")
        else:
            logger.warning("skip-data 模式但数据不存在，重新构建...")
            graphs = phase0_build_data(config)
    
    logger.info(f"\n✓ 图数据就绪: {len(graphs)} 个图")
    if graphs:
        sample = graphs[0]
        logger.info(f"  示例图: 节点数={sample.num_nodes}, 边数={sample.num_edges}")
        logger.info(f"  x.shape={sample.x.shape}, y.shape={sample.y.shape}")
    
    # ===== 2. 仅评估模式 =====
    if args.eval_only:
        ckpt_path = "checkpoints/dgp_net_best.pt"
        if not os.path.exists(ckpt_path):
            logger.error(f"模型文件不存在: {ckpt_path}")
            sys.exit(1)
        from evaluate import evaluate
        evaluate(model_path=ckpt_path, config=config, device=device)
        return
    
    # ===== 3. 阶段一、二：训练 DGP-Net =====
    model, test_metrics = phase1_2_train(graphs, config, device)
    
    logger.info("\n📊 最终测试指标：")
    from src.utils.metrics import format_metrics
    logger.info(format_metrics(test_metrics))
    
    # ===== 4. 阶段三：干预系统 =====
    stats, dqn = phase3_intervention(model, graphs, config, device)
    
    logger.info("\n🛡️  干预系统统计：")
    for k, v in stats.items():
        logger.info(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    
    # ===== 5. 消融实验（可选）=====
    if args.ablation:
        logger.info("\n" + "=" * 60)
        logger.info("🔬 启动消融实验")
        logger.info("=" * 60)
        from run_ablation import run_ablation
        run_ablation(graphs=graphs)
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ DGP-Net 系统全流程运行完成！")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
