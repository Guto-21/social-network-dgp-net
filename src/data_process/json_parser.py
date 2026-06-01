"""
data_process/json_parser.py
底层解析器：专门针对真实微博数据集 (eid:xxx 格式与数组型 JSON) 定制
已升级：移除冗余 Mock 数据，新增中等规模安全抽样机制，优化单文件多帖读取
"""
import os
import json
import random
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from src.utils.logger import get_logger

logger = get_logger("json_parser")

def parse_single_post(post_data: dict) -> Tuple[str, List[float]]:
    """
    解析单条帖子，提取文本和 10 维基础特征矩阵
    
    10 维特征定义：
    [0] followers_count (粉丝数)
    [1] friends_count (关注数)
    [2] statuses_count (发博总数)
    [3] bi_followers_count (互粉数 - 反映社交真实性)
    [4] favourites_count (收藏数 - 活跃度)
    [5] verified (是否认证 1/0)
    [6] account_age_days (账号注册到发博时的存活天数 - 识别刚注册的水军)
    [7] reposts_count (该帖子的转发数)
    [8] comments_count (该帖子的评论数)
    [9] attitudes_count (该帖子的点赞数)
    """
    # --- 1. 提取正文 ---
    text = post_data.get("text", "") or post_data.get("original_text", "") or ""
    
    # --- 2. 提取用户特征 (User Profile) ---
    followers = float(post_data.get("followers_count", 0) or 0)
    friends = float(post_data.get("friends_count", 0) or 0)
    statuses = float(post_data.get("statuses_count", 0) or 0)
    bi_followers = float(post_data.get("bi_followers_count", 0) or 0)
    favourites = float(post_data.get("favourites_count", 0) or 0)
    verified = float(1 if post_data.get("verified", False) else 0)
    
    # 计算账号存活天数 = (发帖时间戳 - 注册时间戳) / 一天的秒数
    post_time = post_data.get("t", 0)
    created_time = post_data.get("user_created_at", 0)
    if post_time > created_time and created_time > 0:
        account_age_days = (post_time - created_time) / (24 * 3600)
    else:
        account_age_days = 0.0
        
    # --- 3. 提取帖子热度特征 (Post Engagement) ---
    reposts = float(post_data.get("reposts_count", 0) or 0)
    comments = float(post_data.get("comments_count", 0) or 0)
    attitudes = float(post_data.get("attitudes_count", 0) or 0)
    
    # --- 4. 组装 10 维特征向量 ---
    profile = [
        followers, friends, statuses, bi_followers, favourites, 
        verified, account_age_days, reposts, comments, attitudes
    ]
    
    return text, profile

def parse_events(
    events_txt_path: str, 
    posts_dir: str, 
    max_events: Optional[int] = 150  # 🌟 默认只抽取 150 个事件，保护额度和显存
) -> Tuple[Dict[str, List[str]], List[str], torch.Tensor, Dict[str, int], Dict[str, int]]:
    
    propagation_trees: Dict[str, List[str]] = {}
    event_labels: Dict[str, int] = {}
    all_texts: List[str] = []
    all_profiles: List[List[float]] = []
    post_id_to_idx: Dict[str, int] = {}
    
    logger.info(f"开始解析真实事件列表: {events_txt_path}")
    
    if not os.path.exists(events_txt_path):
        raise FileNotFoundError(f"❌ 找不到事件列表文件: {events_txt_path}")
    
    with open(events_txt_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    
    # ================= 🌟 安全抽样机制 =================
    if max_events and max_events < len(lines):
        random.seed(42)  
        random.shuffle(lines)
        lines = lines[:max_events]
        logger.warning(f"🛡️ 安全拦截生效：随机抽取了 {max_events} 个事件 (原总数 {len(lines)})")
    # ===================================================

    loaded_count, missing_count = 0, 0
    
    for line in lines:
        # 1. 解析 eid:xxx \t label:1 \t id1 id2 id3
        parts = line.split("\t")
        if len(parts) < 3:
            continue
            
        event_id = parts[0].replace("eid:", "").strip()
        label_str = parts[1].replace("label:", "").strip()
        
        # 你的帖子 ID 是用空格隔开的
        post_ids = parts[2].strip().split()
        
        label = 1 if label_str == "1" else 0
        event_labels[event_id] = label
        propagation_trees[event_id] = post_ids
        
        # 2. 读取该事件打包的 JSON 文件 (里面是一个列表)
        json_path = os.path.join(posts_dir, f"{event_id}.json")
        post_data_map = {}
        
        if os.path.exists(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as jf:
                    posts_list = json.load(jf)
                    # 将列表转换为字典，方便通过 id 快速查找
                    if isinstance(posts_list, list):
                        post_data_map = {str(p.get("id")): p for p in posts_list}
            except Exception as e:
                logger.error(f"解析文件 {json_path} 失败: {e}")

        # 3. 对齐并提取特征
        for pid in post_ids:
            if pid in post_id_to_idx:
                continue
                
            if pid in post_data_map:
                text, profile = parse_single_post(post_data_map[pid])
                loaded_count += 1
            else:
                text, profile = "", [0.0] * 10
                missing_count += 1
            
            post_id_to_idx[pid] = len(all_texts)
            all_texts.append(text)
            all_profiles.append(profile)
    
    logger.info(f"✅ 解析完成: {len(propagation_trees)} 个事件, 共 {len(all_texts)} 个节点")
    logger.info(f"📊 成功加载特征: {loaded_count}, 缺失/空缺: {missing_count}")
    
    # 归一化与 Tensor 转换
    profiles_array = np.array(all_profiles, dtype=np.float32)
    col_means = np.nanmean(np.where(profiles_array == 0, np.nan, profiles_array), axis=0)
    col_means = np.nan_to_num(col_means, nan=0.0)
    
    # 需要做 log 归一化的列索引 (跳过 verified(5))
    cols_to_log = [0, 1, 2, 3, 4, 6, 7, 8, 9] 
    for col in cols_to_log:
        profiles_array[:, col] = np.clip(profiles_array[:, col], a_min=0, a_max=None)
        profiles_array[:, col] = np.log1p(profiles_array[:, col])
        
    user_profiles = torch.tensor(profiles_array, dtype=torch.float32)
    
    return propagation_trees, all_texts, user_profiles, event_labels, post_id_to_idx

def get_user_profile(user_info: dict) -> List[float]:
    """供外部调用的统一接口"""
    _, profile = parse_single_post(user_info)
    return profile