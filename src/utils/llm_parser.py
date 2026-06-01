"""
utils/llm_parser.py
LLM 输出清洗器：强行过滤大模型幻觉，确保输出纯净的 9 维情感张量
"""
import json
import re
import torch
from typing import Optional, Dict

EMOTION_KEYS = ["anxiety", "depression", "anger", "fear", "sadness", "disgust", "shame", "envy", "fatigue"]


def validate_and_parse_emotion(raw_response: str) -> Optional[torch.Tensor]:
    """
    清洗并解析 LLM 返回的情感打分字符串。
    
    Args:
        raw_response (str): LLM 原始输出文本
        
    Returns:
        torch.Tensor: shape [9]，值域 [0, 10]；解析失败返回 None
    """
    if not raw_response or not isinstance(raw_response, str):
        return None
    
    # 1. 去除 Markdown 代码块格式 (```json ... ```)
    text = re.sub(r"```(?:json)?\s*", "", raw_response.strip())
    text = text.replace("```", "").strip()
    
    # 2. 尝试提取第一个 JSON 对象
    json_match = re.search(r'\{[^{}]+\}', text, re.DOTALL)
    if not json_match:
        return None
    
    try:
        parsed: Dict = json.loads(json_match.group())
    except json.JSONDecodeError:
        # 3. 尝试修复常见格式错误（尾随逗号等）
        fixed = re.sub(r',\s*}', '}', json_match.group())
        try:
            parsed = json.loads(fixed)
        except json.JSONDecodeError:
            return None
    
    # 4. 校验所有 9 个维度是否存在
    scores = []
    for key in EMOTION_KEYS:
        val = parsed.get(key)
        if val is None:
            # 尝试中文键名映射
            cn_map = {
                "焦虑": "anxiety", "抑郁": "depression", "愤怒": "anger",
                "恐惧": "fear", "悲伤": "sadness", "厌恶": "disgust",
                "羞耻": "shame", "嫉妒": "envy", "疲惫": "fatigue"
            }
            for cn_key, en_key in cn_map.items():
                if en_key == key and cn_key in parsed:
                    val = parsed[cn_key]
                    break
        
        if val is None:
            val = 0.0  # 缺失维度默认填充 0
        
        # 5. 边界夹紧：强制映射到 [0, 10]
        try:
            val = float(val)
        except (ValueError, TypeError):
            val = 0.0
        val = max(0.0, min(10.0, val))
        scores.append(val)
    
    return torch.tensor(scores, dtype=torch.float32)


def parse_batch(raw_responses: list) -> torch.Tensor:
    """
    批量解析 LLM 情感输出。
    解析失败的行用零向量填充，并给出警告。
    
    Args:
        raw_responses (list): LLM 原始响应列表
        
    Returns:
        torch.Tensor: shape [N, 9]
    """
    results = []
    failed_count = 0
    
    for i, resp in enumerate(raw_responses):
        tensor = validate_and_parse_emotion(resp)
        if tensor is None:
            failed_count += 1
            tensor = torch.zeros(9, dtype=torch.float32)
        results.append(tensor)
    
    if failed_count > 0:
        print(f"[LLMParser] 警告：{failed_count}/{len(raw_responses)} 条响应解析失败，已用零向量填充。")
    
    return torch.stack(results, dim=0)  # [N, 9]
