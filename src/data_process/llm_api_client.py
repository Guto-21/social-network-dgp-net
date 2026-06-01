"""
data_process/llm_api_client.py
LLM 情感提纯器：异步并发调用大模型 API，支持断点续传与安全落盘
已优化：原子写入防损坏，全局 Client 复用防端口耗尽
"""
import os
import json
import asyncio
import time
import torch
import sys

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from typing import List, Optional, Dict
from pathlib import Path

from src.utils.llm_parser import parse_batch, validate_and_parse_emotion, EMOTION_KEYS
from src.utils.logger import get_logger

logger = get_logger("llm_api_client")

# 全局异步锁，控制并发数
semaphore = None

def _load_config() -> Dict:
    """从 .env 或环境变量加载 LLM 配置"""
    env_path = Path("config/.env")
    if env_path.exists():
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, val = line.split("=", 1)
                    os.environ.setdefault(key.strip(), val.strip())
    
    provider = os.environ.get("LLM_PROVIDER", "openai").lower()
    
    if provider == "openrouter":
        return {
            "api_key": os.environ.get("OPENROUTER_API_KEY", ""),
            "base_url": os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            "model": os.environ.get("OPENROUTER_MODEL", "deepseek/deepseek-v3.2"),
        }
    elif provider == "qwen":
        return {
            "api_key": os.environ.get("QWEN_API_KEY", ""),
            "base_url": os.environ.get("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
            "model": os.environ.get("QWEN_MODEL", "qwen-turbo"),
        }
    elif provider == "deepseek":
        return {
            "api_key": os.environ.get("DEEPSEEK_API_KEY", ""),
            "base_url": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
            "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
        }
    else:  
        return {
            "api_key": os.environ.get("OPENAI_API_KEY", ""),
            "base_url": None,
            "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        }

def _mock_emotion_response(text: str) -> str:
    import random
    random.seed(hash(text) % 10000)
    neg_keywords = ["崩溃", "愤怒", "焦虑", "悲伤", "累", "难受", "绝望", "害怕", "厌恶", "嫉妒"]
    pos_keywords = ["开心", "高兴", "愉快", "不错", "好", "棒"]
    
    neg_score_base = sum(3.0 for kw in neg_keywords if kw in text)
    neg_score_base = min(neg_score_base, 8.0)
    pos_factor = 1.0 if any(kw in text for kw in pos_keywords) else 0.0
    
    scores = {}
    for key in EMOTION_KEYS:
        base = max(0.0, neg_score_base + random.uniform(-2, 2) - pos_factor * 4)
        scores[key] = round(min(10.0, max(0.0, base)), 1)
    return json.dumps(scores, ensure_ascii=False)


async def _call_llm_async(
    client,           # 🌟 修复：直接传入初始化好的 client
    text_idx: int,
    text: str,
    sys_prompt: str,
    user_prompt_template: str,
    config: Dict,
    max_retries: int = 3,
) -> tuple:
    """异步调用 LLM API"""
    global semaphore
    async with semaphore:  
        if client is None:
            return text_idx, _mock_emotion_response(text)
        
        user_prompt = user_prompt_template.replace("{text}", text[:500])
        
        for attempt in range(max_retries):
            try:
                response = await client.chat.completions.create(
                    model=config["model"],
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.1,
                    max_tokens=200,
                )
                return text_idx, response.choices[0].message.content or ""
            except Exception as e:
                wait_time = 2 ** attempt
                logger.warning(
                    f"文本 {text_idx} 调用失败 (尝试 {attempt+1}/{max_retries}): {e}，等待 {wait_time}s"
                )
                await asyncio.sleep(wait_time)
        
        logger.error(f"文本 {text_idx} 多次重试失败，返回零向量")
        return text_idx, json.dumps({k: 0.0 for k in EMOTION_KEYS})


def _safe_save_cache(cache: Dict, cache_path: str):
    """🌟 修复：原子写入机制，防止写一半断电导致整个缓存崩溃"""
    tmp_path = cache_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, cache_path)  # 瞬间替换旧文件


async def process_batch_async(
    texts_to_process: List[tuple],
    sys_prompt: str,
    user_prompt_template: str,
    config: Dict,
    max_concurrent: int,
    cache: Dict[str, str],
    cache_path: str,
    save_interval: int = 100
) -> Dict[int, str]:
    """异步处理一批文本，支持【边跑边存】"""
    global semaphore
    semaphore = asyncio.Semaphore(max_concurrent)
    
    # 🌟 修复：在循环外部只实例化一次连接池
    client = None
    try:
        from openai import AsyncOpenAI
        client_kwargs = {"api_key": config["api_key"]}
        if config.get("base_url"):
            client_kwargs["base_url"] = config["base_url"]
        client = AsyncOpenAI(**client_kwargs)
    except ImportError:
        logger.warning("openai 库未安装，使用 Mock 模式")
    
    tasks = [
        _call_llm_async(client, idx, text, sys_prompt, user_prompt_template, config)
        for idx, text in texts_to_process
    ]
    
    results = {}
    completed_tasks = 0
    unsaved_count = 0
    
    for task in asyncio.as_completed(tasks):
        idx, response = await task
        results[idx] = response
        
        cache[str(idx)] = response 
        
        completed_tasks += 1
        unsaved_count += 1
        
        if completed_tasks % 20 == 0:
            logger.info(f"异步处理进度: {completed_tasks}/{len(tasks)}")
            
        if unsaved_count >= save_interval:
            _safe_save_cache(cache, cache_path)
            logger.info(f"💾 [安全存档] 进度 ({completed_tasks}/{len(tasks)}) 已原子写入磁盘！")
            unsaved_count = 0
            
    if unsaved_count > 0:
        _safe_save_cache(cache, cache_path)
            
    return results


def extract_and_validate_emotions(
    texts: List[str],
    sys_prompt_path: str = "prompts/emotion_system_prompt.txt",
    user_prompt_path: str = "prompts/emotion_user_prompt.txt",
    cache_path: str = "data/interim/llm_emotions.json",
    max_concurrent: int = 50,
    use_mock: bool = False,
) -> torch.Tensor:
    
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    
    cache: Dict[str, str] = {}
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f)
        logger.info(f"从缓存加载 {len(cache)} 条情感结果")
    
    sys_prompt = ""
    if os.path.exists(sys_prompt_path):
        with open(sys_prompt_path, "r", encoding="utf-8") as f:
            sys_prompt = f.read()
    
    user_prompt_template = "请对以下文本进行九维情感打分，直接输出 JSON：\n{text}"
    if os.path.exists(user_prompt_path):
        with open(user_prompt_path, "r", encoding="utf-8") as f:
            user_prompt_template = f.read()
    
    config = _load_config()
    has_api_key = bool(config["api_key"] and "your_" not in config["api_key"])
    if not has_api_key and not use_mock:
        logger.warning("未检测到 API Key，自动切换为 Mock 模式")
        use_mock = True
    
    raw_responses = [""] * len(texts)
    
    for i in range(len(texts)):
        text_key = str(i)
        if text_key in cache:
            raw_responses[i] = cache[text_key]
            
    texts_to_process = []
    for i, text in enumerate(texts):
        if str(i) not in cache:
            if use_mock or not text.strip():
                response = _mock_emotion_response(text)
                raw_responses[i] = response
                cache[str(i)] = response
            else:
                texts_to_process.append((i, text))
                
    if texts_to_process and not use_mock:
        logger.info(f"\n🚀 开始异步处理 {len(texts_to_process)} 条文本，最大并发数: {max_concurrent}")
        start_time = time.time()
        
        async_results = asyncio.run(
            process_batch_async(
                texts_to_process=texts_to_process,
                sys_prompt=sys_prompt,
                user_prompt_template=user_prompt_template,
                config=config,
                max_concurrent=max_concurrent,
                cache=cache,
                cache_path=cache_path,
                save_interval=200
            )
        )
        
        for idx, response in async_results.items():
            raw_responses[idx] = response
            
        end_time = time.time()
        logger.info(f"✅ 异步处理完成！耗时: {end_time - start_time:.2f}s")
    
    # 兜底保存，确保所有 mock 数据或扫尾数据都持久化
    _safe_save_cache(cache, cache_path)
    
    emotion_matrix = parse_batch(raw_responses)
    logger.info(f"情感矩阵维度: {emotion_matrix.shape}")
    return emotion_matrix