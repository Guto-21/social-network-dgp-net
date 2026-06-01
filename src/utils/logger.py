"""
utils/logger.py
统一日志模块：负责所有训练日志与报错跟踪
"""
import logging
import sys
import os
from datetime import datetime


def get_logger(name: str, log_dir: str = "logs", level=logging.INFO) -> logging.Logger:
    """
    创建并返回一个标准 Logger 实例。
    同时向控制台和文件输出日志。
    """
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 避免重复添加 handler
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        "[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # 控制台 handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    # 文件 handler
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"{name}_{timestamp}.log")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    return logger


# 默认全局 logger
logger = get_logger("DGPNet")
