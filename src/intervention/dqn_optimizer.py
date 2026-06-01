"""
intervention/dqn_optimizer.py
DQN 强化学习优化器

用于优化干预推荐策略，通过模拟用户反馈奖励来迭代提升推荐效果。

状态 (State):   用户当前情感状态向量 [1, state_dim=128]
动作 (Action):  选择推荐策略索引 (0~action_dim-1)，每个索引对应不同类型的干预内容
奖励 (Reward):  
  +1.0: 用户点击了推荐内容（正向互动）
  +2.0: 用户情感向量负值降低（情绪明显改善）
   0.0: 无互动
  -0.5: 用户忽略推荐
TD 误差: δ = R + γ * max_a' Q(s', a') - Q(s, a)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from collections import deque
from typing import Tuple, Optional
from src.utils.logger import get_logger

logger = get_logger("dqn_optimizer")


class QNetwork(nn.Module):
    """Deep Q-Network：将状态映射到各动作的 Q 值"""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            state: [B, state_dim]
        Returns:
            q_values: [B, action_dim]
        """
        return self.net(state)


class ReplayBuffer:
    """经验回放缓冲区"""
    
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.stack(states),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.stack(next_states),
            torch.tensor(dones, dtype=torch.float32),
        )
    
    def __len__(self):
        return len(self.buffer)


class DQNOptimizer:
    """
    DQN 推荐策略优化器。
    
    使用 Double DQN + Experience Replay 稳定训练。
    """
    
    def __init__(
        self,
        state_dim: int = 128,
        action_dim: int = 10,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        lr: float = 1e-3,
        memory_size: int = 10000,
        batch_size: int = 64,
        target_update_freq: int = 10,
        device: Optional[torch.device] = None,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.device = device or torch.device("cpu")
        
        # 在线网络 + 目标网络（Double DQN）
        self.q_network = QNetwork(state_dim, action_dim).to(self.device)
        self.target_network = QNetwork(state_dim, action_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr)
        self.memory = ReplayBuffer(memory_size)
        
        self.steps = 0
        self.losses = []
        
        logger.info(f"DQN 初始化: state_dim={state_dim}, action_dim={action_dim}, device={self.device}")
    
    def select_action(self, state: torch.Tensor) -> int:
        """
        ε-贪心策略选择动作。
        
        Args:
            state: [state_dim] 或 [1, state_dim]
            
        Returns:
            action: int，推荐策略索引
        """
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        with torch.no_grad():
            state = state.unsqueeze(0).to(self.device)  # [1, state_dim]
            q_values = self.q_network(state)             # [1, action_dim]
            return q_values.argmax(dim=-1).item()
    
    def store_transition(
        self,
        state: torch.Tensor,
        action: int,
        reward: float,
        next_state: torch.Tensor,
        done: bool = False,
    ):
        """存储一条经验到回放缓冲区"""
        self.memory.push(
            state.cpu(),
            action,
            reward,
            next_state.cpu(),
            done,
        )
    
    def update_q_network(self) -> Optional[torch.Tensor]:
        """
        从经验回放中采样，计算 TD 误差，更新 Q 网络。
        
        TD 误差: δ = R + γ * max_a' Q_target(s', a') - Q(s, a)
        损失: L = MSE(δ)
        
        Returns:
            loss: 标量 Tensor，或 None（经验不足时）
        """
        if len(self.memory) < self.batch_size:
            return None
        
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        # 当前 Q 值：Q(s, a)
        q_values = self.q_network(states)  # [B, action_dim]
        q_sa = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)  # [B]
        
        # 目标 Q 值（Double DQN）：
        # - 用在线网络选择最优动作
        # - 用目标网络估计 Q 值
        with torch.no_grad():
            next_q_online = self.q_network(next_states)           # [B, action_dim]
            best_actions = next_q_online.argmax(dim=-1)            # [B]
            next_q_target = self.target_network(next_states)       # [B, action_dim]
            max_next_q = next_q_target.gather(1, best_actions.unsqueeze(1)).squeeze(1)  # [B]
            target_q = rewards + self.gamma * max_next_q * (1 - dones)  # [B]
        
        # TD 误差 & MSE 损失
        dqn_loss = F.mse_loss(q_sa, target_q)
        
        self.optimizer.zero_grad()
        dqn_loss.backward()
        # 梯度裁剪，防止梯度爆炸
        nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        self.steps += 1
        
        # 定期更新目标网络
        if self.steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # ε 衰减
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        self.losses.append(dqn_loss.item())
        return dqn_loss
    
    def simulate_intervention_episode(
        self,
        user_state: torch.Tensor,
        recommended_item_feature: torch.Tensor,
    ) -> Tuple[float, torch.Tensor]:
        """
        模拟一次干预交互，生成奖励和下一状态。
        
        奖励规则（模拟用户反馈）：
        - 若推荐内容与用户取反向量高度相似 → 高奖励
        - 情绪有所改善（情感向量负值降低）→ 额外奖励
        
        Args:
            user_state: [state_dim] 当前用户状态
            recommended_item_feature: [9] 推荐内容的情感特征
            
        Returns:
            reward (float): 即时奖励
            next_state (torch.Tensor): [state_dim] 下一状态
        """
        # 模拟情感状态更新：正面内容影响用户情绪
        # 用推荐内容特征（正面）与用户状态做加权混合
        item_proj = recommended_item_feature[:self.state_dim]  # 截断到 state_dim
        # 零填充至 state_dim
        if item_proj.shape[0] < self.state_dim:
            pad = torch.zeros(self.state_dim - item_proj.shape[0])
            item_proj = torch.cat([item_proj, pad])
        
        # 用户状态缓慢向正面内容移动（学习率 0.1）
        next_state = user_state + 0.1 * (item_proj - user_state)
        next_state = next_state.detach()
        
        # 计算奖励：情感强度是否下降
        # 情感向量均值越低 = 情绪越正面 = 奖励越高
        if self.state_dim >= 9:
            prev_neg = user_state[:9].mean().item()
            next_neg = next_state[:9].mean().item()
        else:
            prev_neg = user_state.mean().item()
            next_neg = next_state.mean().item()
        
        improvement = prev_neg - next_neg  # 正值 = 情绪改善
        reward = np.clip(improvement * 2.0, -1.0, 2.0)
        
        return float(reward), next_state
    
    def save(self, path: str):
        torch.save({
            "q_network": self.q_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "steps": self.steps,
        }, path)
        logger.info(f"DQN 模型已保存: {path}")
    
    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(ckpt["q_network"])
        self.target_network.load_state_dict(ckpt["target_network"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epsilon = ckpt.get("epsilon", self.epsilon_min)
        self.steps = ckpt.get("steps", 0)
        logger.info(f"DQN 模型已加载: {path}")
