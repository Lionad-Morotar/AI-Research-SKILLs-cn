# 算法比较

OpenRLHF 中强化学习算法的完整指南：PPO、REINFORCE++、GRPO、RLOO 及其变体。

## 概述

OpenRLHF 支持通过 `--advantage_estimator` 选择 6 种强化学习算法：
- **gae** - 使用广义优势估计的 PPO
- **reinforce** - REINFORCE++（无 critic 的 PPO 优化）
- **reinforce_baseline** - 带基线的 REINFORCE++
- **group_norm** - GRPO（组归一化策略优化）
- **dr_grpo** - Dr. GRPO（无标准差归一化的 GRPO）
- **rloo** - 带在线离策略校正的强化学习

## 算法详情

### PPO（近端策略优化）

**公式**：
```
loss = -min(ratio * advantages, clip(ratio, 1-ε, 1+ε) * advantages)
ratio = π_new(a|s) / π_old(a|s)
```

**特点**：
- **稳定性**：高（裁剪目标防止大幅更新）
- **内存**：高（存储 actor + critic 经验）
- **速度**：中等（critic 训练开销）
- **要求**：需要 critic 网络进行价值估计

**实现**：
```python
surr1 = ratio * advantages
surr2 = ratio.clamp(1 - clip_eps_low, 1 + clip_eps_high) * advantages
loss = -torch.min(surr1, surr2)
```

**何时使用**：
- 通用 RLHF
- 复杂奖励函数
- 需要稳定训练

**超参数**：
```bash
--advantage_estimator gae  # 启用 PPO
--clip_eps_low 0.2         # 裁剪下界
--clip_eps_high 0.2        # 裁剪上界
--actor_learning_rate 1e-6
--critic_learning_rate 9e-6
--init_kl_coef 0.01
```

### REINFORCE++

**公式**：
```
loss = -ratio * advantages  (with PPO-clip)
advantages = cumulative_returns - baseline
```

**特点**：
- **稳定性**：高于 GRPO
- **内存**：较低（无 critic 网络）
- **速度**：比 PPO 快
- **要求**：无需 critic 网络

**核心创新**：将 PPO 优化（优势归一化、PPO-clip 损失）集成到 REINFORCE 中，同时消除 critic 网络开销。

**何时使用**：
- 想要 PPO 稳定性但不需要 critic
- 内存预算有限
- 优先快速训练

**超参数**：
```bash
--advantage_estimator reinforce
--critic_pretrain None  # 无需 critic
--init_kl_coef 0.01
--actor_learning_rate 1e-6
```

### REINFORCE++-baseline

**公式**：
```
rewards = rewards - mean(rewards_same_prompt)
```

**特点**：
- **稳定性**：非常高
- **内存**：较低（无 critic）
- **速度**：比 PPO 快
- **要求**：每个 prompt 需要多个样本

**核心创新**：使用同一 prompt 多个样本的平均奖励作为基线来重塑奖励。

**何时使用**：
- RLVR（通过验证器奖励的强化学习）设置
- 奖励模式变化（0/1/-0.5）
- 每个 prompt 有多个样本可用

**超参数**：
```bash
--advantage_estimator reinforce_baseline
--n_samples_per_prompt 4  # 必须 > 1
--init_kl_coef 0.01
```

### GRPO（组归一化策略优化）

**公式**：
```
rewards = (rewards - mean(rewards)) / (std(rewards) + 1e-9)
loss = -ratio * normalized_advantages
KL loss (optional): k1, k2, or k3 estimator
```

**特点**：
- **稳定性**：低于 REINFORCE++
- **内存**：较低（无 critic）
- **速度**：快
- **要求**：组奖励归一化

**核心创新**：基于组的优势归一化，可选 KL 损失。

**何时使用**：
- 探索策略优化变体
- 需要奖励归一化
- 内存受限

**超参数**：
```bash
--advantage_estimator group_norm
--use_kl_loss                # 启用 KL 损失
--kl_estimator k3            # k3 用于损失，k2 ≈ k1
--init_kl_coef 0.01
--no_advantage_std_norm      # 可选：禁用标准差归一化
```

**KL 估计器方差**：
- **k3**：在分类分布下方差较大
- **k1, k2**：方差相似，k2 ≈ k1 用于损失

### Dr. GRPO

**公式**：
```
rewards = rewards - mean(rewards)  # No std normalization
```

**特点**：
- **稳定性**：与 GRPO 相似
- **内存**：较低（无 critic）
- **速度**：快
- **要求**：仅需组均值归一化

**核心创新**：从 GRPO 中移除局部组归一化的 `/std`（在 RL 方差缩减理论中不需要）。

**何时使用**：
- GRPO 变体实验
- 避免标准差归一化问题

**超参数**：
```bash
--advantage_estimator dr_grpo
--init_kl_coef 0.01
```

### RLOO（带在线离策略校正的 RL）

**公式**：
```
baseline = (sum(rewards) - rewards) / (n_samples - 1)
rewards = rewards - baseline
loss = -ratio * advantages  (with PPO-clip)
```

**特点**：
- **稳定性**：高（PPO-clip）
- **内存**：较低（无 critic）
- **速度**：快
- **要求**：每个 prompt 需要多个样本，逐 token KL

**核心创新**：结合逐 token KL 奖励和 PPO-clip 损失。

**何时使用**：
- 需要逐 token KL 奖励
- 想要 PPO 稳定性但不需要 critic
- 每个 prompt 有多个样本

**超参数**：
```bash
--advantage_estimator rloo
--n_samples_per_prompt 4  # 必须 > 1
--init_kl_coef 0.01
```

## 对比表

| 算法 | Critic | 稳定性 | 内存 | 速度 | 最佳用途 |
|-----------|--------|-----------|--------|-------|----------|
| PPO | ✅ 是 | ⭐⭐⭐⭐⭐ | 高 | 中等 | 通用场景 |
| REINFORCE++ | ❌ 否 | ⭐⭐⭐⭐ | 低 | **快** | 无 critic 的 PPO |
| REINFORCE++-baseline | ❌ 否 | ⭐⭐⭐⭐⭐ | 低 | **快** | RLVR 设置 |
| GRPO | ❌ 否 | ⭐⭐⭐ | 低 | 快 | 奖励归一化 |
| Dr. GRPO | ❌ 否 | ⭐⭐⭐ | 低 | 快 | GRPO 变体 |
| RLOO | ❌ 否 | ⭐⭐⭐⭐ | 低 | 快 | 逐 token KL |

## 经验数据结构

**PPO（带 critic）**：
```python
@dataclass
class Experience:
    sequences: torch.Tensor       # Token 序列
    attention_mask: torch.Tensor  # 注意力掩码
    action_mask: torch.Tensor     # 动作掩码
    action_log_probs: torch.Tensor # Log π(a|s)
    values: torch.Tensor          # Critic 价值估计
    returns: torch.Tensor         # 累积回报
    advantages: torch.Tensor      # GAE 优势
    reward: float                 # 总奖励
    kl: torch.Tensor             # KL 散度
```

**REINFORCE++（无 critic）**：
```python
# 不存储 values、returns 或 advantages
# 仅存储 sequences、log_probs 和 rewards
```

## 内存对比（7B 模型）

| 算法 | 组件 | 内存（8× A100） |
|-----------|-----------|------------------|
| PPO | Actor + Critic + Reward + Ref | ~40GB |
| REINFORCE++ | Actor + Reward + Ref | ~28GB |
| GRPO | Actor + Reward + Ref | ~28GB |
| RLOO | Actor + Reward + Ref | ~28GB |

**节省**：无 critic 可减少约 30% 内存

## 速度对比

**相对训练时间**（7B 模型，1000 步）：
- PPO：1.0× 基准
- REINFORCE++：**0.75×**（快 25%）
- GRPO：0.80×
- RLOO：0.80×

**REINFORCE++ 更快的原因**：
- 无 critic 训练
- 无价值函数更新
- 更少的反向传播

## 选择算法

### 决策树

```
需要最大稳定性？
  ├─ 是 → PPO（带 critic）
  └─ 否 ↓

每个 prompt 有多个样本？
  ├─ 是 ↓
  │   └─ RLVR 设置且奖励变化？
  │       ├─ 是 → REINFORCE++-baseline
  │       └─ 否 → RLOO（如需逐 token KL）
  └─ 否 ↓

想要比 PPO 更快？
  └─ 是 → REINFORCE++（最稳定的无 critic 方案）

正在实验归一化？
  └─ 是 → GRPO 或 Dr. GRPO
```

### 按使用场景

**生产部署**：
```bash
# 最大稳定性
--advantage_estimator gae  # PPO
--clip_eps_low 0.2
--init_kl_coef 0.01
```

**内存受限**：
```bash
# 无 critic，稳定
--advantage_estimator reinforce  # REINFORCE++
--critic_pretrain None
```

**RLVR / 验证奖励**：
```bash
# 基线奖励重塑
--advantage_estimator reinforce_baseline
--n_samples_per_prompt 4
```

**研究 / 实验**：
```bash
# 探索 GRPO 变体
--advantage_estimator group_norm
--use_kl_loss --kl_estimator k3
```

## 高级配置

### 奖励归一化

**PPO（无需手动归一化）**：
```bash
--advantage_estimator gae
# GAE 处理优势归一化
```

**GRPO（组归一化）**：
```bash
--advantage_estimator group_norm
--normalize_reward  # 可选的额外归一化
```

**禁用标准差归一化**：
```bash
--no_advantage_std_norm  # 仅保留均值归一化
```

### KL 惩罚配置

**所有算法支持**：
```bash
--init_kl_coef 0.01    # 初始 KL 系数
--kl_target 0.1        # 目标 KL 散度
--kl_horizon 10000     # 达到目标的步数
```

**GRPO 专用**：
```bash
--use_kl_loss          # 启用 KL 损失项
--kl_estimator k3      # 损失函数选择
```

### 裁剪配置

**PPO 裁剪**：
```bash
--clip_eps_low 0.2     # 下界
--clip_eps_high 0.2    # 上界
```

**奖励裁剪**：
```bash
--reward_clip_range 10.0  # 将奖励裁剪到 [-10, 10]
```

## 常见问题

### PPO 不稳定

**症状**：大幅策略更新、发散

**解决方案**：减小裁剪范围
```bash
--clip_eps_low 0.1     # 从 0.2 减小
--clip_eps_high 0.1
```

### GRPO 高方差

**症状**：GRPO 训练不稳定

**解决方案**：切换到 REINFORCE++
```bash
--advantage_estimator reinforce  # 更稳定
```

### PPO 内存 OOM

**症状**：critic 训练期间 OOM

**解决方案**：切换到无 critic 方案
```bash
--advantage_estimator reinforce  # 无 critic
--critic_pretrain None
```

### RLOO/Baseline 需要多个样本

**症状**：`AssertionError: n_samples_per_prompt must be > 1`

**解决方案**：
```bash
--n_samples_per_prompt 4  # 最小 2，推荐 4-8
```

## 参考资料

- PPO 论文：https://arxiv.org/abs/1707.06347
- GRPO 论文：https://arxiv.org/abs/2402.03300
- OpenRLHF：https://github.com/OpenRLHF/OpenRLHF
- OpenRLHF 论文：https://arxiv.org/abs/2405.11143
