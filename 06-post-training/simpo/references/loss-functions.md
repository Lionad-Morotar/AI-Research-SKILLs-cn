# 损失函数

SimPO 损失函数和数学公式的完整指南。

## 概述

SimPO 支持两种损失类型：
- **Sigmoid**（默认）- 平滑、可微分的损失
- **Hinge** - 基于边界的稀疏损失

两者都是无参考模型的（不需要参考模型）。

## SimPO 损失公式

### 核心计算

**步骤 1：对数概率比**：
```
pi_logratios = log P_θ(y_chosen|x) - log P_θ(y_rejected|x)
```

**步骤 2：应用目标边界**：
```
logits = pi_logratios - γ/β
```
其中：
- γ/β = `gamma_beta_ratio`（目标边界）

**步骤 3：计算损失**（取决于损失类型）

### Sigmoid 损失（默认）

**公式**：
```
L = -log σ(β * logits) * (1 - ε) - log σ(-β * logits) * ε
```

其中：
- β = `beta`（奖励缩放）
- σ = sigmoid 函数
- ε = `label_smoothing`（默认 0.0）

**实现**：
```python
losses = (
    -F.logsigmoid(self.beta * logits) * (1 - self.label_smoothing)
    - F.logsigmoid(-self.beta * logits) * self.label_smoothing
)
```

**特点**：
- 平滑、连续的梯度
- 具有概率解释
- 大多数任务的标准选择
- 与较高的 beta 值配合良好

### Hinge 损失

**公式**：
```
L = max(0, 1 - β * logits)
```

**实现**：
```python
losses = torch.relu(1 - self.beta * logits)
```

**特点**：
- 非平滑（在 logits = 1/β 处有拐点）
- 基于边界（SVM 风格）
- 可以产生更稀疏的解
- 较少使用

## 与 DPO 的比较

### DPO 损失（需要参考模型）

**公式**：
```
L_DPO = -E[log σ(β * log(π_θ(y_w|x)/π_ref(y_w|x)) - β * log(π_θ(y_l|x)/π_ref(y_l|x)))]
```

**关键特性**：
- 需要参考模型 π_ref
- 通过参考对数概率进行归一化
- 更保守（保持接近参考模型）

### SimPO 损失（无参考模型）

**公式**：
```
L_SimPO = -log σ(β * (log π_θ(y_w|x) - log π_θ(y_l|x) - γ/β))
```

**关键特性**：
- 不需要参考模型
- 直接偏好优化
- 目标边界 γ/β 控制偏好强度
- 更高效（更少的模型前向传播）

**可视化比较**：
```
DPO:    [策略] - [参考] → 损失
SimPO:  [策略]               → 损失
```

## 平均对数概率奖励

### 计算

**每个 token 的对数概率**：
```python
# 获取每个 token 的对数概率
per_token_logps = log_softmax(logits).gather(dim=-1, index=labels)

# 创建掩码以忽略填充
loss_mask = (labels != label_pad_token_id)
```

**平均对数概率**（如果 `average_log_prob=True`）：
```python
avg_logp = (per_token_logps * loss_mask).sum(-1) / loss_mask.sum(-1)
```

**求和对数概率**（如果 `average_log_prob=False`）：
```python
sum_logp = (per_token_logps * loss_mask).sum(-1)
```

**为什么要平均？**
- 按序列长度归一化
- 防止对较短/较长回复的偏差
- SimPO 中的标准做法

### 奖励指标

**选中回复的奖励**：
```python
chosen_rewards = beta * policy_chosen_logps.detach()
```

**拒绝回复的奖励**：
```python
rejected_rewards = beta * policy_rejected_logps.detach()
```

**奖励边界**：
```python
reward_margin = chosen_rewards.mean() - rejected_rewards.mean()
```

## 标签平滑

### 带平滑的公式

**Sigmoid 损失**：
```
L = -log σ(β * logits) * (1 - ε) - log σ(-β * logits) * ε
```

**效果**：
- ε = 0.0：无平滑（默认）
- ε = 0.1：10% 平滑（软标签）
- ε = 0.5：最大平滑

**何时使用**：
- 噪声偏好标签
- 不确定的偏好
- 防止过度自信

**配置**：
```yaml
label_smoothing: 0.1  # 10% 平滑
```

## SFT 正则化

### 组合损失

**带 SFT 组件**：
```
L_total = L_SimPO + λ * L_SFT
```

其中：
- L_SFT = 选中回复上的交叉熵损失
- λ = `sft_weight`（0.0 到 1.0）

**实现**：
```python
if self.sft_weight > 0:
    sft_loss = -policy_chosen_logps
    total_loss = simpo_loss + self.sft_weight * sft_loss
```

**何时使用**：
- 保持模型能力
- 防止灾难性遗忘
- 微调指令模型

**权衡**：
- 较高的 sft_weight：保持能力，对齐较弱
- 较低的 sft_weight：更强的对齐，可能遗忘能力

**配置**：
```yaml
sft_weight: 0.1  # 10% SFT 正则化
```

## 损失类型选择

### Sigmoid vs Hinge

| 方面 | Sigmoid | Hinge |
|------|---------|-------|
| 平滑性 | 平滑 | 非平滑 |
| 梯度 | 连续 | 在边界处不连续 |
| 稀疏性 | 稠密解 | 稀疏解 |
| 可解释性 | 概率性 | 几何边界 |
| 用例 | **通用** | 基于边界的任务 |
| 推荐 | **默认选择** | 实验性 |

**配置**：
```yaml
# Sigmoid（默认）
loss_type: sigmoid

# Hinge（替代方案）
loss_type: hinge
```

## 数学性质

### 梯度分析

**Sigmoid 损失梯度**：
```
∂L/∂logits = -β * σ(-β * logits) * (1 - ε) + β * σ(β * logits) * ε
```

**Hinge 损失梯度**：
```
∂L/∂logits = -β   如果 logits < 1/β
             0     其他情况
```

**含义**：
- Sigmoid：始终提供梯度信号
- Hinge：当边界满足时不提供梯度

### 收敛行为

**Sigmoid**：
- 渐近接近零损失
- 即使在大边界时也继续优化
- 更平滑的训练曲线

**Hinge**：
- 在边界处达到零损失
- 一旦边界满足就停止优化
- 可能有训练停滞期

## 完整损失示例

### 示例 1：基础 SimPO（Sigmoid）

**配置**：
```yaml
beta: 2.0
gamma_beta_ratio: 0.5
loss_type: sigmoid
label_smoothing: 0.0
sft_weight: 0.0
```

**损失计算**：
```python
# 步骤 1：计算对数概率
chosen_logps = avg_log_prob(policy(chosen))    # 例如 -1.2
rejected_logps = avg_log_prob(policy(rejected)) # 例如 -2.5

# 步骤 2：对数比和边界
pi_logratios = -1.2 - (-2.5) = 1.3
logits = 1.3 - 0.5 = 0.8

# 步骤 3：Sigmoid 损失
loss = -log(sigmoid(2.0 * 0.8))
     = -log(sigmoid(1.6))
     = -log(0.832)
     = 0.184
```

### 示例 2：带 SFT 的 SimPO

**配置**：
```yaml
beta: 2.5
gamma_beta_ratio: 0.5
loss_type: sigmoid
sft_weight: 0.1
```

**损失计算**：
```python
# SimPO 损失（如上）
simpo_loss = 0.184

# SFT 损失
sft_loss = -chosen_logps = -(-1.2) = 1.2

# 总损失
total_loss = simpo_loss + 0.1 * sft_loss
           = 0.184 + 0.12
           = 0.304
```

## 调试

### 检查奖励边界

**低边界（< 0.5）**：
- 偏好未被学习
- 增加 beta 或 gamma_beta_ratio

**高边界（> 5.0）**：
- 可能过拟合
- 降低 beta 或学习率

**监控**：
```python
reward_margin = chosen_rewards.mean() - rejected_rewards.mean()
print(f"奖励边界: {reward_margin:.2f}")
```

### 检查对数概率

**典型值**：
- 选中：-1.0 到 -2.0（越高越好）
- 拒绝：-2.0 到 -4.0（越低越差）

**警告信号**：
- 两者都非常负（< -10）：模型未学习
- 两者都非常正（> 0）：数值不稳定

## 参考资料

- SimPO 论文：https://arxiv.org/abs/2405.14734
- DPO 论文：https://arxiv.org/abs/2305.18290
- 实现：https://github.com/princeton-nlp/SimPO
