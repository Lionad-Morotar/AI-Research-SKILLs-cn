# 超参数

SimPO 超参数选择与调优完整指南。

## 概述

SimPO 中的关键超参数：
1. **学习率 (Learning Rate)** - 最关键
2. **Beta (β)** - 奖励缩放
3. **Gamma-Beta 比率 (γ/β)** - 目标边界
4. **SFT 权重** - 正则化强度

## 学习率

### 推荐范围

**按模型大小**：
| 模型大小 | 学习率 | 备注 |
|------------|---------------|-------|
| 1B-3B | 5e-7 至 1e-6 | 较高值安全 |
| 7B-8B | 3e-7 至 5e-7 | **标准** |
| 13B-30B | 1e-7 至 3e-7 | 较低值以保持稳定 |
| 70B+ | 5e-8 至 1e-7 | 非常保守 |

**按任务类型**：
| 任务 | 学习率 | 原因 |
|------|---------------|--------|
| 通用对话 | 5e-7 | 标准 |
| 代码生成 | 3e-7 | **精确推理** |
| 数学推理 | 3e-7 | **谨慎优化** |
| 创意写作 | 1e-6 | 可更激进 |

### 为什么学习率很重要

**过高** (> 1e-6 对于 7B)：
- 损失发散
- 灾难性遗忘
- 训练不稳定

**过低** (< 1e-7 对于 7B)：
- 收敛极慢
- 可能无法按时完成
- 欠训练

**最优** (3e-7 至 5e-7 对于 7B)：
- 稳定收敛
- 良好的最终性能
- 高效训练

### 配置示例

**Mistral 7B (通用)**：
```yaml
learning_rate: 5e-7
num_train_epochs: 1
warmup_ratio: 0.1
lr_scheduler_type: cosine
```

**Llama 3 8B (推理)**：
```yaml
learning_rate: 3e-7
num_train_epochs: 1
warmup_ratio: 0.1
lr_scheduler_type: cosine
```

**Gemma 2 9B (创意)**：
```yaml
learning_rate: 1e-6
num_train_epochs: 1
warmup_ratio: 0.1
lr_scheduler_type: linear
```

## Beta (β)

### 推荐值

**范围**：2.0 至 10.0（远高于 DPO 的 0.01-0.1）

**按偏好强度**：
| Beta | 偏好强度 | 使用场景 |
|------|-------------------|----------|
| 1.0-2.0 | 弱 | 微妙偏好 |
| 2.0-5.0 | **标准** | 通用对齐 |
| 5.0-10.0 | 强 | 明确偏好 |

**默认值**：2.0 至 2.5

### 为什么 Beta 很重要

**低 beta** (< 2.0)：
- 奖励信号弱
- 偏好学习慢
- 可能欠拟合

**高 beta** (> 10.0)：
- 奖励信号很强
- 过拟合风险
- 可能忽略弱偏好

**最优** (2.0-5.0)：
- 平衡的奖励缩放
- 稳定训练
- 良好的泛化

### 与 Gamma 的交互

**Beta 和 gamma 一起**：
```
奖励空间中的目标边界 = gamma
logit 空间中的目标边界 = gamma / beta
```

**示例**：
```yaml
beta: 2.0
gamma_beta_ratio: 0.5
# 有效 gamma = 2.0 * 0.5 = 1.0
```

### 配置示例

**弱偏好**：
```yaml
beta: 2.0
gamma_beta_ratio: 0.3  # 较小边界
```

**标准**：
```yaml
beta: 2.5
gamma_beta_ratio: 0.5  # 默认
```

**强偏好**：
```yaml
beta: 5.0
gamma_beta_ratio: 0.7  # 较大边界
```

## Gamma-Beta 比率 (γ/β)

### 推荐值

**范围**：0.0 至 1.0

**按场景**：
| 比率 | 边界 | 使用场景 |
|-------|--------|----------|
| 0.0-0.3 | 小 | 弱偏好数据 |
| 0.4-0.6 | **标准** | 通用场景 |
| 0.7-1.0 | 大 | 非常明确的偏好 |

**默认值**：0.5

### 为什么 Gamma 很重要

**低 gamma** (< 0.3)：
- 目标边界小
- 对齐不那么激进
- 更保守

**高 gamma** (> 0.7)：
- 目标边界大
- 更强的对齐
- 更激进

**最优** (0.4-0.6)：
- 平衡的边界
- 稳定训练
- 良好的对齐

### 数学含义

**在损失函数中**：
```python
logits = pi_logratios - gamma_beta_ratio
loss = -log(sigmoid(beta * logits))
```

**解释**：
- gamma_beta_ratio 移动决策边界
- 更高的比率 = 需要更大的 log 概率差
- 控制偏好必须有多"明确"

### 配置示例

**噪声偏好**：
```yaml
gamma_beta_ratio: 0.3  # 较小边界，更宽容
```

**标准**：
```yaml
gamma_beta_ratio: 0.5  # 默认
```

**高质量偏好**：
```yaml
gamma_beta_ratio: 0.8  # 较大边界，更严格
```

## SFT 权重

### 推荐值

**范围**：0.0 至 1.0

**按模型类型**：
| 模型类型 | SFT 权重 | 原因 |
|------------|-----------|--------|
| 基础模型 | 0.0 | 无先前能力 |
| **指令模型** | 0.05-0.1 | 保持指令遵循能力 |
| 对话模型 | 0.1-0.2 | 保持对话技能 |

**默认值**：0.0（无 SFT 正则化）

### 为什么 SFT 权重很重要

**零 SFT** (0.0)：
- 纯偏好优化
- 可能遗忘能力
- 基础模型的标准选择

**低 SFT** (0.05-0.1)：
- 平衡方法
- **推荐用于指令模型**
- 轻微能力保持

**高 SFT** (> 0.2)：
- 强能力保持
- 较弱的偏好对齐
- 可能减少对齐收益

### 权衡

```
总损失 = SimPO 损失 + (sft_weight * SFT 损失)
```

**示例**：
```yaml
sft_weight: 0.1
# 90% 偏好优化 + 10% 能力保持
```

### 配置示例

**基础模型（无 SFT）**：
```yaml
model_name_or_path: mistralai/Mistral-7B-v0.1
sft_weight: 0.0
```

**指令模型（轻度 SFT）**：
```yaml
model_name_or_path: meta-llama/Meta-Llama-3-8B-Instruct
sft_weight: 0.1
```

**对话模型（中度 SFT）**：
```yaml
model_name_or_path: HuggingFaceH4/zephyr-7b-beta
sft_weight: 0.2
```

## 按模型大小的推荐

### 7B 模型（Mistral、Llama 3）

**标准配置**：
```yaml
learning_rate: 5e-7
beta: 2.0
gamma_beta_ratio: 0.5
sft_weight: 0.0  # 指令模型用 0.1
num_train_epochs: 1
per_device_train_batch_size: 2
gradient_accumulation_steps: 4
```

### 8B-13B 模型

**标准配置**：
```yaml
learning_rate: 3e-7
beta: 2.5
gamma_beta_ratio: 0.5
sft_weight: 0.1  # 指令模型用
num_train_epochs: 1
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
```

### 70B 模型

**标准配置**：
```yaml
learning_rate: 1e-7
beta: 2.0
gamma_beta_ratio: 0.5
sft_weight: 0.05
num_train_epochs: 1
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
```

## 批次大小与梯度累积

### 有效批次大小

```
有效批次大小 = per_device_batch_size * num_gpus * grad_accum_steps
```

**推荐的有效批次大小**：
- 7B：128-256
- 13B：64-128
- 70B：32-64

### 配置示例

**单 GPU（A100 40GB）**：
```yaml
per_device_train_batch_size: 1
gradient_accumulation_steps: 128  # 有效批次 = 128
```

**4 GPU（A100 40GB）**：
```yaml
per_device_train_batch_size: 2
gradient_accumulation_steps: 16  # 有效批次 = 2*4*16 = 128
```

**8 GPU（A100 80GB）**：
```yaml
per_device_train_batch_size: 2
gradient_accumulation_steps: 8  # 有效批次 = 2*8*8 = 128
```

## 损失类型

### Sigmoid vs Hinge

**Sigmoid**（默认，推荐）：
```yaml
loss_type: sigmoid
label_smoothing: 0.0
```

**Hinge**（实验性）：
```yaml
loss_type: hinge
# hinge 不使用标签平滑
```

**何时使用 hinge**：
- 基于边界的任务
- SVM 风格优化
- 实验目的

**通常**：坚持使用 sigmoid

## 调优指南

### 第一步：从默认值开始

```yaml
learning_rate: 5e-7  # 对于 7B
beta: 2.0
gamma_beta_ratio: 0.5
sft_weight: 0.0  # 指令模型用 0.1
loss_type: sigmoid
```

### 第二步：监控训练

**每 100 步检查**：
- 损失曲线（应平滑下降）
- 奖励边界（应增加）
- chosen/rejected logps（应分离）

### 第三步：根据需要调整

**如果损失发散**：
```yaml
learning_rate: 3e-7  # 从 5e-7 降低
beta: 1.0           # 从 2.0 降低
```

**如果损失过早停滞**：
```yaml
learning_rate: 1e-6  # 从 5e-7 提高
beta: 5.0           # 从 2.0 提高
```

**如果模型遗忘**：
```yaml
sft_weight: 0.2  # 从 0.0 提高
```

## 完整配置示例

### Mistral 7B 基础版（标准）

```yaml
model_name_or_path: mistralai/Mistral-7B-v0.1
dataset_mixer:
  HuggingFaceH4/ultrafeedback_binarized: 1.0

learning_rate: 5e-7
beta: 2.0
gamma_beta_ratio: 0.5
loss_type: sigmoid
sft_weight: 0.0

num_train_epochs: 1
per_device_train_batch_size: 2
gradient_accumulation_steps: 4
warmup_ratio: 0.1
lr_scheduler_type: cosine

bf16: true
gradient_checkpointing: true
```

### Llama 3 8B 指令版（推理）

```yaml
model_name_or_path: meta-llama/Meta-Llama-3-8B-Instruct
dataset_mixer:
  argilla/distilabel-math-preference-dpo: 1.0

learning_rate: 3e-7
beta: 5.0
gamma_beta_ratio: 0.7
loss_type: sigmoid
sft_weight: 0.1

num_train_epochs: 1
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
warmup_ratio: 0.1
lr_scheduler_type: cosine
```

## 参考资料

- SimPO 论文：https://arxiv.org/abs/2405.14734
- Alignment Handbook：https://github.com/huggingface/alignment-handbook
