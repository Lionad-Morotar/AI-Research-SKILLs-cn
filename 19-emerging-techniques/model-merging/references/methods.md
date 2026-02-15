# 模型合并方法：深入探讨

基于研究论文的模型合并算法完整技术指南。

## 目录
- TIES-Merging 算法
- DARE（Drop And REscale）
- 线性合并
- SLERP
- 任务算术
- 比较

## TIES-Merging：解决干扰

**论文**："TIES-Merging: Resolving Interference When Merging Models"（NeurIPS 2023）
**作者**：Prateek Yadav 等
**代码**：https://github.com/prateeky2806/ties-merging

### 算法概述

TIES-Merging 解决两个主要的干扰来源：
1. 冗余参数值
2. 模型间符号不一致

**三步流程**：TRIM、ELECT、MERGE

### 步骤 1：TRIM（重置小变化）

移除微调期间变化最小的参数。

```python
def trim(task_vector, density=0.2):
    """按幅度保留前 k% 参数，其余重置为 0。"""
    # 计算幅度
    magnitudes = torch.abs(task_vector)

    # 获取前 k% 的阈值
    k = int(density * task_vector.numel())
    threshold = torch.topk(magnitudes.flatten(), k).values.min()

    # 创建掩码：保留阈值以上的参数
    mask = magnitudes >= threshold

    # 应用掩码
    trimmed_vector = task_vector * mask

    return trimmed_vector

# 示例
task_vector_1 = finetuned_model_1 - base_model
task_vector_2 = finetuned_model_2 - base_model

trimmed_1 = trim(task_vector_1, density=0.2)  # 保留前 20%
trimmed_2 = trim(task_vector_2, density=0.2)
```

### 步骤 2：ELECT SIGN（解决冲突）

当参数符号冲突时，选举主导符号。

```python
def elect_sign(task_vectors):
    """解决多个任务向量间的符号冲突。"""
    # 堆叠所有任务向量
    stacked = torch.stack(task_vectors)  # (num_models, num_params)

    # 统计每个参数的正负计数
    positive_count = (stacked > 0).sum(dim=0)
    negative_count = (stacked < 0).sum(dim=0)

    # 选举多数符号
    final_sign = torch.where(
        positive_count > negative_count,
        torch.ones_like(stacked[0]),
        -torch.ones_like(stacked[0])
    )

    # 平局时，保留第一个模型的符号
    tie_mask = (positive_count == negative_count)
    final_sign[tie_mask] = torch.sign(stacked[0][tie_mask])

    return final_sign

# 示例
task_vectors = [trimmed_1, trimmed_2, trimmed_3]
elected_sign = elect_sign(task_vectors)
```

### 步骤 3：MERGE（不相交合并）

仅合并与选举符号一致的参数。

```python
def ties_merge(base_model, task_vectors, density=0.2, lambda_param=1.0):
    """完整的 TIES-Merging 算法。"""
    # 步骤 1：修剪每个任务向量
    trimmed_vectors = [trim(tv, density) for tv in task_vectors]

    # 步骤 2：选举符号
    elected_sign = elect_sign(trimmed_vectors)

    # 步骤 3：合并一致参数
    merged_task_vector = torch.zeros_like(task_vectors[0])

    for tv in trimmed_vectors:
        # 仅保留与选举符号一致的参数
        aligned_mask = (torch.sign(tv) == elected_sign) | (tv == 0)
        aligned_params = tv * aligned_mask

        # 累加
        merged_task_vector += aligned_params

    # 平均
    num_models = len(task_vectors)
    merged_task_vector /= num_models

    # 加回基础模型
    final_model = base_model + lambda_param * merged_task_vector

    return final_model

# 使用
base = load_model("mistralai/Mistral-7B-v0.1")
model_1 = load_model("WizardLM/WizardMath-7B-V1.1")
model_2 = load_model("teknium/OpenHermes-2.5-Mistral-7B")
model_3 = load_model("NousResearch/Nous-Hermes-2-Mistral-7B-DPO")

task_vectors = [
    model_1 - base,
    model_2 - base,
    model_3 - base
]

merged = ties_merge(base, task_vectors, density=0.5, lambda_param=1.0)
```

### 超参数

**density**（ρ）：保留参数的比例（默认：0.2）
- 较低（0.1-0.3）：更激进剪枝，更高稀疏性
- 较高（0.5-0.8）：保守剪枝，更稠密结果

**lambda**（λ）：合并任务向量的缩放因子（默认：1.0）
- 较低（<1.0）：微调模型影响较小
- 较高（>1.0）：微调模型影响较大

## DARE：Drop And REscale

**论文**："Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch"（arXiv 2311.03099, 2023）
**作者**：Le Yu, Bowen Yu, Haiyang Yu, Fei Huang, Yongbin Li

### 算法

DARE 随机丢弃增量参数并重新缩放剩余参数。

### 数学公式

给定：
- 基础模型参数：θ₀
- 微调模型参数：θₜ
- 增量参数：δₜ = θₜ - θ₀

**步骤 1：随机丢弃**

```
m_t ~ Bernoulli(p)  # 丢弃掩码
δ̃_t = (1 - m_t) ⊙ δ_t  # 逐元素乘积
```

**步骤 2：重新缩放**

```
δ̂_t = δ̃_t / (1 - p)  # 重新缩放以保持期望
```

**最终模型**

```
θ̂_t = θ₀ + δ̂_t
```

### 实现

```python
def dare(base_model, finetuned_model, drop_rate=0.9):
    """DARE：丢弃并重新缩放增量参数。"""
    # 计算增量
    delta = finetuned_model - base_model

    # 随机丢弃掩码（伯努利）
    drop_mask = torch.bernoulli(torch.full_like(delta, drop_rate))

    # 应用掩码（保留 1-p，丢弃 p）
    dropped_delta = delta * (1 - drop_mask)

    # 重新缩放以保持期望
    rescaled_delta = dropped_delta / (1 - drop_rate)

    # 重建模型
    result = base_model + rescaled_delta

    return result

# 示例
base = load_model("mistralai/Mistral-7B-v0.1")
finetuned = load_model("WizardLM/WizardMath-7B-V1.1")

# 丢弃 90% 的增量参数
result = dare(base, finetuned, drop_rate=0.9)
```

### DARE + TIES（DARE-TIES）

结合两种方法获得最佳结果。

```python
def dare_ties(base_model, finetuned_models, drop_rate=0.9, density=0.5):
    """DARE + TIES-Merging。"""
    # 步骤 1：对每个模型应用 DARE
    dare_deltas = []
    for model in finetuned_models:
        delta = model - base_model

        # DARE 丢弃
        drop_mask = torch.bernoulli(torch.full_like(delta, drop_rate))
        dropped = delta * (1 - drop_mask)
        rescaled = dropped / (1 - drop_rate)

        dare_deltas.append(rescaled)

    # 步骤 2：对 DARE 处理后的增量应用 TIES
    merged = ties_merge(base_model, dare_deltas, density=density)

    return merged
```

### 超参数

**drop_rate**（p）：丢弃每个参数的概率（默认：0.9）
- 较低（0.5-0.7）：保守，保留更多参数
- 较高（0.9-0.99）：激进，最大稀疏性
- 大模型即使 0.99 也工作良好

**观察**：
- 更大的模型可承受更高的丢弃率
- 绝对值较小（<0.002）的增量参数可以安全丢弃
- 性能随模型规模提升

## 线性合并（Model Soup）

简单的加权平均。

```python
def linear_merge(models, weights):
    """模型参数的加权平均。"""
    assert len(models) == len(weights)
    assert sum(weights) == 1.0, "权重之和应为 1"

    merged = sum(w * model for w, model in zip(weights, models))

    return merged

# 示例
models = [model_1, model_2, model_3]
weights = [0.4, 0.3, 0.3]
merged = linear_merge(models, weights)
```

## SLERP：球面线性插值

在权重空间的球面上插值。

```python
def slerp(model_1, model_2, t=0.5):
    """两个模型之间的 SLERP。"""
    # 展平参数
    p1 = torch.cat([p.flatten() for p in model_1.parameters()])
    p2 = torch.cat([p.flatten() for p in model_2.parameters()])

    # 归一化
    p1_norm = p1 / p1.norm()
    p2_norm = p2 / p2.norm()

    # 计算角度
    dot = (p1_norm * p2_norm).sum()
    theta = torch.acos(torch.clamp(dot, -1.0, 1.0))

    # SLERP 公式
    if theta < 1e-6:
        # 向量几乎平行，使用线性插值
        result = (1 - t) * p1 + t * p2
    else:
        # 球面插值
        sin_theta = torch.sin(theta)
        result = (torch.sin((1 - t) * theta) / sin_theta) * p1 + \
                 (torch.sin(t * theta) / sin_theta) * p2

    # 重塑回模型
    merged_model = reshape_to_model(result, model_1)

    return merged_model

# 示例
merged = slerp(model_1, model_2, t=0.5)  # 50-50 混合
```

## 任务算术

将任务向量添加到基础模型。

```python
def task_arithmetic(base_model, finetuned_models, lambdas):
    """任务算术合并。"""
    # 提取任务向量
    task_vectors = [model - base_model for model in finetuned_models]

    # 加权求和
    combined_vector = sum(λ * tv for λ, tv in zip(lambdas, task_vectors))

    # 添加到基础模型
    merged = base_model + combined_vector

    return merged

# 示例
base = load_model("mistralai/Mistral-7B-v0.1")
math_model = load_model("WizardLM/WizardMath-7B-V1.1")
code_model = load_model("ajibawa-2023/Code-Mistral-7B")

merged = task_arithmetic(
    base,
    [math_model, code_model],
    lambdas=[0.6, 0.4]
)
```

## 方法比较

| 方法 | 优点 | 缺点 | 最适合 |
|------|------|------|--------|
| **线性** | 简单、快速 | 基础平均 | 2-3 个相似模型 |
| **SLERP** | 保持幅度 | 仅限 2 个模型 | 平滑混合 |
| **任务算术** | 直观、灵活 | 符号冲突 | 多个专家模型 |
| **TIES** | 解决冲突 | 更复杂 | 多个任务特定模型 |
| **DARE** | 高稀疏性 | 随机方差 | 减少冗余 |
| **DARE-TIES** | 最佳性能 | 最复杂 | 生产环境（最先进） |

## 资源

- **TIES 论文**：https://arxiv.org/abs/2306.01708
- **DARE 论文**：https://arxiv.org/abs/2311.03099
- **mergekit**：https://github.com/arcee-ai/mergekit
