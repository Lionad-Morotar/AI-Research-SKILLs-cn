# MiniLLM：用于大语言模型蒸馏的反向 KL 散度

基于 arXiv 2306.08543 (2024) - MiniLLM: Knowledge Distillation of Large Language Models

## 概述

**论文来源**：https://arxiv.org/abs/2306.08543
**GitHub**：https://github.com/microsoft/LMOps/tree/main/minillm

MiniLLM 用反向 KL 散度替代前向 KL 散度进行知识蒸馏，在生成式大语言模型上取得更好的性能。

## 标准 KL 散度的问题

### 前向 KL 散度（标准方法）

**公式**：`KL(Student || Teacher)`

**最小化行为**：模式搜索
```
学生模型尝试匹配教师模型的平均行为
→ 学生模型关注教师模型最高概率的区域
→ 学生模型忽略低概率但有效的生成
```

**对生成模型的问题**：限制多样性，学生模型生成安全但无趣的输出。

### 为什么前向 KL 在生成任务中失效

```python
# 教师分布（多样化）
teacher_probs = [0.3, 0.3, 0.2, 0.1, 0.1]  # 多个有效选项

# 前向 KL 最小化
# 学生学习：[0.6, 0.3, 0.1, 0.0, 0.0]
# 问题：完全忽略选项 4-5（模式搜索）
```

## MiniLLM 解决方案：反向 KL 散度

### 反向 KL 散度

**公式**：`KL(Teacher || Student)`

**最小化行为**：模式覆盖
```
学生模型尝试覆盖教师模型的所有模式
→ 学生模型学习多样化生成
→ 学生模型不忽略任何有效的教师输出
```

### 数学公式

**前向 KL**（标准蒸馏）：
```
L_forward = Σ p_student(x) log(p_student(x) / p_teacher(x))
          = E_{x~student} [log p_student(x) - log p_teacher(x)]
```

**反向 KL**（MiniLLM）：
```
L_reverse = Σ p_teacher(x) log(p_teacher(x) / p_student(x))
          = E_{x~teacher} [log p_teacher(x) - log p_student(x)]
```

**关键区别**：期望基于教师分布而非学生分布。

## 实现

### 反向 KL 散度损失

```python
import torch
import torch.nn.functional as F

def reverse_kl_loss(student_logits, teacher_logits, temperature=1.0):
    """
    反向 KL 散度：KL(Teacher || Student)。

    参数：
        student_logits: 模型预测 (batch, seq_len, vocab_size)
        teacher_logits: 教师预测 (batch, seq_len, vocab_size)
        temperature: 软化参数

    返回：
        反向 KL 散度损失
    """
    # 教师分布（目标，分离）
    p_teacher = F.softmax(teacher_logits / temperature, dim=-1)
    p_teacher = p_teacher.detach()  # 不对教师进行反向传播

    # 学生分布（可学习）
    log_p_student = F.log_softmax(student_logits / temperature, dim=-1)

    # 反向 KL：-Σ p_teacher * log p_student
    reverse_kl = -(p_teacher * log_p_student).sum(dim=-1).mean()

    # 温度修正
    return reverse_kl * (temperature ** 2)
```

### 策略梯度优化

**挑战**：反向 KL 需要从教师采样。

**解决方案**：使用教师样本的策略梯度。

```python
def minillm_policy_gradient(student_model, teacher_model, prompt_batch):
    """
    使用策略梯度的 MiniLLM 训练。

    步骤：
    1. 从教师采样响应
    2. 使用这些样本计算反向 KL
    3. 优化学生模型以覆盖教师分布
    """
    # 1. 从教师生成（分离）
    with torch.no_grad():
        teacher_outputs = teacher_model.generate(
            prompt_batch,
            max_new_tokens=256,
            do_sample=True,
            temperature=1.0,
            return_dict_in_generate=True,
            output_scores=True
        )

        teacher_sequences = teacher_outputs.sequences
        teacher_scores = teacher_outputs.scores

    # 2. 学生评估教师的样本
    student_outputs = student_model(
        input_ids=teacher_sequences,
        labels=teacher_sequences
    )

    # 3. 策略梯度损失
    # 最大化学生在教师样本上的似然
    loss = -student_outputs.logits.mean()

    return loss
```

## 训练流程

### 两阶段 MiniLLM

**阶段 1**：模仿学习（反向 KL 散度）
```python
# 学习像教师一样生成
for epoch in range(num_imitation_epochs):
    for batch in dataloader:
        # 从教师采样
        teacher_samples = teacher.generate(batch['prompts'])

        # 学生模仿
        loss = reverse_kl_loss(
            student(teacher_samples).logits,
            teacher(teacher_samples).logits
        )

        loss.backward()
        optimizer.step()
```

**阶段 2**：自训练（可选）
```python
# 在学生自己的生成上进行微调
for epoch in range(num_self_train_epochs):
    for batch in dataloader:
        # 学生生成
        student_samples = student.generate(batch['prompts'])

        # 自训练损失
        loss = student(student_samples).loss

        loss.backward()
        optimizer.step()
```

### 完整训练脚本

```python
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

def train_minillm(
    teacher_name="meta-llama/Llama-2-70b-hf",
    student_name="meta-llama/Llama-2-7b-hf",
    output_dir="./minillm-7b",
):
    # 加载模型
    teacher = AutoModelForCausalLM.from_pretrained(teacher_name, torch_dtype=torch.float16, device_map="auto")
    student = AutoModelForCausalLM.from_pretrained(student_name, torch_dtype=torch.float16)

    # 使用反向 KL 散度的自定义训练器
    class MiniLLMTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False):
            # 从教师生成
            with torch.no_grad():
                teacher_outputs = teacher.generate(
                    inputs['input_ids'],
                    max_new_tokens=256,
                    do_sample=True,
                    return_dict_in_generate=True,
                    output_scores=True
                )

                teacher_sequences = teacher_outputs.sequences
                teacher_logits = torch.stack(teacher_outputs.scores, dim=1)

            # 学生评估教师样本
            student_outputs = model(
                input_ids=teacher_sequences,
                labels=teacher_sequences
            )

            student_logits = student_outputs.logits

            # 反向 KL 损失
            loss = reverse_kl_loss(student_logits, teacher_logits)

            return (loss, student_outputs) if return_outputs else loss

    # 训练参数
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=5,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=16,
        learning_rate=5e-5,
        warmup_steps=1000,
        logging_steps=100,
        save_steps=1000,
        bf16=True,
    )

    # 训练
    trainer = MiniLLMTrainer(
        model=student,
        args=training_args,
        train_dataset=train_dataset,
    )

    trainer.train()
    student.save_pretrained(output_dir)

# 使用
train_minillm(
    teacher_name="meta-llama/Llama-2-70b-hf",
    student_name="meta-llama/Llama-2-7b-hf",
)
```

## 性能结果

**来自论文（LLaMA 模型）**：

| 学生模型 | 教师模型 | 方法 | MT-Bench 分数 | AlpacaEval |
|---------|---------|------|---------------|------------|
| LLaMA-7B | - | 基线 | 5.2 | 55% |
| LLaMA-7B | LLaMA-70B | 前向 KL | 5.8 | 62% |
| LLaMA-7B | LLaMA-70B | **MiniLLM（反向 KL）** | **6.4** | **71%** |

**关键发现**：
- 反向 KL 比前向 KL 性能提升约 10%
- 蒸馏后的 7B 模型接近 70B 性能
- 更好的多样性和生成质量

## 比较：前向 KL vs 反向 KL

### 生成质量

```python
# 提示词："解释量子计算"

# 前向 KL（模式搜索）
# 学生输出："量子计算使用量子比特..."
# → 安全、通用、单一模式

# 反向 KL（模式覆盖）
# 学生输出：多个多样化的有效解释
# → 覆盖不同的有效解释
# → 更有创意、更多样化
```

### 使用场景

**前向 KL**：
- 分类任务
- 单一正确答案
- 需要确定性输出

**反向 KL（MiniLLM）**：
- 生成任务
- 多个有效输出
- 需要多样性
- 开放式生成

## 超参数

### 温度

```python
# 教师和学生的温度

T = 1.0  # 标准（来自论文）
T = 0.8  # 更尖锐（较少多样性）
T = 1.2  # 更柔和（更多样性）

# 规则：MiniLLM 使用 T=1.0（较高温度有助于模式覆盖）
```

### 学习率

```python
# MiniLLM 使用比标准蒸馏更高的学习率

lr_forward_kl = 2e-5   # 标准蒸馏
lr_minillm = 5e-5      # MiniLLM（可以承受更高的学习率）

# 原因：反向 KL 具有更好的梯度特性
```

## 局限性

1. **计算成本**：训练期间需要从教师采样
2. **实现复杂度**：比标准蒸馏更复杂
3. **内存**：需要存储教师样本

## 资源

- **论文**：https://arxiv.org/abs/2306.08543
- **GitHub**：https://github.com/microsoft/LMOps/tree/main/minillm
- **博客**：https://www.microsoft.com/en-us/research/blog/minillm-small-language-models-via-large-language-model-distillation/
