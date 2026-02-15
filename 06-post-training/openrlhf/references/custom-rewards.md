# 自定义奖励函数

在 OpenRLHF 中实现自定义奖励函数和智能体 RLHF 的完整指南。

## 概述

OpenRLHF 支持两种自定义奖励范式：
1. **强化微调（RFT）** - 用于单步生成的自定义奖励函数
2. **智能体 RLHF** - 带反馈循环的多步环境交互

## 强化微调（RFT）

### 基本概念

不使用预训练的奖励模型，而是定义自己的奖励逻辑来评估模型输出。

**启用 RFT**：
```bash
--remote_rm_url ./reward_func.py  # 自定义奖励函数的路径
--label_key answers                # 传递额外信息（如标准答案）
```

### 奖励函数 API

**模板**（`reward_func.py`）：
```python
import torch

def reward_func(queries, prompts, labels):
    """
    Args:
        queries: List[str] - 完整的提示词 + 生成的回复
        prompts: List[str] - 仅原始提示词
        labels: List[str] - 标准答案（来自 --label_key）

    Returns:
        dict with:
            "rewards": torch.Tensor - 用于优势计算的奖励
            "scores": torch.Tensor - 用于动态过滤的分数（0-1）
            "extra_logs": dict - 用于 W&B 记录的额外指标
    """
    # 在这里编写你的奖励计算逻辑
    rewards = torch.tensor([...])

    return {
        "rewards": rewards,
        "scores": rewards,
        "extra_logs": {"custom_metric": rewards}
    }
```

### 示例 1：代码生成奖励

**通过执行评估代码正确性**：
```python
# reward_func_code_gen.py
import torch
import subprocess
import tempfile
import os

def reward_func(queries, prompts, labels):
    """基于代码执行和测试通过的奖励。"""
    rewards = []

    for query, prompt, label in zip(queries, prompts, labels):
        # 提取生成的代码（提示词之后的部分）
        generated_code = query.split(prompt)[-1].strip()

        try:
            # 将代码写入临时文件
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(generated_code)
                temp_file = f.name

            # 执行代码并运行测试
            result = subprocess.run(
                ["python", "-m", "pytest", temp_file],
                capture_output=True,
                text=True,
                timeout=5
            )

            # 基于测试结果给予奖励
            if "passed" in result.stdout:
                rewards.append(1.0)  # 所有测试通过
            elif "failed" in result.stdout:
                rewards.append(0.3)  # 部分测试失败
            else:
                rewards.append(0.0)  # 没有测试通过

        except subprocess.TimeoutExpired:
            rewards.append(-0.5)  # 代码执行超时
        except Exception as e:
            rewards.append(-1.0)  # 语法错误或崩溃
        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)

    rewards_tensor = torch.tensor(rewards).float()
    return {
        "rewards": rewards_tensor,
        "scores": (rewards_tensor + 1.0) / 2.0,  # 归一化到 [0, 1]
        "extra_logs": {
            "code_correctness": rewards_tensor,
            "avg_correctness": rewards_tensor.mean()
        }
    }
```

**训练命令**：
```bash
ray job submit --address="http://127.0.0.1:8265" \
  -- python3 -m openrlhf.cli.train_ppo_ray \
  --remote_rm_url ./reward_func_code_gen.py \
  --label_key test_cases \
  --pretrain codellama/CodeLlama-7b-Instruct-hf \
  --prompt_data code-generation-dataset \
  --advantage_estimator reinforce \
  # ... 其他参数
```

### 示例 2：数学推理奖励

**检查最终答案的正确性**：
```python
# reward_func_math.py
import torch
import re

def reward_func(queries, prompts, labels):
    """基于数学正确性的奖励。"""
    rewards = []

    for query, prompt, label in zip(queries, prompts, labels):
        generated_answer = query.split(prompt)[-1].strip()
        expected_answer = label  # 标准答案

        # 从各种格式中提取数值答案
        # 格式 1: "The answer is: 42"
        match1 = re.search(r"(?:answer is:?|=)\s*(-?\d+\.?\d*)", generated_answer, re.IGNORECASE)
        # 格式 2: "#### 42" (GSM8K 格式)
        match2 = re.search(r"####\s*(-?\d+\.?\d*)", generated_answer)

        extracted_answer = None
        if match1:
            extracted_answer = match1.group(1)
        elif match2:
            extracted_answer = match2.group(1)

        # 计算奖励
        if extracted_answer is None:
            rewards.append(-0.5)  # 未找到答案
        else:
            try:
                if abs(float(extracted_answer) - float(expected_answer)) < 1e-6:
                    rewards.append(1.0)  # 答案正确
                else:
                    rewards.append(0.0)  # 答案错误
            except ValueError:
                rewards.append(-0.5)  # 答案格式错误

    rewards_tensor = torch.tensor(rewards).float()
    return {
        "rewards": rewards_tensor,
        "scores": (rewards_tensor + 0.5) / 1.5,  # 归一化到 [0, 1]
        "extra_logs": {
            "math_accuracy": (rewards_tensor == 1.0).float().mean(),
            "answer_formatted": (rewards_tensor >= 0.0).float().mean()
        }
    }
```

**训练命令**：
```bash
ray job submit --address="http://127.0.0.1:8265" \
  -- python3 -m openrlhf.cli.train_ppo_ray \
  --remote_rm_url ./reward_func_math.py \
  --label_key answers \
  --pretrain deepseek-ai/deepseek-math-7b-base \
  --prompt_data gsm8k \
  --advantage_estimator reinforce_baseline \
  --n_samples_per_prompt 4 \
  # ... 其他参数
```

### 示例 3：对话质量奖励

**使用情感/质量模型**：
```python
# reward_func_conversation.py
import torch
from transformers import pipeline

# 加载质量评估模型（一次性，尽可能在 reward_func 外部）
quality_scorer = pipeline("text-classification", model="OpenAssistant/reward-model-deberta-v3-large")

def reward_func(queries, prompts, labels):
    """基于对话质量（有帮助性、安全性）的奖励。"""
    rewards = []

    for query, prompt, label in zip(queries, prompts, labels):
        conversation = query  # 到目前为止的完整对话

        # 使用奖励模型评分对话质量
        result = quality_scorer(conversation)[0]
        score = result['score'] if result['label'] == 'LABEL_1' else 1 - result['score']

        # 可选：额外的启发式规则
        # - 检查有害内容
        # - 验证答案相关性
        # - 衡量连贯性

        # 惩罚过短的回复
        response = query.split(prompt)[-1].strip()
        if len(response.split()) < 10:
            score *= 0.5

        rewards.append(score)

    rewards_tensor = torch.tensor(rewards).float()
    return {
        "rewards": rewards_tensor,
        "scores": rewards_tensor,  # 已经在 [0, 1] 范围内
        "extra_logs": {
            "avg_quality": rewards_tensor.mean(),
            "min_quality": rewards_tensor.min(),
            "max_quality": rewards_tensor.max()
        }
    }
```

**训练命令**：
```bash
ray job submit --address="http://127.0.0.1:8265" \
  -- python3 -m openrlhf.cli.train_ppo_ray \
  --remote_rm_url ./reward_func_conversation.py \
  --pretrain meta-llama/Llama-3-8b-Instruct \
  --prompt_data OpenAssistant/oasst1 \
  --advantage_estimator gae \
  # ... 其他参数
```

### 动态过滤

**使用 `scores` 进行样本过滤**：
```python
def reward_func(queries, prompts, labels):
    rewards = calculate_rewards(...)  # 你的奖励逻辑

    # 过滤：只保留分数 > 0.5 的样本
    scores = (rewards > 0.0).float()

    return {
        "rewards": rewards,      # 用于优势计算
        "scores": scores,        # 用于动态过滤（0 或 1）
        "extra_logs": {"filtered_ratio": scores.mean()}
    }
```

## 智能体 RLHF（多步）

### 基本概念

将语言模型训练为智能体，在多步环境中进行交互，每步动作后接收反馈。

**启用智能体 RLHF**：
```bash
--async_train                      # 启用异步模式
--agent_func_path ./agent_func.py  # 智能体定义的路径
```

### 智能体 API

**模板**（`agent_func.py`）：
```python
from openrlhf.utils.agent import AgentExecutorBase, AgentInstanceBase
import torch
from typing import Dict, Any

class AgentInstance(AgentInstanceBase):
    """管理单个智能体回合的状态。"""

    async def __init__(self, *args, **kwargs):
        self.step_idx = 0
        self.max_steps = 5  # 最大环境步数

    async def reset(self, states: dict, **kwargs):
        """为新回合重置环境。"""
        return {"observation": states["observation"]}

    async def step(self, states: dict, **kwargs) -> Dict[str, Any]:
        """执行一步环境交互。"""
        observation_text = states["observation_text"]
        action_text = states["action_text"]
        label = states["label"]

        # 在这里编写你的环境逻辑
        done = self.step_idx >= self.max_steps
        reward = calculate_reward(action_text, label) if done else 0.0

        # 下一步的环境反馈
        if done:
            environment_feedback = "\n\n[EPISODE COMPLETE]\n</s>"
        else:
            environment_feedback = "\n\nNext step:\n</s>\n\nAssistant: "

        self.step_idx += 1

        return {
            "rewards": torch.tensor([reward]),
            "scores": torch.tensor([reward]),
            "environment_feedback": environment_feedback,
            "done": done,
            "sampling_params": states.get("sampling_params", None),
            "extra_logs": {"step": self.step_idx}
        }

class AgentExecutor(AgentExecutorBase):
    """编排智能体执行。"""

    def __init__(self, max_steps, max_length, llm_engine, hf_tokenizer, result_queue):
        super().__init__(AgentInstance, max_steps, max_length, llm_engine, hf_tokenizer, result_queue)

    async def execute(self, prompt, label, sampling_params):
        # 覆盖以实现自定义执行逻辑
        return await super().execute(prompt, label, sampling_params)
```

### 示例：数学问题求解智能体

**带验证的多步推理**：
```python
# agent_func_math.py
from openrlhf.utils.agent import AgentExecutorBase, AgentInstanceBase
import torch
import re

class AgentInstance(AgentInstanceBase):
    async def __init__(self, *args, **kwargs):
        self.step_idx = 0
        self.max_steps = 3  # 允许 3 次尝试
        self.steps_taken = []

    async def reset(self, states: dict, **kwargs):
        self.step_idx = 0
        self.steps_taken = []
        return {"observation": states["observation"]}

    async def step(self, states: dict, **kwargs):
        observation_text = states["observation_text"]
        action_text = states["action_text"]
        label = states["label"]  # 正确答案

        self.steps_taken.append(action_text)

        # 从当前步骤提取答案
        match = re.search(r"(?:answer is:?|=)\s*(-?\d+\.?\d*)", action_text, re.IGNORECASE)

        if match:
            try:
                answer = float(match.group(1))
                correct = abs(answer - float(label)) < 1e-6

                if correct:
                    # 答案正确 - 回合结束
                    done = True
                    reward = 1.0
                    feedback = "\n\n[CORRECT! Episode complete]\n</s>"
                else:
                    # 答案错误但已尝试
                    done = self.step_idx >= self.max_steps - 1
                    reward = 0.0 if not done else -0.3  # 达到最大步数时惩罚
                    feedback = "\n\n[INCORRECT] Try again. Think step-by-step:\n</s>\n\nAssistant: "
            except ValueError:
                # 答案格式错误
                done = self.step_idx >= self.max_steps - 1
                reward = -0.5 if done else 0.0
                feedback = "\n\n[INVALID FORMAT] Provide numerical answer:\n</s>\n\nAssistant: "
        else:
            # 未找到答案
            done = self.step_idx >= self.max_steps - 1
            reward = -0.5 if done else 0.0
            feedback = "\n\n[NO ANSWER FOUND] Please state the final answer:\n</s>\n\nAssistant: "

        self.step_idx += 1

        return {
            "rewards": torch.tensor([reward]),
            "scores": torch.tensor([max(0.0, reward + 0.5)]),  # 归一化到 [0, 1]
            "environment_feedback": feedback,
            "done": done,
            "sampling_params": states.get("sampling_params", None),
            "extra_logs": {
                "step": self.step_idx,
                "correct": reward == 1.0,
                "attempts": len(self.steps_taken)
            }
        }

class AgentExecutor(AgentExecutorBase):
    def __init__(self, max_steps, max_length, llm_engine, hf_tokenizer, result_queue):
        super().__init__(AgentInstance, max_steps, max_length, llm_engine, hf_tokenizer, result_queue)
```

**训练命令**：
```bash
ray job submit --address="http://127.0.0.1:8265" \
  -- python3 -m openrlhf.cli.train_ppo_ray \
  --async_train \
  --agent_func_path ./agent_func_math.py \
  --label_key answers \
  --pretrain deepseek-ai/deepseek-math-7b-base \
  --prompt_data gsm8k \
  --advantage_estimator reinforce \
  --max_steps 3 \
  # ... 其他参数
```

### Token 进 Token 出原则

**重要**：智能体 RLHF 使用 token 级别处理，以确保采样和训练之间的一致性。

**原因**：文本级别处理可能导致生成的 token 与训练样本之间不匹配。

**实现**：
- `environment_feedback` 被分词并拼接
- 在整个多步回合中保持对齐
- 防止 token/文本不一致

## 最佳实践

### 奖励函数设计

**1. 归一化奖励**：
```python
# 将奖励保持在合理范围 [-1, 1] 或 [0, 1]
rewards = (raw_rewards - raw_rewards.mean()) / (raw_rewards.std() + 1e-9)
```

**2. 优雅处理错误**：
```python
try:
    reward = calculate_reward(output)
except Exception as e:
    reward = 0.0  # 出错时给予中性奖励
    print(f"Error in reward calculation: {e}")
```

**3. 充分记录日志**：
```python
return {
    "rewards": rewards,
    "scores": scores,
    "extra_logs": {
        "avg_reward": rewards.mean(),
        "max_reward": rewards.max(),
        "error_rate": error_count / len(queries),
        "custom_metric": ...
    }
}
```

### 智能体设计

**1. 限制最大步数**：
```python
self.max_steps = 5  # 防止无限循环
```

**2. 提供有信息的反馈**：
```python
if error:
    feedback = f"\n\n[ERROR: {error_msg}] Try again:\n</s>\n\nAssistant: "
else:
    feedback = "\n\nContinue:\n</s>\n\nAssistant: "
```

**3. 稀疏奖励**：
```python
# 只在回合结束时给予奖励
reward = final_score if done else 0.0
```

## 调试

### 打印查询

```python
def reward_func(queries, prompts, labels):
    print(f"Query sample: {queries[0][:200]}")  # 前 200 个字符
    print(f"Prompt sample: {prompts[0]}")
    print(f"Label sample: {labels[0]}")
    # ... 奖励逻辑
```

### 本地测试

```python
# test_reward.py
from reward_func import reward_func
import torch

queries = ["Question: 2+2?\nAnswer: 4"]
prompts = ["Question: 2+2?\n"]
labels = ["4"]

result = reward_func(queries, prompts, labels)
print(result)
```

```bash
python test_reward.py
```

### 监控 W&B

启用详细日志记录：
```bash
--use_wandb {token}
--wandb_project custom-rewards-debug
```

在 W&B 仪表板中查看 `extra_logs`。

## 参考资料

- OpenRLHF: https://github.com/OpenRLHF/OpenRLHF
- 智能体 API: `openrlhf/utils/agent.py`
- 远程 RM: `openrlhf/utils/remote_rm_utils.py`
