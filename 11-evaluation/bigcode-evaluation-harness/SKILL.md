---
name: evaluating-code-models
description: 在 HumanEval、MBPP、MultiPL-E 和 15+ 基准测试中评估代码生成模型，使用 pass@k 指标。用于基准测试代码模型、比较编程能力、测试多语言支持或衡量代码生成质量时使用。来自 BigCode 项目的行业标准，被 HuggingFace 排行榜使用。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Evaluation, Code Generation, HumanEval, MBPP, MultiPL-E, Pass@k, BigCode, Benchmarking, Code Models]
dependencies: [bigcode-evaluation-harness, transformers>=4.25.1, accelerate>=0.13.2, datasets>=2.6.1]
---

# BigCode Evaluation Harness - 代码模型基准测试

## 快速开始

BigCode Evaluation Harness 在 15+ 基准测试中评估代码生成模型，包括 HumanEval、MBPP 和 MultiPL-E（18 种语言）。

**安装**：
```bash
git clone https://github.com/bigcode-project/bigcode-evaluation-harness.git
cd bigcode-evaluation-harness
pip install -e .
accelerate config
```

**在 HumanEval 上评估**：
```bash
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks humaneval \
  --max_length_generation 512 \
  --temperature 0.2 \
  --n_samples 20 \
  --batch_size 10 \
  --allow_code_execution \
  --save_generations
```

**查看可用任务**：
```bash
python -c "from bigcode_eval.tasks import ALL_TASKS; print(ALL_TASKS)"
```

## 常用工作流

### 工作流 1：标准代码基准测试评估

在核心代码基准测试（HumanEval、MBPP、HumanEval+）上评估模型。

**检查清单**：
```
代码基准测试评估：
- [ ] 步骤 1：选择基准测试套件
- [ ] 步骤 2：配置模型和生成参数
- [ ] 步骤 3：运行带代码执行的评估
- [ ] 步骤 4：分析 pass@k 结果
```

**步骤 1：选择基准测试套件**

**Python 代码生成**（最常见）：
- **HumanEval**：164 个手写问题，函数补全
- **HumanEval+**：相同的 164 个问题，测试用例增加 80 倍（更严格）
- **MBPP**：500 个众包问题，入门级难度
- **MBPP+**：399 个精选问题，测试用例增加 35 倍

**多语言**（18 种语言）：
- **MultiPL-E**：HumanEval/MBPP 翻译为 C++、Java、JavaScript、Go、Rust 等

**进阶**：
- **APPS**：10,000 个问题（入门/面试/竞赛）
- **DS-1000**：1,000 个数据科学问题，覆盖 7 个库

**步骤 2：配置模型和生成参数**

```bash
# 标准 HuggingFace 模型
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks humaneval \
  --max_length_generation 512 \
  --temperature 0.2 \
  --do_sample True \
  --n_samples 200 \
  --batch_size 50 \
  --allow_code_execution

# 量化模型（4-bit）
accelerate launch main.py \
  --model codellama/CodeLlama-34b-hf \
  --tasks humaneval \
  --load_in_4bit \
  --max_length_generation 512 \
  --allow_code_execution

# 自定义/私有模型
accelerate launch main.py \
  --model /path/to/my-code-model \
  --tasks humaneval \
  --trust_remote_code \
  --use_auth_token \
  --allow_code_execution
```

**步骤 3：运行评估**

```bash
# 带 pass@k 估算的完整评估（k=1,10,100）
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks humaneval \
  --temperature 0.8 \
  --n_samples 200 \
  --batch_size 50 \
  --allow_code_execution \
  --save_generations \
  --metric_output_path results/starcoder2-humaneval.json
```

**步骤 4：分析结果**

结果保存在 `results/starcoder2-humaneval.json`：
```json
{
  "humaneval": {
    "pass@1": 0.354,
    "pass@10": 0.521,
    "pass@100": 0.689
  },
  "config": {
    "model": "bigcode/starcoder2-7b",
    "temperature": 0.8,
    "n_samples": 200
  }
}
```

### 工作流 2：多语言评估（MultiPL-E）

在 18 种编程语言中评估代码生成。

**检查清单**：
```
多语言评估：
- [ ] 步骤 1：生成解决方案（主机上）
- [ ] 步骤 2：在 Docker 中运行评估（安全执行）
- [ ] 步骤 3：跨语言比较
```

**步骤 1：在主机上生成解决方案**

```bash
# 仅生成不执行（安全）
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks multiple-py,multiple-js,multiple-java,multiple-cpp \
  --max_length_generation 650 \
  --temperature 0.8 \
  --n_samples 50 \
  --batch_size 50 \
  --generation_only \
  --save_generations \
  --save_generations_path generations_multi.json
```

**步骤 2：在 Docker 容器中评估**

```bash
# 拉取 MultiPL-E Docker 镜像
docker pull ghcr.io/bigcode-project/evaluation-harness-multiple

# 在容器内运行评估
docker run -v $(pwd)/generations_multi.json:/app/generations.json:ro \
  -it evaluation-harness-multiple python3 main.py \
  --model bigcode/starcoder2-7b \
  --tasks multiple-py,multiple-js,multiple-java,multiple-cpp \
  --load_generations_path /app/generations.json \
  --allow_code_execution \
  --n_samples 50
```

**支持的语言**：Python、JavaScript、Java、C++、Go、Rust、TypeScript、C#、PHP、Ruby、Swift、Kotlin、Scala、Perl、Julia、Lua、R、Racket

### 工作流 3：指令微调模型评估

使用正确的格式评估聊天/指令模型。

**检查清单**：
```
指令模型评估：
- [ ] 步骤 1：使用指令微调任务
- [ ] 步骤 2：配置指令 token
- [ ] 步骤 3：运行评估
```

**步骤 1：选择指令任务**

- **instruct-humaneval**：带指令提示的 HumanEval
- **humanevalsynthesize-{lang}**：HumanEvalPack 合成任务

**步骤 2：配置指令 token**

```bash
# 适用于带聊天模板的模型（如 CodeLlama-Instruct）
accelerate launch main.py \
  --model codellama/CodeLlama-7b-Instruct-hf \
  --tasks instruct-humaneval \
  --instruction_tokens "<s>[INST],</s>,[/INST]" \
  --max_length_generation 512 \
  --allow_code_execution
```

**步骤 3：指令模型的 HumanEvalPack**

```bash
# 在 6 种语言中测试代码合成
accelerate launch main.py \
  --model codellama/CodeLlama-7b-Instruct-hf \
  --tasks humanevalsynthesize-python,humanevalsynthesize-js \
  --prompt instruct \
  --max_length_generation 512 \
  --allow_code_execution
```

### 工作流 4：比较多个模型

用于模型比较的基准测试套件。

**步骤 1：创建评估脚本**

```bash
#!/bin/bash
# eval_models.sh

MODELS=(
  "bigcode/starcoder2-7b"
  "codellama/CodeLlama-7b-hf"
  "deepseek-ai/deepseek-coder-6.7b-base"
)
TASKS="humaneval,mbpp"

for model in "${MODELS[@]}"; do
  model_name=$(echo $model | tr '/' '-')
  echo "Evaluating $model"

  accelerate launch main.py \
    --model $model \
    --tasks $TASKS \
    --temperature 0.2 \
    --n_samples 20 \
    --batch_size 20 \
    --allow_code_execution \
    --metric_output_path results/${model_name}.json
done
```

**步骤 2：生成比较表格**

```python
import json
import pandas as pd

models = ["bigcode-starcoder2-7b", "codellama-CodeLlama-7b-hf", "deepseek-ai-deepseek-coder-6.7b-base"]
results = []

for model in models:
    with open(f"results/{model}.json") as f:
        data = json.load(f)
        results.append({
            "Model": model,
            "HumanEval pass@1": f"{data['humaneval']['pass@1']:.3f}",
            "MBPP pass@1": f"{data['mbpp']['pass@1']:.3f}"
        })

df = pd.DataFrame(results)
print(df.to_markdown(index=False))
```

## 何时使用 vs 替代方案

**以下情况使用 BigCode Evaluation Harness：**
- 专门评估**代码生成**模型
- 需要**多语言**评估（通过 MultiPL-E 支持 18 种语言）
- 使用单元测试测试**功能正确性**（pass@k）
- 为 **BigCode/HuggingFace 排行榜**进行基准测试
- 评估**中间填充**（FIM）能力

**以下情况使用替代方案：**
- **lm-evaluation-harness**：通用大语言模型基准测试（MMLU、GSM8K、HellaSwag）
- **EvalPlus**：更严格的 HumanEval+/MBPP+，测试用例更多
- **SWE-bench**：真实世界的 GitHub issue 解决
- **LiveCodeBench**：无污染、持续更新的问题
- **CodeXGLUE**：代码理解任务（克隆检测、缺陷预测）

## 支持的基准测试

| 基准测试 | 问题数 | 语言 | 指标 | 用例 |
|-----------|----------|-----------|--------|----------|
| HumanEval | 164 | Python | pass@k | 标准代码补全 |
| HumanEval+ | 164 | Python | pass@k | 更严格的评估（80 倍测试） |
| MBPP | 500 | Python | pass@k | 入门级问题 |
| MBPP+ | 399 | Python | pass@k | 更严格的评估（35 倍测试） |
| MultiPL-E | 164×18 | 18 种语言 | pass@k | 多语言评估 |
| APPS | 10,000 | Python | pass@k | 竞赛级别 |
| DS-1000 | 1,000 | Python | pass@k | 数据科学（pandas、numpy 等） |
| HumanEvalPack | 164×3×6 | 6 种语言 | pass@k | 合成/修复/解释 |
| Mercury | 1,889 | Python | Efficiency | 计算效率 |

## 常见问题

**问题：结果与论文中报告的不同**

检查以下因素：
```bash
# 1. 验证 n_samples（准确的 pass@k 需要 200）
--n_samples 200

# 2. 检查 temperature（0.2 接近贪婪，0.8 用于采样）
--temperature 0.8

# 3. 验证任务名称完全匹配
--tasks humaneval  # 不是 "human_eval" 或 "HumanEval"

# 4. 检查 max_length_generation
--max_length_generation 512  # 对于较长问题需要增加
```

**问题：CUDA 内存不足**

```bash
# 使用量化
--load_in_8bit
# 或
--load_in_4bit

# 减小批大小
--batch_size 1

# 设置内存限制
--max_memory_per_gpu "20GiB"
```

**问题：代码执行挂起或超时**

使用 Docker 进行安全执行：
```bash
# 在主机上生成（不执行）
--generation_only --save_generations

# 在 Docker 中评估
docker run ... --allow_code_execution --load_generations_path ...
```

**问题：指令模型得分低**

确保正确的指令格式：
```bash
# 使用指令专用任务
--tasks instruct-humaneval

# 为你的模型设置指令 token
--instruction_tokens "<s>[INST],</s>,[/INST]"
```

**问题：MultiPL-E 语言失败**

使用专用的 Docker 镜像：
```bash
docker pull ghcr.io/bigcode-project/evaluation-harness-multiple
```

## 命令参考

| 参数 | 默认值 | 描述 |
|----------|---------|-------------|
| `--model` | - | HuggingFace 模型 ID 或本地路径 |
| `--tasks` | - | 逗号分隔的任务名称 |
| `--n_samples` | 1 | 每个问题的样本数（pass@k 需要 200） |
| `--temperature` | 0.2 | 采样温度 |
| `--max_length_generation` | 512 | 最大 token 数（提示 + 生成） |
| `--batch_size` | 1 | 每 GPU 批大小 |
| `--allow_code_execution` | False | 启用代码执行（必需） |
| `--generation_only` | False | 仅生成不评估 |
| `--load_generations_path` | - | 加载预生成的解决方案 |
| `--save_generations` | False | 保存生成的代码 |
| `--metric_output_path` | results.json | 指标输出文件 |
| `--load_in_8bit` | False | 8-bit 量化 |
| `--load_in_4bit` | False | 4-bit 量化 |
| `--trust_remote_code` | False | 允许自定义模型代码 |
| `--precision` | fp32 | 模型精度（fp32/fp16/bf16） |

## 硬件要求

| 模型大小 | VRAM（fp16） | VRAM（4-bit） | 时间（HumanEval，n=200） |
|------------|-------------|--------------|-------------------------|
| 7B | 14GB | 6GB | ~30 分钟（A100） |
| 13B | 26GB | 10GB | ~1 小时（A100） |
| 34B | 68GB | 20GB | ~2 小时（A100） |

## 资源

- **GitHub**: https://github.com/bigcode-project/bigcode-evaluation-harness
- **文档**: https://github.com/bigcode-project/bigcode-evaluation-harness/tree/main/docs
- **BigCode 排行榜**: https://huggingface.co/spaces/bigcode/bigcode-models-leaderboard
- **HumanEval 数据集**: https://huggingface.co/datasets/openai/openai_humaneval
- **MultiPL-E**: https://github.com/nuprl/MultiPL-E
