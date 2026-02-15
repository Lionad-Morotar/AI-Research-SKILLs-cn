---
name: nemo-evaluator-sdk
description: 评估大语言模型在 18+ 套件中的 100+ 基准测试（MMLU、HumanEval、GSM8K、安全性、VLM），支持多后端执行。适用于需要在本地 Docker、Slurm HPC 或云平台上进行可扩展评估的场景。NVIDIA 的企业级平台，采用容器优先架构实现可复现的基准测试。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Evaluation, NeMo, NVIDIA, Benchmarking, MMLU, HumanEval, Multi-Backend, Slurm, Docker, Reproducible, Enterprise]
dependencies: [nemo-evaluator-launcher>=0.1.25, docker]
---

# NeMo Evaluator SDK - 企业级大语言模型基准测试

## 快速开始

NeMo Evaluator SDK 使用容器化、可复现的评估方式，支持多后端执行（本地 Docker、Slurm HPC、Lepton 云），可在 18+ 套件中对大语言模型进行 100+ 基准测试。

**安装**:
```bash
pip install nemo-evaluator-launcher
```

**设置 API 密钥并运行评估**:
```bash
export NGC_API_KEY=nvapi-your-key-here

# 创建最小配置
cat > config.yaml << 'EOF'
defaults:
  - execution: local
  - deployment: none
  - _self_

execution:
  output_dir: ./results

target:
  api_endpoint:
    model_id: meta/llama-3.1-8b-instruct
    url: https://integrate.api.nvidia.com/v1/chat/completions
    api_key_name: NGC_API_KEY

evaluation:
  tasks:
    - name: ifeval
EOF

# 运行评估
nemo-evaluator-launcher run --config-dir . --config-name config
```

**查看可用任务**:
```bash
nemo-evaluator-launcher ls tasks
```

## 常用工作流

### 工作流 1：在标准基准测试上评估模型

在任何兼容 OpenAI 的端点上运行核心学术基准测试（MMLU、GSM8K、IFEval）。

**检查清单**:
```
标准评估:
- [ ] 步骤 1: 配置 API 端点
- [ ] 步骤 2: 选择基准测试
- [ ] 步骤 3: 运行评估
- [ ] 步骤 4: 检查结果
```

**步骤 1：配置 API 端点**

```yaml
# config.yaml
defaults:
  - execution: local
  - deployment: none
  - _self_

execution:
  output_dir: ./results

target:
  api_endpoint:
    model_id: meta/llama-3.1-8b-instruct
    url: https://integrate.api.nvidia.com/v1/chat/completions
    api_key_name: NGC_API_KEY
```

对于自托管端点（vLLM、TRT-LLM）:
```yaml
target:
  api_endpoint:
    model_id: my-model
    url: http://localhost:8000/v1/chat/completions
    api_key_name: ""  # 本地无需密钥
```

**步骤 2：选择基准测试**

向配置中添加任务:
```yaml
evaluation:
  tasks:
    - name: ifeval           # 指令遵循
    - name: gpqa_diamond     # 研究生级别问答
      env_vars:
        HF_TOKEN: HF_TOKEN   # 某些任务需要 HF token
    - name: gsm8k_cot_instruct  # 数学推理
    - name: humaneval        # 代码生成
```

**步骤 3：运行评估**

```bash
# 使用配置文件运行
nemo-evaluator-launcher run \
  --config-dir . \
  --config-name config

# 覆盖输出目录
nemo-evaluator-launcher run \
  --config-dir . \
  --config-name config \
  -o execution.output_dir=./my_results

# 限制样本数量用于快速测试
nemo-evaluator-launcher run \
  --config-dir . \
  --config-name config \
  -o +evaluation.nemo_evaluator_config.config.params.limit_samples=10
```

**步骤 4：检查结果**

```bash
# 检查作业状态
nemo-evaluator-launcher status <invocation_id>

# 列出所有运行
nemo-evaluator-launcher ls runs

# 查看结果
cat results/<invocation_id>/<task>/artifacts/results.yml
```

### 工作流 2：在 Slurm HPC 集群上运行评估

在 HPC 基础设施上执行大规模评估。

**检查清单**:
```
Slurm 评估:
- [ ] 步骤 1: 配置 Slurm 设置
- [ ] 步骤 2: 设置模型部署
- [ ] 步骤 3: 启动评估
- [ ] 步骤 4: 监控作业状态
```

**步骤 1：配置 Slurm 设置**

```yaml
# slurm_config.yaml
defaults:
  - execution: slurm
  - deployment: vllm
  - _self_

execution:
  hostname: cluster.example.com
  account: my_slurm_account
  partition: gpu
  output_dir: /shared/results
  walltime: "04:00:00"
  nodes: 1
  gpus_per_node: 8
```

**步骤 2：设置模型部署**

```yaml
deployment:
  checkpoint_path: /shared/models/llama-3.1-8b
  tensor_parallel_size: 2
  data_parallel_size: 4
  max_model_len: 4096

target:
  api_endpoint:
    model_id: llama-3.1-8b
    # URL 由部署自动生成
```

**步骤 3：启动评估**

```bash
nemo-evaluator-launcher run \
  --config-dir . \
  --config-name slurm_config
```

**步骤 4：监控作业状态**

```bash
# 检查状态（查询 sacct）
nemo-evaluator-launcher status <invocation_id>

# 查看详细信息
nemo-evaluator-launcher info <invocation_id>

# 如需要则终止
nemo-evaluator-launcher kill <invocation_id>
```

### 工作流 3：比较多个模型

在相同任务上对多个模型进行基准测试比较。

**检查清单**:
```
模型比较:
- [ ] 步骤 1: 创建基础配置
- [ ] 步骤 2: 使用覆盖参数运行评估
- [ ] 步骤 3: 导出并比较结果
```

**步骤 1：创建基础配置**

```yaml
# base_eval.yaml
defaults:
  - execution: local
  - deployment: none
  - _self_

execution:
  output_dir: ./comparison_results

evaluation:
  nemo_evaluator_config:
    config:
      params:
        temperature: 0.01
        parallelism: 4
  tasks:
    - name: mmlu_pro
    - name: gsm8k_cot_instruct
    - name: ifeval
```

**步骤 2：使用模型覆盖参数运行评估**

```bash
# 评估 Llama 3.1 8B
nemo-evaluator-launcher run \
  --config-dir . \
  --config-name base_eval \
  -o target.api_endpoint.model_id=meta/llama-3.1-8b-instruct \
  -o target.api_endpoint.url=https://integrate.api.nvidia.com/v1/chat/completions

# 评估 Mistral 7B
nemo-evaluator-launcher run \
  --config-dir . \
  --config-name base_eval \
  -o target.api_endpoint.model_id=mistralai/mistral-7b-instruct-v0.3 \
  -o target.api_endpoint.url=https://integrate.api.nvidia.com/v1/chat/completions
```

**步骤 3：导出并比较**

```bash
# 导出到 MLflow
nemo-evaluator-launcher export <invocation_id_1> --dest mlflow
nemo-evaluator-launcher export <invocation_id_2> --dest mlflow

# 导出为本地 JSON
nemo-evaluator-launcher export <invocation_id> --dest local --format json

# 导出到 Weights & Biases
nemo-evaluator-launcher export <invocation_id> --dest wandb
```

### 工作流 4：安全性和视觉语言评估

在安全性基准测试和 VLM 任务上评估模型。

**检查清单**:
```
安全性/VLM 评估:
- [ ] 步骤 1: 配置安全性任务
- [ ] 步骤 2: 设置 VLM 任务（如适用）
- [ ] 步骤 3: 运行评估
```

**步骤 1：配置安全性任务**

```yaml
evaluation:
  tasks:
    - name: aegis              # 安全性套件
    - name: wildguard          # 安全性分类
    - name: garak              # 安全探测
```

**步骤 2：配置 VLM 任务**

```yaml
# 用于视觉语言模型
target:
  api_endpoint:
    type: vlm  # 视觉语言端点
    model_id: nvidia/llama-3.2-90b-vision-instruct
    url: https://integrate.api.nvidia.com/v1/chat/completions

evaluation:
  tasks:
    - name: ocrbench           # OCR 评估
    - name: chartqa            # 图表理解
    - name: mmmu               # 多模态理解
```

## 何时使用 vs 替代方案

**使用 NeMo Evaluator 的场景:**
- 需要在**一个平台**上进行 **18+ 套件的 100+ 基准测试**
- 在 **Slurm HPC 集群**或云上运行评估
- 需要**可复现的**容器化评估
- 针对**兼容 OpenAI 的 API**（vLLM、TRT-LLM、NIMs）进行评估
- 需要**企业级**评估并支持结果导出（MLflow、W&B）

**使用替代方案的场景:**
- **lm-evaluation-harness**: 更简单的设置，适合快速本地评估
- **bigcode-evaluation-harness**: 仅专注于代码基准测试
- **HELM**: 斯坦福大学的更广泛评估（公平性、效率）
- **自定义脚本**: 高度专业化的领域评估

## 支持的套件和任务

| 套件 | 任务数量 | 类别 |
|---------|-----------|------------|
| `lm-evaluation-harness` | 60+ | MMLU, GSM8K, HellaSwag, ARC |
| `simple-evals` | 20+ | GPQA, MATH, AIME |
| `bigcode-evaluation-harness` | 25+ | HumanEval, MBPP, MultiPL-E |
| `safety-harness` | 3 | Aegis, WildGuard |
| `garak` | 1 | 安全探测 |
| `vlmevalkit` | 6+ | OCRBench, ChartQA, MMMU |
| `bfcl` | 6 | 函数调用 v2/v3 |
| `mtbench` | 2 | 多轮对话 |
| `livecodebench` | 10+ | 实时编码评估 |
| `helm` | 15 | 医疗领域 |
| `nemo-skills` | 8 | 数学、科学、智能体 |

## 常见问题

**问题：容器拉取失败**

确保已配置 NGC 凭证:
```bash
docker login nvcr.io -u '$oauthtoken' -p $NGC_API_KEY
```

**问题：任务需要环境变量**

某些任务需要 HF_TOKEN 或 JUDGE_API_KEY:
```yaml
evaluation:
  tasks:
    - name: gpqa_diamond
      env_vars:
        HF_TOKEN: HF_TOKEN  # 将环境变量名映射到环境变量
```

**问题：评估超时**

增加并行度或减少样本数:
```bash
-o +evaluation.nemo_evaluator_config.config.params.parallelism=8
-o +evaluation.nemo_evaluator_config.config.params.limit_samples=100
```

**问题：Slurm 作业未启动**

检查 Slurm 账户和分区:
```yaml
execution:
  account: correct_account
  partition: gpu
  qos: normal  # 可能需要特定的 QOS
```

**问题：结果与预期不同**

验证配置与报告的设置匹配:
```yaml
evaluation:
  nemo_evaluator_config:
    config:
      params:
        temperature: 0.0  # 确定性
        num_fewshot: 5    # 检查论文中的 fewshot 数量
```

## CLI 参考

| 命令 | 描述 |
|---------|-------------|
| `run` | 使用配置执行评估 |
| `status <id>` | 检查作业状态 |
| `info <id>` | 查看详细作业信息 |
| `ls tasks` | 列出可用的基准测试 |
| `ls runs` | 列出所有调用 |
| `export <id>` | 导出结果 (mlflow/wandb/local) |
| `kill <id>` | 终止运行中的作业 |

## 配置覆盖示例

```bash
# 覆盖模型端点
-o target.api_endpoint.model_id=my-model
-o target.api_endpoint.url=http://localhost:8000/v1/chat/completions

# 添加评估参数
-o +evaluation.nemo_evaluator_config.config.params.temperature=0.5
-o +evaluation.nemo_evaluator_config.config.params.parallelism=8
-o +evaluation.nemo_evaluator_config.config.params.limit_samples=50

# 更改执行设置
-o execution.output_dir=/custom/path
-o execution.mode=parallel

# 动态设置任务
-o 'evaluation.tasks=[{name: ifeval}, {name: gsm8k}]'
```

## Python API 用法

用于不使用 CLI 的编程式评估:

```python
from nemo_evaluator.core.evaluate import evaluate
from nemo_evaluator.api.api_dataclasses import (
    EvaluationConfig,
    EvaluationTarget,
    ApiEndpoint,
    EndpointType,
    ConfigParams
)

# 配置评估
eval_config = EvaluationConfig(
    type="mmlu_pro",
    output_dir="./results",
    params=ConfigParams(
        limit_samples=10,
        temperature=0.0,
        max_new_tokens=1024,
        parallelism=4
    )
)

# 配置目标端点
target_config = EvaluationTarget(
    api_endpoint=ApiEndpoint(
        model_id="meta/llama-3.1-8b-instruct",
        url="https://integrate.api.nvidia.com/v1/chat/completions",
        type=EndpointType.CHAT,
        api_key="nvapi-your-key-here"
    )
)

# 运行评估
result = evaluate(eval_cfg=eval_config, target_cfg=target_config)
```

## 高级主题

**多后端执行**: 参见 [references/execution-backends.md](references/execution-backends.md)
**配置深入讲解**: 参见 [references/configuration.md](references/configuration.md)
**适配器和拦截器系统**: 参见 [references/adapter-system.md](references/adapter-system.md)
**自定义基准测试集成**: 参见 [references/custom-benchmarks.md](references/custom-benchmarks.md)

## 系统要求

- **Python**: 3.10-3.13
- **Docker**: 本地执行所需
- **NGC API Key**: 用于拉取容器和使用 NVIDIA Build
- **HF_TOKEN**: 某些基准测试所需（GPQA、MMLU）

## 资源

- **GitHub**: https://github.com/NVIDIA-NeMo/Evaluator
- **NGC 容器**: nvcr.io/nvidia/eval-factory/
- **NVIDIA Build**: https://build.nvidia.com（免费托管模型）
- **文档**: https://github.com/NVIDIA-NeMo/Evaluator/tree/main/docs
