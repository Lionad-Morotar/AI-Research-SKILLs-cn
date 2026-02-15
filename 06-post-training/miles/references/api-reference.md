# miles API 参考

## 概述

miles 是一个基于 slime 构建的企业级强化学习框架，为大规模 MoE 训练添加了高级功能：

- 统一 FP8 训练和推理
- INT4 量化感知训练
- 推理路由回放（R3）
- 推测性强化学习训练

**注意**：miles 继承了 slime 的配置系统。基础参数请参见 [slime API 参考](../../slime/references/api-reference.md)。

## 核心数据结构

miles 使用与 slime 相同的 `Sample` 数据类，并添加了 `rollout_routed_experts` 字段用于 MoE 路由回放。

## 快速开始

```bash
python train.py \
    --advantage-estimator grpo \
    --model-name qwen3-30b-a3b \
    --hf-checkpoint /path/to/qwen3-30b-a3b-hf \
    --rollout-batch-size 512 \
    --n-samples-per-prompt 8
```

## 配置选项

miles 继承了 slime 的三类参数（Megatron、带 `--sglang-` 前缀的 SGLang，以及 slime 特有参数）。主要新增内容：

### 集群资源（继承自 slime）

```bash
--actor-num-nodes 1
--actor-num-gpus-per-node 8
--rollout-num-gpus 8
--rollout-num-gpus-per-engine 2
--colocate
```

### Megatron 并行（继承自 slime）

```bash
--tensor-model-parallel-size 8
--pipeline-model-parallel-size 2
--expert-model-parallel-size 4    # MoE 专家并行
```

### 推测解码

来自 miles 文档的已验证标志：

```bash
# 基础推测解码
--sglang-speculative-algorithm EAGLE
--sglang-speculative-num-steps 3
--sglang-speculative-eagle-topk 1
--sglang-speculative-num-draft-tokens 4
--sglang-enable-draft-weights-cpu-backup

# 草稿模型路径
--sglang-speculative-draft-model-path /your/draft/model/path

# 草稿模型的在线 SFT（MTP）
--mtp-num-layers 1
--enable-mtp-training
--mtp-loss-scaling-factor 0.2
```

**注意**：在线 MTP 训练需要包含 MTP 权重的 torch dist 检查点。在从 HuggingFace 转换为 torch dist 格式时，添加 `--mtp-num-layers 1`。

## 核心功能（概念性）

以下功能在 miles 中有文档记录，但具体的 CLI 标志尚未公开文档化。请查阅 miles 仓库获取最新配置选项。

### 统一 FP8 流水线

端到端 FP8 采样和训练，消除导致 MoE 模型强化学习崩溃的量化差异。

### 推理路由回放（R3）

在 SGLang 推理期间记录专家路由决策，并在 Megatron 训练期间回放，实现按位专家对齐。

**R3 工作原理**：
1. 在 SGLang 推理期间，记录专家路由决策
2. 路由决策存储在 `sample.rollout_routed_experts` 中
3. 在 Megatron 训练期间，回放路由而非重新计算
4. 确保训练和推理之间的专家选择完全一致

### INT4 量化感知训练

支持 1TB+ 模型的单机部署（例如在 H200 上）。

**INT4 内存节省**：

| 模型大小 | BF16 显存 | INT4 显存 | 降低比例 |
|----------|-----------|-----------|----------|
| 70B | 140GB | 45GB | 3.1 倍 |
| 235B | 470GB | 150GB | 3.1 倍 |
| 671B | 1.3TB | 420GB | 3.1 倍 |

### 训练-推理对齐

miles 通过基础设施优化实现训练和推理之间"精确的 0 KL 散度"：
- Flash Attention 3
- DeepGEMM
- 来自 Thinking Machines Lab 的批处理不变内核
- `torch.compile` 集成

### 截断/掩码重要性采样（TIS/MIS）

用于离策略训练的算法修正。`--use-tis` 标志请参见 slime 文档。

## 自定义函数

与 slime 接口相同：

```bash
--custom-generate-function-path generate.py
--custom-rm-path reward.py
```

## 支持的模型

| 系列 | 模型 | MoE 支持 |
|------|------|----------|
| DeepSeek | R1, V3, V3.2 | 完整 |
| Qwen | 2, 2.5, 3（包括 MoE） | 完整 |
| Llama | 3, 3.1, 3.3, 4 | 仅密集 |
| Gemma | 2, 3, 3N | 仅密集 |
| GLM | 4.5, 4.6, 4.7 | 仅密集 |
| MiniMax | M2, M2.1 | 完整 |

## 资源

- GitHub: https://github.com/radixark/miles
- 介绍博客: https://lmsys.org/blog/2025-11-19-miles/
- Slime（上游）: https://github.com/THUDM/slime
- SGLang: https://github.com/sgl-project/sglang
