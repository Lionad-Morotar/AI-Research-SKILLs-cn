# 生产示例

使用 Megatron-Core 和 Megatron-LM 的真实生产部署案例。

## Meta LLaMA 3

### 概述
- **模型**：8B, 70B, 405B 参数
- **训练基础设施**：两个 24,000 H100 GPU 集群
- **总投资**：大规模，数月训练
- **训练数据**：405B 模型使用 15 万亿 token
- **状态**：生产部署（llama.meta.com）

### LLaMA 3.1 405B - 最大的开放模型

**架构**：
```yaml
参数量：4050 亿
层数：126
隐藏大小：16384
注意力头：128
查询组：8（GQA）
FFN 大小：53248
词汇量：128,256 tokens
最大上下文：128K tokens（支持）
位置编码：RoPE
激活函数：SwiGLU
归一化：RMSNorm
```

**训练配置**：
```bash
# 1024 H100 GPU（128 节点 × 8 GPU）
张量并行（TP）：8     # 节点内
流水线并行（PP）：8   # 跨节点
上下文并行（CP）：2   # 用于长序列
数据并行（DP）：8     # 剩余维度

总 GPU 数：8 × 8 × 2 × 8 = 1024
有效批量大小：2048
每 GPU 微批量：1
序列长度：4096 tokens
```

**性能指标**：
- **持续吞吐量**：400 TFlops/GPU
- **MFU**：H100 上约 46%
- **正常运行时间**：95%+ 持续数月
- **效率提升**：相比 LLaMA 2 训练提升 3×

**训练时长**：
- 总共 15 万亿 token
- 在 16,384 H100 GPU 上约 54 天
- 或在 1,024 H100 GPU 上约 6 个月

**使用的关键优化**：
```bash
--use-mcore-models \
--transformer-impl transformer_engine \
--sequence-parallel \
--context-parallel-size 2 \
--use-distributed-optimizer \
--overlap-grad-reduce \
--overlap-param-gather \
--use-flash-attn-v2 \
--bf16
```

**生产服务**：
- 部署在 llama.meta.com
- 通过 API 和下载提供
- 用于 Meta 产品（Instagram、Facebook、WhatsApp）

### LLaMA 3 70B

**训练配置**：
```bash
# 64 H100 GPU（8 节点 × 8 GPU）
TP=4, PP=4, CP=2, DP=2

torchrun --nproc_per_node=8 --nnodes=8 pretrain_gpt.py \
  --num-layers 80 \
  --hidden-size 8192 \
  --num-attention-heads 64 \
  --num-query-groups 8 \
  --seq-length 4096 \
  --micro-batch-size 1 \
  --global-batch-size 1024 \
  --tensor-model-parallel-size 4 \
  --pipeline-model-parallel-size 4 \
  --context-parallel-size 2 \
  --bf16 \
  --use-mcore-models
```

**每 GPU 内存**：
- 模型参数：140GB / 4 (TP) / 4 (PP) = 8.75GB
- 优化器状态：约 17.5GB
- 激活：约 3GB
- **总计**：H100 上约 30GB（可放入 80GB）

## NVIDIA Nemotron-4 340B

### 概述
- **组织**：NVIDIA
- **参数**：3400 亿
- **框架**：NeMo（基于 Megatron-Core）
- **用途**：企业 AI 基础模型
- **状态**：商业部署

**关键特性**：
- 混合专家架构
- 针对企业用例优化
- NeMo 框架集成
- 生产就绪部署

**架构**：
```yaml
类型：混合专家（MoE）
总参数：340B
每 token 激活参数：约 40B
专家数：8
路由：Top-2
上下文长度：4096
```

**训练基础设施**：
- NVIDIA DGX H100 系统
- Megatron-Core + NeMo
- 多节点训练
- 企业级容错

**生产特性**：
- NeMo Guardrails 集成
- 企业支持
- 定制选项
- 支持本地部署

## Microsoft & NVIDIA Megatron-Turing NLG 530B

### 概述
- **组织**：Microsoft + NVIDIA 合作
- **参数**：5300 亿（发布时最大的密集模型）
- **年份**：2021
- **框架**：DeepSpeed ZeRO-3 + Megatron 张量/流水线并行
- **硬件**：560 个 NVIDIA A100 80GB GPU

**架构**：
```yaml
参数量：5300 亿
层数：105
隐藏大小：20480
注意力头：128
词汇量：51,200 tokens
序列长度：2048
```

**训练配置**：
```bash
# 560 A100 80GB GPU
张量并行：8
流水线并行：35
数据并行：2
总计：8 × 35 × 2 = 560

DeepSpeed ZeRO 阶段 3：
- 完整参数分片
- 梯度分片
- 优化器状态分片
```

**创新**：
- 首次将 DeepSpeed ZeRO-3 与 Megatron 并行结合
- 展示了 500B+ 规模的训练
- 证明了极端并行的可行性

**性能**：
- 在 3390 亿 token 上训练
- 数月训练时间
- 2021 年达到最先进结果

## BigScience BLOOM 176B

### 概述
- **组织**：BigScience（1000+ 研究人员）
- **参数**：1760 亿
- **年份**：2022
- **框架**：Megatron-DeepSpeed
- **硬件**：384 个 NVIDIA A100 80GB GPU
- **训练时长**：46 天

**架构**：
```yaml
参数量：1760 亿
层数：70
隐藏大小：14336
注意力头：112
词汇量：250,680 tokens（多语言）
序列长度：2048
语言：46 种自然语言 + 13 种编程语言
```

**训练配置**：
```bash
# Jean Zay 超级计算机上 384 A100 80GB GPU
张量并行：4
流水线并行：12
数据并行：8
总计：4 × 12 × 8 = 384

全局批量大小：2048
微批量大小：4
学习率：6e-5
优化器：Adam（β1=0.9，β2=0.95）
```

**训练数据**：
- 3660 亿 token（1.6TB）
- ROOTS 语料库（自定义多语言数据集）
- 46 种自然语言
- 13 种编程语言

**关键成就**：
- 发布时最大的多语言开源模型
- 在公共超级计算机（Jean Zay）上训练
- 完整记录的训练过程
- 开源模型和训练代码

**公共影响**：
- 下载 100,000+ 次
- 用于数百篇研究论文
- 推动多语言 AI 研究
- 展示大规模开放科学

## DeepSeek-V3

### 概述
- **组织**：DeepSeek
- **参数**：6710 亿总参数，每 token 激活 37B
- **类型**：混合专家（MoE）
- **年份**：2024-2025
- **框架**：Megatron-Core

**架构**：
```yaml
类型：混合专家
总参数：671B
每 token 激活参数：37B
层数：61
隐藏大小：7168
注意力头：128
查询组：16
专家数：256（大规模 MoE）
路由 top-k：8（多头潜在注意力）
共享专家大小：18432
```

**训练配置**：
```bash
# 1024 H100 GPU
张量并行（TP）：2
流水线并行（PP）：16
专家并行（EP）：64
上下文并行（CP）：1

总计：2 × 16 × 64 = 2048 插槽
# 使用重叠并行

全局批量大小：4096
序列长度：4096
训练 token：14.8 万亿
```

**创新**：
- 多头潜在注意力（MLA）路由
- 共享专家 + 路由专家
- 超大规模专家数（256）
- 高级负载均衡

**性能**：
- 与 GPT-4 相当
- 37B 激活参数媲美 70B+ 密集模型
- 高效推理（仅 37B 激活）

## OpenAI GPT-3 175B（2020）

### 概述
- **组织**：OpenAI
- **参数**：1750 亿
- **年份**：2020
- **框架**：受 Megatron 启发的自定义实现
- **硬件**：数千个 NVIDIA V100 GPU

**架构**：
```yaml
参数量：1750 亿
层数：96
隐藏大小：12288
注意力头：96
FFN 大小：49152
词汇量：50,257 tokens（GPT-2 BPE）
序列长度：2048
上下文窗口：2048 tokens
```

**训练配置**：
```bash
# 估计配置
张量并行：4-8
流水线并行：8-16
数据并行：剩余 GPU

全局批量大小：1536
学习率：6e-5
训练 token：3000 亿
```

**训练计算量**：
- 3.14 × 10^23 FLOPs
- 相当于 V100 上约 355 GPU 年
- 估计成本：4-12 百万美元

**影响**：
- 开启了大语言模型时代
- 展示了少样本学习
- ChatGPT 的基础

## Stability AI StableLM

### 概述
- **组织**：Stability AI
- **框架**：GPT-NeoX（Megatron + DeepSpeed）
- **硬件**：在超级计算机上训练
- **状态**：开源

**模型**：
- StableLM-Base-Alpha：3B, 7B
- StableLM-Tuned-Alpha：微调版本
- StableCode：代码专用

**训练配置**：
```yaml
框架：GPT-NeoX
并行策略：Megatron TP/PP + DeepSpeed ZeRO
GPU：A100 集群
训练数据：1.5 万亿 token（The Pile）
```

**关键特性**：
- 完全开源（Apache 2.0）
- GPT-NeoX 框架
- 在 The Pile 数据集上训练
- 多种模型尺寸

## 常见生产模式

### 容错

**检查点策略**：
```bash
--save-interval 500              # 每 500 次迭代保存
--save /checkpoints/model_name  # 检查点目录
--load /checkpoints/model_name  # 从最新自动恢复
```

**监控**：
```python
# 检查 progress.txt
作业吞吐量：45.2 TFLOPs/GPU
累计吞吐量：44.8 TFLOPs/GPU
内存使用：68.2 GB / 80 GB
损失：2.143
```

### 数据流水线

**预处理**：
```bash
python tools/preprocess_data.py \
  --input data.jsonl \
  --output-prefix /data/processed \
  --vocab-file vocab.json \
  --merge-file merges.txt \
  --tokenizer-type GPT2BPETokenizer \
  --append-eod \
  --workers 64
```

**使用预处理数据训练**：
```bash
--data-path /data/processed_text_document \
--split 969,30,1  # 训练/验证/测试分割
```

### 监控与日志

**需要跟踪的关键指标**：
```bash
# 训练指标
- 损失（应稳定下降）
- 学习率（按计划）
- 梯度范数（注意峰值）
- 吞吐量（TFlops/GPU）
- MFU 百分比

# 系统指标
- GPU 利用率（>90%）
- 内存使用（<95% 容量）
- 网络带宽（TP 饱和）
- 数据加载时间（应最小）
```

**生产监控工具**：
- TensorBoard 用于损失曲线
- Weights & Biases 用于实验跟踪
- Prometheus + Grafana 用于系统指标
- 用于 MFU 计算的自定义脚本

### 多数据中心训练

**挑战**：
- 数据中心间更高延迟
- 网络带宽限制
- 故障隔离

**解决方案**：
```bash
# 保持 TP 在数据中心内
--tensor-model-parallel-size 8  # 仅单节点

# 跨数据中心使用 PP
--pipeline-model-parallel-size 16  # 跨站点

# 跨所有数据并行
# 从剩余 GPU 自动
```

## 生产经验教训

1. **容错至关重要**
   - 频繁保存检查点（每 500-1000 步）
   - 定期测试检查点恢复
   - 监控 GPU 故障

2. **数据质量比数量更重要**
   - LLaMA 3：精心筛选的 15T token
   - 优于简单网页抓取
   - 数据预处理投资物有所值

3. **并行策略随规模演进**
   - <70B：TP + DP 足够
   - 70-175B：添加 PP
   - 175B+：需要 3D 或 4D 并行
   - MoE：添加 EP 维度

4. **硬件很重要**
   - H100 vs A100：更好的硬件带来 2× 加速
   - NVLink 拓扑影响 TP 效率
   - InfiniBand 对多节点至关重要

5. **监控必不可少**
   - 跟踪 MFU 以发现性能问题
   - 监控损失以了解训练健康
   - 关注内存使用以避免 OOM
   - 记录所有内容以便调试

## 参考资料

- Meta LLaMA 3 技术报告
- NVIDIA Nemotron 博客文章
- Microsoft Megatron-Turing NLG 论文
- BigScience BLOOM 文档
- DeepSeek-V3 技术报告
