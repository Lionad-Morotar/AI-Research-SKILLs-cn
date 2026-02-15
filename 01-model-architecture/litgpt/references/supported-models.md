# 支持的模型

LitGPT 支持的模型架构完整列表，包含参数规模和变体。

## 概述

LitGPT 支持 **20+ 模型家族**，包含 **100+ 模型变体**，参数规模从 135M 到 405B。

**列出所有模型**：
```bash
litgpt download list
```

**列出支持预训练的模型**：
```bash
litgpt pretrain list
```

## 模型家族

### Llama 家族

**Llama 3, 3.1, 3.2, 3.3**：
- **规模**：1B, 3B, 8B, 70B, 405B
- **用途**：通用、长上下文（128K）、多模态
- **适用场景**：生产应用、研究、指令遵循

**Code Llama**：
- **规模**：7B, 13B, 34B, 70B
- **用途**：代码生成、补全、填充
- **适用场景**：编程助手、代码分析

**Function Calling Llama 2**：
- **规模**：7B
- **用途**：工具使用、API 集成
- **适用场景**：智能体、函数执行

**Llama 2**：
- **规模**：7B, 13B, 70B
- **用途**：通用（Llama 3 的前身）
- **适用场景**：基准测试、研究对比

**Llama 3.1 Nemotron**：
- **规模**：70B
- **用途**：NVIDIA 优化变体
- **适用场景**：企业级部署

**TinyLlama**：
- **规模**：1.1B
- **用途**：边缘设备、资源受限环境
- **适用场景**：快速推理、移动端部署

**OpenLLaMA**：
- **规模**：3B, 7B, 13B
- **用途**：开源 Llama 复现
- **适用场景**：研究、教育

**Vicuna**：
- **规模**：7B, 13B, 33B
- **用途**：聊天机器人、指令遵循
- **适用场景**：对话 AI

**R1 Distill Llama**：
- **规模**：8B, 70B
- **用途**：蒸馏推理模型
- **适用场景**：高效推理任务

**MicroLlama**：
- **规模**：300M
- **用途**：极小 Llama 变体
- **适用场景**：原型开发、测试

**Platypus**：
- **规模**：7B, 13B, 70B
- **用途**：STEM 专项微调
- **适用场景**：科学、数学、技术领域

### Mistral 家族

**Mistral**：
- **规模**：7B, 123B
- **用途**：高效开源模型、长上下文
- **适用场景**：成本效益型部署

**Mathstral**：
- **规模**：7B
- **用途**：数学推理
- **适用场景**：数学问题求解

**Mixtral MoE**：
- **规模**：8×7B（总计 47B，激活 13B）、8×22B（总计 141B，激活 39B）
- **用途**：稀疏混合专家
- **适用场景**：高容量、低计算开销

### Falcon 家族

**Falcon**：
- **规模**：7B, 40B, 180B
- **用途**：TII 开源模型
- **适用场景**：多语言应用

**Falcon 3**：
- **规模**：1B, 3B, 7B, 10B
- **用途**：新一代 Falcon
- **适用场景**：高效多语言模型

### Phi 家族（Microsoft）

**Phi 1.5 & 2**：
- **规模**：1.3B, 2.7B
- **用途**：性能强劲的小型语言模型
- **适用场景**：边缘部署、低资源环境

**Phi 3 & 3.5**：
- **规模**：3.8B
- **用途**：改进型小模型
- **适用场景**：移动端、浏览器端应用

**Phi 4**：
- **规模**：14B
- **用途**：中型高性能模型
- **适用场景**：规模与能力的平衡

**Phi 4 Mini Instruct**：
- **规模**：3.8B
- **用途**：指令微调变体
- **适用场景**：聊天、任务完成

### Gemma 家族（Google）

**Gemma**：
- **规模**：2B, 7B
- **用途**：Google 开源模型
- **适用场景**：研究、教育

**Gemma 2**：
- **规模**：2B, 9B, 27B
- **用途**：第二代改进
- **适用场景**：增强性能

**Gemma 3**：
- **规模**：1B, 4B, 12B, 27B
- **用途**：最新 Gemma 代
- **适用场景**：最先进开源模型

**CodeGemma**：
- **规模**：7B
- **用途**：代码专用 Gemma
- **适用场景**：代码生成、分析

### Qwen 家族（阿里巴巴）

**Qwen2.5**：
- **规模**：0.5B, 1.5B, 3B, 7B, 14B, 32B, 72B
- **用途**：通用多语言模型
- **适用场景**：中英文应用

**Qwen2.5 Coder**：
- **规模**：0.5B, 1.5B, 3B, 7B, 14B, 32B
- **用途**：代码专用变体
- **适用场景**：多语言编程

**Qwen2.5 Math**：
- **规模**：1.5B, 7B, 72B
- **用途**：数学推理
- **适用场景**：数学问题、STEM 教育

**QwQ & QwQ-Preview**：
- **规模**：32B
- **用途**：问答专项
- **适用场景**：推理任务

### Pythia 家族（EleutherAI）

**Pythia**：
- **规模**：14M, 31M, 70M, 160M, 410M, 1B, 1.4B, 2.8B, 6.9B, 12B
- **用途**：研究、可解释性
- **适用场景**：科学研究、消融实验

### StableLM 家族（Stability AI）

**StableLM**：
- **规模**：3B, 7B
- **用途**：Stability AI 开源模型
- **适用场景**：研究、商业用途

**StableLM Zephyr**：
- **规模**：3B
- **用途**：指令微调变体
- **适用场景**：聊天应用

**StableCode**：
- **规模**：3B
- **用途**：代码生成
- **适用场景**：编程任务

**FreeWilly2（Stable Beluga 2）**：
- **规模**：70B
- **用途**：Stability AI 大型模型
- **适用场景**：高能力任务

### 其他模型

**Danube2**：
- **规模**：1.8B
- **用途**：高效小模型
- **适用场景**：资源受限环境

**Dolly**：
- **规模**：3B, 7B, 12B
- **用途**：Databricks 指令遵循模型
- **适用场景**：企业应用

**LongChat**：
- **规模**：7B, 13B
- **用途**：扩展上下文窗口
- **适用场景**：长文档理解

**Nous-Hermes**：
- **规模**：7B, 13B, 70B
- **用途**：指令遵循微调
- **适用场景**：任务完成、推理

**OLMo**：
- **规模**：1B, 7B
- **用途**：Allen AI 全开源模型
- **适用场景**：研究透明度

**RedPajama-INCITE**：
- **规模**：3B, 7B
- **用途**：开源复现项目
- **适用场景**：研究、教育

**Salamandra**：
- **规模**：2B, 7B
- **用途**：多语言欧洲模型
- **适用场景**：欧洲语言支持

**SmolLM2**：
- **规模**：135M, 360M, 1.7B
- **用途**：超小型模型
- **适用场景**：边缘设备、测试

## 下载示例

**下载指定模型**：
```bash
litgpt download meta-llama/Llama-3.2-1B
litgpt download microsoft/phi-2
litgpt download google/gemma-2-9b
```

**使用 HuggingFace token 下载**（用于受限模型）：
```bash
export HF_TOKEN=hf_...
litgpt download meta-llama/Llama-3.1-405B
```

## 模型选择指南

### 按用途

**通用聊天/指令遵循**：
- 小型：Phi-2 (2.7B), TinyLlama (1.1B)
- 中型：Llama-3.2-8B, Mistral-7B
- 大型：Llama-3.1-70B, Mixtral-8x22B

**代码生成**：
- 小型：Qwen2.5-Coder-3B
- 中型：CodeLlama-13B, CodeGemma-7B
- 大型：CodeLlama-70B, Qwen2.5-Coder-32B

**数学/推理**：
- 小型：Qwen2.5-Math-1.5B
- 中型：Mathstral-7B, Qwen2.5-Math-7B
- 大型：QwQ-32B, Qwen2.5-Math-72B

**多语言**：
- 小型：SmolLM2-1.7B
- 中型：Qwen2.5-7B, Falcon-7B
- 大型：Qwen2.5-72B

**研究/教育**：
- Pythia 家族（14M-12B，用于消融实验）
- OLMo（完全开源）
- TinyLlama（快速迭代）

### 按硬件

**消费级 GPU（8-16GB 显存）**：
- Phi-2 (2.7B)
- TinyLlama (1.1B)
- Gemma-2B
- SmolLM2 家族

**单卡 A100（40-80GB）**：
- Llama-3.2-8B
- Mistral-7B
- CodeLlama-13B
- Gemma-9B

**多 GPU（总计 200GB+）**：
- Llama-3.1-70B (TP=4)
- Mixtral-8x22B (TP=2)
- Falcon-40B

**大型集群**：
- Llama-3.1-405B (FSDP)
- Falcon-180B

## 模型能力

### 上下文长度

| 模型 | 上下文窗口 |
|------|-----------|
| Llama 3.1 | 128K |
| Llama 3.2/3.3 | 128K |
| Mistral-123B | 128K |
| Mixtral | 32K |
| Gemma 2 | 8K |
| Phi-3 | 128K |
| Qwen2.5 | 32K |

### 训练数据

- **Llama 3**：15T tokens（多语言）
- **Mistral**：网页数据、代码
- **Qwen**：多语言（侧重中英文）
- **Pythia**：The Pile（受控训练）

## 参考资料

- LitGPT GitHub：https://github.com/Lightning-AI/litgpt
- 模型配置：`litgpt/config.py`
- 下载教程：`tutorials/download_model_weights.md`
