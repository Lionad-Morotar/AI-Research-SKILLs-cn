# AI 研究工程 `Skills` 库

> **最全面的开源 AI 研究工程 skills 库，专为 AI 智能体设计**

<p align="center">
  <img src="docs/assets/promo.gif" alt="AI Research Skills Demo" width="700">
</p>

<p align="center">
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <a href="https://www.npmjs.com/package/@orchestra-research/ai-research-skills"><img src="https://img.shields.io/npm/v/@orchestra-research/ai-research-skills.svg" alt="npm version"></a>
  <a href="https://www.orchestra-research.com/perspectives/ai-research-skills"><img src="https://img.shields.io/badge/Blog-Read%20More-orange.svg" alt="Blog Post"></a>
  <a href="https://join.slack.com/t/orchestrarese-efu1990/shared_invite/zt-3iu6gr8io-zJvpkZTPToEviQ9KFZvNSg"><img src="https://img.shields.io/badge/Slack-Join%20Community-4A154B.svg?logo=slack" alt="Slack"></a>
  <a href="https://x.com/orch_research"><img src="https://img.shields.io/badge/Twitter-Follow-1DA1F2.svg?logo=x" alt="Twitter"></a>
  <a href="https://www.linkedin.com/company/orchestra-research/"><img src="https://img.shields.io/badge/LinkedIn-Follow-0A66C2.svg?logo=linkedin" alt="LinkedIn"></a>
</p>

<div align="center">

### **2026 年驱动 AI 研究的 83 个 Skills**

</div>

<details>
<summary><b>查看全部 20 个分类</b></summary>

<div align="center">

| | | |
|:---:|:---:|:---:|
| **模型架构** (5) | **微调** (4) | **后训练** (8) |
| **分布式训练** (6) | **优化** (6) | **推理** (4) |
| **分词** (2) | **数据处理** (2) | **评估** (3) |
| **安全与对齐** (4) | **智能体** (4) | **RAG** (5) |
| **多模态** (7) | **提示词工程** (4) | **MLOps** (3) |
| **可观测性** (2) | **基础设施** (3) | **机制可解释性** (4) |
| **新兴技术** (6) | **ML 论文写作** (1) | |

</div>

</details>

---

## 目录

- [我们的使命](#我们的使命)
- [迈向 AI 研究智能体之路](#迈向-ai-研究智能体之路)
- [可用的 AI 研究工程 Skills](#可用的-ai-研究工程-skills)
- [演示](#演示)
- [Skill 结构](#skill-结构)
- [路线图](#路线图)
- [仓库结构](#仓库结构)
- [使用场景](#使用场景)
- [贡献](#贡献)
- [社区](#社区)


## 我们的使命

我们提供**工程能力**层，**让你的编码智能体能够编写和执行 AI 研究实验**，包括准备数据集、执行训练流程、部署模型以及构建你的 AI 智能体。
<p align="center">
  <img src="docs/skills.png" alt="AI Research Agent System" width="50%">
  <br>
  <em>AI 研究智能体的系统架构图</em>
</p>

## 迈向 AI 研究智能体之路

现代 AI 研究需要掌握数十种专业工具和框架。
AI 研究人员花在调试基础设施上的时间比测试假设还多——这减缓了科学发现的步伐。
我们提供全面的专业级研究工程 skills 库，使 AI 智能体能够自主实现和执行 AI 研究实验的各个阶段——从数据准备和模型训练到评估和部署。
  - 专业能力 - 每个 skill 提供特定框架的深度、生产就绪的知识（Megatron-LM、vLLM、TRL 等）
  - 端到端覆盖 - 83 个 skills 覆盖完整的 AI 研究生命周期，从模型架构到部署
  - 研究级质量 - 文档来源于官方仓库、真实 GitHub issue 和经过实战检验的生产工作流

## 可用的 AI 研究工程 Skills

**质量优先**：每个 skill 提供全面、专家级的指导，包含真实代码示例、故障排除指南和生产就绪的工作流。

### 📦 快速安装（推荐）

一条命令即可将 skills 安装到**任何编码智能体**（Claude Code、OpenCode、Cursor、Codex、Gemini CLI、Qwen Code）：

```bash
npx @orchestra-research/ai-research-skills
```

这将启动一个交互式安装器：
- **自动检测**你已安装的编码智能体
- **安装** skills 到 `~/.orchestra/skills/` 并为每个智能体创建符号链接
- **提供**全套安装、快速入门包、按分类或单个 skill 选择
- **更新**已安装的 skills 到最新版本
- **卸载**全部或选定的 skills

<details>
<summary><b>CLI 命令</b></summary>

```bash
# 交互式安装器（推荐）
npx @orchestra-research/ai-research-skills

# 直接命令
npx @orchestra-research/ai-research-skills list      # 查看已安装的 skills
npx @orchestra-research/ai-research-skills update    # 更新已安装的 skills
```

</details>

<details>
<summary><b>Claude Code Marketplace（备选方案）</b></summary>

使用 **Claude Code CLI** 直接安装 skill 分类：

```bash
# 添加 marketplace
/plugin marketplace add orchestra-research/AI-research-SKILLs

# 按分类安装（20 个分类可用）
/plugin install fine-tuning@ai-research-skills        # Axolotl, LLaMA-Factory, PEFT, Unsloth
/plugin install post-training@ai-research-skills      # TRL, GRPO, OpenRLHF, SimPO, verl, slime, miles, torchforge
/plugin install inference-serving@ai-research-skills  # vLLM, TensorRT-LLM, llama.cpp, SGLang
/plugin install distributed-training@ai-research-skills
/plugin install optimization@ai-research-skills
```

</details>

### 全部 20 个分类（83 个 Skills）

| 分类 | Skills 数量 | 包含内容 |
|------|-------------|----------|
| 模型架构 | 5 | LitGPT, Mamba, NanoGPT, RWKV, TorchTitan |
| 分词 | 2 | HuggingFace Tokenizers, SentencePiece |
| 微调 | 4 | Axolotl, LLaMA-Factory, PEFT, Unsloth |
| 机制可解释性 | 4 | TransformerLens, SAELens, pyvene, nnsight |
| 数据处理 | 2 | NeMo Curator, Ray Data |
| 后训练 | 8 | TRL, GRPO, OpenRLHF, SimPO, verl, slime, miles, torchforge |
| 安全 | 4 | Constitutional AI, LlamaGuard, NeMo Guardrails, Prompt Guard |
| 分布式 | 6 | DeepSpeed, FSDP, Accelerate, Megatron-Core, Lightning, Ray Train |
| 基础设施 | 3 | Modal, Lambda Labs, SkyPilot |
| 优化 | 6 | Flash Attention, bitsandbytes, GPTQ, AWQ, HQQ, GGUF |
| 评估 | 3 | lm-eval-harness, BigCode, NeMo Evaluator |
| 推理 | 4 | vLLM, TensorRT-LLM, llama.cpp, SGLang |
| MLOps | 3 | W&B, MLflow, TensorBoard |
| 智能体 | 4 | LangChain, LlamaIndex, CrewAI, AutoGPT |
| RAG | 5 | Chroma, FAISS, Pinecone, Qdrant, Sentence Transformers |
| 提示词工程 | 4 | DSPy, Instructor, Guidance, Outlines |
| 可观测性 | 2 | LangSmith, Phoenix |
| 多模态 | 7 | CLIP, Whisper, LLaVA, BLIP-2, SAM, Stable Diffusion, AudioCraft |
| 新兴技术 | 6 | MoE, 模型合并, 长上下文, 投机解码, 蒸馏, 剪枝 |
| ML 论文写作 | 1 | ML 论文写作（LaTeX 模板、引用验证） |

### 🏗️ 模型架构（5 个 skills）
- **[LitGPT](01-model-architecture/litgpt/)** - Lightning AI 的 20+ 种简洁大语言模型实现，附带生产训练配方（462 行 + 4 个参考文件）
- **[Mamba](01-model-architecture/mamba/)** - 状态空间模型，O(n) 复杂度，比 Transformer 快 5 倍（253 行 + 3 个参考文件）
- **[RWKV](01-model-architecture/rwkv/)** - RNN+Transformer 混合架构，无限上下文，Linux 基金会项目（253 行 + 3 个参考文件）
- **[NanoGPT](01-model-architecture/nanogpt/)** - Karpathy 的教学用 GPT，约 300 行代码（283 行 + 3 个参考文件）
- **[TorchTitan](01-model-architecture/torchtitan/)** - PyTorch 原生分布式训练，支持 Llama 3.1 的 4D 并行

### 🔤 分词（2 个 skills）
- **[HuggingFace Tokenizers](02-tokenization/huggingface-tokenizers/)** - 基于 Rust，<20秒/GB，支持 BPE/WordPiece/Unigram 算法（486 行 + 4 个参考文件）
- **[SentencePiece](02-tokenization/sentencepiece/)** - 语言无关，50k 句/秒，被 T5/ALBERT 使用（228 行 + 2 个参考文件）

### 🎯 微调（4 个 skills）
- **[Axolotl](03-fine-tuning/axolotl/)** - 基于 YAML 的微调，支持 100+ 模型（156 行 + 4 个参考文件）
- **[LLaMA-Factory](03-fine-tuning/llama-factory/)** - WebUI 无代码微调（78 行 + 5 个参考文件）
- **[Unsloth](03-fine-tuning/unsloth/)** - 2 倍速 QLoRA 微调（75 行 + 4 个参考文件）
- **[PEFT](03-fine-tuning/peft/)** - 参数高效微调，支持 LoRA、QLoRA、DoRA 等 25+ 种方法（431 行 + 2 个参考文件）

### 🔬 机制可解释性（4 个 skills）
- **[TransformerLens](04-mechanistic-interpretability/transformer-lens/)** - Neel Nanda 的机制可解释性库，支持 HookPoints、激活缓存（346 行 + 3 个参考文件）
- **[SAELens](04-mechanistic-interpretability/saelens/)** - 稀疏自编码器训练和分析，用于特征发现（386 行 + 3 个参考文件）
- **[pyvene](04-mechanistic-interpretability/pyvene/)** - 斯坦福的因果干预库，支持声明式配置（473 行 + 3 个参考文件）
- **[nnsight](04-mechanistic-interpretability/nnsight/)** - 通过 NDIF 进行远程可解释性研究，可在 70B+ 模型上运行实验（436 行 + 3 个参考文件）

### 📊 数据处理（2 个 skills）
- **[Ray Data](05-data-processing/ray-data/)** - 分布式 ML 数据处理，流式执行，GPU 支持（318 行 + 2 个参考文件）
- **[NeMo Curator](05-data-processing/nemo-curator/)** - GPU 加速数据治理，去重速度提升 16 倍（375 行 + 2 个参考文件）

### 🎓 后训练（8 个 skills）
- **[TRL Fine-Tuning](06-post-training/trl-fine-tuning/)** - Transformer 强化学习（447 行 + 4 个参考文件）
- **[GRPO-RL-Training](06-post-training/grpo-rl-training/)** (TRL) - 使用 TRL 的分组相对策略优化（569 行，**黄金标准**）
- **[OpenRLHF](06-post-training/openrlhf/)** - 完整 RLHF 流程，支持 Ray + vLLM（241 行 + 4 个参考文件）
- **[SimPO](06-post-training/simpo/)** - 简单偏好优化，无需参考模型（211 行 + 3 个参考文件）
- **[verl](06-post-training/verl/)** - 字节跳动的 HybridFlow RL 框架，支持 FSDP/Megatron + vLLM/SGLang 后端（389 行 + 2 个参考文件）
- **[slime](06-post-training/slime/)** - THUDM 的 Megatron+SGLang 框架，驱动 GLM-4.x 模型（464 行 + 2 个参考文件）
- **[miles](06-post-training/miles/)** - slime 的企业分支，支持 FP8、INT4、MoE 训练的投机 RL（315 行 + 2 个参考文件）
- **[torchforge](06-post-training/torchforge/)** - Meta 的 PyTorch 原生 RL，支持 Monarch+TorchTitan+vLLM（380 行 + 2 个参考文件）

### 🛡️ 安全与对齐（4 个 skills）
- **[Constitutional AI](07-safety-alignment/constitutional-ai/)** - 通过原则驱动的 AI 自我改进（282 行）
- **[LlamaGuard](07-safety-alignment/llamaguard/)** - 大语言模型输入/输出的安全分类器（329 行）
- **[NeMo Guardrails](07-safety-alignment/nemo-guardrails/)** - 使用 Colang 的可编程护栏（289 行）
- **[Prompt Guard](07-safety-alignment/prompt-guard/)** - Meta 的 86M 参数提示词注入和越狱检测器，99%+ TPR，<2ms GPU（313 行）

### ⚡ 分布式训练（6 个 skills）
- **[Megatron-Core](08-distributed-training/megatron-core/)** - NVIDIA 的框架，用于训练 2B-462B 参数模型，在 H100 上达到 47% MFU（359 行 + 4 个参考文件）
- **[DeepSpeed](08-distributed-training/deepspeed/)** - 微软的 ZeRO 优化（137 行 + 9 个参考文件）
- **[PyTorch FSDP2](08-distributed-training/pytorch-fsdp2/)** - 全分片数据并行 v2，支持 `fully_shard` 和 DTensor（231 行 + 12 个参考文件）
- **[Accelerate](08-distributed-training/accelerate/)** - HuggingFace 的 4 行分布式训练 API（324 行 + 3 个参考文件）
- **[PyTorch Lightning](08-distributed-training/pytorch-lightning/)** - 高级训练框架，使用 Trainer 类（339 行 + 3 个参考文件）
- **[Ray Train](08-distributed-training/ray-train/)** - 多节点编排和超参数调优（399 行 + 1 个参考文件）

### 🚀 优化（6 个 skills）
- **[Flash Attention](10-optimization/flash-attention/)** - 2-4 倍速注意力，内存效率高（359 行 + 2 个参考文件）
- **[bitsandbytes](10-optimization/bitsandbytes/)** - 8 位/4 位量化，减少 50-75% 内存（403 行 + 3 个参考文件）
- **[GPTQ](10-optimization/gptq/)** - 4 位训练后量化，4 倍内存减少，<2% 精度损失（443 行 + 3 个参考文件）
- **[AWQ](10-optimization/awq/)** - 激活感知权重量化，4 位且精度损失最小（310 行 + 2 个参考文件）
- **[HQQ](10-optimization/hqq/)** - 半二次量化，无需校准数据，多后端支持（370 行 + 2 个参考文件）
- **[GGUF](10-optimization/gguf/)** - llama.cpp 量化格式，K-quant 方法，CPU/Metal 推理（380 行 + 2 个参考文件）

### 📊 评估（3 个 skills）
- **[lm-evaluation-harness](11-evaluation/lm-evaluation-harness/)** - EleutherAI 的大语言模型基准测试标准，涵盖 60+ 任务（482 行 + 4 个参考文件）
- **[BigCode Evaluation Harness](11-evaluation/bigcode-evaluation-harness/)** - 代码模型基准测试，支持 HumanEval、MBPP、MultiPL-E、pass@k 指标（406 行 + 3 个参考文件）
- **[NeMo Evaluator](11-evaluation/nemo-evaluator/)** - NVIDIA 的企业平台，支持 18+ 套测试框架的 100+ 基准，多后端执行（454 行 + 4 个参考文件）

### ☁️ 基础设施（3 个 skills）
- **[Modal](09-infrastructure/modal/)** - 无服务器 GPU 云，Python 原生 API，按需 T4-H200（342 行 + 2 个参考文件）
- **[SkyPilot](09-infrastructure/skypilot/)** - 跨 20+ 云服务商的多云编排，支持 spot 实例恢复（390 行 + 2 个参考文件）
- **[Lambda Labs](09-infrastructure/lambda-labs/)** - 预留/按需 GPU 云，支持 H100/A100，持久文件系统（390 行 + 2 个参考文件）

### 🔥 推理与服务（4 个 skills）
- **[vLLM](12-inference-serving/vllm/)** - 高吞吐量大语言模型服务，支持 PagedAttention（356 行 + 4 个参考文件，**生产就绪**）
- **[TensorRT-LLM](12-inference-serving/tensorrt-llm/)** - NVIDIA 最快推理，24k tok/s，FP8/INT4 量化（180 行 + 3 个参考文件）
- **[llama.cpp](12-inference-serving/llama-cpp/)** - CPU/Apple Silicon 推理，GGUF 量化（251 行 + 3 个参考文件）
- **[SGLang](12-inference-serving/sglang/)** - 结构化生成，支持 RadixAttention，智能体场景快 5-10 倍（435 行 + 3 个参考文件）

### 🤖 智能体（4 个 skills）
- **[LangChain](14-agents/langchain/)** - 最流行的智能体框架，500+ 集成，ReAct 模式（658 行 + 3 个参考文件，**生产就绪**）
- **[LlamaIndex](14-agents/llamaindex/)** - 大语言模型应用的数据框架，300+ 连接器，专注 RAG（535 行 + 3 个参考文件）
- **[CrewAI](14-agents/crewai/)** - 多智能体编排，角色协作，自主工作流（498 行 + 3 个参考文件）
- **[AutoGPT](14-agents/autogpt/)** - 自主 AI 智能体平台，可视化工作流构建器，持续执行（400 行 + 2 个参考文件）

### 🔍 RAG（5 个 skills）
- **[Chroma](15-rag/chroma/)** - 开源向量数据库，本地/云端，24k stars（385 行 + 1 个参考文件）
- **[FAISS](15-rag/faiss/)** - Facebook 的相似度搜索，十亿级规模，GPU 加速（295 行）
- **[Sentence Transformers](15-rag/sentence-transformers/)** - 5000+ 嵌入模型，多语言，15k stars（370 行）
- **[Pinecone](15-rag/pinecone/)** - 托管向量数据库，自动扩缩容，<100ms 延迟（410 行）
- **[Qdrant](15-rag/qdrant/)** - 高性能向量搜索，Rust 驱动，支持过滤的混合搜索（493 行 + 2 个参考文件）

### 🎨 多模态（7 个 skills）
- **[CLIP](18-multimodal/clip/)** - OpenAI 的视觉-语言模型，零样本分类，25k stars（320 行）
- **[Whisper](18-multimodal/whisper/)** - 鲁棒语音识别，99 种语言，73k stars（395 行）
- **[LLaVA](18-multimodal/llava/)** - 视觉-语言助手，图像对话，GPT-4V 级别（360 行）
- **[Stable Diffusion](18-multimodal/stable-diffusion/)** - 通过 HuggingFace Diffusers 的文本生成图像，SDXL、ControlNet（380 行 + 2 个参考文件）
- **[Segment Anything](18-multimodal/segment-anything/)** - Meta 的 SAM，支持点/框的零样本图像分割（500 行 + 2 个参考文件）
- **[BLIP-2](18-multimodal/blip-2/)** - 使用 Q-Former 的视觉-语言预训练，图像描述、VQA（500 行 + 2 个参考文件）
- **[AudioCraft](18-multimodal/audiocraft/)** - Meta 的 MusicGen/AudioGen，文本生成音乐和声音（470 行 + 2 个参考文件）

### 🎯 提示词工程（4 个 skills）
- **[DSPy](16-prompt-engineering/dspy/)** - 声明式提示词编程，带优化器，Stanford NLP，22k stars（438 行 + 3 个参考文件）
- **[Instructor](16-prompt-engineering/instructor/)** - 使用 Pydantic 验证的结构化大语言模型输出，15k stars（726 行 + 3 个参考文件）
- **[Guidance](16-prompt-engineering/guidance/)** - 使用正则/语法的约束生成，Microsoft Research，18k stars（485 行 + 3 个参考文件）
- **[Outlines](16-prompt-engineering/outlines/)** - 使用 FSM 的结构化文本，零开销，8k stars（601 行 + 3 个参考文件）

### 📊 MLOps（3 个 skills）
- **[Weights & Biases](13-mlops/weights-and-biases/)** - 实验追踪、超参搜索、artifacts、模型注册（427 行 + 3 个参考文件）
- **[MLflow](13-mlops/mlflow/)** - 模型注册、追踪、部署、自动日志（514 行 + 3 个参考文件）
- **[TensorBoard](13-mlops/tensorboard/)** - 可视化、性能分析、嵌入、标量/图像（538 行 + 3 个参考文件）

### 👁️ 可观测性（2 个 skills）
- **[LangSmith](17-observability/langsmith/)** - 大语言模型可观测性、追踪、评估、AI 应用监控（422 行 + 2 个参考文件）
- **[Phoenix](17-observability/phoenix/)** - 开源 AI 可观测性，支持 OpenTelemetry 追踪和大语言模型评估（380 行 + 2 个参考文件）

### 🔬 新兴技术（6 个 skills）
- **[MoE Training](19-emerging-techniques/moe-training/)** - 使用 DeepSpeed 的混合专家训练，Mixtral 8x7B，5 倍成本降低（515 行 + 3 个参考文件）
- **[Model Merging](19-emerging-techniques/model-merging/)** - 使用 TIES、DARE、SLERP 通过 mergekit 合并模型（528 行 + 3 个参考文件）
- **[Long Context](19-emerging-techniques/long-context/)** - 使用 RoPE、YaRN、ALiBi 扩展上下文窗口，32k-128k tokens（624 行 + 3 个参考文件）
- **[Speculative Decoding](19-emerging-techniques/speculative-decoding/)** - 使用 Medusa、Lookahead 实现 1.5-3.6 倍推理加速（379 行）
- **[Knowledge Distillation](19-emerging-techniques/knowledge-distillation/)** - 使用 MiniLLM、温度缩放将模型从 70B 压缩到 7B（424 行）
- **[Model Pruning](19-emerging-techniques/model-pruning/)** - 使用 Wanda、SparseGPT 实现 50% 稀疏度，<1% 精度损失（417 行）

### 📝 ML 论文写作（1 个 skill）
- **[ML Paper Writing](20-ml-paper-writing/)** - 为 NeurIPS、ICML、ICLR、ACL、AAAI、COLM 撰写可发表的论文，包含 LaTeX 模板、引用验证和写作最佳实践（532 行 + 5 个参考文件）

## 演示

本仓库中的全部 83 个 skills 会自动同步到 [Orchestra Research](https://www.orchestra-research.com/research-skills)，你可以一键添加到项目中并与 AI 研究智能体一起使用。

**查看 skills 实战演示 → [demos/](demos/README.md)**

我们维护了一份精选的演示仓库集合，展示如何在真实 AI 研究任务中使用 skills：

| 演示 | 使用的 Skills | 功能 |
|------|---------------|------|
| **[NeMo Eval: GPQA Benchmark](https://github.com/zechenzhangAGI/Nemo-Eval-Skill-Demo)** | NeMo Evaluator | 在研究生级别科学问题上比较 Llama 8B/70B/405B |
| **[LoRA Without Regret 复现](https://www.orchestra-research.com/perspectives/LLM-with-Orchestra)** | GRPO, TRL | 通过提示词复现 SFT + GRPO RL 实验 |
| **ML 论文写作** *(即将推出)* | ML Paper Writing | 将研究仓库转化为可发表的论文 |
| **[层级量化实验](https://github.com/AmberLJC/llama-quantization-experiment)** | llama.cpp, GGUF | 研究最佳层级精度分配——早期层使用 Q8 可实现 1.9 倍压缩，困惑度损失 1.3% |
| **[跨语言对齐分析](https://github.com/AmberLJC/faiss-demo)** | FAISS | 使用 FAISS 相似度搜索量化多语言嵌入在 8 种语言中对齐语义概念的效果 |

**精选演示**：通过简单地提示 AI 智能体来复现 Thinking Machines Lab 的 "LoRA Without Regret" 论文。智能体自主编写 SFT 和 GRPO 强化学习的训练代码、配置 H100 GPU、通宵运行 LoRA rank 消融实验，并生成可发表的分析。无需手动编码——只需描述你想要复现的内容。（[博客](https://www.orchestra-research.com/perspectives/LLM-with-Orchestra) | [视频](https://www.youtube.com/watch?v=X0DoLYfXl5I)）

## Skill 结构

每个 skill 遵循经过实战检验的格式，以实现最大实用性：

```
skill-name/
├── SKILL.md                    # 快速参考（50-150 行）
│   ├── 元数据（名称、描述、版本）
│   ├── 何时使用此 skill
│   ├── 快速模式与示例
│   └── 参考链接
│
├── references/                 # 深度文档（300KB+）
│   ├── README.md              # 来自 GitHub/官方文档
│   ├── api.md                 # API 参考
│   ├── tutorials.md           # 分步指南
│   ├── issues.md              # 真实 GitHub issue 与解决方案
│   ├── releases.md            # 版本历史与重大变更
│   └── file_structure.md      # 代码库导航
│
├── scripts/                    # 辅助脚本（可选）
└── assets/                     # 模板与示例（可选）
```

<details>
<summary><b>质量标准</b></summary>

- 300KB+ 来自官方来源的文档
- 真实 GitHub issue 与解决方案（如可用）
- 带语言检测的代码示例
- 版本历史与重大变更
- 官方文档链接

</details>

## 路线图

我们正在构建覆盖完整 AI 研究生命周期的 80 个全面 skills。查看我们的[详细路线图](docs/ROADMAP.md)了解完整开发计划。

[查看完整路线图 →](docs/ROADMAP.md)

<details>
<summary><b>查看详细统计</b></summary>

| 指标 | 当前 | 目标 |
|------|------|------|
| **Skills** | **83**（高质量、标准化 YAML） | 80 ✅ |
| **平均行数/Skill** | **420 行**（聚焦 + 渐进式披露） | 200-600 行 |
| **文档** | **总计约 130,000 行**（SKILL.md + references） | 100,000+ 行 |
| **黄金标准 Skills** | **65** 个含全面参考 | 50+ |
| **贡献者** | 1 | 100+ |
| **覆盖范围** | 架构、分词、微调、机制可解释性、数据处理、后训练、安全、分布式、优化、评估、基础设施、推理、智能体、RAG、多模态、提示词工程、MLOps、可观测性 | 完整生命周期 ✅ |

**近期进展**：npm 包 `@orchestra-research/ai-research-skills` 支持一键安装到所有编码智能体

**理念**：质量 > 数量。遵循 [Anthropic 官方最佳实践](anthropic_official_docs/best_practices.md) - 每个 skill 提供 200-500 行聚焦、可操作的指导，采用渐进式披露。

</details>



## 仓库结构

```
claude-ai-research-skills/
├── README.md                    ← 你在这里
├── CONTRIBUTING.md              ← 贡献指南
├── demos/                       ← 精选演示画廊（链接到演示仓库）
├── docs/
├── 01-model-architecture/       (5 skills ✓ - LitGPT, Mamba, RWKV, NanoGPT, TorchTitan)
├── 02-tokenization/             (2 skills ✓ - HuggingFace Tokenizers, SentencePiece)
├── 03-fine-tuning/              (4 skills ✓ - Axolotl, LLaMA-Factory, Unsloth, PEFT)
├── 04-mechanistic-interpretability/ (4 skills ✓ - TransformerLens, SAELens, pyvene, nnsight)
├── 05-data-processing/          (2 skills ✓ - Ray Data, NeMo Curator)
├── 06-post-training/            (8 skills ✓ - TRL, GRPO, OpenRLHF, SimPO, verl, slime, miles, torchforge)
├── 07-safety-alignment/         (4 skills ✓ - Constitutional AI, LlamaGuard, NeMo Guardrails, Prompt Guard)
├── 08-distributed-training/     (6 skills ✓ - Megatron-Core, DeepSpeed, FSDP, Accelerate, Lightning, Ray Train)
├── 09-infrastructure/           (3 skills ✓ - Modal, SkyPilot, Lambda Labs)
├── 10-optimization/             (6 skills ✓ - Flash Attention, bitsandbytes, GPTQ, AWQ, HQQ, GGUF)
├── 11-evaluation/               (3 skills ✓ - lm-evaluation-harness, BigCode, NeMo Evaluator)
├── 12-inference-serving/        (4 skills ✓ - vLLM, TensorRT-LLM, llama.cpp, SGLang)
├── 13-mlops/                    (3 skills ✓ - Weights & Biases, MLflow, TensorBoard)
├── 14-agents/                   (4 skills ✓ - LangChain, LlamaIndex, CrewAI, AutoGPT)
├── 15-rag/                      (5 skills ✓ - Chroma, FAISS, Sentence Transformers, Pinecone, Qdrant)
├── 16-prompt-engineering/       (4 skills ✓ - DSPy, Instructor, Guidance, Outlines)
├── 17-observability/            (2 skills ✓ - LangSmith, Phoenix)
├── 18-multimodal/               (7 skills ✓ - CLIP, Whisper, LLaVA, Stable Diffusion, SAM, BLIP-2, AudioCraft)
├── 19-emerging-techniques/      (6 skills ✓ - MoE, Model Merging, Long Context, Speculative Decoding, Distillation, Pruning)
├── 20-ml-paper-writing/         (1 skill ✓ - ML Paper Writing with LaTeX templates)
└── packages/ai-research-skills/ (npm 包，支持一键安装)
```

## 使用场景

### 研究人员
"我需要用自定义数据微调 Llama 3"
→ **03-fine-tuning/axolotl/** - YAML 配置，100+ 模型支持

### ML 工程师
"如何优化推理延迟？"
→ **12-inference-serving/vllm/** - PagedAttention、批处理

### 学生
"我想学习 transformer 的工作原理"
→ **01-model-architecture/litgpt/** - 简洁实现

### 团队
"我们需要将训练扩展到 100 个 GPU"
→ **08-distributed-training/deepspeed/** - ZeRO 阶段、3D 并行

## 许可证

MIT 许可证 - 详见 [LICENSE](LICENSE)。

**注意**：单个 skills 可能引用具有不同许可证的库。使用前请检查每个项目的许可证。

## 致谢

构建工具：
- **[Claude Code](https://www.claude.com/product/claude-code)** - AI 结对编程
- **[Skill Seeker](https://github.com/yusufkaraaslan/Skill_Seekers)** - 自动化文档抓取
- **开源 AI 社区** - 提供优秀的工具和文档

特别感谢：
- EleutherAI、HuggingFace、NVIDIA、Lightning AI、Meta AI、Anthropic
- 所有维护优秀文档的研究人员


## 贡献

我们欢迎 AI 研究社区的贡献！详见 [CONTRIBUTING.md](CONTRIBUTING.md) 了解：

- 添加新 skills
- 改进现有 skills
- 质量标准和最佳实践
- 提交流程

所有贡献者将在我们的[贡献者名人堂](CONTRIBUTORS.md)中展示 🌟


## 最近更新

<details open>
<summary><b>2026 年 2 月 - v0.15.0 🛡️ Prompt Guard 与 83 个 Skills</b></summary>

- 🛡️ **新 SKILL**: Prompt Guard - Meta 的 86M 参数提示词注入和越狱检测器
- ⚡ 99%+ TPR，<1% FPR，<2ms GPU 延迟，多语言（8 种语言）
- 🔒 3 种工作流：用户输入过滤、第三方数据过滤、批量 RAG 处理
- 📊 **总计 83 个 skills**，涵盖 20 个分类

</details>

<details>
<summary><b>2026 年 1 月 - v0.14.0 📦 npm 包与 82 个 Skills</b></summary>

- 📦 **新增**: `npx @orchestra-research/ai-research-skills` - 所有编码智能体的一键安装
- 🤖 **支持的智能体**: Claude Code、OpenCode、Cursor、Codex、Gemini CLI、Qwen Code
- ✨ 交互式安装器，支持分类/单个 skill 选择
- 🔄 更新已安装的 skills，选择性卸载
- 📊 **总计 82 个 skills**（5 个新的后训练 skills：verl、slime、miles、torchforge + TorchTitan）
- 🏗️ Megatron-Core 移至分布式训练分类

</details>

<details>
<summary><b>2026 年 1 月 - v0.13.0 📝 ML 论文写作与演示画廊</b></summary>

- 📝 **新分类**: ML 论文写作（第 20 个分类，第 77 个 skill）
- 🎯 为 NeurIPS、ICML、ICLR、ACL、AAAI、COLM 撰写可发表的论文
- 📚 来自顶级研究者的写作理念（Neel Nanda、Farquhar、Gopen & Swan、Lipton、Perez）
- 🔬 引用验证工作流 - 永不产生虚假引用
- 📄 6 个主要会议的 LaTeX 模板
- 🎪 **新增**: 精选演示画廊（`demos/`）展示 skills 实战
- 🔗 演示仓库：NeMo Evaluator 基准测试、LoRA Without Regret 复现
- 📖 936 行全面 SKILL.md，含 4 种工作流

</details>

<details>
<summary><b>2026 年 1 月 - v0.12.0 📊 NeMo Evaluator SDK</b></summary>

- 📊 **新 SKILL**: NeMo Evaluator SDK 用于企业级大语言模型基准测试
- 🔧 NVIDIA 的评估平台，支持来自 18+ 套测试框架的 100+ 基准（MMLU、HumanEval、GSM8K、安全、VLM）
- ⚡ 多后端执行：本地 Docker、Slurm HPC、Lepton 云
- 📦 容器优先架构，确保可复现的评估
- 📝 454 行 SKILL.md + 4 个全面参考文件（约 48KB 文档）

</details>

<details>
<summary><b>2025 年 12 月 - v0.11.0 🔬 机制可解释性</b></summary>

- 🔬 **新分类**: 机制可解释性（4 个 skills）
- 🔍 TransformerLens skill: Neel Nanda 的机制可解释性库，支持 HookPoints、激活缓存、电路分析
- 🧠 SAELens skill: 稀疏自编码器训练和分析，用于特征发现、单义性研究
- ⚡ pyvene skill: 斯坦福的因果干预库，支持声明式配置、DAS、激活补丁
- 🌐 nnsight skill: 通过 NDIF 进行远程可解释性研究，无需本地 GPU 即可在 70B+ 模型上运行实验
- 📝 16 个文件共约 6,500 行新文档
- **总计 76 个 skills**（填补缺失的 04 分类位置）

</details>

<details>
<summary><b>2025 年 11 月 25 日 - v0.10.0 🎉 70 个 Skills 完成！</b></summary>

- 🎉 **路线图完成**: 达到 70-skill 里程碑！
- 🚀 新增 4 个 skills: Lambda Labs、Segment Anything (SAM)、BLIP-2、AudioCraft
- ☁️ Lambda Labs skill: 预留/按需 GPU 云，支持 H100/A100、持久文件系统、一键集群
- 🖼️ SAM skill: Meta 的 Segment Anything，支持点/框/掩码的零样本图像分割
- 👁️ BLIP-2 skill: 使用 Q-Former 的视觉-语言预训练、图像描述、VQA
- 🎵 AudioCraft skill: Meta 的 MusicGen/AudioGen，文本生成音乐和声音
- 📝 12 个文件共约 10,000 行新文档
- **总计 70 个 skills**（路线图 100% 完成！）

</details>

<details>
<summary><b>2025 年 11 月 25 日 - v0.9.0</b></summary>

- 🚀 新增 2 个基础设施 skills: Modal、SkyPilot
- ☁️ Modal skill: 无服务器 GPU 云，Python 原生 API，按需 T4-H200，自动扩缩容
- 🌐 SkyPilot skill: 跨 20+ 云服务商的多云编排，支持 spot 实例恢复
- ✨ 新基础设施分类（2 个 skills - 无服务器 GPU 和多云编排）
- 📝 6 个文件共约 2,500 行新文档
- **总计 66 个 skills**（距离 70-skill 目标 94%）

</details>

<details>
<summary><b>2025 年 11 月 25 日 - v0.8.0</b></summary>

- 🚀 新增 5 个高优先级 skills: HQQ、GGUF、Phoenix、AutoGPT、Stable Diffusion
- ⚡ HQQ skill: 无需校准数据的半二次量化，多后端支持
- 📦 GGUF skill: llama.cpp 量化格式，K-quant 方法，CPU/Metal 推理
- 👁️ Phoenix skill: 开源 AI 可观测性，支持 OpenTelemetry 追踪和大语言模型评估
- 🤖 AutoGPT skill: 自主 AI 智能体平台，可视化工作流构建器
- 🎨 Stable Diffusion skill: 通过 Diffusers 的文本生成图像，SDXL、ControlNet、LoRA
- 📝 15 个文件共约 9,000 行新文档
- **总计 64 个 skills**（距离 70-skill 目标 91%）

</details>

<details>
<summary><b>2025 年 11 月 25 日 - v0.7.0</b></summary>

- 🚀 新增 5 个高优先级 skills: PEFT、CrewAI、Qdrant、AWQ、LangSmith
- ✅ 新可观测性分类，LangSmith 用于大语言模型追踪和评估
- 🎯 PEFT skill: 参数高效微调，支持 LoRA、QLoRA、DoRA 等 25+ 种方法
- 🤖 CrewAI skill: 多智能体编排，角色协作
- 🔍 Qdrant skill: 高性能 Rust 向量搜索，混合过滤
- ⚡ AWQ skill: 激活感知 4 位量化，精度损失最小
- 📝 15 个文件共约 8,000 行新文档
- **总计 59 个 skills**（距离 70-skill 目标 84%）

</details>

<details>
<summary><b>2025 年 11 月 15 日 - v0.6.0</b></summary>

- 📊 新增 3 个全面的 MLOps skills: Weights & Biases、MLflow、TensorBoard
- ✅ 新 MLOps 分类（3 个 skills - 实验追踪、模型注册、可视化）
- 📝 13 个文件共约 10,000 行新文档
- 🔧 全面覆盖：实验追踪、超参搜索、模型注册、性能分析、嵌入可视化
- **总计 54 个 skills**（距离 70-skill 目标 77%）

</details>

<details>
<summary><b>2025 年 11 月 12 日 - v0.5.0</b></summary>

- 🎯 新增 4 个全面的提示词工程 skills: DSPy、Instructor、Guidance、Outlines
- ✅ 新提示词工程分类（4 个 skills - DSPy、Instructor、Guidance、Outlines）
- 📝 16 个文件共约 10,000 行新文档
- 🔧 全面覆盖：声明式编程、结构化输出、约束生成、基于 FSM 的生成
- **总计 47 个 skills**（距离 70-skill 目标 67%）

</details>

<details>
<summary><b>2025 年 11 月 9 日 - v0.4.0</b></summary>

- 🤖 新增 11 个全面 skills: LangChain、LlamaIndex、Chroma、FAISS、Sentence Transformers、Pinecone、CLIP、Whisper、LLaVA
- ✅ 新智能体分类（2 个 skills - LangChain、LlamaIndex）
- 🔍 新 RAG 分类（4 个 skills - Chroma、FAISS、Sentence Transformers、Pinecone）
- 🎨 新多模态分类（3 个 skills - CLIP、Whisper、LLaVA）
- 📝 约 15,000 行新文档
- **总计 43 个 skills**（距离 70-skill 目标 61%）

</details>

<details>
<summary><b>2025 年 11 月 8 日 - v0.3.0</b></summary>

- 🚀 新增 8 个全面 skills: TensorRT-LLM、llama.cpp、SGLang、GPTQ、HuggingFace Tokenizers、SentencePiece、Ray Data、NeMo Curator
- ⚡ 完成推理与服务分类（4/4 skills）
- 🔤 新分词分类（2 个 skills）
- 📊 新数据处理分类（2 个 skills）
- 📝 30 个文件共 9,617 行新文档
- **总计 32 个 skills**（距离 70-skill 目标 45%）

</details>

<details>
<summary><b>2025 年 11 月 6 日 - v0.2.0</b></summary>

- 从 GitHub 添加 10 个 skills（Megatron-Core、Lightning、Ray Train 等）
- 改进 skill 结构，增加全面参考
- 创建 70 个 skills 的战略路线图
- 添加贡献指南

</details>

<details>
<summary><b>2025 年 11 月 3 日 - v0.1.0</b></summary>

- 🎉 初始版本，包含 5 个微调 skills

</details>

## 社区

加入我们的社区，获取最新动态、提问并与其他 AI 研究人员交流：

- **[Slack 社区](https://join.slack.com/t/orchestrarese-efu1990/shared_invite/zt-3iu6gr8io-zJvpkZTPToEviQ9KFZvNSg)** - 与团队和其他用户聊天
- **[Twitter/X](https://x.com/orch_research)** - 关注获取更新和公告
- **[LinkedIn](https://www.linkedin.com/company/orchestra-research/)** - 专业连接

## Star 历史

<a href="https://star-history.com/#orchestra-research/AI-research-SKILLs&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=orchestra-research/AI-research-SKILLs&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=orchestra-research/AI-research-SKILLs&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=orchestra-research/AI-research-SKILLs&type=Date" />
 </picture>
</a>
