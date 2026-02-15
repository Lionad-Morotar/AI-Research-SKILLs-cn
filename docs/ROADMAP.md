# 🗺️ 路线图

## 愿景

构建最全面的开源 AI 研究 skill 库，使 AI 智能体能够从假设到部署自主进行实验。

**目标**：6 个月内达到 70 个综合 skill

## 进度概览

| 指标 | 当前 | 目标 |
|--------|---------|--------|
| **Skill 数量** | **70**（高质量、标准化 YAML） | 70 ✅ |
| **平均行数/Skill** | **420 行**（聚焦 + 渐进式展示） | 200-500 行 |
| **文档** | **约 115,000 行**总计（SKILL.md + 参考资料） | 100,000+ 行 |
| **黄金标准 Skill** | **58** 个含全面参考资料 | 50+ |
| **覆盖范围** | 架构、分词、微调、数据处理、训练后、安全、分布式、基础设施、优化、评估、推理、智能体、RAG、多模态、MLOps、可观测性、提示词工程、新兴技术 | 全生命周期 ✅ |

## 开发阶段

### ✅ 阶段 1：模型架构（已完成 - 5 个 skill）
**状态**：核心模型架构已覆盖

**已完成的 Skill**：
- ✅ **Megatron-Core** - NVIDIA 用于训练 2B-462B 参数模型的框架
- ✅ **LitGPT** - Lightning AI 的 20+ 个简洁大语言模型实现
- ✅ **Mamba** - 具有 O(n) 复杂度的状态空间模型
- ✅ **RWKV** - RNN+Transformer 混合架构，无限上下文
- ✅ **NanoGPT** - Karpathy 编写的教育性 GPT，约 300 行代码

### ✅ 阶段 2：分词（已完成 - 2 个 skill）
**状态**：基础分词框架已覆盖

**已完成的 Skill**：
- ✅ **HuggingFace Tokenizers** - 基于 Rust，支持 BPE/WordPiece/Unigram
- ✅ **SentencePiece** - 语言无关的分词方案

### ✅ 阶段 3：微调（已完成 - 4 个 skill）
**状态**：核心微调框架已覆盖

**已完成的 Skill**：
- ✅ **Axolotl** - 基于 YAML 的微调，支持 100+ 模型
- ✅ **LLaMA-Factory** - WebUI 无代码微调
- ✅ **Unsloth** - 2 倍速度的 QLoRA 微调
- ✅ **PEFT** - 参数高效微调，支持 LoRA、QLoRA、DoRA 等 25+ 种方法

### ✅ 阶段 4：数据处理（已完成 - 2 个 skill）
**状态**：分布式数据处理已覆盖

**已完成的 Skill**：
- ✅ **Ray Data** - 分布式 ML 数据处理
- ✅ **NeMo Curator** - GPU 加速的数据管理

### ✅ 阶段 5：训练后处理（已完成 - 4 个 skill）
**状态**：RLHF 和对齐技术已覆盖

**已完成的 Skill**：
- ✅ **TRL Fine-Tuning** - Transformer 强化学习
- ✅ **GRPO-RL-Training** - 群体相对策略优化（黄金标准）
- ✅ **OpenRLHF** - 完整 RLHF 流水线，集成 Ray + vLLM
- ✅ **SimPO** - 简单偏好优化

### ✅ 阶段 6：安全与对齐（已完成 - 4 个 skill）
**状态**：核心安全框架已覆盖

**已完成的 Skill**：
- ✅ **Constitutional AI** - 通过原则驱动的 AI 自我改进
- ✅ **LlamaGuard** - 大语言模型输入/输出的安全分类器
- ✅ **NeMo Guardrails** - 使用 Colang 的可编程护栏
- ✅ **Prompt Guard** - Meta 的 8600 万参数提示词注入和越狱检测器

### ✅ 阶段 7：分布式训练（已完成 - 5 个 skill）
**状态**：主要分布式训练框架已覆盖

**已完成的 Skill**：
- ✅ **DeepSpeed** - 微软的 ZeRO 优化
- ✅ **PyTorch FSDP** - 完全分片数据并行
- ✅ **Accelerate** - HuggingFace 的分布式训练 API
- ✅ **PyTorch Lightning** - 高级训练框架
- ✅ **Ray Train** - 多节点编排

### ✅ 阶段 8：优化（已完成 - 6 个 skill）
**状态**：核心优化技术已覆盖

**已完成的 Skill**：
- ✅ **Flash Attention** - 2-4 倍更快的注意力机制，具有内存效率
- ✅ **bitsandbytes** - 8 位/4 位量化
- ✅ **GPTQ** - 4 位训练后量化
- ✅ **AWQ** - 激活感知权重量化
- ✅ **HQQ** - 无需校准数据的半二次量化
- ✅ **GGUF** - llama.cpp 的量化格式，用于 CPU/Metal 推理

### ✅ 阶段 9：评估（已完成 - 1 个 skill）
**状态**：标准基准测试框架已可用

**已完成的 Skill**：
- ✅ **lm-evaluation-harness** - EleutherAI 的大语言模型基准测试标准

### ✅ 阶段 10：推理与服务（已完成 - 4 个 skill）
**状态**：生产级推理框架已覆盖

**已完成的 Skill**：
- ✅ **vLLM** - 使用 PagedAttention 的高吞吐量大语言模型服务
- ✅ **TensorRT-LLM** - NVIDIA 最快的推理
- ✅ **llama.cpp** - CPU/Apple Silicon 推理
- ✅ **SGLang** - 使用 RadixAttention 的结构化生成

### ✅ 阶段 10.5：基础设施（已完成 - 3 个 skill）
**状态**：云基础设施和编排已覆盖

**已完成的 Skill**：
- ✅ **Modal** - 无服务器 GPU 云，Python 原生 API，按需提供 T4-H200
- ✅ **SkyPilot** - 跨 20+ 供应商的多云编排，支持竞价实例恢复
- ✅ **Lambda Labs** - 预留/按需 GPU 云，提供 H100/A100，持久化文件系统

### ✅ 阶段 11：智能体（已完成 - 4 个 skill）
**状态**：主要智能体框架已覆盖

**已完成的 Skill**：
- ✅ **LangChain** - 最流行的智能体框架，500+ 集成
- ✅ **LlamaIndex** - 大语言模型应用的数据框架，300+ 连接器
- ✅ **CrewAI** - 基于角色的多智能体协作编排
- ✅ **AutoGPT** - 自主 AI 智能体平台，具有可视化工作流构建器

### ✅ 阶段 12：RAG（已完成 - 5 个 skill）
**状态**：核心 RAG 和向量数据库 skill 已覆盖

**已完成的 Skill**：
- ✅ **Chroma** - 开源嵌入数据库
- ✅ **FAISS** - Facebook 的相似度搜索，十亿级规模
- ✅ **Sentence Transformers** - 5000+ 嵌入模型
- ✅ **Pinecone** - 托管向量数据库
- ✅ **Qdrant** - 高性能 Rust 向量搜索，支持混合过滤

### ✅ 阶段 13：多模态（已完成 - 7 个 skill）
**状态**：全面的多模态框架已覆盖

**已完成的 Skill**：
- ✅ **CLIP** - OpenAI 的视觉-语言模型
- ✅ **Whisper** - 鲁棒的语音识别，支持 99 种语言
- ✅ **LLaVA** - 视觉-语言助手，GPT-4V 级别
- ✅ **Stable Diffusion** - 通过 HuggingFace Diffusers 进行文本生成图像
- ✅ **Segment Anything (SAM)** - Meta 的零样本图像分割，支持点/框/掩码
- ✅ **BLIP-2** - 使用 Q-Former 的视觉-语言预训练，图像描述、视觉问答
- ✅ **AudioCraft** - Meta 的 MusicGen/AudioGen，用于文本生成音乐和文本生成音效

### ✅ 阶段 14：高级优化（已完成）
**状态**：高级优化技术已覆盖（合并到阶段 8）

**注意**：HQQ 和 GGUF skill 已完成并合并到阶段 8：优化。

### ✅ 阶段 15：MLOps 与可观测性（已完成 - 5 个 skill）
**状态**：核心 MLOps 和大语言模型可观测性已覆盖

**已完成的 Skill**：
- ✅ **MLflow** - 开源 MLOps 平台，用于实验追踪
- ✅ **TensorBoard** - 可视化和实验追踪
- ✅ **Weights & Biases** - 实验追踪和协作
- ✅ **LangSmith** - 大语言模型可观测性、追踪、评估
- ✅ **Phoenix** - 开源 AI 可观测性，支持 OpenTelemetry 追踪

### ✅ 阶段 16：提示词工程与高级应用（已完成 - 6 个 skill）
**状态**：核心提示词工程和多智能体工具已覆盖

**已完成的 Skill**：
- ✅ **DSPy** - 声明式提示词优化和大语言模型编程
- ✅ **Guidance** - 约束生成和结构化提示
- ✅ **Instructor** - 使用 Pydantic 模型的结构化输出
- ✅ **Outlines** - 使用正则表达式和语法的结构化文本生成
- ✅ **CrewAI** - 多智能体编排（在阶段 11 完成）
- ✅ **AutoGPT** - 自主智能体（在阶段 11 完成）

### ✅ 阶段 17：扩展多模态（已完成）
**状态**：所有扩展多模态 skill 已完成，合并到阶段 13

**注意**：BLIP-2、SAM 和 AudioCraft 已完成并合并到阶段 13：多模态。

### ✅ 阶段 18：新兴技术（已完成 - 6 个 skill）
**状态**：核心新兴技术已覆盖

**已完成的 Skill**：
- ✅ **MoE Training** - 使用 DeepSpeed/HuggingFace 的混合专家训练
- ✅ **Model Merging** - mergekit、SLERP 和模型组合
- ✅ **Long Context** - RoPE 扩展、ALiBi 和上下文扩展
- ✅ **Speculative Decoding** - Medusa、Lookahead 和草稿模型加速推理
- ✅ **Knowledge Distillation** - MiniLLM、逆向 KLD、教师-学生训练
- ✅ **Model Pruning** - Wanda、SparseGPT 和结构化剪枝

## 为路线图做贡献

想要帮助我们实现这些目标？

1. **从路线图中选择一个 skill** - 在 [GitHub Discussions](https://github.com/orchestra-research/AI-research-SKILLs/discussions) 评论认领
2. **遵循[贡献指南](CONTRIBUTING.md)** - 使用我们的模板和质量标准
3. **提交你的 PR** - 我们在 48 小时内审核

## 🎉 路线图完成！

所有 70 个 skill 已完成！该库现在覆盖完整的 AI 研究生命周期：

1. ✅ **阶段 1-10**：核心 ML 基础设施（架构、分词、微调、数据处理、训练后、安全、分布式训练、优化、评估、推理）
2. ✅ **阶段 10.5**：基础设施（Modal、SkyPilot、Lambda Labs）
3. ✅ **阶段 11-12**：应用（智能体、RAG）
4. ✅ **阶段 13**：多模态（CLIP、Whisper、LLaVA、Stable Diffusion、SAM、BLIP-2、AudioCraft）
5. ✅ **阶段 14-16**：高级（优化、MLOps 与可观测性、提示词工程）
6. ✅ **阶段 17-18**：扩展（扩展多模态、新兴技术）

## 未来方向

虽然 70 个 skill 的路线图已完成，但该库将继续演进：
- **更新**：保持现有 skill 与最新版本同步
- **社区贡献**：来自贡献者的额外 skill
- **新兴工具**：随着成熟引入新框架和技术

## 理念

**质量优先于数量**：每个 skill 必须通过全面的指导提供真正的价值，而不仅仅是文档链接。我们的目标是每个 skill 300+ 行专家级内容，包含真实的代码示例、故障排除指南和生产就绪的工作流。
