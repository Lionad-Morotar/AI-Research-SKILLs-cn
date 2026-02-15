# AI Research Skills - 示例展示

> **精选示例仓库集合，展示 skill 的实际应用**

每个示例都是独立的仓库，演示如何使用本库中的特定 skill 来完成真实的 AI 研究任务。示例包含完整的代码、结果、分析和文档。

---

## 可用示例

### 1. NeMo Evaluator: GPQA Diamond 基准测试

**仓库：** [zechenzhangAGI/Nemo-Eval-Skill-Demo](https://github.com/zechenzhangAGI/Nemo-Eval-Skill-Demo)

**使用的 Skill：** [NeMo Evaluator](../11-evaluation/nemo-evaluator/)

**功能说明：**
在 GPQA Diamond 基准测试上比较 Llama 模型（8B、70B、405B）——包含 198 道研究生级别的科学问题。演示使用 NVIDIA NeMo Evaluator 进行端到端评估工作流。

**关键结果：**
| 模型 | 准确率 | 备注 |
|-------|----------|-------|
| Llama-3.1-8B-Instruct | 27.3% | 20.7% 提取失败 |
| Llama-3.3-70B-Instruct | 48.0% | 干净提取 |
| Llama-3.1-405B-Instruct | 53.0% | 最佳性能 |

**你将学到：**
- 使用 NVIDIA Build API 设置 NeMo Evaluator
- 为不同模型编写评估配置
- 分析跨模型规模的基准测试结果
- 创建可视化（准确率图表、韦恩图、失败分类）

**仓库内容：**
```
├── configs/           # 每个模型的 YAML 配置
├── results/           # 原始评估输出
├── analysis/          # 分析脚本和可视化
│   ├── model_accuracy.png
│   ├── failure_taxonomy_plot.png
│   └── venn_diagrams.png
└── README.md          # 完整文档
```

---

### 2. 使用 AI 智能体复现 "LoRA Without Regret"

**仓库：** 发表在 [Orchestra Research Blog](https://www.orchestra-research.com/perspectives/LLM-with-Orchestra)

**使用的 Skill：** [GRPO RL Training](../06-post-training/grpo-rl-training/), [TRL Fine-Tuning](../06-post-training/trl-fine-tuning/)

**功能说明：**
**完全通过提示 AI 智能体**复现 Thinking Machines Lab 的 "LoRA Without Regret" 论文发现。智能体自主完成：
- 编写 SFT 和 GRPO 强化学习的训练代码
- 配置 H100 GPU 并通宵运行实验
- 执行 LoRA 秩消融研究（秩 1 到 256）
- 生成可发表级别的分析和可视化

**为什么令人印象深刻：**
研究员只需描述想要复现的论文，AI 智能体就能处理一切——从理解方法论到执行多日 GPU 实验再到分析结果。无需手动编码。

**你将学到：**
- 如何提示 AI 智能体进行自主研究复现
- 端到端 SFT 和 GRPO 训练流程
- LoRA 与全量微调的实验设计
- 自动化分析和报告

**资源：**
- [博客文章](https://www.orchestra-research.com/perspectives/LLM-with-Orchestra) - 完整演示
- [视频演示](https://www.youtube.com/watch?v=X0DoLYfXl5I) - 观看智能体实际操作

---

### 3. 逐层量化实验

**仓库：** [AmberLJC/llama-quantization-experiment](https://github.com/AmberLJC/llama-quantization-experiment)

**使用的 Skill：** [llama.cpp](../12-inference-serving/llama-cpp/), [GGUF](../10-optimization/gguf/)

**功能说明：**
研究量化大语言模型的最佳层精度分配。证明早期层使用 Q8 可实现 1.9 倍压缩，困惑度损失仅为 1.3%——表明在量化方面并非所有层都是平等的。

**你将学到：**
- 大语言模型的逐层量化策略
- 测量每层不同精度级别对困惑度的影响
- 使用 llama.cpp 和 GGUF 进行量化实验
- 识别哪些层对精度降低最敏感

---

### 4. 跨语言对齐分析

**仓库：** [AmberLJC/faiss-demo](https://github.com/AmberLJC/faiss-demo)

**使用的 Skill：** [FAISS](../15-rag/faiss/)

**功能说明：**
使用 FAISS 相似度搜索量化多语言嵌入在 8 种语言间对齐语义概念的程度。揭示跨语言表示的结构以及对齐失效的地方。

**你将学到：**
- 为多语言嵌入构建和查询 FAISS 索引
- 测量跨语言语义对齐质量
- 分析跨语言的嵌入空间结构
- 使用相似度搜索评估多语言模型

---

## 即将推出

### 5. ML 论文写作：从仓库到发表

**使用的 Skill：** [ML Paper Writing](../20-ml-paper-writing/)

**功能说明：**
将包含实验结果的研究仓库转换为可在顶级 ML 会议（NeurIPS、ICML、ICLR）发表的论文。

**计划内容：**
- 包含代码和结果的源研究仓库
- 生成的论文草稿（LaTeX）
- 引用验证工作流
- 前后对比

*状态：开发中*

---

## 示例组织方式

每个示例仓库遵循一致的结构：

```
demo-name/
├── README.md              # 概述、结果摘要、如何运行
├── configs/               # 配置文件
├── results/               # 原始输出和数据
├── analysis/              # 脚本和可视化
├── .env.example           # 必需的环境变量
└── requirements.txt       # Python 依赖（如适用）
```

**设计原则：**
- **自包含**：克隆即可运行，无需外部依赖（API 密钥除外）
- **可复现**：清晰的说明以复制结果
- **教育性**：解释"为什么"而不仅仅是"怎么做"
- **真实结果**：实际输出，非模拟数据

---

## 贡献示例

想展示某个 skill？我们欢迎示例贡献！

**要求：**
1. 使用本库中的一个或多个 skill
2. 产生有意义、可复现的结果
3. 包含清晰的文档
4. 具有可视化输出（图表、表格、报告）

**贡献方式：**
1. 创建你的示例仓库
2. 遵循上述结构
3. 提交 issue 或 PR 将其添加到本索引

---

## 快速链接

- [主 Skill 库](../README.md)
- [全部 83 个 Skill](../README.md#available-ai-research-engineering-skills)
- [贡献指南](../CONTRIBUTING.md)
