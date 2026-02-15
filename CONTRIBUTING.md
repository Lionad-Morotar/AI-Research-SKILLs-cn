# 贡献 Claude AI Research Skills

感谢你对本项目的贡献兴趣！本指南将帮助你向库中添加新的 skill。

---

## 我们正在构建什么

**愿景**：为 Claude Code 构建最全面的开源 AI 研究 skill 库。

**目标**：70 个覆盖 AI 研究全生命周期的综合 skill——从模型架构到生产部署。

**当前进度**：7/70 个 skill (10%)

**理念**：质量 > 数量。我们删除了 9 个低质量 skill 以保持高标准。

---

## 如何贡献

### 贡献方式

1. **添加新 skill** - 最有价值的贡献
2. **改进现有 skill** - 更新文档、添加示例、修复错误
3. **报告问题** - 过时信息、损坏链接、缺失内容
4. **分享反馈** - 你需要什么 skill？还缺少什么？

---

## 添加新 Skill

### 第一步：选择 Skill
### 第二步：Fork 并克隆

```bash
# 首先在 GitHub 上 Fork 仓库
git clone https://github.com/YOUR_USERNAME/AI-research-SKILLs.git
cd claude-ai-research-skills

# 创建功能分支
git checkout -b add-vllm-skill
```

### 第三步：使用 Skill Seeker MCP

**选项 A：文档抓取**
```bash
# 创建配置文件
python3 cli/doc_scraper.py --interactive
# 或复制并修改现有配置
cp configs/react.json configs/vllm.json

# 抓取并构建
python3 cli/doc_scraper.py --config configs/vllm.json
```

**选项 B：GitHub 抓取**
```bash
# 从 GitHub 仓库抓取
export GITHUB_TOKEN=$(gh auth token)
python3 cli/github_scraper.py --repo vllm-project/vllm --name vllm --description "High-performance LLM inference with PagedAttention"
```

**选项 C：统一抓取**（推荐用于综合 skill）
```bash
# 结合文档 + GitHub + PDF
python3 cli/unified_scraper.py --config configs/vllm_unified.json
```

### 第四步：移动到正确目录

```bash
# 确定分类（见下方目录结构）
mv output/vllm/ 12-inference-serving/vllm/

# 移动元数据
mv output/vllm_data/ .metadata/vllm_data/
```

### 第五步：质量验证

**基于 [Anthropic 官方最佳实践](anthropic_official_docs/best_practices.md)**

**核心要求**（否则 skill 将被拒绝）：
- YAML frontmatter 包含 `name`（动名词形式，如 "serving-llms"）和 `description`（第三人称，包含做什么以及何时使用）
- SKILL.md 正文：**200-300 行**（最多不超过 500 行）
- 渐进式披露：SKILL.md 作为概述，详细信息放在单独的参考文件中
- 复杂任务需提供可复制粘贴检查清单的工作流
- 何时使用 vs 替代方案指导
- 常见问题及解决方案部分
- 简洁内容：假设 Claude 是聪明的，不要过度解释基础内容
- 代码示例需有语言标识（```python, ```bash 等）

**黄金标准**（以此为目标）：
- SKILL.md：200-300 行聚焦、可操作的指导
- 2-3 个带有分步检查清单的完整工作流
- 针对高级主题的参考文件（从 SKILL.md 往下一层）
- 质量关键操作需有反馈循环（验证 → 修复 → 重复）
- 全文术语一致
- 具体示例（有用的输入/输出对）
- 清晰、简洁的故障排除指南

**不接受**：
- SKILL.md 超过 500 行（应拆分到参考文件）
- 过度解释 Claude 已知的基础内容
- 第一人称描述（"我可以帮助你..."）
- 模糊的 skill 名称（"helper"、"utils"、"tools"）
- 嵌套引用（SKILL.md → ref1.md → ref2.md）
- 只链接到 README/CHANGELOG 的通用模板
- 复杂任务缺少带检查清单的工作流
- 时效性信息（应使用"旧模式"部分代替）

**快速质量检查**：
```bash
# 检查 SKILL.md 是否有真实代码示例
cat 12-inference-serving/vllm/SKILL.md

# 检查参考文件是否存在
ls -lh 12-inference-serving/vllm/references/

# 验证文档总大小（应为 300KB+）
du -sh 12-inference-serving/vllm/references/
```

### YAML Frontmatter 格式标准

所有 SKILL.md 文件**必须**包含格式正确的 YAML frontmatter，包含以下字段：

```yaml
---
name: skill-name-here
description: Clear description of when to use this skill
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Tag One, Tag Two, Tag Three]
dependencies: [package1>=1.0.0, package2>=2.0.0]
---
```

**字段要求：**

| 字段 | 必需 | 格式 | 备注 |
|-------|----------|--------|-------|
| `name` | 是 | kebab-case | 无引号，小写加连字符 |
| `description` | 是 | 纯文本 | 无引号，简洁说明 |
| `version` | 是 | 语义版本 | 格式：`MAJOR.MINOR.PATCH` |
| `author` | 是 | 纯文本 | 使用 "Orchestra Research" |
| `license` | 是 | 许可证标识符 | 通常为 `MIT` |
| `tags` | 是 | 数组 | 首字母大写，无引号 |
| `dependencies` | 可选 | 数组 | 包含版本约束 |

**标签指南：**
- 所有标签使用**标题大小写**（每个单词首字母大写）
- 缩略词保持**大写**（如 `GRPO`、`TRL`、`RLHF`、`DPO`）
- 使用描述性、可搜索的术语
- 包含 5-10 个相关标签
- 标签不加引号

**标签示例：**
```yaml
tags: [Reinforcement Learning, GRPO, TRL, Post-Training, RLHF, Reward Modeling]
```

**依赖指南：**
- 只包含使用该 skill 所需的**直接依赖**
- 使用 `>=` 包含**最低版本约束**
- 包名不加引号
- 核心包在前，可选包在后

**依赖示例：**
```yaml
dependencies: [transformers>=4.47.0, trl>=0.14.0, datasets>=3.2.0, peft>=0.14.0, torch]
```

**完整示例：**
```yaml
---
name: grpo-rl-training
description: Expert guidance for GRPO/RL fine-tuning with TRL for reasoning and task-specific model training
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Reinforcement Learning, GRPO, TRL, Post-Training, RLHF, Reward Modeling, Reasoning, DPO, PPO, Structured Output]
dependencies: [transformers>=4.47.0, trl>=0.14.0, datasets>=3.2.0, peft>=0.14.0, torch]
---
```

**验证清单：**
- [ ] YAML frontmatter 位于 SKILL.md 最开头
- [ ] 所有必需字段已包含
- [ ] 字段值无引号（数组除外）
- [ ] 标签使用标题大小写（单词首字母大写）
- [ ] 依赖包含适当的版本约束
- [ ] YAML 有效（使用以下命令测试：`python -c "import yaml; yaml.safe_load(open('SKILL.md').read().split('---')[1])"`）

### 第六步：更新市场

将你的 skill 添加到 `.claude-plugin/marketplace.json`，使其出现在 Claude Code 插件市场中。

**在 `plugins` 数组中添加新条目：**
```json
{
  "name": "your-skill-name",
  "source": "./XX-category/skill-folder",
  "description": "Description from your SKILL.md frontmatter (what it does AND when to use it)"
}
```

**示例：**
```json
{
  "name": "serving-llms-vllm",
  "source": "./12-inference-serving/vllm",
  "description": "Serves LLMs with high throughput using vLLM's PagedAttention and continuous batching. Use when deploying production LLM APIs or optimizing inference latency/throughput."
}
```

**验证：**
```bash
# 编辑后验证 JSON 有效
python3 -c "import json; json.load(open('.claude-plugin/marketplace.json'))"
```

**重要**：将你的条目放在正确位置（skill 按分类编号排序）。

### 第七步：提交 Pull Request

```bash
# 添加你的更改
git add 12-inference-serving/vllm/
git add .metadata/vllm_data/
git add .claude-plugin/marketplace.json

# 使用描述性消息提交
git commit -m "Add vLLM inference serving skill

- 215 pages of documentation
- 12 GitHub issues with solutions
- API reference and examples
- Performance benchmarks included"

# 推送到你的 fork
git push origin add-vllm-skill
```

然后在 GitHub 上创建 Pull Request，包含：
- **标题**："Add [Skill Name] skill"
- **描述**：
  - skill 涵盖的内容
  - 来源（文档、GitHub 或两者）
  - 文档大小
  - 包含的关键功能/示例

---

## 目录结构

将 skill 放入正确的分类：

```
claude-ai-research-skills/
├── 01-model-architecture/      # 模型架构（GPT、LLaMA 等）
├── 02-tokenization/            # 分词器（HuggingFace、SentencePiece）
├── 03-fine-tuning/             # 微调框架（Axolotl、TRL）
├── 04-peft/                    # 参数高效方法（LoRA、QLoRA）
├── 05-data-processing/         # 数据整理和处理
├── 06-post-training/           # RLHF、DPO、PPO
├── 07-safety-alignment/        # 防护栏、安全、内容审核
├── 08-distributed-training/    # DeepSpeed、FSDP、分布式系统
├── 09-infrastructure/          # PyTorch Lightning、Ray、Composer
├── 10-optimization/            # Flash Attention、bitsandbytes、内核
├── 11-evaluation/              # 基准测试、评估框架
├── 12-inference-serving/       # vLLM、TensorRT-LLM、llama.cpp
├── 13-mlops/                   # Weights & Biases、MLflow、TensorBoard
├── 14-agents/                  # LangChain、LlamaIndex、CrewAI
├── 15-rag/                     # RAG 流水线、向量数据库
├── 16-prompt-engineering/      # DSPy、Instructor、结构化输出
├── 17-observability/           # LangSmith、Phoenix、监控
├── 18-multimodal/              # LLaVA、Whisper、Stable Diffusion
└── 19-emerging-techniques/     # MoE、模型合并、长上下文
```

---

## Skill 结构模板

使用 [SKILL_TEMPLATE.md](docs/SKILL_TEMPLATE.md) 作为起点。每个 skill 应包含：

```
skill-name/
├── SKILL.md                    # 快速参考（50-150 行）
│   ├── 元数据（name、description、version）
│   ├── 何时使用此 skill
│   ├── 快速入门示例
│   ├── 常见模式
│   └── 参考链接
│
├── references/                 # 深度文档（300KB+）
│   ├── README.md              # 来自 GitHub/官方文档
│   ├── api.md                 # API 参考
│   ├── tutorials.md           # 分步指南
│   ├── issues.md              # 真实 GitHub 问题（如适用）
│   ├── releases.md            # 版本历史（如适用）
│   └── file_structure.md      # 代码库导航（如适用）
│
├── scripts/                    # 辅助脚本（可选）
└── assets/                     # 模板和示例（可选）
```

---

## 质量标准

### 代码示例

所有代码示例必须有语言标识：

正确：
````markdown
```python
from transformers import AutoModel
model = AutoModel.from_pretrained("gpt2")
```
````

错误：
````markdown
```
from transformers import AutoModel
model = AutoModel.from_pretrained("gpt2")
```
````

### 文档大小

- **最低**：references/ 中总计 100KB
- **目标**：总计 300KB+
- **黄金标准**：500KB+ 包含问题、发布、示例

### 真实内容

优先包含以下内容的 skill：
- 真实 GitHub 问题和解决方案
- 发布说明和破坏性变更
- 社区讨论
- 性能基准测试
- 故障排除指南

### 链接和引用

始终包含：
- 官方文档链接
- GitHub 仓库链接
- 许可证信息
- 版本/发布信息

---

## 测试

提交前，请验证：

```bash
# 1. SKILL.md 格式良好
cat your-skill/SKILL.md

# 2. 所有参考文件存在
ls -R your-skill/references/

# 3. 文档大小充足（目标 300KB+）
du -sh your-skill/references/

# 4. 代码块有语言标签
grep -A 1 '```' your-skill/SKILL.md | head -20

# 5. 无损坏链接（手动检查）
# 打开 SKILL.md 并验证所有 [links](urls) 可用

# 6. 市场条目已添加且有效
python3 -c "import json; json.load(open('.claude-plugin/marketplace.json'))"
```

---

## 高质量 Skill 示例

**黄金标准**（以此为榜样）：
1. **06-post-training/grpo-rl-training/** (569 行)
   - 完整实现工作流
   - 10+ 代码示例及解释
   - 故障排除指南
   - 常见陷阱和解决方案
   - 性能技巧
   - **这是质量标杆**

**良好示例**：
2. **03-fine-tuning/axolotl/** (151 行)
   - 真实配置示例
   - 何时使用指导
   - 全面但可添加更多工作流

3. **08-distributed-training/deepspeed/** (132 行)
   - ZeRO 优化模式
   - 配置示例
   - 良好基础，需要更多故障排除内容

---

## 不要贡献什么

- 专有/闭源工具
- 已废弃的库（除非具有历史重要性）
- 重复的 skill（请先检查现有 skill）
- 不完整的 skill（SKILL.md <50 行，refs <100KB）
- 没有代码示例的 skill

---

## 认可

所有贡献者将：
- 列入 [CONTRIBUTORS.md](CONTRIBUTORS.md)
- 在发布说明中提及
- 在项目主页展示（上线后）
- 在 SKILL.md 元数据中署名

**顶级贡献者**（5+ skill）将获得特别认可和维护者身份。

---

## 获取帮助

- **问题**：[GitHub Issues](https://github.com/YOUR_USERNAME/claude-ai-research-skills/issues)
- **讨论**：[GitHub Discussions](https://github.com/YOUR_USERNAME/claude-ai-research-skills/discussions)
- **提问**：以 "Question:" 前缀开启讨论

---

## 审核流程

1. **自动检查**（实现后）：
   - 文件结构验证
   - 代码块语言检测
   - 文档大小检查
   - Marketplace.json 验证

2. **人工审核**（由维护者进行）：
   - 内容质量和准确性
   - 代码示例有效性
   - 正确分类
   - 许可证合规

3. **反馈循环**：
   - 48-72 小时内审核
   - 提供建设性反馈
   - 迭代直至批准

4. **合并**：
   - 合并到主分支
   - 添加到发布说明
   - 认可贡献者

---

## 感谢！

你的贡献帮助整个 AI 研究社区。每添加一个 skill 都让 Claude Code 对全球研究人员、工程师和学生更强大。

**让我们一起构建了不起的东西！**
