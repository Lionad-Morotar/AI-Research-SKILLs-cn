# CLAUDE.md

本文件为 Claude Code (claude.ai/code) 在此代码仓库中工作时提供指导。

## 项目概述

**AI 研究工程 Skill 库** - 包含 54 个 AI 研究 skill 的综合开源库，旨在让 AI 智能体能够自主进行 AI 研究实验。每个 skill 提供专家级指导（200-600 行），包含真实代码示例、故障排除指南和生产级工作流。

**使命**：让 AI 智能体能够自主进行 AI 研究，从假设到实验验证，覆盖数据集准备、训练流水线、模型部署和科学假设验证。

## 仓库架构

### 目录结构（19 个类别共 76 个 Skill）

Skill 按编号类别组织，代表 AI 研究生命周期：

- `01-model-architecture/` - 模型架构（5 个 skill：Megatron-Core、LitGPT、Mamba、RWKV、NanoGPT）
- `02-tokenization/` - 分词器（2 个 skill：HuggingFace Tokenizers、SentencePiece）
- `03-fine-tuning/` - 微调框架（4 个 skill：Axolotl、LLaMA-Factory、Unsloth、Torchtune）
- `04-mechanistic-interpretability/` - 可解释性工具（4 个 skill：TransformerLens、SAELens、NNsight、Pyvene）
- `05-data-processing/` - 数据治理（2 个 skill：Ray Data、NeMo Curator）
- `06-post-training/` - RLHF/DPO/GRPO（4 个 skill：TRL、GRPO、OpenRLHF、SimPO）
- `07-safety-alignment/` - 安全与护栏（4 个 skill：Constitutional AI、LlamaGuard、NeMo Guardrails、Prompt Guard）
- `08-distributed-training/` - 分布式系统（5 个 skill：DeepSpeed、FSDP、Accelerate、PyTorch Lightning、Ray Train）
- `09-infrastructure/` - 云计算（3 个 skill：Modal、SkyPilot、Lambda Labs）
- `10-optimization/` - 优化技术（6 个 skill：Flash Attention、bitsandbytes、GPTQ、AWQ、GGUF、Quanto）
- `11-evaluation/` - 基准测试（3 个 skill：lm-evaluation-harness、NeMo Evaluator、Inspect AI）
- `12-inference-serving/` - 推理引擎（4 个 skill：vLLM、TensorRT-LLM、llama.cpp、SGLang）
- `13-mlops/` - 实验跟踪（3 个 skill：Weights & Biases、MLflow、TensorBoard）
- `14-agents/` - 智能体框架（4 个 skill：LangChain、LlamaIndex、Smolagents、Claude Agent SDK）
- `15-rag/` - 检索增强生成（5 个 skill：Chroma、FAISS、Sentence Transformers、Pinecone、Milvus）
- `16-prompt-engineering/` - 结构化输出（4 个 skill：DSPy、Instructor、Guidance、Outlines）
- `17-observability/` - 大语言模型可观测性（2 个 skill：LangSmith、Phoenix）
- `18-multimodal/` - 视觉与语音（7 个 skill：CLIP、Whisper、LLaVA、Qwen2-VL、Pixtral、Florence-2、ColPali）
- `19-emerging-techniques/` - 高级方法（6 个 skill：MoE Training、Model Merging、Long Context、Speculative Decoding、Knowledge Distillation、Model Pruning）

### Skill 文件结构

每个 skill 遵循标准化格式：
```
skill-name/
├── SKILL.md                    # 主要指导（200-600 行，含 YAML 前置信息）
├── references/                 # 深度文档（目标 300KB+）
│   ├── README.md              # 来自官方文档
│   ├── api.md                 # API 参考
│   ├── tutorials.md           # 分步指南
│   ├── issues.md              # 真实 GitHub 问题与解决方案
│   └── releases.md            # 版本历史
├── scripts/                    # 辅助脚本（可选）
├── templates/                  # 代码模板（可选）
└── examples/                   # 示例实现（可选）
```

## Skill 质量标准

### YAML 前置信息要求（关键）

所有 `SKILL.md` 文件必须包含以下 YAML 前置信息字段：

```yaml
---
name: skill-name-here              # kebab-case，不加引号，优先使用动名词形式
description: Third-person description of what AND when to use this skill  # 不加引号，最多 1024 字符
version: 1.0.0                     # 语义化版本
author: Orchestra Research         # 标准作者
license: MIT                       # 标准许可证
tags: [Tag One, Tag Two]          # 标题大小写（GRPO、TRL、RLHF 等首字母缩写用大写）
dependencies: [pkg>=1.0.0]         # 可选，带版本约束
---
```

**关键规则**：
- `name`：使用动名词形式（如 `serving-llms`、`processing-data`、`grpo-rl-training`）
- `description`：第三人称（"Provides guidance for..."），包含功能说明和使用时机
- `tags`：普通词汇使用标题大小写，首字母缩写使用大写（GRPO、TRL、RLHF、DPO、PPO）
- 任何字段值不加引号（数组除外）
- 依赖应包含版本约束：`transformers>=4.47.0`

### 内容质量标准

**核心要求**（基于 Anthropic 官方最佳实践）：
- ✅ SKILL.md 正文：**200-500 行**（500 行以内对性能至关重要）
- ✅ 渐进式披露：SKILL.md 作为概览，详情放在单独的参考文件中
- ✅ 包含可复制粘贴清单的工作流，用于复杂任务
- ✅ "何时使用 vs 替代方案"指导章节
- ✅ 常见问题与解决方案章节
- ✅ 简洁内容：假设 Claude 很聪明，不要过度解释基础知识
- ✅ 带语言标识的代码示例（```python、```bash 等）
- ✅ 参考文件从 SKILL.md 向下一层（不要嵌套引用）

**黄金标准**（以此为目标 - 参见 `06-post-training/grpo-rl-training/`）：
- ✅ 2-3 个完整工作流，带分步清单
- ✅ 高级主题的参考文件（一层深度）
- ✅ 质量关键操作的反馈循环（验证 → 修复 → 重复）
- ✅ 全文术语一致
- ✅ 具体的输入/输出示例
- ✅ 真实 GitHub 问题与解决方案（如有）

**不可接受**：
- ❌ SKILL.md 超过 500 行（应拆分到参考文件）
- ❌ 过度解释 Claude 已知的基础知识
- ❌ 第一人称描述（"I can help you..."）
- ❌ 模糊的 skill 名称（"helper"、"utils"、"tools"）
- ❌ 嵌套引用（SKILL.md → ref1.md → ref2.md）
- ❌ 复杂任务缺少带清单的工作流

## 开发工作流

### 添加新 Skill

1. **从路线图选择 skill**（参见 CONTRIBUTING.md 或 README.md）
2. **创建目录结构**在适当类别中（01-19）
3. **编写 SKILL.md**，遵循上述标准的 YAML 前置信息
4. **添加参考文档**（目标 300KB+，来自官方来源）
5. **验证质量**：
   - 检查 SKILL.md 有 YAML 前置信息
   - 验证 SKILL.md 为 200-500 行
   - 确保代码块有语言标签
   - 确认引用从 SKILL.md 向下一层
   - 检查文档大小：`du -sh skill-name/references/`
6. **测试 skill**，在提交前用真实用例测试

### 改进现有 Skill

更新 skill 时：
1. **保持 YAML 前置信息**格式和字段
2. **保持 SKILL.md 在 500 行以内** - 如需要拆分到参考文件
3. **添加工作流**，复杂操作要有清单
4. **更新版本号**在 YAML 前置信息中
5. **测试更改**，用代表性任务测试

### 质量验证命令

```bash
# 检查 YAML 前置信息是否存在
head -20 skill-name/SKILL.md

# 验证 SKILL.md 行数（目标 200-500 行）
wc -l skill-name/SKILL.md

# 检查文档大小（目标 300KB+）
du -sh skill-name/references/

# 验证代码块有语言标签
grep -A 1 '```' skill-name/SKILL.md | head -20

# 验证 YAML 前置信息语法
python -c "import yaml; yaml.safe_load(open('skill-name/SKILL.md').read().split('---')[1])"
```

## 关键文件

- **README.md** - 项目概述，列出全部 54 个 skill 及描述和统计
- **CONTRIBUTING.md** - 完整贡献指南和质量标准
- **SKILL_TEMPLATE.md** - 新 skill 的复制粘贴模板
- **ROADMAP.md** - 通向 70 个 skill 的开发路线图
- **anthropic_official_docs/** - Anthropic 官方 skill 最佳实践

## Git 工作流

标准 Git 工作流：
```bash
# 创建功能分支
git checkout -b add-skill-name

# 添加并提交更改
git add category/skill-name/
git commit -m "Add [Skill Name] skill

- X lines of documentation
- Y GitHub issues with solutions
- API reference and examples included"

# 推送到 fork 并创建 PR
git push origin add-skill-name
```

## 自动化：Orchestra Skill 市场同步

### 自动同步原理

当 skill 提交到 `main` 分支时，GitHub Actions 自动将它们同步到 Orchestra skill 市场：

1. **GitHub Actions 检测**推送到 `main` 时变更的 skill 文件夹
2. **对于每个变更的 skill**：
   - 从 SKILL.md 前置信息提取元数据（`name`、`author` 等）
   - 创建包含整个 skill 目录的 ZIP 文件（SKILL.md、references/、scripts/ 等）
   - 上传到 Orchestra API 端点
3. **Orchestra 存储**ZIP 到 Supabase Storage 并创建数据库记录
4. **Skill 出现**在市场 `https://orchestra.com/research-skills`

### 工作流文件位置

- **文件**：`.github/workflows/sync-skills.yml`
- **触发器**：推送到 `main` 分支、手动工作流调度
- **同步内容**：仅限提交中变更的 skill 目录

### 作者检测（Orchestra vs 社区）

工作流读取 SKILL.md 前置信息中的 `author:` 字段来确定徽章：

**Orchestra 官方 Skill**：
```yaml
---
author: Orchestra Research  # 包含 "Orchestra"
---
```
- 结果：Source = `orchestra`（官方徽章）
- 存储：`research-skills/orchestra/skill-name.zip`

**社区 Skill**：
```yaml
---
author: Jane Doe  # 不包含 "Orchestra"
---
```
- 结果：Source = `community`（社区徽章）
- 存储：`research-skills/community/skill-name.zip`

### 同步内容

工作流打包 skill 目录的**所有内容**：
- ✅ SKILL.md
- ✅ references/（所有子目录）
- ✅ scripts/（如存在）
- ✅ assets/（如存在）
- ✅ examples/（如存在）
- ✅ templates/（如存在）
- ❌ 隐藏文件（`.gitkeep`、`.DS_Store`）

### 测试同步

**手动触发**：
1. 进入 GitHub Actions 标签页
2. 选择 "Sync Skills to Orchestra" 工作流
3. 点击 "Run workflow"

**通过提交测试**：
```bash
# 对任意 skill 做小改动
echo "\n<!-- Updated $(date) -->" >> 01-model-architecture/litgpt/SKILL.md

# 提交并推送到 main
git add .
git commit -m "test: trigger auto-sync"
git push origin main
```

**验证同步成功**：
1. 检查 GitHub Actions 标签页的工作流运行状态
2. 检查 Orchestra 市场的已更新 skill
3. 检查 Supabase Storage 的 ZIP 文件

### 重要说明

- **需要 GitHub Secrets**：`ORCHESTRA_API_URL`、`ORCHESTRA_SYNC_API_KEY`（已配置）
- **仅同步变更的 skill**：工作流检测提交中哪些 skill 目录发生了变化
- **需要 SKILL.md**：没有 SKILL.md 的 skill 会被跳过并警告
- **详见设置文档**：`dev_data/GITHUB_SKILLS_SYNC_SETUP.md`

## npm 包发布

### 工作原理

当 `packages/ai-research-skills/package.json` 中的版本在 `main` 分支上变更时，`publish-npm.yml` 工作流自动发布到 npm。

- **认证**：使用 OIDC 可信发布（无需 npm token）。在 npmjs.com 的包 Trusted Publishers 设置中配置。
- **来源证明**：`--provenance` 标志使用 Sigstore 签名包以保障供应链安全。
- **工作流**：`.github/workflows/publish-npm.yml`

### 版本升级

**始终使用 `npm version`**（不要手动编辑）以保持 `package-lock.json` 同步：

```bash
cd packages/ai-research-skills
npm version patch   # 1.3.6 → 1.3.7
npm version minor   # 1.3.7 → 1.4.0
npm version major   # 1.4.0 → 2.0.0
```

如需手动提交，使用 `--no-git-tag-version`。

### 常见问题

- **`npm ci` 在 CI 中失败**：`package-lock.json` 不同步。在本地运行 `npm install` 并提交 lockfile。
- **OIDC 认证失败**：npmjs.com 上的可信发布者配置必须与仓库完全匹配（区分大小写：`Orchestra-Research/AI-Research-SKILLs`，工作流：`publish-npm.yml`）。
- **`NODE_AUTH_TOKEN` 阻止 OIDC**：带 `registry-url` 的 `actions/setup-node` 会自动设置此 token。工作流在发布前取消设置以让 OIDC 接管。
- **版本未变更跳过**：工作流比较 `HEAD` vs `HEAD~1`。如果只有 lockfile 变了（`package.json` 版本没变），则跳过发布。升级版本以触发。

## 重要约定

### 命名约定

- **Skill 名称**：使用 kebab-case 的动名词形式（动词 + -ing）：`processing-pdfs`、`serving-llms`、`grpo-rl-training`
- **标签**：普通词汇用标题大小写，首字母缩写用大写（GRPO、TRL、RLHF、DPO、PPO、FSDP、MoE）
- **描述**：第三人称，包含功能和使用时机

### 代码示例

代码块始终使用语言标识：
```python
# 好 - 有语言标签
from transformers import AutoModel
```

不要：
```
# 差 - 没有语言标签
from transformers import AutoModel
```

### 渐进式披露模式

SKILL.md 应直接链接到参考文件（一层深度）：

```markdown
## 高级功能

**API 参考**：参见 [references/api.md](references/api.md)
**故障排除**：参见 [references/issues.md](references/issues.md)
```

## 理念

**质量优于数量**：本库通过以下方式保持高标准：
- 要求 200-500 行的 SKILL.md 文件（专注、可操作的指导）
- 包含 300KB+ 的官方来源文档
- 提供真实 GitHub 问题与解决方案
- 遵循 Anthropic 官方 skill 最佳实践
- 在收录前用真实用例测试 skill

每个 skill 代表专家级知识，经过提炼优化为适合 AI 智能体消费的格式。
