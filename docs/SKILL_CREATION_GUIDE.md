# Skill 创建指南

**基于**: [Anthropic 官方最佳实践](anthropic_official_docs/best_practices.md)
**最后更新**: 2025年11月6日

---

## 核心原则（来自 Anthropic）

### 1. 简洁至上

**上下文窗口是公共资源。** 你的 skill 与系统提示词、对话历史和其他 skill 共享它。

**默认假设：Claude 已经很聪明**

只添加 Claude 尚未掌握的上下文。审视每一条信息：
- "Claude 真的需要这个解释吗？"
- "我可以假设 Claude 已经知道这个吗？"
- "这段内容值得它的 token 成本吗？"

**好**（50 tokens）:
```markdown
## 提取 PDF 文本

使用 pdfplumber 进行文本提取：

```python
import pdfplumber
with pdfplumber.open("file.pdf") as pdf:
    text = pdf.pages[0].extract_text()
```
```

**差**（150 tokens）:
```markdown
## 提取 PDF 文本

PDF（便携式文档格式）文件是一种常见的文件格式，包含
文本、图像和其他内容。要从 PDF 中提取文本，你需要
使用一个库。有很多可用于 PDF 处理的库，但我们
推荐 pdfplumber，因为它易于使用且能很好地处理大多数情况。
首先，你需要使用 pip 安装它。然后你可以使用下面的代码...
```

### 2. 渐进式披露

**SKILL.md 作为概述**，根据需要引导 Claude 查看详细资料。

- 保持 SKILL.md 正文**在 500 行以下**以获得最佳性能
- 实践中以**200-300 行**为目标
- 将内容拆分到单独的参考文件中
- 保持参考文件在 SKILL.md 的**一层深度**（不要嵌套引用）

**结构**:
```
skill-name/
├── SKILL.md              # 主要概述（200-300 行）
├── server-deployment.md  # 特定主题（按需加载）
├── offline-inference.md  # 另一个主题（按需加载）
├── optimization.md       # 高级主题（按需加载）
└── scripts/
    ├── validate.py       # 实用脚本（被执行，而非加载）
    └── helper.py         # 另一个脚本
```

### 3. 使用带检查清单的工作流

对于多步骤任务，提供可复制粘贴的检查清单：

```markdown
## 部署工作流

复制此检查清单并跟踪进度：

```
任务进度：
- [ ] 步骤 1：配置服务器设置
- [ ] 步骤 2：验证配置
- [ ] 步骤 3：部署到生产环境
- [ ] 步骤 4：验证部署
```

**步骤 1：配置服务器设置**

使用生产环境值编辑 `config.yaml`。

**步骤 2：验证配置**

运行验证器并修复错误：
```bash
python validate.py config.yaml
# 如果有错误：修复 → 再次验证 → 继续
```

**步骤 3：部署到生产环境**

[具体的部署命令]

**步骤 4：验证部署**

[验证步骤]
```

### 4. 质量反馈循环

**常见模式**：运行验证器 → 修复错误 → 重复

```markdown
## 文档编辑流程

1. 编辑 `document.xml`
2. **立即验证**：`python validate.py document.xml`
3. 如果验证失败：
   - 仔细查看错误信息
   - 修复问题
   - 再次运行验证
4. **仅在验证通过后继续**
5. 导出最终文档
```

---

## YAML 前言要求

所有 SKILL.md 文件**必须**包含格式正确的 YAML 前言，包含以下字段：

```yaml
---
name: skill-name-here
description: 第三人称描述此 skill 的功能及何时使用它。包含关键术语和触发词。最多 1024 个字符。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Tag One, Tag Two, Tag Three]
dependencies: [package1>=1.0.0, package2>=2.0.0]
---
```

### 字段要求

| 字段 | 必需 | 格式 | 备注 |
|-------|----------|--------|-------|
| `name` | ✅ 是 | kebab-case | 无引号，小写加连字符 |
| `description` | ✅ 是 | 纯文本 | 无引号，简洁说明 |
| `version` | ✅ 是 | 语义版本 | 格式：`MAJOR.MINOR.PATCH` |
| `author` | ✅ 是 | 纯文本 | 使用 "Orchestra Research" |
| `license` | ✅ 是 | 许可证标识符 | 通常为 `MIT` |
| `tags` | ✅ 是 | 数组 | 首字母大写的单词，无引号 |
| `dependencies` | ⚠️ 可选 | 数组 | 包含版本约束 |

**name** 字段：
- 最多 64 个字符
- 仅限小写字母、数字、连字符
- 无 XML 标签
- 无保留词："anthropic"、"claude"
- **推荐**：使用动名词形式（如 `serving-llms`、`processing-pdfs`、`analyzing-data`）

**description** 字段：
- 最多 1024 个字符
- 非空
- 无 XML 标签
- 文本周围无引号
- **必须是第三人称**："处理文件..."而不是"我可以帮你..."
- 包含**做什么**以及**何时使用**
- 包含用于发现的关键术语

**tags** 字段：
- 所有标签使用**标题大写**（每个单词首字母大写）
- 缩写词保持**大写**（如 `GRPO`、`TRL`、`RLHF`、`DPO`、`MLOps`、`RAG`）
- 使用描述性、可搜索的术语
- 包含 5-10 个相关标签
- 标签周围无引号

**dependencies** 字段：
- 仅包含使用该 skill 所需的**直接依赖**
- 使用 `>=` 包含**最低版本约束**
- 包名周围无引号
- 先列出核心包，后列出可选包

**示例**：

✅ **好**:
```yaml
---
name: serving-llms
description: 使用 vLLM 的 PagedAttention 和连续批处理技术，以高吞吐量提供大语言模型服务。适用于部署生产环境大语言模型 API、优化推理延迟或在有限 GPU 内存下服务模型。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Inference, Serving, vLLM, PagedAttention, Production Deployment, High Throughput]
dependencies: [vllm>=0.2.0, torch>=2.0.0, transformers>=4.35.0]
---
```

✅ **好**:
```yaml
---
name: processing-pdfs
description: 从 PDF 文件中提取文本和表格、填写表单、合并文档。适用于处理 PDF 文件或用户提到 PDF、表单或文档提取时使用。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [PDF Processing, Text Extraction, Document Processing, Forms]
dependencies: [pdfplumber>=0.9.0, PyPDF2>=3.0.0]
---
```

❌ **差**（有引号且缺少字段）:
```yaml
---
name: "skill-name"
description: "我可以帮你处理 PDF 文件"
---
```

❌ **差**（第一人称，模糊）:
```yaml
---
name: docs-helper
description: Helps with documents
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [documents]
---
```

---

## Skill 结构最佳实践

### 文件组织

**简单 skill**（仅 SKILL.md）：
```
skill-name/
└── SKILL.md
```

**复杂 skill**（带参考文件）：
```
skill-name/
├── SKILL.md                  # 概述，指向参考文件
├── server-deployment.md      # 主题特定指南
├── offline-inference.md      # 另一个主题
├── optimization.md           # 高级功能
├── troubleshooting.md        # 常见问题
└── scripts/
    ├── validate.py           # 实用脚本
    └── setup.sh              # 设置脚本
```

**领域特定组织**（用于多领域 Skill）：
```
bigquery-skill/
├── SKILL.md                  # 概述和导航
└── reference/
    ├── finance.md            # 收入、账单指标
    ├── sales.md              # 机会、管道
    ├── product.md            # API 使用、功能
    └── marketing.md          # 活动、归因
```

### 参考文件

**一层深度**：所有参考文件应直接从 SKILL.md 链接

✅ **好**:
```markdown
# SKILL.md

**服务器部署**：参见 [server-deployment.md](server-deployment.md)
**离线推理**：参见 [offline-inference.md](offline-inference.md)
**API 参考**：参见 [api-reference.md](api-reference.md)
```

❌ **差**（嵌套引用）:
```markdown
# SKILL.md
参见 [advanced.md](advanced.md)...

# advanced.md
参见 [details.md](details.md)...

# details.md
这里是实际信息...
```

**目录**：对于超过 100 行的参考文件，在顶部包含目录

```markdown
# API 参考

## 目录
- 认证和设置
- 核心方法（创建、读取、更新、删除）
- 高级功能（批量操作、Webhook）
- 错误处理模式
- 代码示例

## 认证和设置
...
```

---

## 内容指南

### 假设 Claude 是聪明的

不要解释基础内容。假设 Claude 知道：
- PDF 是什么
- 库如何工作
- API 是什么
- 常见编程概念
- 标准机器学习/人工智能术语

只解释：
- 此工具特有的领域特定概念
- 不明显的陷阱
- 社区经验中的最佳实践

### 一致的术语

选择一个术语并始终使用：

✅ **好**：
- 始终使用 "API endpoint"
- 始终使用 "field"
- 始终使用 "extract"

❌ **差**：
- 混用 "API endpoint"、"URL"、"API route"、"path"
- 混用 "field"、"box"、"element"、"control"
- 混用 "extract"、"pull"、"get"、"retrieve"

### 避免时效性信息

❌ **差**:
```markdown
如果你在 2025 年 8 月之前做这个，使用旧 API。
2025 年 8 月之后，使用新 API。
```

✅ **好**:
```markdown
## 当前方法

使用 v2 API 端点：`api.example.com/v2/messages`

## 旧模式

<details>
<summary>旧版 v1 API（2025-08 弃用）</summary>

v1 API 使用：`api.example.com/v1/messages`

此端点不再受支持。
</details>
```

### 提供示例（输入/输出对）

对于输出质量依赖于看到示例的 skill：

```markdown
## 提交信息格式

按照以下示例生成提交信息：

**示例 1：**
输入：使用 JWT 令牌添加了用户认证
输出：
```
feat(auth): implement JWT-based authentication

Add login endpoint and token validation middleware
```

**示例 2：**
输入：修复了报告中日期显示错误的 bug
输出：
```
fix(reports): correct date formatting in timezone conversion

Use UTC timestamps consistently across report generation
```

遵循此风格：type(scope): 简短描述，然后是详细说明。
```

---

## 常见模式

### 模板模式

为输出格式提供模板。根据需求匹配严格程度。

**对于严格要求**：
````markdown
## 报告结构

始终使用此精确的模板结构：

```markdown
# [分析标题]

## 执行摘要
[关键发现的一段概述]

## 关键发现
- 发现 1 及支持数据
- 发现 2 及支持数据
- 发现 3 及支持数据

## 建议
1. 具体可操作的建议
2. 具体可操作的建议
```
````

**对于灵活指导**：
````markdown
## 报告结构

这是一个合理的默认格式，但请根据最佳判断使用：

```markdown
# [分析标题]

## 执行摘要
[概述]

## 关键发现
[根据发现调整章节]

## 建议
[针对具体上下文定制]
```

根据分析类型按需调整章节。
````
### 条件工作流模式

引导 Claude 通过决策点：

```markdown
## 文档修改工作流

1. 确定修改类型：

   **创建新内容？** → 遵循下方"创建工作流"
   **编辑现有内容？** → 遵循下方"编辑工作流"

2. 创建工作流：
   - 使用 docx-js 库
   - 从头构建文档
   - 导出为 .docx 格式

3. 编辑工作流：
   - 解包现有文档
   - 直接修改 XML
   - 每次更改后验证
   - 完成后重新打包
```

---

## 应避免的反模式

### ❌ Windows 风格路径

始终使用正斜杠：

✅ **好**: `scripts/helper.py`、`reference/guide.md`
❌ **差**: `scripts\helper.py`、`reference\guide.md`

### ❌ 选项过多

除非必要，不要呈现多种方法：

❌ **差**：
"你可以使用 pypdf、或 pdfplumber、或 PyMuPDF、或 pdf2image、或..."

✅ **好**：
"使用 pdfplumber 进行文本提取：
```python
import pdfplumber
```

对于需要 OCR 的扫描 PDF，改用 pdf2image 配合 pytesseract。"

### ❌ 嵌套引用

❌ **差**：SKILL.md → advanced.md → details.md → 实际信息
✅ **好**：SKILL.md → [topic].md（所有引用一层深度）

### ❌ 过度解释基础

❌ **差**（150 tokens）：
"PDF 文件是一种常见格式。它们包含文本和图像。要处理它们，你需要一个库。Python 有很多 PDF 库。我们推荐 pdfplumber 因为..."

✅ **好**（30 tokens）：
"使用 pdfplumber 进行 PDF 文本提取：
```python
import pdfplumber
with pdfplumber.open("file.pdf") as pdf:
    text = pdf.pages[0].extract_text()
```"

---

## 质量检查清单

在提交 skill 之前：

### 核心质量
- [ ] 描述具体且包含关键术语
- [ ] 描述包含做什么以及何时使用
- [ ] SKILL.md 正文在 500 行以下（目标 200-300 行）
- [ ] 额外详情放在单独文件中（如需要）
- [ ] 无时效性信息（或在"旧模式"部分）
- [ ] 全文术语一致
- [ ] 示例具体，非抽象
- [ ] 文件引用一层深度
- [ ] 适当使用渐进式披露
- [ ] 工作流有清晰的步骤和检查清单

### 代码和脚本
- [ ] 脚本解决问题而非推给 Claude
- [ ] 错误处理明确且有助益
- [ ] 无"魔法数字"（所有值有说明）
- [ ] 说明中列出了必需的包
- [ ] 无 Windows 风格路径（全部使用正斜杠）
- [ ] 关键操作有验证/确认步骤
- [ ] 质量关键任务包含反馈循环

### 内容质量
- [ ] 假设 Claude 聪明（不过度解释基础）
- [ ] 第三人称描述
- [ ] 动名词命名（如 "serving-llms" 而非 "llm-server"）
- [ ] 清晰说明何时使用 vs 替代方案
- [ ] 带输入/输出对的具体示例
- [ ] 常见问题的故障排除部分

---

## 推荐流程

### 1. 研究阶段

- 仔细阅读官方文档
- 分析实际使用案例（博客文章、Stack Overflow、GitHub issues）
- 识别关键概念和常见陷阱
- 查找生产环境代码示例

### 2. 大纲阶段

创建结构大纲：
1. 快速开始（20-30 行）
2. 带检查清单的常见工作流（80-120 行）
3. 何时使用 vs 替代方案（20-30 行）
4. 常见问题（30-50 行）
5. 带参考文件链接的高级主题（10-20 行）

**目标**：SKILL.md 200-300 行

### 3. 编写阶段

使用 SKILL_TEMPLATE.md 作为起点：
- 填写 YAML 前言（name、description）
- 编写简洁的快速开始
- 创建 2-3 个带可复制粘贴检查清单的工作流
- 添加常见问题部分
- 链接到高级主题的参考文件

### 4. 参考文件阶段

为以下内容创建单独的 markdown 文件：
- 详细的 API 文档
- 高级功能
- 故障排除指南
- 配置参考
- 领域特定内容

每个文件：
- 有明确目的
- 直接从 SKILL.md 链接
- 如果超过 100 行则包含目录
- 聚焦一个主题

### 5. 测试阶段

使用 Claude 测试：
- 激活该 skill
- 尝试常见工作流
- 验证检查清单格式有效
- 测试渐进式披露（Claude 是否加载了正确的文件？）
- 检查交叉引用是否有效

### 6. 迭代阶段

根据测试结果：
- 简化过度解释的部分
- 添加缺失的常见问题
- 改进工作流清晰度
- 如需要重新组织参考文件

---

## 优秀 Skill 示例

**结构参考**，参见 `anthropic_official_docs/best_practices.md` 中的官方 Anthropic 示例：
- PDF 处理 skill（第 286-307 行）
- BigQuery skill（第 316-344 行）
- Git 提交助手（第 229-233 行）

**来自本项目**：
- 参考 GRPO-RL-Training skill 了解全面的工作流
- 但按照 Anthropic 指南使其更加简洁

---

## 应避免的常见错误

1. **SKILL.md 太长**（>500 行是危险信号）
2. **过度解释基础**（假设 Claude 懂机器学习/编程）
3. **没有带检查清单的工作流**（使复杂任务难以完成）
4. **嵌套引用**（保持一层深度）
5. **第一人称描述**（使用第三人称！）
6. **模糊的 skill 名称**（使用带具体术语的动名词形式）
7. **没有"何时使用 vs 替代方案"**（对 skill 选择至关重要）
8. **缺少验证步骤**（添加反馈循环）
9. **选项太多**（提供默认方案加备选）
10. **时效性信息**（改用"旧模式"部分）

---

## 资源

- **Anthropic 官方最佳实践**：[anthropic_official_docs/best_practices.md](anthropic_official_docs/best_practices.md)
- **Skill 模板**：[SKILL_TEMPLATE.md](SKILL_TEMPLATE.md)
- **贡献指南**：[CONTRIBUTING.md](CONTRIBUTING.md)
