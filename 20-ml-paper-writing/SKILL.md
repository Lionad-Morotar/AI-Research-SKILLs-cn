---
name: ml-paper-writing
description: 为 NeurIPS、ICML、ICLR、ACL、AAAI、COLM 撰写可发表的机器学习/AI 论文。适用于从研究仓库起草论文、构建论证结构、验证引用或准备终稿提交。包含 LaTeX 模板、审稿人指南和引用验证工作流。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [学术写作, NeurIPS, ICML, ICLR, ACL, AAAI, COLM, LaTeX, 论文写作, 引用, 研究]
dependencies: [semanticscholar, arxiv, habanero, requests]
---

# 顶级 AI 会议的机器学习论文写作

面向 **NeurIPS、ICML、ICLR、ACL、AAAI 和 COLM** 的可发表论文专家级指导。本 skill 结合了顶级研究者（Nanda、Farquhar、Karpathy、Lipton、Steinhardt）的写作哲学与实用工具：LaTeX 模板、引用验证 API 和会议检查清单。

## 核心理念：协作式写作

**论文写作是协作性的，但 Claude 应该主动交付初稿。**

典型的工作流始于包含代码、结果和实验产物的研究仓库。Claude 的角色是：

1. **理解项目** —— 探索仓库、结果和现有文档
2. **交付完整初稿** —— 当对贡献有信心时
3. **搜索文献** —— 使用网络搜索和 API 查找相关引用
4. **通过反馈循环完善** —— 根据科学家的输入进行迭代
5. **请求澄清** —— 仅在真正不确定关键决策时

**关键原则**：主动出击。如果仓库和结果清晰，就交付完整初稿。不要等待每个部分的反馈——科学家很忙。产出具体的内容让他们可以反应，然后根据反馈迭代。

---

## ⚠️ 关键：绝不要捏造引用

**这是 AI 辅助学术写作中最重要的规则。**

### 问题所在
AI 生成的引用有 **约 40% 的错误率**。捏造的参考文献——不存在的论文、错误的作者、不正确的年份、伪造的 DOI——是一种严重的学术不端行为，可能导致直接拒稿或撤稿。

### 规则
**绝不要凭记忆生成 BibTeX 条目。始终通过程序获取。**

| 操作 | ✅ 正确 | ❌ 错误 |
|------|---------|---------|
| 添加引用 | 搜索 API → 验证 → 获取 BibTeX | 凭记忆写 BibTeX |
| 对论文不确定 | 标记为 `[CITATION NEEDED]` | 猜测参考文献 |
| 找不到确切论文 | 备注："placeholder - verify" | 编造听起来类似的论文 |

### 当无法验证引用时

如果你无法通过程序验证引用，你必须：

```latex
% EXPLICIT PLACEHOLDER - requires human verification
\cite{PLACEHOLDER_author2024_verify_this}  % TODO: Verify this citation exists
```

**始终告诉科学家**："我已将 [X] 处引用标记为需要验证的占位符。我无法确认这些论文是否存在。"

### 推荐：安装 Exa MCP 用于论文搜索

为获得最佳论文搜索体验，安装 **Exa MCP**，它提供实时学术搜索：

**Claude Code:**
```bash
claude mcp add exa -- npx -y mcp-remote "https://mcp.exa.ai/mcp"
```

**Cursor / VS Code**（添加到 MCP 设置）：
```json
{
  "mcpServers": {
    "exa": {
      "type": "http",
      "url": "https://mcp.exa.ai/mcp"
    }
  }
}
```

Exa MCP 支持如下搜索：
- "Find papers on RLHF for language models published after 2023"
- "Search for transformer architecture papers by Vaswani"
- "Get recent work on sparse autoencoders for interpretability"

然后使用 Semantic Scholar API 验证结果，并通过 DOI 获取 BibTeX。

---

## 工作流 0：从研究仓库开始

开始论文写作时，首先理解项目：

```
项目理解：
- [ ] 步骤 1：探索仓库结构
- [ ] 步骤 2：阅读 README、现有文档和关键结果
- [ ] 步骤 3：与科学家一起确定主要贡献
- [ ] 步骤 4：找出代码库中已引用的论文
- [ ] 步骤 5：搜索其他相关文献
- [ ] 步骤 6：共同拟定论文大纲
- [ ] 步骤 7：通过反馈迭代起草各部分
```

**步骤 1：探索仓库**

```bash
# 理解项目结构
ls -la
find . -name "*.py" | head -20
find . -name "*.md" -o -name "*.txt" | xargs grep -l -i "result\|conclusion\|finding"
```

查找：
- `README.md` - 项目概述和主张
- `results/`、`outputs/`、`experiments/` - 关键发现
- `configs/` - 实验设置
- 现有 `.bib` 文件或引用参考
- 任何草稿文档或笔记

**步骤 2：识别现有引用**

检查代码库中已引用的论文：

```bash
# 查找现有引用
grep -r "arxiv\|doi\|cite" --include="*.md" --include="*.bib" --include="*.py"
find . -name "*.bib"
```

这些是相关工作部分的高信号起点——科学家已经认为它们相关。

**步骤 3：明确贡献**

在写作之前，与科学家明确确认：

> "根据我对仓库的理解，主要贡献似乎是 [X]。
> 关键结果显示 [Y]。这是你想要论文的框架吗，
> 还是我们应该强调不同的方面？"

**绝不要假设叙事——始终与人类确认。**

**步骤 4：搜索其他文献**

使用网络搜索查找相关论文：

```
尝试的搜索查询：
- "[main technique] + [application domain]"
- "[baseline method] comparison"
- "[problem name] state-of-the-art"
- 现有引用中的作者姓名
```

然后使用下面的引用工作流进行验证和检索 BibTeX。

**步骤 5：交付初稿**

**主动——交付完整初稿，而不是为每个部分请求许可。**

如果仓库提供了清晰的结果且贡献明显：
1. 端到端地写出完整初稿
2. 展示完整初稿以获取反馈
3. 根据科学家的反应迭代

如果确实对框架或主要主张不确定：
1. 起草你能自信完成的部分
2. 标记具体的不确定之处："我将 X 框架为主要贡献——如果你想强调 Y，请告诉我"
3. 继续起草而不是阻塞

**与初稿一起提出的问题**（不是之前）：
- "我强调 X 为主要贡献——如需调整"
- "我突出显示了结果 A、B、C——让我知道是否有其他更重要的"
- "相关工作部分包含 [论文]——添加我遗漏的"

---

## 何时使用此 Skill

在以下情况下使用此 skill：
- **从研究仓库开始** 撰写论文
- **起草或修订** 特定部分
- **查找和验证引用** 用于相关工作
- **格式化** 会议投稿
- **重新投稿** 到不同会议（格式转换）
- **迭代** 根据科学家反馈修改草稿

**始终记住**：初稿是讨论的起点，而非最终产出。

---

## 平衡主动性和协作性

**默认：主动。交付初稿，然后迭代。**

| 信心水平 | 行动 |
|---------|------|
| **高**（仓库清晰，贡献明显） | 写完整初稿，交付，根据反馈迭代 |
| **中**（有一些模糊） | 写初稿并标记不确定之处，继续 |
| **低**（有重大未知） | 提出 1-2 个针对性问题，然后起草 |

**先起草，与初稿一起提出问题**（不是之前）：

| 部分 | 独立起草 | 与初稿一起标记 |
|------|---------|---------------|
| 摘要 | 是 | "将贡献框架为 X——如需调整" |
| 引言 | 是 | "强调问题 Y——如有误请更正" |
| 方法 | 是 | "包含细节 A、B、C——添加遗漏部分" |
| 实验 | 是 | "突出显示结果 1、2、3——如需重新排序" |
| 相关工作 | 是 | "引用论文 X、Y、Z——添加遗漏的" |

**仅在以下情况下阻塞等待输入：**
- 目标会议不明确（影响页数限制、框架）
- 多个相互矛盾的框架似乎同样有效
- 结果似乎不完整或不一致
- 明确要求在继续之前审查

**不要阻塞等待：**
- 用词选择
- 部分排序
- 展示哪些具体结果（做出选择，标记它）
- 引用完整性（用找到的起草，注明差距）

---

## 叙事原则

**最关键的洞察**：你的论文不是实验的集合——它是一个有明确贡献的故事，由证据支持。

每篇成功的机器学习论文都围绕 Neel Nanda 所说的"叙事"展开：一个简短、严谨、基于证据的技术故事，带有读者关心的收获。

**三大支柱（必须在引言结束前清晰明了）：**

| 支柱 | 描述 | 示例 |
|------|------|------|
| **做什么** | 主题内 1-3 个具体的新主张 | "我们证明 X 在条件 Z 下实现 Y" |
| **为什么** | 支持主张的严谨实证证据 | 强基线、区分假设的实验 |
| **那又怎样** | 为什么读者应该关心 | 与公认社区问题的联系 |

**如果你不能用一句话陈述你的贡献，你还没有一篇论文。**

---

## 论文结构工作流

### 工作流 1：撰写完整论文（迭代式）

复制此检查清单并跟踪进度。**每一步都涉及起草 → 反馈 → 修订：**

```
论文写作进度：
- [ ] 步骤 1：定义一句话贡献（与科学家一起）
- [ ] 步骤 2：起草图 1 → 获取反馈 → 修订
- [ ] 步骤 3：起草摘要 → 获取反馈 → 修订
- [ ] 步骤 4：起草引言 → 获取反馈 → 修订
- [ ] 步骤 5：起草方法 → 获取反馈 → 修订
- [ ] 步骤 6：起草实验 → 获取反馈 → 修订
- [ ] 步骤 7：起草相关工作 → 获取反馈 → 修订
- [ ] 步骤 8：起草局限性 → 获取反馈 → 修订
- [ ] 步骤 9：完成论文检查清单（必需）
- [ ] 步骤 10：最终审查循环和提交
```

**步骤 1：定义一句话贡献**

**此步骤需要科学家的明确确认。**

在写任何东西之前，阐明并验证：
- 你的论文贡献的一件事是什么？
- 在你的工作之前有什么是不明显或不存在的？

> "我建议将贡献框架为：'[一句话]'。这是否捕捉到了
> 你认为的主要收获？我们应该调整重点吗？"

**步骤 2：起草图 1**

图 1 值得特别关注——许多读者直接跳到它。
- 传达核心思想、方法或最引人注目的结果
- 使用矢量图形（图表用 PDF/EPS）
- 撰写无需正文即可独立理解的图注
- 确保黑白可读性（8% 的男性有色彩视觉缺陷）

**步骤 3：撰写摘要（5 句公式）**

来自 Sebastian Farquhar（DeepMind）：

```
1. 你实现了什么："我们引入..."、"我们证明..."、"我们展示..."
2. 为什么这既困难又重要
3. 你如何做到（包含专业关键词以便发现）
4. 你有什么证据
5. 你最显著的数字/结果
```

**删除** 通用开头如"大型语言模型已经取得了显著成功..."

**步骤 4：撰写引言（最多 1-1.5 页）**

必须包含：
- 2-4 个要点的贡献列表（双栏格式下每条最多 1-2 行）
- 清晰的问题陈述
- 简要的方法概述
- 方法部分应在第 2-3 页之前开始

**步骤 5：方法部分**

支持复现：
- 概念大纲或伪代码
- 列出所有超参数
- 足以复现的架构细节
- 展示最终设计决策；消融实验放在实验部分

**步骤 6：实验部分**

对于每个实验，明确说明：
- 它支持什么主张
- 它如何与主要贡献相关联
- 实验设置（细节放在附录）
- 观察什么："蓝线显示 X，这证明了 Y"

要求：
- 带方法论的错误条（标准差 vs 标准误差）
- 超参数搜索范围
- 计算基础设施（GPU 类型、总小时数）
- 种子设置方法

**步骤 7：相关工作**

按方法论组织，而不是逐篇论文：

**好：** "一系列工作使用 Floogledoodle 的假设 [refs]，而我们使用 Doobersnoddle 的假设，因为..."

**差：** "Snap 等人引入了 X，而 Crackle 等人引入了 Y。"

慷慨引用——审稿人可能撰写了相关论文。

**步骤 8：局限性部分（必需）**

所有主要会议都要求此项。反直觉的是，诚实有帮助：
- 审稿人被指示不要因诚实的局限性承认而惩罚
- 通过首先识别弱点来预先防范批评
- 解释为什么局限性不会削弱核心主张

**步骤 9：论文检查清单**

NeurIPS、ICML 和 ICLR 都要求论文检查清单。参见 [references/checklists.md](references/checklists.md)。

---

## 顶级机器学习会议的写作哲学

**本节提炼了来自领先机器学习研究者的最重要写作原则。** 这些不是可选的风格建议——它们是区分被接收论文和被拒论文的关键。

> "论文是一个简短、严谨、基于证据的技术故事，带有读者关心的收获。" — Neel Nanda

### 本指南的来源

本 skill 综合了在顶级会议广泛发表的研究者的写作哲学：

| 来源 | 关键贡献 | 链接 |
|------|---------|------|
| **Neel Nanda**（Google DeepMind） | 叙事原则，What/Why/So What 框架 | [How to Write ML Papers](https://www.alignmentforum.org/posts/eJGptPbbFPZGLpjsp/highly-opinionated-advice-on-how-to-write-ml-papers) |
| **Sebastian Farquhar**（DeepMind） | 5 句摘要公式 | [How to Write ML Papers](https://sebastianfarquhar.com/on-research/2024/11/04/how_to_write_ml_papers/) |
| **Gopen & Swan** | 读者期望的 7 原则 | [Science of Scientific Writing](https://cseweb.ucsd.edu/~swanson/papers/science-of-writing.pdf) |
| **Zachary Lipton** | 用词选择，消除模糊表达 | [Heuristics for Scientific Writing](https://www.approximatelycorrect.com/2018/01/29/heuristics-technical-scientific-writing-machine-learning-perspective/) |
| **Jacob Steinhardt**（UC Berkeley） | 精确性，一致的术语 | [Writing Tips](https://bounded-regret.ghost.io/) |
| **Ethan Perez**（Anthropic） | 微观层面清晰度技巧 | [Easy Paper Writing Tips](https://ethanperez.net/easy-paper-writing-tips/) |
| **Andrej Karpathy** | 单一贡献聚焦 | 各种讲座 |

**深入了解其中任何一个，参见：**
- [references/writing-guide.md](references/writing-guide.md) - 完整解释与示例
- [references/sources.md](references/sources.md) - 完整参考书目

### 时间分配（来自 Neel Nanda）

在以下各项上花费大约**相等的时间**：
1. 摘要
2. 引言
3. 图表
4. 其他所有内容加起来

**为什么？** 大多数审稿人在看到你的方法之前就形成了判断。读者接触你的论文的顺序：**标题 → 摘要 → 引言 → 图表 → 可能是其余部分。**

### 写作风格指南

#### 句子层面清晰度（Gopen & Swan 的 7 原则）

这些原则基于读者实际处理文本的方式。违反它们会迫使读者将认知努力花在结构而非内容上。

| 原则 | 规则 | 示例 |
|------|------|------|
| **主谓接近** | 保持主语和动词靠近 | ❌ "The model, which was trained on..., achieves" → ✅ "The model achieves... after training on..." |
| **强调位置** | 将重点放在句尾 | ❌ "Accuracy improves by 15% when using attention" → ✅ "When using attention, accuracy improves by **15%**" |
| **主题位置** | 先放背景，后放新信息 | ✅ "Given these constraints, we propose..." |
| **旧信息在前** | 熟悉信息 → 不熟悉信息 | 先向后链接，然后引入新内容 |
| **一个单元一个功能** | 每段只讲一个观点 | 拆分多观点段落 |
| **动作在动词** | 使用动词，而非名词化 | ❌ "We performed an analysis" → ✅ "We analyzed" |
| **新信息前先有背景** | 在展示前设定场景 | 在展示方程前解释 |

**完整的 7 原则与详细示例：** 参见 [references/writing-guide.md](references/writing-guide.md#the-7-principles-of-reader-expectations)

#### 微观层面技巧（Ethan Perez）

这些小变化积累成显著更清晰的文本：

- **最小化代词**：❌ "This shows..." → ✅ "This result shows..."
- **动词靠前**：将动词放在句子开头附近
- **展开撇号**：❌ "X's Y" → ✅ "The Y of X"（当尴尬时）
- **删除填充词**："actually"、"a bit"、"very"、"really"、"basically"、"quite"、"essentially"

**完整的微观技巧与示例：** 参见 [references/writing-guide.md](references/writing-guide.md#micro-level-writing-tips)

#### 用词选择（Zachary Lipton）

- **具体**：❌ "performance" → ✅ "accuracy" 或 "latency"（说出你的意思）
- **消除模糊**：除非真正不确定，否则删除 "may" 和 "can"
- **避免渐进式词汇**：❌ "combine"、"modify"、"expand" → ✅ "develop"、"propose"、"introduce"
- **删除强化词**：❌ "provides *very* tight approximation" → ✅ "provides tight approximation"

#### 精确性优于简洁性（Jacob Steinhardt）

- **一致的术语**：同一概念使用不同术语会造成困惑。选一个并坚持使用。
- **正式陈述假设**：在定理之前，明确列出所有假设
- **直觉 + 严谨**：在正式证明旁边提供直观解释

### 审稿人实际阅读什么

理解审稿人行为有助于优先安排你的努力：

| 论文部分 | 阅读的审稿人比例 | 含义 |
|---------|-----------------|------|
| 摘要 | 100% | 必须完美 |
| 引言 | 90%+（浏览） | 将贡献放在前面 |
| 图表 | 在方法之前检查 | 图 1 至关重要 |
| 方法 | 只有感兴趣时 | 不要埋没重点 |
| 附录 | 很少 | 只放补充细节 |

**底线**：如果你的摘要和引言不能吸引审稿人，他们可能永远不会阅读你精彩的方法部分。

---

## 会议要求快速参考

| 会议 | 页数限制 | 终稿额外页数 | 关键要求 |
|------|---------|-------------|---------|
| **NeurIPS 2025** | 9 页 | +0 | 强制检查清单，接收后需要通俗摘要 |
| **ICML 2026** | 8 页 | +1 | 需要更广泛影响声明 |
| **ICLR 2026** | 9 页 | +1 | 需要 LLM 披露，互惠审稿 |
| **ACL 2025** | 8 页（长文） | 不定 | 强制局限性部分 |
| **AAAI 2026** | 7 页 | +1 | 严格遵守样式文件 |
| **COLM 2025** | 9 页 | +1 | 聚焦语言模型 |

**通用要求：**
- 双盲审稿（匿名提交）
- 参考文献不计入页数限制
- 附录无限制但审稿人不必阅读
- 所有会议都需要 LaTeX

**LaTeX 模板：** 参见 [templates/](templates/) 目录获取所有会议模板。

---

## 正确使用 LaTeX 模板

### 工作流 4：从模板开始新论文

**始终先复制整个模板目录，然后在其中写作。**

```
模板设置检查清单：
- [ ] 步骤 1：将整个模板目录复制到新项目
- [ ] 步骤 2：验证模板原样可编译（做任何更改之前）
- [ ] 步骤 3：阅读模板的示例内容以理解结构
- [ ] 步骤 4：逐部分替换示例内容
- [ ] 步骤 5：保留模板注释/示例作为参考直到完成
- [ ] 步骤 6：仅在最后清理模板产物
```

**步骤 1：复制完整模板**

```bash
# 使用完整模板创建论文目录
cp -r templates/neurips2025/ ~/papers/my-new-paper/
cd ~/papers/my-new-paper/

# 验证结构完整
ls -la
# 应该看到：main.tex, neurips.sty, Makefile, 等。
```

**⚠️ 重要**：复制整个目录，而不仅仅是 `main.tex`。模板包括：
- 样式文件（`.sty`）- 编译所需
- 参考文献样式（`.bst`）- 引用所需
- 示例内容 - 作为参考有用
- Makefile - 便于编译

**步骤 2：首先验证模板可编译**

在进行任何更改之前，原样编译模板：

```bash
# 使用 latexmk（推荐）
latexmk -pdf main.tex

# 或手动编译
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

如果未修改的模板无法编译，先修复。常见问题：
- 缺少 TeX 包 → 通过 `tlmgr install <package>` 安装
- 错误的 TeX 发行版 → 使用 TeX Live（推荐）

**步骤 3：保留模板内容作为参考**

不要立即删除所有示例内容。相反：

```latex
% KEEP template examples commented out as you write
% This shows you the expected format

% Template example (keep for reference):
% \begin{figure}[t]
%   \centering
%   \includegraphics[width=0.8\linewidth]{example-image}
%   \caption{Template shows caption style}
% \end{figure}

% Your actual figure:
\begin{figure}[t]
  \centering
  \includegraphics[width=0.8\linewidth]{your-figure.pdf}
  \caption{Your caption following the same style.}
\end{figure}
```

**步骤 4：逐部分替换内容**

系统地完成论文：

```
替换顺序：
1. 标题和作者（提交时匿名）
2. 摘要
3. 引言
4. 方法
5. 实验
6. 相关工作
7. 结论
8. 参考文献（你的 .bib 文件）
9. 附录
```

对于每个部分：
1. 阅读模板的示例内容
2. 注意任何使用的特殊格式或宏
3. 按照相同模式替换为你的内容
4. 频繁编译以尽早捕获错误

**步骤 5：使用模板宏**

模板通常定义有用的宏。检查导言区：

```latex
% Common template macros to use:
\newcommand{\method}{YourMethodName}  % Consistent method naming
\newcommand{\eg}{e.g.,\xspace}        % Proper abbreviations
\newcommand{\ie}{i.e.,\xspace}
\newcommand{\etal}{\textit{et al.}\xspace}
```

**步骤 6：仅在最后清理**

只在论文接近完成时删除模板产物：

```latex
% BEFORE SUBMISSION - remove these:
% - Commented-out template examples
% - Unused packages
% - Template's example figures/tables
% - Lorem ipsum or placeholder text

% KEEP these:
% - All style files (.sty)
% - Bibliography style (.bst)
% - Required packages from template
% - Any custom macros you're using
```

### 要避免的模板陷阱

| 陷阱 | 问题 | 解决方案 |
|------|------|---------|
| 只复制 `main.tex` | 缺少 `.sty`，无法编译 | 复制整个目录 |
| 修改 `.sty` 文件 | 破坏会议格式 | 永远不要编辑样式文件 |
| 添加随机包 | 冲突，破坏模板 | 只在必要时添加 |
| 过早删除模板内容 | 失去格式参考 | 保留为注释直到完成 |
| 不频繁编译 | 错误积累 | 每部分后编译 |

### 快速模板参考

| 会议 | 主文件 | 关键样式文件 | 备注 |
|------|--------|-------------|------|
| NeurIPS 2025 | `main.tex` | `neurips.sty` | 有 Makefile |
| ICML 2026 | `example_paper.tex` | `icml2026.sty` | 包含算法包 |
| ICLR 2026 | `iclr2026_conference.tex` | `iclr2026_conference.sty` | 有 math_commands.tex |
| ACL | `acl_latex.tex` | `acl.sty` | 严格格式 |
| AAAI 2026 | `aaai2026-unified-template.tex` | `aaai2026.sty` | 非常严格的合规性 |
| COLM 2025 | `colm2025_conference.tex` | `colm2025_conference.sty` | 类似 ICLR |

---

## 会议重新投稿和格式转换

当论文被一个会议拒稿或撤回并重新投稿到另一个会议时，需要格式转换。这是机器学习研究中的常见工作流。

### 工作流 3：在会议格式之间转换

```
格式转换检查清单：
- [ ] 步骤 1：识别源模板和目标模板的差异
- [ ] 步骤 2：使用目标模板创建新项目
- [ ] 步骤 3：复制内容部分（不是导言区）
- [ ] 步骤 4：调整页数限制和内容
- [ ] 步骤 5：更新会议特定要求
- [ ] 步骤 6：验证编译和格式
```

**步骤 1：关键模板差异**

| 从 → 到 | 页数变化 | 关键调整 |
|--------|---------|---------|
| NeurIPS → ICML | 9 → 8 页 | 删减 1 页，如缺少则添加更广泛影响 |
| ICML → ICLR | 8 → 9 页 | 可扩展实验，添加 LLM 披露 |
| NeurIPS → ACL | 9 → 8 页 | 为 NLP 惯例重构，添加局限性 |
| ICLR → AAAI | 9 → 7 页 | 需要大幅删减，严格遵守样式 |
| 任意 → COLM | 不定 → 9 | 为语言模型聚焦重新框架 |

**步骤 2：内容迁移（非模板合并）**

**绝不要在模板之间复制 LaTeX 导言区。** 相反：

```bash
# 1. 使用目标模板重新开始
cp -r templates/icml2026/ new_submission/

# 2. 只从旧论文复制内容部分
# - 摘要文本
# - 部分内容（在 \section{} 命令之间）
# - 图表
# - 参考文献条目

# 3. 粘贴到目标模板结构中
```

**步骤 3：调整页数限制**

当削减页面时（例如 NeurIPS 9 → AAAI 7）：
- 将详细证明移至附录
- 压缩相关工作（引用综述而非单独论文）
- 将类似实验合并到统一表格
- 使用更小的图表尺寸和子图
- 紧凑写作：消除冗余，使用主动语态

当扩展时（例如 ICML 8 → ICLR 9）：
- 添加审稿人要求的消融研究
- 扩展局限性讨论
- 包含额外的基线
- 添加定性示例

**步骤 4：会议特定调整**

| 目标会议 | 必需添加 |
|---------|---------|
| **ICML** | 更广泛影响声明（结论后） |
| **ICLR** | LLM 使用披露，互惠审稿协议 |
| **ACL/EMNLP** | 局限性部分（强制），伦理声明 |
| **AAAI** | 严格遵守样式文件（不修改） |
| **NeurIPS** | 论文检查清单（附录），如被接收需通俗摘要 |

**步骤 5：更新参考文献**

```latex
% Remove self-citations that reveal identity (for blind review)
% Update any "under review" citations to published versions
% Add new relevant work published since last submission
```

**步骤 6：处理之前的审稿意见**

被拒后重新投稿时：
- **要** 在新版本中处理审稿人的关注点
- **要** 添加审稿人要求的实验/澄清
- **不要** 包含"与之前提交相比的更改"部分（盲审）
- **不要** 引用之前的提交或审稿意见

**常见转换陷阱：**
- ❌ 复制 `\usepackage` 命令（导致冲突）
- ❌ 保留旧会议页眉/页脚命令
- ❌ 忘记更新 `\bibliography{}` 路径
- ❌ 缺少会议特定的必需部分
- ❌ 格式更改后超出页数限制

---

## 引用工作流（防止捏造）

**⚠️ 关键**：AI 生成的引用有约 40% 的错误率。**绝不要凭记忆写 BibTeX。**

### 黄金法则

```
IF 你无法通过程序获取引用：
    → 将其标记为 [CITATION NEEDED] 或 [PLACEHOLDER - VERIFY]
    → 明确告诉科学家
    → 绝不要编造一个听起来合理的参考文献
```

### 工作流 2：添加引用

```
引用验证（每个引用都必须）：
- [ ] 步骤 1：使用 Exa MCP 或 Semantic Scholar API 搜索
- [ ] 步骤 2：在 2+ 个来源中验证论文存在（Semantic Scholar + arXiv/CrossRef）
- [ ] 步骤 3：通过 DOI 检索 BibTeX（通过程序，而非记忆）
- [ ] 步骤 4：验证你引用的主张确实出现在论文中
- [ ] 步骤 5：将验证的 BibTeX 添加到参考文献
- [ ] 步骤 6：如果任何步骤失败 → 标记为占位符，通知科学家
```

**步骤 0：使用 Exa MCP 进行初始搜索（推荐）**

如果安装了 Exa MCP，使用它来查找相关论文：
```
搜索："RLHF language model alignment 2023"
搜索："sparse autoencoders interpretability"
搜索："attention mechanism transformers Vaswani"
```

然后用 Semantic Scholar 验证每个结果，并通过 DOI 获取 BibTeX。

**步骤 1：搜索 Semantic Scholar**

```python
from semanticscholar import SemanticScholar

sch = SemanticScholar()
results = sch.search_paper("attention mechanism transformers", limit=5)
for paper in results:
    print(f"{paper.title} - {paper.paperId}")
    print(f"  DOI: {paper.externalIds.get('DOI', 'N/A')}")
```

**步骤 2：验证存在**

确认论文出现在至少两个来源中（Semantic Scholar + CrossRef/arXiv）。

**步骤 3：通过 DOI 检索 BibTeX**

```python
import requests

def doi_to_bibtex(doi: str) -> str:
    """Get verified BibTeX from DOI via CrossRef."""
    response = requests.get(
        f"https://doi.org/{doi}",
        headers={"Accept": "application/x-bibtex"}
    )
    response.raise_for_status()
    return response.text

# Example
bibtex = doi_to_bibtex("10.48550/arXiv.1706.03762")
print(bibtex)
```

**步骤 4：验证主张**

在为特定主张引用之前，访问论文并确认归属的主张确实出现。

**步骤 5：显式处理失败**

如果你在任何步骤无法验证引用：

```latex
% Option 1: Explicit placeholder
\cite{PLACEHOLDER_smith2023_verify}  % TODO: Could not verify - scientist must confirm

% Option 2: Note in text
... as shown in prior work [CITATION NEEDED - could not verify Smith et al. 2023].
```

**始终通知科学家：**
> "我无法验证以下引用并将它们标记为占位符：
> - Smith 等人 2023 关于奖励黑客 - 在 Semantic Scholar 中找不到
> - Jones 2022 关于缩放定律 - 找到类似论文但作者不同
> 请在提交前验证这些。"

### 总结：引用规则

| 情况 | 行动 |
|------|------|
| 找到论文，获得 DOI，获取了 BibTeX | ✅ 使用该引用 |
| 找到论文，无 DOI | ✅ 使用 arXiv BibTeX 或从论文手动录入 |
| 论文存在但无法获取 BibTeX | ⚠️ 标记占位符，通知科学家 |
| 不确定论文是否存在 | ❌ 标记 `[CITATION NEEDED]`，通知科学家 |
| "我认为有一篇关于 X 的论文" | ❌ **绝不要引用** - 先搜索或标记占位符 |

**🚨 绝不要凭记忆生成 BibTeX——始终通过程序获取。 🚨**

完整 API 文档参见 [references/citation-workflow.md](references/citation-workflow.md)。

---

## 常见问题及解决方案

**问题：摘要太通用**

如果第一句话可以加到任何机器学习论文前面，删除它。从你的具体贡献开始。

**问题：引言超过 1.5 页**

将背景拆分到相关工作。将贡献要点放在前面。方法应在第 2-3 页之前开始。

**问题：实验缺乏明确主张**

在每个实验前添加句子："本实验测试是否 [具体主张]..."

**问题：审稿人发现论文难以理解**

- 添加明确的路标："在本节中，我们展示 X"
- 始终使用一致的术语
- 包含可独立理解的图注

**问题：缺少统计显著性**

始终包含：
- 错误条（说明：标准差或标准误差）
- 运行次数
- 如果比较方法则需统计检验

---

## 审稿人评估标准

审稿人从四个维度评估论文：

| 标准 | 审稿人关注什么 |
|------|---------------|
| **质量** | 技术稳健性，有充分支持的主张 |
| **清晰度** | 清晰的写作，专家可复现 |
| **重要性** | 社区影响，推进理解 |
| **原创性** | 新见解（不要求新方法） |

**评分（NeurIPS 6 分制）：**
- 6：强接收 - 开创性，无瑕疵
- 5：接收 - 技术稳健，高影响
- 4：边缘接收 - 稳健，评估有限
- 3：边缘拒稿 - 稳健但弱点超过优点
- 2：拒稿 - 技术缺陷
- 1：强拒稿 - 已知结果或伦理问题

详细审稿人说明参见 [references/reviewer-guidelines.md](references/reviewer-guidelines.md)。

---

## 表格和图表

### 表格

使用 `booktabs` LaTeX 包制作专业表格：

```latex
\usepackage{booktabs}
\begin{tabular}{lcc}
\toprule
Method & Accuracy ↑ & Latency ↓ \\
\midrule
Baseline & 85.2 & 45ms \\
\textbf{Ours} & \textbf{92.1} & 38ms \\
\bottomrule
\end{tabular}
```

**规则：**
- 每个指标的最佳值加粗
- 包含方向符号（↑ 越高越好，↓ 越低越好）
- 数值列右对齐
- 一致的小数精度

### 图表

- 所有图表和图解使用**矢量图形**（PDF、EPS）
- 仅照片使用**位图**（PNG 600 DPI）
- 使用**色盲友好调色板**（Okabe-Ito 或 Paul Tol）
- 验证**灰度可读性**（8% 的男性有色彩视觉缺陷）
- **图表内无标题**——图注起此功能
- **自包含的图注**——读者应无需正文即可理解

---

## 参考资料和资源

### 参考文档（深入内容）

| 文档 | 内容 |
|------|------|
| [writing-guide.md](references/writing-guide.md) | Gopen & Swan 7 原则，Ethan Perez 微观技巧，用词选择 |
| [citation-workflow.md](references/citation-workflow.md) | 引用 API，Python 代码，BibTeX 管理 |
| [checklists.md](references/checklists.md) | NeurIPS 16 项，ICML，ICLR，ACL 要求 |
| [reviewer-guidelines.md](references/reviewer-guidelines.md) | 评估标准，评分，反驳 |
| [sources.md](references/sources.md) | 所有来源的完整参考书目 |

### LaTeX 模板

`templates/` 目录中的模板：**ICML 2026**、**ICLR 2026**、**NeurIPS 2025**、**ACL/EMNLP**、**AAAI 2026**、**COLM 2025**。

**编译为 PDF：**
- **VS Code/Cursor**：安装 LaTeX Workshop 扩展 + TeX Live → 保存时自动编译
- **命令行**：`latexmk -pdf main.tex` 或 `pdflatex` + `bibtex` 工作流
- **在线**：上传到 [Overleaf](https://overleaf.com)

详细设置说明参见 [templates/README.md](templates/README.md)。

### 关键外部来源

**写作哲学：**
- [Neel Nanda: How to Write ML Papers](https://www.alignmentforum.org/posts/eJGptPbbFPZGLpjsp/highly-opinionated-advice-on-how-to-write-ml-papers) - 叙事，"What/Why/So What"
- [Farquhar: How to Write ML Papers](https://sebastianfarquhar.com/on-research/2024/11/04/how_to_write_ml_papers/) - 5 句摘要
- [Gopen & Swan: Science of Scientific Writing](https://cseweb.ucsd.edu/~swanson/papers/science-of-writing.pdf) - 7 读者期望原则
- [Lipton: Heuristics for Scientific Writing](https://www.approximatelycorrect.com/2018/01/29/heuristics-technical-scientific-writing-machine-learning-perspective/) - 用词选择
- [Perez: Easy Paper Writing Tips](https://ethanperez.net/easy-paper-writing-tips/) - 微观层面清晰度

**API：** [Semantic Scholar](https://api.semanticscholar.org/api-docs/) | [CrossRef](https://www.crossref.org/documentation/retrieve-metadata/rest-api/) | [arXiv](https://info.arxiv.org/help/api/basics.html)

**会议：** [NeurIPS](https://neurips.cc/Conferences/2025/PaperInformation/StyleFiles) | [ICML](https://icml.cc/Conferences/2025/AuthorInstructions) | [ICLR](https://iclr.cc/Conferences/2026/AuthorGuide) | [ACL](https://github.com/acl-org/acl-style-files)

