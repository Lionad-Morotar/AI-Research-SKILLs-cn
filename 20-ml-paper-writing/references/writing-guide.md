# ML 论文写作理念与最佳实践

本文档汇总了来自知名 ML 研究者的写作建议，包括 Neel Nanda、Andrej Karpathy、Sebastian Farquhar、Zachary Lipton 和 Jacob Steinhardt。

---

## 目录

- [叙事原则](#叙事原则)
- [时间分配](#时间分配)
- [摘要写作公式](#摘要写作公式)
- [引言结构](#引言结构)
- [句子级清晰度](#句子级清晰度)
- [用词与精确性](#用词与精确性)
- [数学写作](#数学写作)
- [图表设计](#图表设计)
- [应避免的常见错误](#应避免的常见错误)

---

## 叙事原则

### 来自 Neel Nanda

"一篇论文是一个简短、严谨、基于证据的技术故事，带有读者关心的收获。"

叙事依赖于三个支柱，在引言结束时必须非常清晰：

**"是什么"**：一到三个符合连贯主题的具体新颖声明。像"我们研究 X"这样模糊的贡献会立即失败——审稿人需要精确、可证伪的声明。

**"为什么"**：令人信服地支持这些声明的严谨实证证据，包括诚实调优的强基线，以及能区分竞争假设而非仅仅展示"不错结果"的实验。

**"那又怎样"**：为什么读者应该关心，将你的贡献与社区认可的重要问题联系起来。

### 来自 Andrej Karpathy

"一篇论文不是你报告的随机实验集合。论文销售的是以前不存在或不明显的一件事。整篇论文都围绕这个核心贡献以手术般的精确度组织。"

无论你是在展示新架构、理论结果，还是对现有方法的改进理解，这都适用——NeurIPS 明确指出"原创性不一定需要全新的方法"。

**实践意义**：如果你不能用一句话陈述你的贡献，你还没有一篇论文。其他一切——实验、相关工作、讨论——都只是为了支持那个核心声明而存在。

---

## 时间分配

### 来自 Neel Nanda

在以下每一项上花费**大约相同的时间**：
1. 摘要
2. 引言
3. 图表
4. 其他所有内容加起来

这不是夸张——大多数审稿人在到达方法部分之前就形成了初步判断。读者以可预测的模式接触你的论文：**标题 → 摘要 → 引言 → 图表 → 可能是其余部分。**

### 审稿人阅读模式

对审稿人行为的研究表明：
- 摘要 100% 被阅读
- 引言被 90%+ 的审稿人略读
- 大多数审稿人在方法之前先看图表
- 只有在建立兴趣后才阅读完整方法

**含义**：前置论文的价值。不要埋没贡献。

---

## 摘要写作公式

### Sebastian Farquhar 的 5 句公式

1. **你实现了什么**："我们引入..."、"我们证明..."、"我们展示..."
2. **为什么这很难且重要**
3. **你怎么做到的**（带专家关键词以便发现）
4. **你有什么证据**
5. **你最了不起的数字/结果**

### 示例（好摘要）

```
We prove that gradient descent on overparameterized neural networks
converges to global minima at a linear rate. [What]
This resolves a fundamental question about why deep learning works
despite non-convex optimization landscapes. [Why hard/important]
Our proof relies on showing that the Neural Tangent Kernel remains
approximately constant during training, reducing the problem to
kernel regression. [How with keywords]
We validate our theory on CIFAR-10 and ImageNet, showing that
predicted convergence rates match experiments within 5%. [Evidence]
This is the first polynomial-time convergence guarantee for
networks with practical depth and width. [Remarkable result]
```
（译文：我们证明了过参数化神经网络上的梯度下降以线性速率收敛到全局最小值。[是什么] 这解决了一个关于深度学习为何在非凸优化景观下仍然有效的根本问题。[为什么难/重要] 我们的证明依赖于展示神经正切核在训练过程中保持近似恒定，将问题简化为核回归。[怎么做，带关键词] 我们在 CIFAR-10 和 ImageNet 上验证了我们的理论，表明预测的收敛率与实验相差在 5% 以内。[证据] 这是首个对具有实际深度和宽度的网络的多项式时间收敛保证。[了不起的结果]）

### 应避免的内容

来自 Zachary Lipton："如果第一句话可以加到任何 ML 论文前面，删掉它。"

**删除这些开头**：
- "Large language models have achieved remarkable success..."
- "Deep learning has revolutionized..."
- "In recent years, neural networks have..."

**改为从你的具体贡献开始。**

---

## 引言结构

### 要求

- **最多 1-1.5 页**（双栏格式）
- **方法部分应在第 2-3 页开始**
- 必须包含 **2-4 个贡献要点**（每个最多 1-2 行）

### 结构模板

```markdown
1. 开场钩子（2-3 句）
   - 陈述论文解决的问题
   - 为什么它现在很重要

2. 背景/挑战（1 段）
   - 这个问题难在哪里？
   - 其他人尝试了什么？为什么不够？

3. 你的方法（1 段）
   - 你有什么不同的做法？
   - 使你的贡献成为可能的关键洞见

4. 贡献要点（2-4 项）
   - 具体且可证伪
   - 每点：最多 1-2 行

5. 结果预览（2-3 句）
   - 最令人印象深刻的数字
   - 评估范围

6. 论文组织（可选，1-2 句）
   - "第 2 节呈现...第 3 节描述..."
```

### 贡献要点：好 vs 坏

**好：**
- 我们证明 X 在假设 Y 下以 O(n log n) 时间收敛
- 我们引入 Z，一种 3 层架构，将内存减少 40%
- 我们展示 A 在基准 C 上比 B 高 15%

**坏：**
- 我们研究 X 问题（不是贡献）
- 我们提供大量实验（太模糊）
- 我们对该领域做出多项贡献（什么都没说）

---

## 句子级清晰度

### 来自 Gopen & Swan："科学写作的科学"

George Gopen 和 Judith Swan 1990 年的开创性论文确立，**读者对信息在散文中出现的位置有结构性期望**。违反这些期望会迫使读者把精力花在结构上而非内容上。

> "如果读者要理解作者的意思，作者必须理解读者需要什么。"

#### 读者期望的 7 条原则

**原则 1：主谓接近**

保持语法主语和动词靠近在一起。任何插入的内容都会被读作较不重要的打断。

**弱**："The model, which was trained on 100M tokens and fine-tuned on domain-specific data using LoRA with rank 16, achieves state-of-the-art results"

**强**："The model achieves state-of-the-art results after training on 100M tokens and fine-tuning with LoRA (rank 16)"

**原则 2：强调位置（好戏在后头）**

读者自然会强调**句子的最后几个词**。把最重要的信息放在那里。

**弱**："Accuracy improves by 15% when using attention"
**强**："When using attention, accuracy improves by **15%**"

**原则 3：主题位置（先来后到）**

句子的开头建立视角。把"谁的故事"元素放在前面——读者期望句子是关于最先出现的人或物的。

**弱**："A novel attention mechanism that computes alignment scores is introduced"
**强**："To address the alignment problem, we introduce a novel attention mechanism"

**原则 4：先旧后新**

把熟悉信息（旧）放在主题位置以向后连接；把新信息放在强调位置以突出。

**弱**："Sparse attention was introduced by Child et al. The quadratic complexity of standard attention motivates this work."
**强**："Standard attention has quadratic complexity. To address this, Child et al. introduced sparse attention."

**原则 5：一个单元一个功能**

每个话语单元（句子、段落、章节）应该服务单一功能。如果你有两个观点，用两个单元。

**原则 6：用动词表达动作**

在动词中表达每个句子的动作，而不是在名词化的名词中。

**弱**："We performed an analysis of the results"（名词化）
**强**："We analyzed the results"（动作在动词中）

**原则 7：新信息前先提供背景**

在要求读者考虑任何新内容之前提供背景。这适用于所有层面——句子、段落、章节。

**弱**："Equation 3 shows that convergence is guaranteed when the learning rate satisfies..."
**强**："For convergence to be guaranteed, the learning rate must satisfy the condition in Equation 3..."

#### 总结表

| 原则 | 规则 | 记忆口诀 |
|------|------|----------|
| 主谓接近 | 保持主语和动词靠近 | "不要打断自己" |
| 强调位置 | 强调在句末 | "好戏在后头" |
| 主题位置 | 背景在句首 | "先来后到" |
| 先旧后新 | 熟悉 → 不熟悉 | "在已知基础上构建" |
| 一个单元一个功能 | 每段 = 一个观点 | "一个容器一个想法" |
| 动作在动词 | 用动词，不用名词化 | "动词做事，名词坐着" |
| 新信息前先背景 | 展示前先解释 | "先搭台再唱戏" |

---

---

## 微观层面写作技巧

### 来自 Ethan Perez（Anthropic）

这些实用的微观层面技巧在句子和单词层面提高清晰度。

#### 代词管理

**尽量减少代词**（"this"、"it"、"these"、"that"）。当必须使用代词时，将它们作为带名词的形容词使用：

**弱**："This shows that the model converges."
**强**："This result shows that the model converges."

**弱**："It improves performance."
**强**："This modification improves performance."

#### 动词位置

**将动词放在句子早期**以便更好地解析：

**弱**："The gradient, after being computed and normalized, updates the weights."
**强**："The gradient updates the weights after being computed and normalized."

#### 撇号展开

转换所有格结构以提高清晰度：

**原始**："X's Y" → **展开后**："The Y of X"

**之前**："The model's accuracy on the test set"
**之后**："The accuracy of the model on the test set"

这不总是更好，但当句子感觉笨拙时，尝试展开。

#### 应删除的词

在几乎所有情况下删除这些填充词：
- "actually"
- "a bit"
- "fortunately" / "unfortunately"
- "very" / "really"
- "quite"
- "basically"
- "essentially"
- 过多的连接词（不需要时的"however"、"moreover"、"furthermore"）

#### 句子构建规则

1. **一句一意**——如果难以在一句话中表达一个想法，它需要两句
2. **无重复声音**——避免同一句中有相似发音的词
3. **每句增加信息**——删除仅重述的句子
4. **始终使用主动语态**——指定执行者（"We find..."而非"It is found..."）
5. **展开缩写**——"don't" → "do not"以保持正式

#### 段落架构

- **第一句**：清晰陈述观点
- **中间句**：用证据支持
- **最后一句**：强化或过渡

不要把关键信息埋在段落中间。

---

## 用词与精确性

### 来自 Zachary Lipton

**消除模糊措辞**，除非存在真正的不确定性：
- 删除"may"和"can"，除非必要
- "provides *very* tight approximation" 滴漏着不安全感
- "provides tight approximation" 显示自信

**避免空洞的强化词**：
- 删除：very、extremely、highly、significantly（除非是统计学上的）
- 这些词传递的是不安全感，而非强度

### 来自 Jacob Steinhardt

**精确优于简洁**：用具体的词替换模糊的词。

| 模糊 | 具体 |
|------|------|
| performance | accuracy、latency、throughput |
| improves | 准确率提高 X%，延迟降低 Y |
| large | 1B 参数、100M token |
| fast | 3 倍速度、50ms 延迟 |
| good results | 92% 准确率、0.85 F1 |

**一致的术语**：用不同的词指代同一概念会造成混淆。

**选择一个并坚持使用**：
- "model" vs "network" vs "architecture"
- "training" vs "learning" vs "optimization"
- "sample" vs "example" vs "instance"

### 词汇信号

**避免传递增量工作的词**：
- 永远不要用："combine"、"modify"、"expand"、"extend"
- 改用："develop"、"propose"、"introduce"

**为什么**："We combine X and Y"听起来像是你把两个现有想法钉在一起。"We develop a method that leverages X for Y"听起来像是真正的贡献。

---

## 数学写作

### 来自 Ethan Perez

**展开撇号**以提高清晰度：
- 弱："X's Y"
- 强："The Y of X"

示例："the model's accuracy" → "the accuracy of the model"

### 一般原则

1. **在定理前正式陈述所有假设**
2. **在证明旁提供直观解释**
3. **全篇使用一致的符号**
4. **首次使用时定义符号**

### 符号约定

```latex
% 标量：小写斜体
$x$, $y$, $\alpha$, $\beta$

% 向量：小写粗体
$\mathbf{x}$, $\mathbf{v}$

% 矩阵：大写粗体
$\mathbf{W}$, $\mathbf{X}$

% 集合：大写花体
$\mathcal{X}$, $\mathcal{D}$

% 函数：命名函数使用正体
$\mathrm{softmax}$, $\mathrm{ReLU}$
```

---

## 图表设计

### 来自 Neel Nanda

即使读者跳过正文，图表也应该讲述一个连贯的故事。许多读者确实会先跳过正文。

### 设计原则

1. **图 1 至关重要**：通常是读者在摘要后首先看的东西
2. **自成一体标题**：读者应该能不看正文就理解图表
3. **图内无标题**：标题承担此功能（ICML/NeurIPS 规则）
4. **矢量图形**：图表使用 PDF/EPS，仅照片使用 PNG（600 DPI）

### 无障碍要求

8% 的男性有色彩视觉缺陷。你的图表必须对他们可用。

**解决方案**：
- 使用色盲安全调色板：Okabe-Ito 或 Paul Tol
- 避免红绿组合
- 验证图表在灰度下可用
- 除了颜色外使用不同的线型（实线、虚线、点线）

### 工具

```python
# SciencePlots：出版就绪的样式
import matplotlib.pyplot as plt
plt.style.use(['science', 'ieee'])

# 或 Nature 样式
plt.style.use(['science', 'nature'])
```

---

## 应避免的常见错误

### 结构错误

| 错误 | 解决方案 |
|------|----------|
| 引言太长（>1.5 页） | 将背景移至相关工作 |
| 方法被埋没（第 3 页后） | 前置贡献，删减引言 |
| 缺少贡献要点 | 添加 2-4 个具体、可证伪的声明 |
| 没有明确声明的实验 | 陈述每个实验测试什么 |

### 写作错误

| 错误 | 解决方案 |
|------|----------|
| 通用摘要开头 | 从你的具体贡献开始 |
| 术语不一致 | 每个概念选一个词 |
| 被动语态过度使用 | 使用主动语态："We show"而非"It is shown" |
| 到处模糊措辞 | 除非真正不确定，否则要自信 |

### 图表错误

| 错误 | 解决方案 |
|------|----------|
| 图表使用位图 | 使用矢量（PDF/EPS） |
| 红绿配色方案 | 使用色盲安全调色板 |
| 图内有标题 | 把标题放在标题中 |
| 标题需要正文 | 使标题自成一体 |

### 引用错误

| 错误 | 解决方案 |
|------|----------|
| 按论文罗列相关工作 | 按方法论组织 |
| 缺少相关引用 | 审稿人是论文作者——慷慨引用 |
| AI 生成的引用 | 始终通过 API 验证 |
| 引用格式不一致 | 使用 BibLaTeX 配合一致的键 |

---

## 提交前清单

提交前，验证：

**叙事**：
- [ ] 能用一句话陈述贡献
- [ ] 三个支柱（是什么/为什么/那又怎样）在引言中清晰
- [ ] 每个实验支持一个具体声明

**结构**：
- [ ] 摘要遵循 5 句公式
- [ ] 引言不超过 1.5 页
- [ ] 方法在第 2-3 页开始
- [ ] 包含 2-4 个贡献要点
- [ ] 有局限性章节

**写作**：
- [ ] 全文术语一致
- [ ] 无通用开头句
- [ ] 已删除不必要的模糊措辞
- [ ] 所有图表有自成一体标题

**技术内容**：
- [ ] 所有引用通过 API 验证
- [ ] 包含误差棒及其方法论
- [ ] 已记录计算资源
- [ ] 已声明代码/数据可用性
