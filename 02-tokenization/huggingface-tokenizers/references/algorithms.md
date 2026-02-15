# 分词算法深入解析

BPE、WordPiece 和 Unigram 算法的全面解析。

## 字节对编码（BPE）

### 算法概述

BPE 迭代地合并语料库中出现频率最高的 token 对。

**训练过程**：
1. 用所有字符初始化词表
2. 统计所有相邻 token 对的出现频率
3. 将频率最高的 token 对合并为新 token
4. 将新 token 添加到词表
5. 用新 token 更新语料库
6. 重复直到达到目标词表大小

### 分步示例

**语料库**：
```
low: 5
lower: 2
newest: 6
widest: 3
```

**第 1 轮迭代**：
```
统计 token 对：
'e' + 's': 9 (newest: 6, widest: 3)  ← 频率最高
'l' + 'o': 7
'o' + 'w': 7
...

合并：'e' + 's' → 'es'

更新后的语料库：
low: 5
lower: 2
newest: 6 → newes|t: 6
widest: 3 → wides|t: 3

词表：[a-z] + ['es']
```

**第 2 轮迭代**：
```
统计 token 对：
'es' + 't': 9  ← 频率最高
'l' + 'o': 7
...

合并：'es' + 't' → 'est'

更新后的语料库：
low: 5
lower: 2
newest: 6 → new|est: 6
widest: 3 → wid|est: 3

词表：[a-z] + ['es', 'est']
```

**继续直到达到目标词表大小...**

### 使用训练好的 BPE 进行分词

给定词表：`['l', 'o', 'w', 'e', 'r', 'n', 's', 't', 'i', 'd', 'es', 'est', 'lo', 'low', 'ne', 'new', 'newest', 'wi', 'wid', 'widest']`

分词 "lowest"：
```
步骤 1：拆分为字符
['l', 'o', 'w', 'e', 's', 't']

步骤 2：按训练时学习的顺序应用合并
- 合并 'l' + 'o' → 'lo'（如果学习了这个合并）
- 合并 'lo' + 'w' → 'low'（如果学习了）
- 合并 'e' + 's' → 'es'（已学习）
- 合并 'es' + 't' → 'est'（已学习）

最终结果：['low', 'est']
```

### 实现

```python
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

# 初始化
tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = Whitespace()

# 配置训练器
trainer = BpeTrainer(
    vocab_size=1000,
    min_frequency=2,
    special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"]
)

# 训练
corpus = [
    "This is a sample corpus for BPE training.",
    "BPE learns subword units from the training data.",
    # ... 更多句子
]

tokenizer.train_from_iterator(corpus, trainer=trainer)

# 使用
output = tokenizer.encode("This is tokenization")
print(output.tokens)  # ['This', 'is', 'token', 'ization']
```

### 字节级 BPE（GPT-2 变体）

**问题**：标准 BPE 的字符覆盖有限（256+ 个 Unicode 字符）

**解决方案**：在字节级别操作（256 个字节）

```python
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

tokenizer = Tokenizer(BPE())

# 字节级预分词
tokenizer.pre_tokenizer = ByteLevel()
tokenizer.decoder = ByteLevelDecoder()

# 可以处理所有可能的字符，包括表情符号
text = "Hello 🌍 世界"
tokens = tokenizer.encode(text).tokens
```

**优势**：
- 处理任何 Unicode 字符（256 字节覆盖）
- 没有未知 token（最坏情况：字节）
- 被 GPT-2、GPT-3、BART 使用

**权衡**：
- 压缩率略差（字节 vs 字符）
- 非 ASCII 文本需要更多 token

### BPE 变体

**SentencePiece BPE**：
- 语言无关（无预分词）
- 将输入视为原始字节流
- 被 T5、ALBERT、XLNet 使用

**鲁棒 BPE**：
- 训练时使用 dropout（随机跳过合并）
- 推理时更加鲁棒的分词
- 减少对训练数据的过拟合

## WordPiece

### 算法概述

WordPiece 与 BPE 类似，但使用不同的合并选择标准。

**训练过程**：
1. 用所有字符初始化词表
2. 统计所有 token 对的频率
3. 对每个 token 对计算得分：`score = freq(pair) / (freq(first) × freq(second))`
4. 合并得分最高的 token 对
5. 重复直到达到目标词表大小

### 为什么使用不同的评分方式？

**BPE**：合并频率最高的 token 对
- "aa" 出现 100 次 → 高优先级
- 即使 'a' 单独出现 1000 次

**WordPiece**：合并语义相关的 token 对
- "aa" 出现 100 次，'a' 出现 1000 次 → 低得分（100 / (1000 × 1000)）
- "th" 出现 50 次，'t' 出现 60 次，'h' 出现 55 次 → 高得分（50 / (60 × 55)）
- 优先处理那些比预期更常一起出现的 token 对

### 分步示例

**语料库**：
```
low: 5
lower: 2
newest: 6
widest: 3
```

**第 1 轮迭代**：
```
统计频率：
'e': 11 (lower: 2, newest: 6, widest: 3)
's': 9
't': 9
...

统计 token 对：
'e' + 's': 9 (newest: 6, widest: 3)
'es' + 't': 9 (newest: 6, widest: 3)
...

计算得分：
score('e' + 's') = 9 / (11 × 9) = 0.091
score('es' + 't') = 9 / (9 × 9) = 0.111  ← 最高得分
score('l' + 'o') = 7 / (7 × 9) = 0.111   ← 并列

选择：'es' + 't' → 'est'（或并列时选 'lo'）
```

**关键区别**：WordPiece 优先处理罕见组合而非高频组合。

### 使用 WordPiece 分词

给定词表：`['##e', '##s', '##t', 'l', 'o', 'w', 'new', 'est', 'low']`

分词 "lowest"：
```
步骤 1：找到最长匹配前缀
'lowest' → 'low'（匹配）

步骤 2：为剩余部分找到最长匹配
'est' → 'est'（匹配）

最终结果：['low', 'est']
```

**如果没有匹配**：
```
分词 "unknownword"：
'unknownword' → 无匹配
'unknown' → 无匹配
'unkn' → 无匹配
'un' → 无匹配
'u' → 无匹配
→ [UNK]
```

### 实现

```python
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.trainers import WordPieceTrainer
from tokenizers.normalizers import BertNormalizer
from tokenizers.pre_tokenizers import BertPreTokenizer

# 初始化 BERT 风格分词器
tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))

# 归一化（小写、去除重音）
tokenizer.normalizer = BertNormalizer(lowercase=True)

# 预分词（空格 + 标点）
tokenizer.pre_tokenizer = BertPreTokenizer()

# 配置训练器
trainer = WordPieceTrainer(
    vocab_size=30522,  # BERT 词表大小
    min_frequency=2,
    special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"],
    continuing_subword_prefix="##"  # BERT 使用 ##
)

# 训练
tokenizer.train_from_iterator(corpus, trainer=trainer)

# 使用
output = tokenizer.encode("Tokenization works great!")
print(output.tokens)  # ['token', '##ization', 'works', 'great', '!']
```

### 子词前缀

**BERT 使用 `##` 前缀**：
```
"unbelievable" → ['un', '##believ', '##able']
```

**为什么？**
- 表示该 token 是延续部分
- 允许重建：移除 ##，拼接
- 帮助模型区分词边界

### WordPiece 优势

**语义合并**：
- 优先处理有意义的组合
- "qu" 得分高（总是在一起）
- "qx" 得分低（罕见组合）

**更适合形态学**：
- 捕获词缀：un-、-ing、-ed
- 保留词干

**权衡**：
- 训练比 BPE 慢
- 需要更多内存（存储词表而非合并规则）
- 原始实现不开源（HF 重新实现）

## Unigram

### 算法概述

Unigram 反向工作：从大词表开始，逐步移除 token。

**训练过程**：
1. 用大词表初始化（所有子串）
2. 估计每个 token 的概率（基于频率）
3. 对每个 token，计算移除后的损失增量
4. 移除对损失影响最小的 10-20% token
5. 重新估计概率
6. 重复直到达到目标词表大小

### 概率分词

**Unigram 假设**：每个 token 是独立的。

给定带概率的词表：
```
P('low') = 0.02
P('l') = 0.01
P('o') = 0.015
P('w') = 0.01
P('est') = 0.03
P('e') = 0.02
P('s') = 0.015
P('t') = 0.015
```

分词 "lowest"：
```
选项 1：['low', 'est']
P = P('low') × P('est') = 0.02 × 0.03 = 0.0006

选项 2：['l', 'o', 'w', 'est']
P = 0.01 × 0.015 × 0.01 × 0.03 = 0.000000045

选项 3：['low', 'e', 's', 't']
P = 0.02 × 0.02 × 0.015 × 0.015 = 0.0000009

选择选项 1（概率最高）
```

### 维特比算法

寻找最佳分词方案代价昂贵（指数级可能性）。

**维特比算法**（动态规划）：
```python
def tokenize_viterbi(word, vocab, probs):
    n = len(word)
    # dp[i] = (best_prob, best_tokens) for word[:i]
    dp = [{} for _ in range(n + 1)]
    dp[0] = (0.0, [])  # 对数概率

    for i in range(1, n + 1):
        best_prob = float('-inf')
        best_tokens = []

        # 尝试所有可能的最后一个 token
        for j in range(i):
            token = word[j:i]
            if token in vocab:
                prob = dp[j][0] + log(probs[token])
                if prob > best_prob:
                    best_prob = prob
                    best_tokens = dp[j][1] + [token]

        dp[i] = (best_prob, best_tokens)

    return dp[n][1]
```

**时间复杂度**：O(n² × vocab_size) vs 暴力搜索 O(2^n)

### 实现

```python
from tokenizers import Tokenizer
from tokenizers.models import Unigram
from tokenizers.trainers import UnigramTrainer

# 初始化
tokenizer = Tokenizer(Unigram())

# 配置训练器
trainer = UnigramTrainer(
    vocab_size=8000,
    special_tokens=["<unk>", "<s>", "</s>"],
    unk_token="<unk>",
    max_piece_length=16,      # 最大 token 长度
    n_sub_iterations=2,       # EM 迭代次数
    shrinking_factor=0.75     # 每轮移除 25%
)

# 训练
tokenizer.train_from_iterator(corpus, trainer=trainer)

# 使用
output = tokenizer.encode("Tokenization with Unigram")
print(output.tokens)  # ['▁Token', 'ization', '▁with', '▁Un', 'igram']
```

### Unigram 优势

**概率性**：
- 多种有效的分词方案
- 可以采样不同的分词结果（数据增强）

**子词正则化**：
```python
# 采样不同的分词方案
for _ in range(3):
    tokens = tokenizer.encode("tokenization", is_pretokenized=False).tokens
    print(tokens)

# 输出（每次不同）：
# ['token', 'ization']
# ['tok', 'en', 'ization']
# ['token', 'iz', 'ation']
```

**语言无关**：
- 不需要词边界
- 适用于 CJK 语言（中文、日文、韩文）
- 将输入视为字符流

**权衡**：
- 训练较慢（EM 算法）
- 超参数更多
- 模型更大（存储概率）

## 算法对比

### 训练速度

| 算法       | 小型（10MB） | 中型（100MB） | 大型（1GB） |
|------------|--------------|---------------|-------------|
| BPE        | 10-15 秒     | 1-2 分钟      | 10-20 分钟  |
| WordPiece  | 15-20 秒     | 2-3 分钟      | 15-30 分钟  |
| Unigram    | 20-30 秒     | 3-5 分钟      | 30-60 分钟  |

**测试环境**：16 核 CPU，30k 词表

### 分词质量

在英文维基百科上测试（困惑度测量）：

| 算法       | 词表大小 | Token/词 | 未知率 |
|------------|----------|----------|--------|
| BPE        | 30k      | 1.3      | 0.5%   |
| WordPiece  | 30k      | 1.2      | 1.2%   |
| Unigram    | 8k       | 1.5      | 0.3%   |

**关键观察**：
- WordPiece：压缩率略好
- BPE：未知率更低
- Unigram：最小词表，覆盖良好

### 压缩率

每个 token 的字符数（越高 = 压缩越好）：

| 语言   | BPE（30k）| WordPiece（30k）| Unigram（8k）|
|--------|-----------|-----------------|--------------|
| 英文   | 4.2       | 4.5             | 3.8          |
| 中文   | 2.1       | 2.3             | 2.5          |
| 阿拉伯文| 3.5      | 3.8             | 3.2          |

**各语言最佳选择**：
- 英文：WordPiece
- 中文：Unigram（语言无关）
- 阿拉伯文：WordPiece

### 使用场景推荐

**BPE** - 最适合：
- 英文语言模型
- 代码（处理符号能力强）
- 需要快速训练
- **模型**：GPT-2、GPT-3、RoBERTa、BART

**WordPiece** - 最适合：
- 掩码语言建模（BERT 风格）
- 形态丰富的语言
- 语义理解任务
- **模型**：BERT、DistilBERT、ELECTRA

**Unigram** - 最适合：
- 多语言模型
- 没有词边界的语言（CJK）
- 通过子词正则化进行数据增强
- **模型**：T5、ALBERT、XLNet（通过 SentencePiece）

## 高级主题

### 处理罕见词

**BPE 方式**：
```
"antidisestablishmentarianism"
→ ['anti', 'dis', 'establish', 'ment', 'arian', 'ism']
```

**WordPiece 方式**：
```
"antidisestablishmentarianism"
→ ['anti', '##dis', '##establish', '##ment', '##arian', '##ism']
```

**Unigram 方式**：
```
"antidisestablishmentarianism"
→ ['▁anti', 'dis', 'establish', 'ment', 'arian', 'ism']
```

### 处理数字

**挑战**：无限的数字组合

**BPE 解决方案**：字节级（处理任意数字序列）
```python
tokenizer = Tokenizer(BPE())
tokenizer.pre_tokenizer = ByteLevel()

# 处理任意数字
"123456789" → 字节级 token
```

**WordPiece 解决方案**：数字预分词
```python
from tokenizers.pre_tokenizers import Digits

# 单独拆分数字或作为组
tokenizer.pre_tokenizer = Digits(individual_digits=True)

"123" → ['1', '2', '3']
```

**Unigram 解决方案**：学习常见数字模式
```python
# 训练时学习模式
"2023" → ['202', '3'] 或 ['20', '23']
```

### 处理大小写敏感

**小写（BERT）**：
```python
from tokenizers.normalizers import Lowercase

tokenizer.normalizer = Lowercase()

"Hello WORLD" → "hello world" → ['hello', 'world']
```

**保留大小写（GPT-2）**：
```python
# 不进行大小写归一化
tokenizer.normalizer = None

"Hello WORLD" → ['Hello', 'WORLD']
```

**区分大小写 token（RoBERTa）**：
```python
# 为不同大小写学习单独的 token
词表：['Hello', 'hello', 'HELLO', 'world', 'WORLD']
```

### 处理表情符号和特殊字符

**字节级（GPT-2）**：
```python
tokenizer.pre_tokenizer = ByteLevel()

"Hello 🌍 👋" → 字节级表示（始终有效）
```

**Unicode 归一化**：
```python
from tokenizers.normalizers import NFKC

tokenizer.normalizer = NFKC()

"é"（组合形式）↔ "é"（分解形式）→ 归一化为一种形式
```

## 故障排除

### 问题：子词拆分不佳

**症状**：
```
"running" → ['r', 'u', 'n', 'n', 'i', 'n', 'g']  （过于细粒度）
```

**解决方案**：
1. 增加词表大小
2. 训练更长时间（更多合并迭代）
3. 降低 `min_frequency` 阈值

### 问题：未知 token 过多

**症状**：
```
5% 的 token 是 [UNK]
```

**解决方案**：
1. 增加词表大小
2. 使用字节级 BPE（不可能有 UNK）
3. 确保训练语料库具有代表性

### 问题：分词不一致

**症状**：
```
"running" → ['run', 'ning']
"runner" → ['r', 'u', 'n', 'n', 'e', 'r']
```

**解决方案**：
1. 检查归一化一致性
2. 确保预分词是确定性的
3. 使用 Unigram 处理概率性变化

## 最佳实践

1. **匹配算法与模型架构**：
   - BERT 风格 → WordPiece
   - GPT 风格 → BPE
   - T5 风格 → Unigram

2. **多语言使用字节级**：
   - 处理任何 Unicode
   - 没有未知 token

3. **在代表性数据上测试**：
   - 测量压缩率
   - 检查未知 token 率
   - 检查样本分词结果

4. **版本控制分词器**：
   - 与模型一起保存
   - 记录特殊 token
   - 跟踪词表变化
