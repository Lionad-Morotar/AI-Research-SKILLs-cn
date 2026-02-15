# 训练自定义分词器

从头训练分词器的完整指南。

## 训练工作流

### 步骤 1：选择分词算法

**决策树**：
- **GPT 风格模型** → BPE
- **BERT 风格模型** → WordPiece
- **多语言/无词边界** → Unigram

### 步骤 2：准备训练数据

```python
# 方式 1：从文件
files = ["train.txt", "validation.txt"]

# 方式 2：从 Python 列表
texts = [
    "This is the first sentence.",
    "This is the second sentence.",
    # ... 更多文本
]

# 方式 3：从数据集迭代器
from datasets import load_dataset

dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")

def batch_iterator(batch_size=1000):
    for i in range(0, len(dataset), batch_size):
        yield dataset[i:i + batch_size]["text"]
```

### 步骤 3：初始化分词器

**BPE 示例**：
```python
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

tokenizer = Tokenizer(BPE())
tokenizer.pre_tokenizer = ByteLevel()
tokenizer.decoder = ByteLevelDecoder()

trainer = BpeTrainer(
    vocab_size=50000,
    min_frequency=2,
    special_tokens=["<|endoftext|>", "<|padding|>"],
    show_progress=True
)
```

**WordPiece 示例**：
```python
from tokenizers.models import WordPiece
from tokenizers.trainers import WordPieceTrainer
from tokenizers.normalizers import BertNormalizer
from tokenizers.pre_tokenizers import BertPreTokenizer

tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
tokenizer.normalizer = BertNormalizer(lowercase=True)
tokenizer.pre_tokenizer = BertPreTokenizer()

trainer = WordPieceTrainer(
    vocab_size=30522,
    min_frequency=2,
    special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"],
    continuing_subword_prefix="##",
    show_progress=True
)
```

**Unigram 示例**：
```python
from tokenizers.models import Unigram
from tokenizers.trainers import UnigramTrainer

tokenizer = Tokenizer(Unigram())

trainer = UnigramTrainer(
    vocab_size=8000,
    special_tokens=["<unk>", "<s>", "</s>", "<pad>"],
    unk_token="<unk>",
    show_progress=True
)
```

### 步骤 4：训练

```python
# 从文件
tokenizer.train(files=files, trainer=trainer)

# 从迭代器（推荐用于大型数据集）
tokenizer.train_from_iterator(
    batch_iterator(),
    trainer=trainer,
    length=len(dataset)  # 可选，用于进度条
)
```

**训练时间**（16 核 CPU 上训练 30k 词汇表）：
- 10 MB：15-30 秒
- 100 MB：1-3 分钟
- 1 GB：15-30 分钟
- 10 GB：2-4 小时

### 步骤 5：添加后处理

```python
from tokenizers.processors import TemplateProcessing

# BERT 风格
tokenizer.post_processor = TemplateProcessing(
    single="[CLS] $A [SEP]",
    pair="[CLS] $A [SEP] $B [SEP]",
    special_tokens=[
        ("[CLS]", tokenizer.token_to_id("[CLS]")),
        ("[SEP]", tokenizer.token_to_id("[SEP]")),
    ],
)

# GPT-2 风格
tokenizer.post_processor = TemplateProcessing(
    single="$A <|endoftext|>",
    special_tokens=[
        ("<|endoftext|>", tokenizer.token_to_id("<|endoftext|>")),
    ],
)
```

### 步骤 6：保存

```python
# 保存为 JSON
tokenizer.save("my-tokenizer.json")

# 保存到目录（用于 transformers）
tokenizer.save("my-tokenizer-dir/tokenizer.json")

# 转换为 transformers 格式
from transformers import PreTrainedTokenizerFast

transformers_tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=tokenizer,
    unk_token="[UNK]",
    pad_token="[PAD]",
    cls_token="[CLS]",
    sep_token="[SEP]",
    mask_token="[MASK]"
)

transformers_tokenizer.save_pretrained("my-tokenizer-dir")
```

## 训练器配置

### BpeTrainer 参数

```python
from tokenizers.trainers import BpeTrainer

trainer = BpeTrainer(
    vocab_size=30000,              # 目标词汇表大小
    min_frequency=2,               # 合并的最小频率
    special_tokens=["[UNK]"],      # 特殊标记（首先添加）
    limit_alphabet=1000,           # 限制初始字母表大小
    initial_alphabet=[],           # 预定义的初始字符
    show_progress=True,            # 显示进度条
    continuing_subword_prefix="",  # 连续子词的前缀
    end_of_word_suffix=""          # 词尾后缀
)
```

**参数调优**：
- **vocab_size**：英语从 30k 开始，多语言从 50k 开始
- **min_frequency**：大型语料库用 2-5，小型用 1
- **limit_alphabet**：非英语语言减少此值（CJK 语言）

### WordPieceTrainer 参数

```python
from tokenizers.trainers import WordPieceTrainer

trainer = WordPieceTrainer(
    vocab_size=30522,              # BERT 使用 30,522
    min_frequency=2,
    special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"],
    limit_alphabet=1000,
    continuing_subword_prefix="##", # BERT 风格前缀
    show_progress=True
)
```

### UnigramTrainer 参数

```python
from tokenizers.trainers import UnigramTrainer

trainer = UnigramTrainer(
    vocab_size=8000,               # 通常比 BPE/WordPiece 小
    special_tokens=["<unk>", "<s>", "</s>"],
    unk_token="<unk>",
    max_piece_length=16,           # 最大 token 长度
    n_sub_iterations=2,            # EM 算法迭代次数
    shrinking_factor=0.75,         # 词汇表缩减率
    show_progress=True
)
```

## 从大型数据集训练

### 内存高效训练

```python
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

# 加载数据集
dataset = load_dataset("wikipedia", "20220301.en", split="train", streaming=True)

# 创建迭代器（批量产出）
def batch_iterator(batch_size=1000):
    batch = []
    for sample in dataset:
        batch.append(sample["text"])
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch

# 初始化分词器
tokenizer = Tokenizer(BPE())
trainer = BpeTrainer(vocab_size=50000, special_tokens=["<|endoftext|>"])

# 训练（内存高效 - 流式传输数据）
tokenizer.train_from_iterator(
    batch_iterator(),
    trainer=trainer
)
```

**内存使用**：约 200 MB（对比加载完整数据集需要 10+ GB）

### 多文件训练

```python
import glob

# 查找所有训练文件
files = glob.glob("data/train/*.txt")
print(f"在 {len(files)} 个文件上训练")

# 在所有文件上训练
tokenizer.train(files=files, trainer=trainer)
```

### 并行训练（多进程）

```python
from multiprocessing import Pool, cpu_count
import os

def train_shard(shard_files):
    """在文件分片上训练分词器。"""
    tokenizer = Tokenizer(BPE())
    trainer = BpeTrainer(vocab_size=50000)
    tokenizer.train(files=shard_files, trainer=trainer)
    return tokenizer.get_vocab()

# 将文件拆分为分片
num_shards = cpu_count()
file_shards = [files[i::num_shards] for i in range(num_shards)]

# 并行训练分片
with Pool(num_shards) as pool:
    vocab_shards = pool.map(train_shard, file_shards)

# 合并词汇表（需要自定义逻辑）
# 这是一个简化示例 - 实际实现需要智能合并
final_vocab = {}
for vocab in vocab_shards:
    final_vocab.update(vocab)
```

## 领域特定分词器

### 代码分词器

```python
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.normalizers import Sequence, NFC

# 代码优化配置
tokenizer = Tokenizer(BPE())

# 最小化规范化（保留大小写、空白）
tokenizer.normalizer = NFC()  # 仅规范化 Unicode

# 字节级预分词（处理所有字符）
tokenizer.pre_tokenizer = ByteLevel()

# 在代码语料库上训练
trainer = BpeTrainer(
    vocab_size=50000,
    special_tokens=["<|endoftext|>", "<|pad|>"],
    min_frequency=2
)

tokenizer.train(files=["code_corpus.txt"], trainer=trainer)
```

### 医学/科学分词器

```python
# 保留大小写和特殊字符
from tokenizers.normalizers import NFKC
from tokenizers.pre_tokenizers import Whitespace, Punctuation, Sequence

tokenizer = Tokenizer(BPE())

# 最小化规范化
tokenizer.normalizer = NFKC()

# 保留医学术语
tokenizer.pre_tokenizer = Sequence([
    Whitespace(),
    Punctuation(behavior="isolated")  # 保持标点符号独立
])

trainer = BpeTrainer(
    vocab_size=50000,
    special_tokens=["[UNK]", "[CLS]", "[SEP]"],
    min_frequency=3  # 对罕见医学术语使用更高阈值
)

tokenizer.train(files=["pubmed_corpus.txt"], trainer=trainer)
```

### 多语言分词器

```python
# 处理多种文字
from tokenizers.normalizers import NFKC, Lowercase, Sequence

tokenizer = Tokenizer(BPE())

# 规范化但不大写转换（保留文字差异）
tokenizer.normalizer = NFKC()

# 字节级处理所有 Unicode
from tokenizers.pre_tokenizers import ByteLevel
tokenizer.pre_tokenizer = ByteLevel()

trainer = BpeTrainer(
    vocab_size=100000,  # 多语言需要更大的词汇表
    special_tokens=["<unk>", "<s>", "</s>"],
    limit_alphabet=None  # 无限制（处理所有文字）
)

# 在多语言语料库上训练
tokenizer.train(files=["multilingual_corpus.txt"], trainer=trainer)
```

## 词汇表大小选择

### 按任务指南

| 任务                   | 推荐词汇表大小        | 理由 |
|------------------------|----------------------|------|
| 英语（单语）           | 30,000 - 50,000      | 平衡覆盖 |
| 多语言                 | 50,000 - 250,000     | 更多语言 = 更多 token |
| 代码                   | 30,000 - 50,000      | 与英语类似 |
| 领域特定               | 10,000 - 30,000      | 更小、专注的词汇表 |
| 字符级任务             | 1,000 - 5,000        | 仅字符 + 子词 |

### 词汇表大小影响

**小词汇表（10k）**：
- 优点：训练更快，模型更小，内存更少
- 缺点：每句更多 token，OOV 处理更差

**中等词汇表（30k-50k）**：
- 优点：良好平衡，标准选择
- 缺点：无（推荐默认值）

**大词汇表（100k+）**：
- 优点：每句更少 token，更好 OOV
- 缺点：训练更慢，嵌入表更大

### 经验测试

```python
# 用不同词汇表大小训练多个分词器
vocab_sizes = [10000, 30000, 50000, 100000]

for vocab_size in vocab_sizes:
    tokenizer = Tokenizer(BPE())
    trainer = BpeTrainer(vocab_size=vocab_size)
    tokenizer.train(files=["sample.txt"], trainer=trainer)

    # 在测试集上评估
    test_text = "Test sentence for evaluation..."
    tokens = tokenizer.encode(test_text).ids

    print(f"词汇表: {vocab_size:6d} | Token数: {len(tokens):3d} | 平均: {len(test_text)/len(tokens):.2f} 字符/token")

# 示例输出：
# 词汇表:  10000 | Token数:  12 | 平均: 2.33 字符/token
# 词汇表:  30000 | Token数:   8 | 平均: 3.50 字符/token
# 词汇表:  50000 | Token数:   7 | 平均: 4.00 字符/token
# 词汇表: 100000 | Token数:   6 | 平均: 4.67 字符/token
```

## 测试分词器质量

### 覆盖率测试

```python
# 在留出数据上测试
test_corpus = load_dataset("wikitext", "wikitext-103-raw-v1", split="test")

total_tokens = 0
unk_tokens = 0
unk_id = tokenizer.token_to_id("[UNK]")

for text in test_corpus["text"]:
    if text.strip():
        encoding = tokenizer.encode(text)
        total_tokens += len(encoding.ids)
        unk_tokens += encoding.ids.count(unk_id)

unk_rate = unk_tokens / total_tokens
print(f"未知 token 率: {unk_rate:.2%}")

# 良好质量：<1% 未知 token
# 可接受：1-5%
# 较差：>5%
```

### 压缩测试

```python
# 测量分词效率
import numpy as np

token_lengths = []

for text in test_corpus["text"][:1000]:
    if text.strip():
        encoding = tokenizer.encode(text)
        chars_per_token = len(text) / len(encoding.ids)
        token_lengths.append(chars_per_token)

avg_chars_per_token = np.mean(token_lengths)
print(f"每个 token 平均字符数: {avg_chars_per_token:.2f}")

# 良好：4-6 字符/token（英语）
# 可接受：3-4 字符/token
# 较差：<3 字符/token（压缩不足）
```

### 语义测试

```python
# 手动检查常见词/短语的分词
test_phrases = [
    "tokenization",
    "machine learning",
    "artificial intelligence",
    "preprocessing",
    "hello world"
]

for phrase in test_phrases:
    tokens = tokenizer.encode(phrase).tokens
    print(f"{phrase:25s} → {tokens}")

# 良好分词：
# tokenization              → ['token', 'ization']
# machine learning          → ['machine', 'learning']
# artificial intelligence   → ['artificial', 'intelligence']
```

## 故障排除

### 问题：训练太慢

**解决方案**：
1. 减少词汇表大小
2. 增加 `min_frequency`
3. 使用 `limit_alphabet` 减少初始字母表
4. 先在子集上训练

```python
# 快速训练配置
trainer = BpeTrainer(
    vocab_size=20000,      # 更小的词汇表
    min_frequency=5,       # 更高的阈值
    limit_alphabet=500,    # 限制字母表
    show_progress=True
)
```

### 问题：高未知 token 率

**解决方案**：
1. 增加词汇表大小
2. 降低 `min_frequency`
3. 检查规范化（可能过于激进）

```python
# 更好覆盖的配置
trainer = BpeTrainer(
    vocab_size=50000,      # 更大的词汇表
    min_frequency=1,       # 更低的阈值
)
```

### 问题：分词质量差

**解决方案**：
1. 验证规范化适合你的用例
2. 检查预分词是否正确分割
3. 确保训练数据有代表性
4. 尝试不同算法（BPE vs WordPiece vs Unigram）

```python
# 调试分词流水线
text = "Sample text to debug"

# 检查规范化
normalized = tokenizer.normalizer.normalize_str(text)
print(f"规范化后: {normalized}")

# 检查预分词
pre_tokens = tokenizer.pre_tokenizer.pre_tokenize_str(text)
print(f"预分词: {pre_tokens}")

# 检查最终分词
tokens = tokenizer.encode(text).tokens
print(f"Token: {tokens}")
```

## 最佳实践

1. **使用有代表性的训练数据** - 匹配你的目标领域
2. **从标准配置开始** - BERT WordPiece 或 GPT-2 BPE
3. **在留出数据上测试** - 测量未知 token 率
4. **迭代词汇表大小** - 测试 30k、50k、100k
5. **将分词器与模型一起保存** - 确保可复现性
6. **为分词器版本控制** - 跟踪变更以确保可复现性
7. **记录特殊标记** - 对模型训练至关重要
