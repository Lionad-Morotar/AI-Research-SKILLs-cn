# SentencePiece 训练指南

训练 SentencePiece 模型的完整指南。

## 训练工作流

### 步骤 1：准备语料库

```bash
# Plain text file, one sentence per line (recommended)
cat corpus.txt
# Hello world
# This is a test
# SentencePiece is language-independent

# Or use raw text (SentencePiece handles sentence splitting)
```

### 步骤 2：训练模型

**命令行**:
```bash
spm_train \
  --input=corpus.txt \
  --model_prefix=m \
  --vocab_size=8000 \
  --model_type=unigram \
  --character_coverage=0.9995
```

**Python API**:
```python
import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input='corpus.txt',
    model_prefix='m',
    vocab_size=8000,
    model_type='unigram'
)
```

**输出**：`m.model`（二进制）、`m.vocab`（文本词汇表）

### 步骤 3：加载和使用

```python
sp = spm.SentencePieceProcessor(model_file='m.model')
pieces = sp.encode('Test sentence', out_type=str)
```

## 训练参数

### 核心参数

```python
spm.SentencePieceTrainer.train(
    # Required
    input='corpus.txt',           # Input corpus
    model_prefix='output',        # Output prefix
    vocab_size=8000,              # Target vocabulary size

    # Algorithm
    model_type='unigram',         # 'unigram', 'bpe', 'char', 'word'

    # Coverage
    character_coverage=0.9995,    # 0.9995 for most, 1.0 for CJK

    # Normalization
    normalization_rule_name='nmt_nfkc',  # 'nmt_nfkc', 'nfkc', 'identity'

    # Performance
    num_threads=16,               # Training threads
    input_sentence_size=10000000  # Max sentences to load
)
```

### 特殊标记

```python
spm.SentencePieceTrainer.train(
    input='corpus.txt',
    model_prefix='m',
    vocab_size=32000,

    # Control symbols (special tokens for model control)
    control_symbols=['<s>', '</s>', '<pad>'],

    # User-defined symbols (never split)
    user_defined_symbols=['<TAG>', '[SEP]', '[CLS]'],

    # Special token pieces
    unk_piece='<unk>',
    bos_piece='<s>',
    eos_piece='</s>',
    pad_piece='<pad>',

    # Special token IDs
    unk_id=0,
    bos_id=1,
    eos_id=2,
    pad_id=3
)
```

### 高级选项

```python
spm.SentencePieceTrainer.train(
    input='corpus.txt',
    model_prefix='m',
    vocab_size=32000,

    # Byte fallback (handle unknown chars)
    byte_fallback=True,

    # Digit handling
    split_digits=True,            # Split digits individually

    # Script splitting
    split_by_unicode_script=True, # Split by Unicode script
    split_by_whitespace=True,     # Split by whitespace

    # Length constraints
    max_sentencepiece_length=16,  # Max token length

    # Rare word handling
    min_frequency=2,              # Min frequency for token

    # Training size
    input_sentence_size=10000000, # Max sentences
    shuffle_input_sentence=True,  # Shuffle training data

    # Seed
    seed_sentencepiece_size=1000000  # Seed vocab size
)
```

## 从 Python 迭代器训练

```python
import sentencepiece as spm
from datasets import load_dataset

# Load dataset
dataset = load_dataset('wikitext', 'wikitext-103-raw-v1', split='train')

# Create iterator
def corpus_iterator():
    for example in dataset:
        if example['text'].strip():
            yield example['text']

# Train from iterator
spm.SentencePieceTrainer.train(
    sentence_iterator=corpus_iterator(),
    model_prefix='wiki',
    vocab_size=32000,
    model_type='unigram'
)
```

## 模型类型

### BPE

```python
spm.SentencePieceTrainer.train(
    input='corpus.txt',
    model_type='bpe',
    vocab_size=16000
)
```

**训练时间**：1GB 语料库约 10-15 分钟

### Unigram（推荐）

```python
spm.SentencePieceTrainer.train(
    input='corpus.txt',
    model_type='unigram',
    vocab_size=8000
)
```

**训练时间**：1GB 语料库约 30-40 分钟

## 字符覆盖率

### 英语/欧洲语言（0.9995）

```python
spm.SentencePieceTrainer.train(
    input='en_corpus.txt',
    character_coverage=0.9995  # Cover 99.95% of chars
)
```

覆盖：a-z、A-Z、标点符号、常见重音符号

### CJK（1.0）

```python
spm.SentencePieceTrainer.train(
    input='zh_corpus.txt',
    character_coverage=1.0  # Cover ALL characters
)
```

适用于：中文、日语、韩语

### 多语言（0.9995-1.0）

```python
spm.SentencePieceTrainer.train(
    input='multilingual_corpus.txt',
    character_coverage=0.9995  # Balance coverage/size
)
```

## 词汇表大小选择

| 任务 | 词汇表大小 | 理由 |
|------|------------|------|
| 英语单语 | 16k-32k | 标准 |
| 多语言 | 32k-250k | 更多语言 |
| CJK | 32k-100k | 更多字符 |
| 代码 | 16k-32k | 类似英语 |

## 归一化规则

### nmt_nfkc（推荐）

```python
normalization_rule_name='nmt_nfkc'
```

- NFKC Unicode 归一化
- 空格处理
- **推荐用于大多数任务**

### identity（不归一化）

```python
normalization_rule_name='identity'
```

- 完全保留原始输入
- 用于代码、区分大小写的任务

### nfkc（标准 Unicode）

```python
normalization_rule_name='nfkc'
```

- 标准 Unicode 归一化
- 比 nmt_nfkc 更温和

## 性能优化

### 多线程

```python
spm.SentencePieceTrainer.train(
    input='large_corpus.txt',
    num_threads=32  # Use all cores
)
```

**加速**：16 核以上约 4-8 倍

### 采样输入

```python
spm.SentencePieceTrainer.train(
    input='huge_corpus.txt',
    input_sentence_size=10000000,  # Sample 10M sentences
    shuffle_input_sentence=True
)
```

**适用于超大型语料库**（>10GB）

### 极大型语料库

```python
spm.SentencePieceTrainer.train(
    input='massive_corpus.txt',
    train_extremely_large_corpus=True,  # Enable for >10GB
    input_sentence_size=100000000
)
```

## 最佳实践

1. **大多数任务使用 Unigram** - 更适合多语言
2. **CJK 设置 character_coverage=1.0** - 需要完整覆盖
3. **使用 nmt_nfkc 归一化** - 适用于大多数情况
4. **为特殊标记添加 user_defined_symbols** - BERT 风格标记
5. **启用 byte_fallback 以提高鲁棒性** - 处理表情符号/罕见字符
6. **从 vocab_size=32000 开始** - 大多数任务的良好默认值
7. **使用多线程** - 显著加速训练
