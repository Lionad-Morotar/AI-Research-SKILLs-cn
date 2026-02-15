# NanoGPT 数据准备

## 数据格式

NanoGPT 使用**二进制词元文件**进行高效加载：

```
dataset/
├── train.bin       # 训练词元（uint16 数组）
├── val.bin         # 验证词元（uint16 数组）
└── meta.pkl        # 元数据（vocab_size、映射表）
```

**为什么用二进制？**
- 比读取文本文件快 100 倍
- 内存映射加载（无 RAM 开销）
- 简单格式（仅词元 ID）

## 字符级分词

### 莎士比亚示例

**输入文本**：
```
First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.
```

**字符词表**（共 65 个）：
```python
chars = ['\n', ' ', '!', ',', '.', ':', ';', '?', 'A', 'B', ..., 'z']
stoi = {'\n': 0, ' ': 1, '!': 2, ...}  # char → ID
itos = {0: '\n', 1: ' ', 2: '!', ...}  # ID → char
```

**分词**：
```python
text = "First Citizen:"
tokens = [18, 47, 56, 57, 58, 1, 15, 47, 58, 47, 63, 43, 52, 10]
# F=18, i=47, r=56, s=57, t=58, ' '=1, C=15, ...
```

**完整准备脚本**：

```python
# data/shakespeare_char/prepare.py
import os
import requests
import pickle
import numpy as np

# 下载莎士比亚数据集
input_file = 'input.txt'
if not os.path.exists(input_file):
    url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
    with open(input_file, 'w') as f:
        f.write(requests.get(url).text)

# 加载文本
with open(input_file, 'r') as f:
    data = f.read()

print(f"Dataset size: {len(data):,} characters")

# 构建词表
chars = sorted(list(set(data)))
vocab_size = len(chars)
print(f"Vocabulary: {vocab_size} unique characters")
print(f"Characters: {''.join(chars[:20])}...")

# 创建映射
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

# 编码整个数据集
def encode(s):
    return [stoi[c] for c in s]

def decode(l):
    return ''.join([itos[i] for i in l])

# 划分训练/验证（90/10）
n = len(data)
train_data = data[:int(n * 0.9)]
val_data = data[int(n * 0.9):]

# 分词
train_ids = encode(train_data)
val_ids = encode(val_data)

print(f"Train: {len(train_ids):,} tokens")
print(f"Val: {len(val_ids):,} tokens")

# 保存为二进制（uint16）
train_ids = np.array(train_ids, dtype=np.uint16)
val_ids = np.array(val_ids, dtype=np.uint16)

train_ids.tofile('train.bin')
val_ids.tofile('val.bin')

# 保存元数据
meta = {
    'vocab_size': vocab_size,
    'itos': itos,
    'stoi': stoi,
}

with open('meta.pkl', 'wb') as f:
    pickle.dump(meta, f)

print("Saved train.bin, val.bin, meta.pkl")
```

**输出**：
```
Dataset size: 1,115,394 characters
Vocabulary: 65 unique characters
Characters:  !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz
Train: 1,003,854 tokens
Val: 111,540 tokens
Saved train.bin, val.bin, meta.pkl
```

### 自定义字符数据集

```python
# 用于你自己的文本数据集
text = open('my_data.txt', 'r').read()

# 构建词表
chars = sorted(list(set(text)))
vocab_size = len(chars)

# 创建映射
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

# 编码
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# 划分并保存
data = np.array(encode(text), dtype=np.uint16)
n = len(data)
train = data[:int(n*0.9)]
val = data[int(n*0.9):]

train.tofile('data/custom/train.bin')
val.tofile('data/custom/val.bin')

# 保存元数据
with open('data/custom/meta.pkl', 'wb') as f:
    pickle.dump({'vocab_size': vocab_size, 'itos': itos, 'stoi': stoi}, f)
```

## BPE（字节对编码）

### 使用 GPT-2 分词器的 OpenWebText

**BPE 优势**：
- 更好地处理稀有词（子词单元）
- GPT-2、GPT-3 的标准方案
- 词表大小：50,257 个词元

**准备脚本**：

```python
# data/openwebtext/prepare.py
import os
import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

# 并行处理的工作进程数
num_proc = 8
num_proc_load_dataset = num_proc

# 下载 OpenWebText 数据集
dataset = load_dataset("openwebtext", num_proc=num_proc_load_dataset)

# 使用 GPT-2 分词器
enc = tiktoken.get_encoding("gpt2")

def process(example):
    """分词单个样本。"""
    ids = enc.encode_ordinary(example['text'])  # 分词
    ids.append(enc.eot_token)  # 添加文本结束词元
    out = {'ids': ids, 'len': len(ids)}
    return out

# 分词整个数据集（并行）
tokenized = dataset.map(
    process,
    remove_columns=['text'],
    desc="Tokenizing",
    num_proc=num_proc,
)

# 将所有样本拼接成一个大数组
train_ids = np.concatenate([
    np.array(sample['ids'], dtype=np.uint16)
    for sample in tqdm(tokenized['train'], desc="Concatenating")
])

print(f"Total tokens: {len(train_ids):,}")  # 约 90 亿个词元

# 保存 train.bin
train_ids.tofile(os.path.join(os.path.dirname(__file__), 'train.bin'))

# 创建 val.bin（从训练集采样）
# 取前 5000 个文档作为验证集
val_ids = np.concatenate([
    np.array(sample['ids'], dtype=np.uint16)
    for sample in tokenized['train'][:5000]
])
val_ids.tofile(os.path.join(os.path.dirname(__file__), 'val.bin'))

# 保存元数据
import pickle
meta = {
    'vocab_size': enc.n_vocab,
    'eot_token': enc.eot_token,
}
with open(os.path.join(os.path.dirname(__file__), 'meta.pkl'), 'wb') as f:
    pickle.dump(meta, f)

print(f"Train tokens: {len(train_ids):,}")
print(f"Val tokens: {len(val_ids):,}")
print(f"Vocab size: {enc.n_vocab:,}")
```

**输出**：
```
Total tokens: 9,035,582,198
Train tokens: 9,035,582,198
Val tokens: 4,123,676
Vocab size: 50,257
```

**耗时**：8 核 CPU 约 1-2 小时

**磁盘占用**：
- train.bin：约 18 GB（90 亿词元 × 2 字节）
- val.bin：约 8 MB
- 原始文本：约 54 GB

### BPE 分词示例

```python
import tiktoken

enc = tiktoken.get_encoding("gpt2")

# 分词
text = "Hello world! This is a test."
tokens = enc.encode_ordinary(text)
print(tokens)
# [15496, 995, 0, 770, 318, 257, 1332, 13]

# 解码
decoded = enc.decode(tokens)
print(decoded)
# "Hello world! This is a test."

# 词元 → 文本
print([enc.decode([t]) for t in tokens])
# ['Hello', ' world', '!', ' This', ' is', ' a', ' test', '.']
```

**子词拆分**：
```python
# 稀有词 "electroencephalography" 会被拆分
tokens = enc.encode_ordinary("electroencephalography")
print([enc.decode([t]) for t in tokens])
# ['elect', 'ro', 'ence', 'ph', 'al', 'ography']
```

## 数据加载

### 内存映射加载（高效）

```python
import numpy as np
import torch

# 加载数据（内存映射，无 RAM 开销）
data_dir = 'data/shakespeare_char'
train_data = np.memmap(
    os.path.join(data_dir, 'train.bin'),
    dtype=np.uint16,
    mode='r'
)

print(f"Loaded {len(train_data):,} tokens")  # 尚未实际读取！

# 获取批次（按需读取）
def get_batch(split):
    data = train_data if split == 'train' else val_data

    # 随机索引
    ix = torch.randint(len(data) - block_size, (batch_size,))

    # 提取序列
    x = torch.stack([torch.from_numpy(data[i:i+block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i+1:i+1+block_size].astype(np.int64)) for i in ix])

    # 移至 GPU
    x, y = x.to('cuda'), y.to('cuda')

    return x, y

# 使用
X, Y = get_batch('train')
# X 形状：(batch_size, block_size)
# Y 形状：(batch_size, block_size)
```

**内存效率**：
- 9 GB 数据集加载仅占用约 0 MB RAM
- 只有批次数据会被加载到内存中

### 数据加载器（PyTorch）

```python
from torch.utils.data import Dataset, DataLoader

class TokenDataset(Dataset):
    def __init__(self, data_path, block_size):
        self.data = np.memmap(data_path, dtype=np.uint16, mode='r')
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        x = torch.from_numpy(self.data[idx:idx+self.block_size].astype(np.int64))
        y = torch.from_numpy(self.data[idx+1:idx+1+self.block_size].astype(np.int64))
        return x, y

# 创建数据加载器
train_dataset = TokenDataset('data/shakespeare_char/train.bin', block_size=256)
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=4,
    pin_memory=True
)

# 使用
for X, Y in train_loader:
    X, Y = X.to('cuda'), Y.to('cuda')
    # 训练...
```

## 自定义数据集

### 维基百科

```python
from datasets import load_dataset

# 加载维基百科
dataset = load_dataset("wikipedia", "20220301.en", num_proc=8)

# 分词
enc = tiktoken.get_encoding("gpt2")

def tokenize(example):
    ids = enc.encode_ordinary(example['text'])
    return {'ids': ids, 'len': len(ids)}

tokenized = dataset.map(tokenize, num_proc=8, remove_columns=['text', 'title'])

# 保存
train_ids = np.concatenate([np.array(x['ids'], dtype=np.uint16) for x in tokenized['train']])
train_ids.tofile('data/wikipedia/train.bin')
```

### 代码（GitHub）

```python
from datasets import load_dataset

# 加载代码数据集（The Stack）
dataset = load_dataset("bigcode/the-stack", data_dir="data/python", num_proc=8)

# 分词（同上）
enc = tiktoken.get_encoding("gpt2")
# ... 分词并保存
```

### 自定义文本文件

```python
# 加载自定义文本文件
import glob

files = glob.glob('my_dataset/*.txt')
text = ''

for file in files:
    with open(file, 'r') as f:
        text += f.read() + '\n'

# 字符级
chars = sorted(list(set(text)))
stoi = {ch: i for i, ch in enumerate(chars)}
data = np.array([stoi[c] for c in text], dtype=np.uint16)

# 划分并保存
n = len(data)
train = data[:int(n*0.9)]
val = data[int(n*0.9):]

train.tofile('data/custom/train.bin')
val.tofile('data/custom/val.bin')

# 元数据
with open('data/custom/meta.pkl', 'wb') as f:
    pickle.dump({'vocab_size': len(chars), 'itos': {i: ch for i, ch in enumerate(chars)}, 'stoi': stoi}, f)
```

## 数据增强（进阶）

### 随机掩码（BERT 风格）

```python
def random_mask(tokens, mask_prob=0.15):
    """随机掩码词元，用于去噪目标。"""
    mask = torch.rand(tokens.shape) < mask_prob
    tokens[mask] = mask_token_id
    return tokens

# 训练中使用
X, Y = get_batch('train')
X_masked = random_mask(X.clone())
logits, loss = model(X_masked, Y)  # 从掩码预测原始内容
```

### 文档打乱

```python
# 打乱文档顺序（而非词元顺序）
# 比顺序文档有更好的泛化能力

import random

# 加载文档
docs = dataset['train']
random.shuffle(docs)

# 拼接打乱后的文档
train_ids = np.concatenate([np.array(doc['ids'], dtype=np.uint16) for doc in docs])
```

## 基准测试

| 数据集 | 词元数 | 词表大小 | 准备时间 | 磁盘大小 |
|---------|--------|-------|-----------|-----------|
| Shakespeare（字符） | 1M | 65 | 1 秒 | 2 MB |
| TinyStories | 250M | 50K | 5 分钟 | 500 MB |
| OpenWebText | 9B | 50K | 90 分钟 | 18 GB |
| The Pile | 300B | 50K | 约 2 天 | 600 GB |

## 资源

- 数据准备脚本：https://github.com/karpathy/nanoGPT/tree/master/data
- Tiktoken（BPE 分词器）：https://github.com/openai/tiktoken
- HuggingFace 数据集：https://huggingface.co/datasets
- OpenWebText：https://huggingface.co/datasets/Skylion007/openwebtext
- The Stack（代码）：https://huggingface.co/datasets/bigcode/the-stack
