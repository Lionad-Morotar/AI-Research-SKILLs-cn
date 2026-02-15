# 分词算法

BPE 与 Unigram 对比及子词正则化。

## BPE（字节对编码）

### 算法

1. 用字符初始化词表
2. 统计相邻词元对的频率
3. 合并频率最高的词对
4. 重复直到达到词表大小

### 示例

**语料库**：
```
low: 5
lower: 2
newest: 6
widest: 3
```

**第 1 轮迭代**：
- 频率最高的词对：'e' + 's'（9 次）
- 合并 → 'es'
- 词表：[字符] + ['es']

**第 2 轮迭代**：
- 频率最高：'es' + 't'（9 次）
- 合并 → 'est'
- 词表：[字符] + ['es', 'est']

**结果**：`newest` → `new|est`，`widest` → `wid|est`

### 实现

```python
import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input='corpus.txt',
    model_type='bpe',
    vocab_size=16000
)
```

### 优点

- 算法简单
- 训练速度快
- 压缩比良好

### 缺点

- 确定性（无法采样）
- 可能意外拆分常见词

## Unigram

### 算法

1. 从大词表开始（所有子串）
2. 计算每个词元的概率
3. 移除对损失影响最小的词元
4. 重复直到达到词表大小

### 概率分词

给定带概率的词表：
```
P('low') = 0.02
P('est') = 0.03
P('l') = 0.01
P('o') = 0.015
...
```

对 "lowest" 进行分词：
```
方案 1：['low', 'est']
P = 0.02 × 0.03 = 0.0006  ← 最高

方案 2：['l', 'o', 'w', 'est']
P = 0.01 × 0.015 × 0.01 × 0.03 = 0.000000045

选择方案 1（概率最高）
```

### 实现

```python
spm.SentencePieceTrainer.train(
    input='corpus.txt',
    model_type='unigram',
    vocab_size=8000
)
```

### 优点

- 概率性（可采样）
- 更适合形态丰富的语言
- 支持子词正则化

### 缺点

- 训练较慢
- 算法更复杂

## 对比

| 特性 | BPE | Unigram |
|---------|-----|---------|
| 训练速度 | 快 | 慢 |
| 分词方式 | 确定性 | 概率性 |
| 采样 | 不支持 | 支持 |
| 典型词表大小 | 16k-32k | 8k-32k |
| 使用者 | mBART | T5、ALBERT、XLNet |

## 子词正则化

在训练期间采样不同的分词结果以提高鲁棒性。

### 启用采样

```python
sp = spm.SentencePieceProcessor(model_file='m.model')

# 采样不同的分词结果
for _ in range(5):
    pieces = sp.encode('tokenization', out_type=str, enable_sampling=True, alpha=0.1)
    print(pieces)

# 输出（每次不同）：
# ['▁token', 'ization']
# ['▁tok', 'en', 'ization']
# ['▁token', 'iz', 'ation']
# ['▁to', 'ken', 'ization']
# ['▁token', 'ization']
```

### 参数

- `alpha`：正则化强度
  - 0.0 = 确定性（无采样）
  - 0.1 = 轻微变化
  - 0.5 = 高度变化
  - 1.0 = 最大变化

### 优势

1. **鲁棒性**：模型学习多种分词方式
2. **数据增强**：更多样化的训练数据
3. **更好的泛化**：减少对特定分词方式的过拟合

### 使用场景

```python
# 带正则化的训练循环
for batch in dataloader:
    # 每个 epoch 采样不同的分词结果
    tokens = sp.encode(batch['text'], enable_sampling=True, alpha=0.1)
    # 训练模型...
```

**使用者**：mT5、XLM-RoBERTa

## NBest 编码

获取多个带分数的分词候选。

```python
sp = spm.SentencePieceProcessor(model_file='m.model')

# 获取 top-5 分词结果
nbest = sp.nbest_encode('tokenization', nbest_size=5, out_type=str)

for pieces, score in nbest:
    print(f"{pieces} (对数概率: {score:.4f})")

# 输出：
# ['▁token', 'ization'] (对数概率: -2.34)
# ['▁tok', 'en', 'ization'] (对数概率: -2.41)
# ['▁token', 'iz', 'ation'] (对数概率: -2.57)
```

### 使用场景

1. **集成分词**：对多种分词结果取平均
2. **不确定性估计**：检查分数的方差
3. **调试**：理解分词器行为

## 最佳实践

1. **多语言场景使用 Unigram** - 更适合多样化语言
2. **追求速度时使用 BPE** - 训练和推理更快
3. **启用子词正则化** - 提高模型鲁棒性
4. **设置 alpha=0.1 获得轻微变化** - 平衡效果
5. **推理时使用确定性模式** - 结果一致
