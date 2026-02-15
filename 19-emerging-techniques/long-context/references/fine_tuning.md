# 长上下文微调

针对长上下文窗口的 transformer 模型微调完整指南。

## 目录
- 数据准备
- 训练配置
- YaRN 微调
- 位置插值微调
- 评估
- 生产部署

## 数据准备

### 长文档数据集

**最适合上下文扩展的数据集**：

```python
# 1. PG-19（书籍）
from datasets import load_dataset

pg19 = load_dataset("pg19", split="train")
# 平均长度：50k-150k token
# 质量：高（文学作品）

# 2. arXiv 论文
arxiv = load_dataset("scientific_papers", "arxiv", split="train")
# 平均长度：4k-15k token
# 质量：高（技术内容）

# 3. 长篇 GitHub 代码
github = load_dataset("codeparrot/github-code", split="train")
# 筛选大文件（>5k token）

# 4. 长对话
conversations = load_dataset("HuggingFaceH4/ultrachat_200k", split="train")
# 拼接多轮对话

# 5. 维基百科文章（拼接）
wikipedia = load_dataset("wikipedia", "20220301.en", split="train")
```

### 创建训练序列

```python
def create_long_sequences(dataset, target_length=32768, tokenizer=None):
    """创建目标长度的训练序列。"""
    sequences = []

    for example in dataset:
        # 分词
        tokens = tokenizer.encode(example['text'])

        # 如果单个文档足够长
        if len(tokens) >= target_length:
            # 分块
            for i in range(0, len(tokens) - target_length, target_length // 2):
                sequences.append(tokens[i:i + target_length])
        else:
            # 拼接多个文档
            buffer = tokens
            while len(buffer) < target_length:
                next_example = next(dataset)
                buffer.extend(tokenizer.encode(next_example['text']))

            sequences.append(buffer[:target_length])

    return sequences
```

### 数据质量检查

```python
def validate_training_data(sequences, tokenizer, min_length=8192):
    """确保上下文扩展的数据质量。"""
    issues = []

    for i, seq in enumerate(sequences):
        # 1. 检查长度
        if len(seq) < min_length:
            issues.append(f"序列 {i}：太短（{len(seq)} token）")

        # 2. 检查重复（复制粘贴错误）
        if has_excessive_repetition(seq):
            issues.append(f"序列 {i}：过度重复")

        # 3. 检查截断伪影
        if looks_truncated(seq, tokenizer):
            issues.append(f"序列 {i}：似乎被截断")

    if issues:
        print(f"⚠️  发现 {len(issues)} 个数据质量问题：")
        for issue in issues[:10]:  # 显示前 10 个
            print(f"  - {issue}")

    return len(issues) == 0

def has_excessive_repetition(tokens, window=50, threshold=0.8):
    """检测复制粘贴或生成重复。"""
    for i in range(len(tokens) - window * 2):
        chunk1 = tokens[i:i + window]
        chunk2 = tokens[i + window:i + window * 2]
        similarity = sum(a == b for a, b in zip(chunk1, chunk2)) / window
        if similarity > threshold:
            return True
    return False

def looks_truncated(tokens, tokenizer):
    """检查序列是否在句子中间结束。"""
    last_20 = tokenizer.decode(tokens[-20:])
    # 检查不完整句子
    return not any(last_20.endswith(c) for c in ['.', '!', '?', '\n'])
```

## 训练配置

### 位置插值设置

**最小微调**（最快方法）：

```python
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer
)

# 1. 加载基础模型
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    torch_dtype=torch.float16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

# 2. 配置位置插值
scaling_factor = 16.0  # 2k → 32k
model.config.max_position_embeddings = 32768
model.config.rope_scaling = {
    "type": "linear",
    "factor": scaling_factor
}

# 3. 训练参数
training_args = TrainingArguments(
    output_dir="./llama-2-7b-32k",
    num_train_epochs=1,
    max_steps=1000,                # 仅 1000 步！
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=2e-5,            # 低学习率
    warmup_steps=100,
    lr_scheduler_type="cosine",
    logging_steps=10,
    save_steps=500,
    bf16=True,
    gradient_checkpointing=True,   # 减少内存
    dataloader_num_workers=4,
)

# 4. 创建训练器
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=long_context_dataset,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)

# 5. 训练
trainer.train()
```

### YaRN 设置

**最先进的扩展**（最佳质量）：

```python
# 1. 安装 YaRN
# git clone https://github.com/jquesnelle/yarn
# cd yarn && pip install -e .

# 2. 配置 YaRN 缩放
model.config.max_position_embeddings = 32768
model.config.rope_scaling = {
    "type": "yarn",
    "factor": 16.0,
    "original_max_position_embeddings": 2048,
    "attention_factor": 1.0,
    "beta_fast": 32,
    "beta_slow": 1,
}

# 3. 训练参数（比位置插值更少步数！）
training_args = TrainingArguments(
    output_dir="./llama-2-7b-32k-yarn",
    max_steps=400,                 # 400 步（位置插值需 1000）
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=2e-5,
    warmup_steps=50,
    bf16=True,
    gradient_checkpointing=True,
)

# 4. 训练
trainer = Trainer(model=model, args=training_args, train_dataset=dataset)
trainer.train()
```

### 完整配置示例

```python
# 完整微调脚本
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import load_dataset

def prepare_long_context_data(dataset, tokenizer, context_length=32768):
    """准备训练数据。"""
    def tokenize_function(examples):
        # 拼接所有文本
        concatenated = "\n\n".join(examples['text'])
        # 分词
        tokenized = tokenizer(
            concatenated,
            truncation=False,
            return_tensors=None,
        )
        # 分块
        total_length = len(tokenized['input_ids'])
        chunks = []
        for i in range(0, total_length - context_length, context_length // 2):
            chunk = {
                'input_ids': tokenized['input_ids'][i:i + context_length],
                'attention_mask': tokenized['attention_mask'][i:i + context_length],
            }
            chunks.append(chunk)
        return chunks

    return dataset.map(tokenize_function, batched=True, remove_columns=dataset.column_names)

def fine_tune_long_context(
    base_model="meta-llama/Llama-2-7b-hf",
    target_context=32768,
    method="yarn",  # 或 "linear"
    output_dir="./output",
    max_steps=400,
):
    """完整的微调流水线。"""

    # 加载模型和分词器
    print(f"加载 {base_model}...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        use_cache=False  # 梯度检查点所需
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.pad_token = tokenizer.eos_token

    # 配置缩放
    original_context = model.config.max_position_embeddings
    scaling_factor = target_context / original_context

    print(f"缩放 {original_context} → {target_context}（{scaling_factor} 倍）")
    model.config.max_position_embeddings = target_context

    if method == "yarn":
        model.config.rope_scaling = {
            "type": "yarn",
            "factor": scaling_factor,
            "original_max_position_embeddings": original_context,
            "attention_factor": 1.0,
            "beta_fast": 32,
            "beta_slow": 1,
        }
    else:  # linear
        model.config.rope_scaling = {
            "type": "linear",
            "factor": scaling_factor
        }

    # 启用梯度检查点
    model.gradient_checkpointing_enable()

    # 加载并准备数据
    print("准备训练数据...")
    dataset = load_dataset("pg19", split="train[:1000]")  # 测试用子集
    train_dataset = prepare_long_context_data(dataset, tokenizer, target_context)

    # 训练参数
    training_args = TrainingArguments(
        output_dir=output_dir,
        max_steps=max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=2e-5,
        warmup_steps=max_steps // 10,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_steps=max_steps // 4,
        bf16=True,
        gradient_checkpointing=True,
        dataloader_num_workers=4,
        remove_unused_columns=False,
    )

    # 训练器
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    # 训练
    print("开始微调...")
    trainer.train()

    # 保存
    print(f"保存模型到 {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("完成！")

# 使用
if __name__ == "__main__":
    fine_tune_long_context(
        base_model="meta-llama/Llama-2-7b-hf",
        target_context=32768,
        method="yarn",
        max_steps=400,
    )
```

## 评估

### 困惑度评估

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import math

def evaluate_perplexity(model, tokenizer, dataset, context_length=32768):
    """在长上下文上评估困惑度。"""
    model.eval()
    total_loss = 0
    total_tokens = 0

    with torch.no_grad():
        for example in dataset:
            # 分词
            tokens = tokenizer(
                example['text'],
                return_tensors='pt',
                max_length=context_length,
                truncation=True,
            ).to(model.device)

            # 前向传播
            outputs = model(**tokens, labels=tokens['input_ids'])
            loss = outputs.loss
            num_tokens = tokens['input_ids'].numel()

            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    # 计算困惑度
    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)

    return perplexity

# 使用
model = AutoModelForCausalLM.from_pretrained("./llama-2-7b-32k")
tokenizer = AutoTokenizer.from_pretrained("./llama-2-7b-32k")

test_dataset = load_dataset("pg19", split="test[:100]")
ppl = evaluate_perplexity(model, tokenizer, test_dataset, context_length=32768)

print(f"32k 上下文困惑度：{ppl:.2f}")
```

### 密钥检索测试

```python
def passkey_retrieval_test(model, tokenizer, context_lengths=[4096, 8192, 16384, 32768]):
    """测试从不同位置检索信息的能力。"""
    results = {}

    for context_len in context_lengths:
        # 创建带有随机位置密钥的合成文档
        passkey = "12345"
        position = random.randint(100, context_len - 100)

        # 生成填充文本
        filler = "The quick brown fox jumps over the lazy dog. " * (context_len // 10)
        text = filler[:position] + f"The passkey is {passkey}. " + filler[position:]

        # 截断到上下文长度
        tokens = tokenizer(text, return_tensors='pt', max_length=context_len, truncation=True)

        # 查询
        prompt = text + "\nWhat is the passkey?"
        inputs = tokenizer(prompt, return_tensors='pt').to(model.device)

        # 生成
        outputs = model.generate(**inputs, max_new_tokens=10)
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # 检查是否检索到密钥
        success = passkey in response
        results[context_len] = success

        print(f"上下文 {context_len}：{'✓' if success else '✗'}")

    return results
```

### 长文档问答

```python
from datasets import load_dataset

def test_long_qa(model, tokenizer, max_length=32768):
    """在长篇问答数据集上测试。"""
    # 加载数据集
    dataset = load_dataset("narrativeqa", split="test[:100]")

    correct = 0
    total = 0

    for example in dataset:
        # 长文档
        document = example['document']['text']
        question = example['question']['text']
        gold_answers = example['answers']

        # 创建提示词
        prompt = f"Document:\n{document}\n\nQuestion: {question}\n\nAnswer:"

        # 分词（可能超过原始上下文）
        inputs = tokenizer(
            prompt,
            return_tensors='pt',
            max_length=max_length,
            truncation=True
        ).to(model.device)

        # 生成
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            temperature=0.7,
        )
        answer = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

        # 检查正确性
        if any(gold in answer.lower() for gold in gold_answers):
            correct += 1
        total += 1

    accuracy = correct / total
    print(f"长文档问答准确率：{accuracy:.1%}")
    return accuracy
```

## 最佳实践

### 1. 渐进式缩放

```python
# 不要直接跳到 128k！
# 逐步缩放：

# 步骤 1：2k → 8k
fine_tune(model, target=8192, steps=200)

# 步骤 2：8k → 16k
fine_tune(model, target=16384, steps=200)

# 步骤 3：16k → 32k
fine_tune(model, target=32768, steps=400)

# 每一步都建立在前一步基础上，减少总训练量
```

### 2. 学习率调优

```python
# 位置插值：较低学习率
lr_pi = 2e-5

# YaRN：可使用稍高学习率
lr_yarn = 5e-5

# 规则：更大缩放因子需要更低学习率
lr = base_lr / sqrt(scaling_factor)
```

### 3. 梯度检查点

```python
# 长上下文必备（节省约 50% 内存）
model.gradient_checkpointing_enable()

# 权衡：训练慢约 20%，但能放入内存
```

### 4. Flash Attention

```python
# 长序列 2-3 倍加速
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    attn_implementation="flash_attention_2",  # Flash Attention 2
    torch_dtype=torch.bfloat16
)
```

## 生产部署

### 保存和上传

```python
# 保存微调模型
model.save_pretrained("./llama-2-7b-32k-yarn")
tokenizer.save_pretrained("./llama-2-7b-32k-yarn")

# 上传到 HuggingFace Hub
from huggingface_hub import HfApi

api = HfApi()
api.upload_folder(
    folder_path="./llama-2-7b-32k-yarn",
    repo_id="your-username/llama-2-7b-32k-yarn",
    repo_type="model",
)
```

### 推理配置

```python
# 加载用于推理
model = AutoModelForCausalLM.from_pretrained(
    "your-username/llama-2-7b-32k-yarn",
    torch_dtype=torch.float16,
    device_map="auto",
    max_memory={0: "40GB", "cpu": "100GB"}  # 必要时卸载到 CPU
)

# 处理长文档
long_text = "..." * 30000  # 30k token
inputs = tokenizer(long_text, return_tensors="pt", truncation=False).to('cuda')

outputs = model.generate(
    **inputs,
    max_new_tokens=512,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
)

response = tokenizer.decode(outputs[0], skip_special_tokens=True)
```

## 故障排除

### 问题：内存不足

**解决方案**：
1. 启用梯度检查点
2. 减少批次大小到 1
3. 增加梯度累积步数
4. 使用 bfloat16 或 float16
5. 使用 Flash Attention

### 问题：外推效果差

**解决方案**：
1. 使用 YaRN 而非线性缩放
2. 增加微调步数
3. 使用更高质量的长篇数据
4. 渐进式缩放（8k → 16k → 32k）

### 问题：训练不稳定

**解决方案**：
1. 降低学习率
2. 增加预热步数
3. 使用梯度裁剪
4. 检查数据质量

## 资源

- **位置插值论文**：https://arxiv.org/abs/2306.15595
- **YaRN 论文**：https://arxiv.org/abs/2309.00071
- **Together AI 指南**：https://www.together.ai/blog/llama-2-7b-32k
- **HuggingFace 长上下文指南**：https://huggingface.co/blog/long-range-transformers
