# GPTQ 校准指南

校准数据选择和量化流程的完整指南。

## 校准数据选择

### 为什么校准很重要

校准数据用于：
1. **计算权重重要性**（Hessian 矩阵）
2. **最小化重要权重的量化误差**
3. **量化后保持模型精度**

**影响**：
- 良好校准：<1.5% 困惑度增加
- 较差校准：5-10% 困惑度增加
- 无校准：模型可能输出乱码

### 数据集大小

**推荐**：
- **128-256 个样本**，每个 512 tokens
- 总计：65K-131K tokens

**并非越多越好**：
- <64 个样本：欠拟合（质量差）
- 128-256 个样本：最佳范围
- >512 个样本：收益递减，量化更慢

### 按领域选择数据集

**通用模型（GPT、Llama）**：
```python
from datasets import load_dataset

# C4 数据集（推荐用于通用模型）
dataset = load_dataset("c4", split="train", streaming=True)
calibration_data = [
    tokenizer(example["text"])["input_ids"][:512]
    for example in dataset.take(128)
]
```

**代码模型（CodeLlama、StarCoder）**：
```python
# The Stack 数据集
dataset = load_dataset("bigcode/the-stack", split="train", streaming=True)
calibration_data = [
    tokenizer(example["content"])["input_ids"][:512]
    for example in dataset.take(128)
    if example["lang"] == "Python"  # 或你的目标语言
]
```

**聊天模型**：
```python
# ShareGPT 或 Alpaca 格式
dataset = load_dataset("anon8231489123/ShareGPT_Vicuna_unfiltered", split="train")

calibration_data = []
for example in dataset.select(range(128)):
    # 格式化为对话
    conversation = tokenizer.apply_chat_template(
        example["conversations"],
        tokenize=True,
        max_length=512
    )
    calibration_data.append(conversation)
```

**特定领域（医疗、法律）**：
```python
# 使用特定领域文本
dataset = load_dataset("medical_dataset", split="train")
calibration_data = [
    tokenizer(example["text"])["input_ids"][:512]
    for example in dataset.take(256)  # 小众领域需要更多样本
]
```

## 量化流程

### 基本量化

```python
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
from transformers import AutoTokenizer
from datasets import load_dataset

# 1. 加载模型
model_name = "meta-llama/Llama-2-7b-hf"
model = AutoGPTQForCausalLM.from_pretrained(
    model_name,
    quantize_config=BaseQuantizeConfig(
        bits=4,
        group_size=128,
        desc_act=False
    )
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 2. 准备校准数据
dataset = load_dataset("c4", split="train", streaming=True)
calibration_data = [
    tokenizer(example["text"])["input_ids"][:512]
    for example in dataset.take(128)
]

# 3. 量化
model.quantize(calibration_data)

# 4. 保存
model.save_quantized("llama-2-7b-gptq")
```

**时间**：在 A100 上 7B 模型约 10-30 分钟

### 高级配置

```python
config = BaseQuantizeConfig(
    bits=4,                    # 3、4 或 8 比特
    group_size=128,            # 32、64、128 或 -1（按列）
    desc_act=False,            # 激活顺序（True = 更高精度，更慢）
    damp_percent=0.01,         # 阻尼（0.001-0.1，默认 0.01）
    static_groups=False,       # 静态量化
    sym=True,                  # 对称量化
    true_sequential=True,      # 顺序量化（更准确）
    model_seqlen=2048          # 模型序列长度
)
```

**参数调优**：
- `damp_percent`：更低 = 更准确，更慢。尝试 0.005-0.02。
- `desc_act=True`：精度提高 0.5-1%，推理慢 20-30%
- `group_size=32`：更高精度，模型略大

### 多 GPU 量化

```python
# 在多个 GPU 上量化（更快）
model = AutoGPTQForCausalLM.from_pretrained(
    model_name,
    quantize_config=config,
    device_map="auto",         # 跨 GPU 分配
    max_memory={0: "40GB", 1: "40GB"}
)

model.quantize(calibration_data)
```

## 质量评估

### 困惑度测试

```python
from datasets import load_dataset
import torch

# 加载测试数据集
test_dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
test_text = "\n\n".join(test_dataset["text"])

# 分词
encodings = tokenizer(test_text, return_tensors="pt")
max_length = model.seqlen

# 计算困惑度
nlls = []
for i in range(0, encodings.input_ids.size(1), max_length):
    begin_loc = i
    end_loc = min(i + max_length, encodings.input_ids.size(1))
    input_ids = encodings.input_ids[:, begin_loc:end_loc].to("cuda")

    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        nll = outputs.loss

    nlls.append(nll)

ppl = torch.exp(torch.stack(nlls).mean())
print(f"困惑度: {ppl.item():.2f}")
```

**质量目标**：
- <1.5% 增加：优秀
- 1.5-3% 增加：良好
- 3-5% 增加：某些用例可接受
- >5% 增加：较差，重新校准

### 基准测试评估

```python
from lm_eval import evaluator

# 在标准基准上评估
results = evaluator.simple_evaluate(
    model=model,
    tasks=["hellaswag", "mmlu", "arc_challenge"],
    num_fewshot=5
)

print(results["results"])

# 与基线 FP16 分数比较
```

## 优化技巧

### 提高精度

**1. 使用更多校准样本**：
```python
# 尝试 256 或 512 个样本
calibration_data = [... for example in dataset.take(256)]
```

**2. 使用特定领域数据**：
```python
# 匹配你的用例
if code_model:
    dataset = load_dataset("bigcode/the-stack")
elif chat_model:
    dataset = load_dataset("ShareGPT")
```

**3. 启用激活重排序**：
```python
config = BaseQuantizeConfig(
    bits=4,
    group_size=128,
    desc_act=True  # 更高精度，推理更慢
)
```

**4. 使用更小的组大小**：
```python
config = BaseQuantizeConfig(
    bits=4,
    group_size=32,  # vs 128
    desc_act=False
)
```

### 减少量化时间

**1. 使用更少样本**：
```python
# 64-128 个样本通常足够
calibration_data = [... for example in dataset.take(64)]
```

**2. 禁用激活排序**：
```python
config = BaseQuantizeConfig(
    desc_act=False  # 更快的量化
)
```

**3. 使用多 GPU**：
```python
model = AutoGPTQForCausalLM.from_pretrained(
    model_name,
    device_map="auto"  # 跨 GPU 并行
)
```

## 故障排除

### 量化后质量差

**症状**：>5% 困惑度增加或乱码输出

**解决方案**：
1. **检查校准数据**：
   ```python
   # 验证数据具有代表性
   for sample in calibration_data[:5]:
       print(tokenizer.decode(sample))
   ```

2. **尝试更多样本**：
   ```python
   calibration_data = [... for example in dataset.take(256)]
   ```

3. **使用特定领域数据**：
   ```python
   # 匹配模型的用例
   dataset = load_dataset("domain_specific_dataset")
   ```

4. **调整阻尼**：
   ```python
   config = BaseQuantizeConfig(damp_percent=0.005)  # 更低阻尼
   ```

### 量化时 OOM

**解决方案**：
1. **减少批量大小**：
   ```python
   model.quantize(calibration_data, batch_size=1)  # 默认：auto
   ```

2. **使用 CPU 卸载**：
   ```python
   model = AutoGPTQForCausalLM.from_pretrained(
       model_name,
       device_map="auto",
       max_memory={"cpu": "100GB"}
   )
   ```

3. **在更大 GPU 上量化**或使用多 GPU

### 量化速度慢

**典型时间**（7B 模型）：
- 单卡 A100：10-15 分钟
- 单卡 RTX 4090：20-30 分钟
- CPU：2-4 小时（不推荐）

**加速方法**：
- 使用更少样本（64 vs 256）
- 禁用 `desc_act`
- 使用多 GPU

## 最佳实践

1. **通用模型使用 C4 数据集** - 平衡、多样
2. **匹配领域** - 代码模型需要代码数据，聊天需要对话
3. **从 128 个样本开始** - 速度和质量的良好平衡
4. **测试困惑度** - 部署前始终验证质量
5. **比较内核** - 尝试 ExLlama、Marlin、Triton 以获得速度
6. **保存多个版本** - 尝试 group_size 32、128、256
7. **记录设置** - 保存 quantize_config.json 以便复现
