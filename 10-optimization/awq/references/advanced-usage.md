# AWQ 高级用法指南

## 量化算法详解

### AWQ 工作原理

AWQ（激活感知权重量化）基于一个关键洞察：大语言模型中并非所有权重同等重要。该算法：

1. **识别显著权重**（约 1%）通过检查激活分布
2. **应用数学缩放**来保护关键通道
3. **将剩余权重量化为 4 位**，误差最小

**核心公式**：`L(s) = ||Q(W * s)(s^-1 * X) - W * X||`

其中：
- `Q` 是量化函数
- `W` 是权重矩阵
- `s` 是缩放因子
- `X` 是输入激活

### 为什么 AWQ 优于 GPTQ

| 方面 | AWQ | GPTQ |
|--------|-----|------|
| 校准方法 | 激活感知缩放 | 基于 Hessian 的重建 |
| 过拟合风险 | 低（无反向传播） | 较高（基于重建） |
| 校准数据 | 128-1024 个 token | 需要更大数据集 |
| 泛化能力 | 跨领域更好 | 可能过拟合校准数据 |

## WQLinear 内核变体

AutoAWQ 为不同用例提供多种内核实现：

### WQLinear_GEMM
- **用例**：批量推理、训练
- **最适合**：批大小 > 1，吞吐量优化
- **实现**：通用矩阵乘法

```python
quant_config = {"version": "GEMM"}
```

### WQLinear_GEMV
- **用例**：单 token 生成
- **最适合**：流式传输、聊天应用
- **加速**：批大小=1 时比 GEMM 快约 20%
- **限制**：仅适用于批大小=1

```python
quant_config = {"version": "GEMV"}
```

### WQLinear_GEMVFast
- **用例**：优化的单 token 生成
- **要求**：已安装 awq_v2_ext 内核
- **最适合**：最大单 token 速度

```python
# 需要安装 autoawq[kernels]
quant_config = {"version": "gemv_fast"}
```

### WQLinear_Marlin
- **用例**：高吞吐量推理
- **要求**：Ampere+ GPU（计算能力 8.0+）
- **加速**：在 A100/H100 上快 2 倍

```python
from transformers import AwqConfig

config = AwqConfig(bits=4, version="marlin")
```

### WQLinear_Exllama / ExllamaV2
- **用例**：AMD GPU 兼容、更快的预填充
- **优势**：支持 ROCm

```python
config = AwqConfig(bits=4, version="exllama")
```

### WQLinear_IPEX
- **用例**：Intel CPU/XPU 加速
- **要求**：Intel Extension for PyTorch，torch 2.4+

```python
pip install autoawq[cpu]
```

## 组大小配置

组大小决定权重如何分组进行量化：

| 组大小 | 模型大小 | 精度 | 速度 | 用例 |
|------------|------------|----------|-------|----------|
| 32 | 较大 | 最佳 | 较慢 | 最大精度 |
| **128** | 中等 | 良好 | 快 | **推荐默认值** |
| 256 | 较小 | 较低 | 更快 | 速度关键场景 |

```python
quant_config = {
    "q_group_size": 128,  # 推荐
    "w_bit": 4,
    "zero_point": True
}
```

## 零点量化

零点量化添加偏移来处理非对称权重分布：

```python
# 带零点（推荐用于大多数模型）
quant_config = {"zero_point": True, "w_bit": 4, "q_group_size": 128}

# 不带零点（对称量化）
quant_config = {"zero_point": False, "w_bit": 4, "q_group_size": 128}
```

**何时禁用零点**：
- 权重分布对称的模型
- 使用不支持它的特定内核时

## 自定义校准策略

### 领域特定校准

对于领域特定模型，使用相关校准数据：

```python
# 医疗领域
medical_samples = [
    "患者出现急性呼吸道症状...",
    "鉴别诊断包括肺炎、支气管炎...",
    # 更多领域特定示例
]

model.quantize(
    tokenizer,
    quant_config=quant_config,
    calib_data=medical_samples,
    max_calib_samples=256
)
```

### 指令微调模型校准

对于聊天/指令模型，包含对话数据：

```python
chat_samples = [
    "Human: 什么是机器学习？\nAssistant: 机器学习是...",
    "Human: 解释神经网络。\nAssistant: 神经网络是...",
]

model.quantize(tokenizer, quant_config=quant_config, calib_data=chat_samples)
```

### 校准参数

```python
model.quantize(
    tokenizer,
    quant_config=quant_config,
    calib_data="pileval",          # 数据集名称或列表
    max_calib_samples=128,         # 样本数量（更多 = 更慢但更好）
    max_calib_seq_len=512,         # 序列长度
    duo_scaling=True,              # 缩放权重和激活
    apply_clip=True                # 应用权重裁剪
)
```

## 层融合

层融合将多个操作组合以获得更好性能：

### 自动融合

```python
model = AutoAWQForCausalLM.from_quantized(
    model_name,
    fuse_layers=True  # 启用自动融合
)
```

### 融合内容

- **注意力**：Q、K、V 投影组合
- **MLP**：Gate 和 Up 投影融合
- **归一化**：替换为 FasterTransformerRMSNorm

### 手动融合配置

```python
from transformers import AwqConfig

config = AwqConfig(
    bits=4,
    fuse_max_seq_len=2048,  # 融合注意力的最大上下文
    do_fuse=True,
    modules_to_fuse={
        "attention": ["q_proj", "k_proj", "v_proj"],
        "mlp": ["gate_proj", "up_proj"],
        "layernorm": ["input_layernorm", "post_attention_layernorm"],
    }
)
```

## 内存优化

### 分块处理

对于大型模型，AWQ 分块处理以避免 OOM：

```python
from awq import AutoAWQForCausalLM

# 在量化期间减少内存
model = AutoAWQForCausalLM.from_pretrained(
    model_path,
    low_cpu_mem_usage=True
)
```

### 多 GPU 量化

```python
model = AutoAWQForCausalLM.from_pretrained(
    "meta-llama/Llama-2-70b-hf",
    device_map="auto"
)
```

### CPU 卸载

```python
model = AutoAWQForCausalLM.from_quantized(
    model_name,
    device_map="auto",
    max_memory={
        0: "24GB",
        "cpu": "100GB"
    }
)
```

## 不转换的模块

某些模块应保持全精度：

```python
# 多模态模型中的视觉编码器
class LlavaAWQForCausalLM(BaseAWQForCausalLM):
    modules_to_not_convert = ["visual"]
```

常见排除项：
- `visual` - VLM 中的视觉编码器
- `lm_head` - 输出投影
- `embed_tokens` - 嵌入层

## 保存和加载

### 保存量化模型

```python
# 本地保存
model.save_quantized("./my-awq-model")
tokenizer.save_pretrained("./my-awq-model")

# 使用 safetensors 保存（推荐）
model.save_quantized("./my-awq-model", safetensors=True)

# 分片保存（用于大型模型）
model.save_quantized("./my-awq-model", shard_size="5GB")
```

### 推送到 HuggingFace

```python
model.push_to_hub("username/my-awq-model")
tokenizer.push_to_hub("username/my-awq-model")
```

### 使用特定后端加载

```python
from awq import AutoAWQForCausalLM

# 使用特定内核加载
model = AutoAWQForCausalLM.from_quantized(
    model_name,
    use_exllama=True,           # ExLlama 后端
    use_exllama_v2=True,        # ExLlamaV2（更快）
    use_marlin=True,            # Marlin 内核
    use_ipex=True,              # Intel CPU
    fuse_layers=True            # 启用融合
)
```

## 模型基准测试

```python
from awq.utils.utils import get_best_device
import time

model = AutoAWQForCausalLM.from_quantized(model_name, fuse_layers=True)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 预热
inputs = tokenizer("你好", return_tensors="pt").to(get_best_device())
model.generate(**inputs, max_new_tokens=10)

# 基准测试
prompt = "写一篇关于的详细文章"
inputs = tokenizer(prompt, return_tensors="pt").to(get_best_device())

start = time.time()
outputs = model.generate(**inputs, max_new_tokens=200)
end = time.time()

tokens_generated = outputs.shape[1] - inputs.input_ids.shape[1]
print(f"Token/秒: {tokens_generated / (end - start):.2f}")
```
