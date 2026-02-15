# AWQ 故障排除指南

## 安装问题

### CUDA 版本不匹配

**错误**: `RuntimeError: CUDA error: no kernel image is available for execution`

**修复**: 安装匹配的 CUDA 版本：
```bash
# 检查您的 CUDA 版本
nvcc --version

# 安装匹配的 autoawq
pip install autoawq --extra-index-url https://download.pytorch.org/whl/cu118  # 用于 CUDA 11.8
pip install autoawq --extra-index-url https://download.pytorch.org/whl/cu121  # 用于 CUDA 12.1
```

### 计算能力过低

**错误**: `AssertionError: Compute capability must be >= 7.5`

**修复**: AWQ 需要计算能力 7.5+ 的 NVIDIA GPU（Turing 或更新）：
- RTX 20xx 系列：7.5（支持）
- RTX 30xx 系列：8.6（支持）
- RTX 40xx 系列：8.9（支持）
- A100/H100：8.0/9.0（支持）

较旧的 GPU（GTX 10xx、V100）不受支持。

### Transformers 版本冲突

**错误**: `ImportError: cannot import name 'AwqConfig'`

**修复**: AutoAWQ 可能降级了 transformers。重新安装正确版本：
```bash
pip install autoawq
pip install transformers>=4.45.0 --upgrade
```

### Triton 未找到（Linux）

**错误**: `ModuleNotFoundError: No module named 'triton'`

**修复**:
```bash
pip install triton
# 或安装带内核的版本
pip install autoawq[kernels]
```

## 量化问题

### 量化期间 CUDA 内存不足

**错误**: `torch.cuda.OutOfMemoryError: CUDA out of memory`

**解决方案**:

1. **减少校准样本**:
```python
model.quantize(
    tokenizer,
    quant_config=quant_config,
    max_calib_samples=64  # 从 128 减少
)
```

2. **使用 CPU 卸载**:
```python
model = AutoAWQForCausalLM.from_pretrained(
    model_path,
    low_cpu_mem_usage=True
)
```

3. **多 GPU 量化**:
```python
model = AutoAWQForCausalLM.from_pretrained(
    model_path,
    device_map="auto"
)
```

### 量化后权重出现 NaN

**错误**: `AssertionError: NaN detected in weights`

**原因**: 校准数据问题或数值不稳定。

**修复**:
```python
# 使用更多校准样本
model.quantize(
    tokenizer,
    quant_config=quant_config,
    max_calib_samples=256,
    max_calib_seq_len=1024
)
```

### 空校准样本

**错误**: `ValueError: Calibration samples are empty`

**修复**: 确保 tokenizer 产生有效输出：
```python
# 检查 tokenizer
test = tokenizer("test", return_tensors="pt")
print(f"Token 数量: {test.input_ids.shape[1]}")

# 使用显式校准数据
calib_data = ["您的示例文本..."] * 128
model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_data)
```

### 不支持的模型架构

**错误**: `TypeError: 'model_type' is not supported`

**原因**: 模型架构不在 AWQ 注册表中。

**检查支持的模型**:
```python
from awq.models import AWQ_CAUSAL_LM_MODEL_MAP
print(list(AWQ_CAUSAL_LM_MODEL_MAP.keys()))
```

**支持的**: llama、mistral、qwen2、falcon、mpt、phi、gemma 等。

## 推理问题

### 推理速度慢

**问题**: 推理比预期慢。

**解决方案**:

1. **启用层融合**:
```python
model = AutoAWQForCausalLM.from_quantized(
    model_name,
    fuse_layers=True
)
```

2. **根据批大小使用正确内核**:
```python
# 对于批大小=1
quant_config = {"version": "GEMV"}

# 对于批大小>1
quant_config = {"version": "GEMM"}
```

3. **在 Ampere+ GPU 上使用 Marlin**:
```python
from transformers import AwqConfig
config = AwqConfig(bits=4, version="marlin")
```

### 输出错误/乱码文本

**问题**: 量化后模型产生无意义输出。

**原因和修复**:

1. **校准数据不佳**: 使用领域相关数据
```python
calib_data = [
    "来自您用例的相关示例...",
]
model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_data)
```

2. **Tokenizer 不匹配**: 确保使用相同的 tokenizer
```python
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
```

3. **检查生成配置**:
```python
outputs = model.generate(
    **inputs,
    max_new_tokens=200,
    do_sample=True,
    temperature=0.7,
    pad_token_id=tokenizer.eos_token_id
)
```

### FlashAttention2 不兼容

**错误**: `ValueError: Cannot use FlashAttention2 with fused modules`

**修复**: 禁用其中一个：
```python
# 选项 1：使用融合模块（AWQ 推荐）
model = AutoAWQForCausalLM.from_quantized(model_name, fuse_layers=True)

# 选项 2：使用 FlashAttention2 但不融合
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    attn_implementation="flash_attention_2",
    device_map="auto"
)
```

### AMD GPU 问题

**错误**: `RuntimeError: ROCm/HIP not found`

**修复**: 使用 ExLlama 后端用于 AMD：
```python
from transformers import AwqConfig

config = AwqConfig(bits=4, version="exllama")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=config
)
```

## 加载问题

### 模型未找到

**错误**: `OSError: model_name is not a valid model identifier`

**修复**: 检查 HuggingFace 模型是否存在：
```bash
# 搜索 AWQ 模型
https://huggingface.co/models?library=awq

# 常见 AWQ 模型提供者
TheBloke, teknium, Qwen, NousResearch
```

### Safetensors 错误

**错误**: `safetensors_rust.SafetensorError: Error while deserializing`

**修复**: 尝试不使用 safetensors 加载：
```python
model = AutoAWQForCausalLM.from_quantized(
    model_name,
    safetensors=False
)
```

### 设备映射冲突

**错误**: `ValueError: You cannot use device_map with max_memory`

**修复**: 使用其中一个：
```python
# 自动设备映射
model = AutoAWQForCausalLM.from_quantized(model_name, device_map="auto")

# 或手动内存限制
model = AutoAWQForCausalLM.from_quantized(
    model_name,
    max_memory={0: "20GB", 1: "20GB"}
)
```

## vLLM 集成问题

### 量化未检测到

**错误**: vLLM 以 FP16 而非量化格式加载模型。

**修复**: 显式指定量化：
```python
from vllm import LLM

llm = LLM(
    model="TheBloke/Llama-2-7B-AWQ",
    quantization="awq",  # 显式设置
    dtype="half"
)
```

### vLLM 中 Marlin 内核错误

**错误**: `RuntimeError: Marlin kernel not supported`

**修复**: 检查 GPU 兼容性：
```python
import torch
print(torch.cuda.get_device_capability())  # 必须 >= (8, 0)

# 如不支持，使用 GEMM
llm = LLM(model="...", quantization="awq")  # 默认使用 GEMM
```

## 性能调试

### 内存使用检查

```python
import torch

def print_gpu_memory():
    for i in range(torch.cuda.device_count()):
        allocated = torch.cuda.memory_allocated(i) / 1e9
        reserved = torch.cuda.memory_reserved(i) / 1e9
        print(f"GPU {i}: {allocated:.2f}GB 已分配, {reserved:.2f}GB 已保留")

print_gpu_memory()
```

### 推理性能分析

```python
import time

def benchmark_model(model, tokenizer, prompt, n_runs=5):
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    # 预热
    model.generate(**inputs, max_new_tokens=10)
    torch.cuda.synchronize()

    # 基准测试
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        outputs = model.generate(**inputs, max_new_tokens=100)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)

    tokens = outputs.shape[1] - inputs.input_ids.shape[1]
    avg_time = sum(times) / len(times)
    print(f"平均: {tokens/avg_time:.2f} token/秒")
```

## 获取帮助

1. **检查弃用通知**: AutoAWQ 已弃用，新项目请使用 llm-compressor
2. **GitHub Issues**: https://github.com/casper-hansen/AutoAWQ/issues
3. **HuggingFace 论坛**: https://discuss.huggingface.co/
4. **vLLM Discord**: 用于 vLLM 集成问题
