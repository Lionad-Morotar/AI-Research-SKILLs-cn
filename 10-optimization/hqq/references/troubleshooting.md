# HQQ 故障排除指南

## 安装问题

### 找不到包

**错误**：`ModuleNotFoundError: No module named 'hqq'`

**修复**：
```bash
pip install hqq

# 验证安装
python -c "import hqq; print(hqq.__version__)"
```

### 后端依赖缺失

**错误**：`ImportError: Cannot import marlin backend`

**修复**：
```bash
# 安装特定后端
pip install hqq[marlin]

# 或所有后端
pip install hqq[all]

# BitBlas
pip install bitblas

# TorchAO
pip install torchao
```

### CUDA 版本不匹配

**错误**：`RuntimeError: CUDA error: no kernel image is available`

**修复**：
```bash
# 检查 CUDA 版本
nvcc --version
python -c "import torch; print(torch.version.cuda)"

# 用匹配的 CUDA 重装 PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 然后重装 hqq
pip install hqq --force-reinstall
```

## 量化错误

### 量化时内存不足

**错误**：`torch.cuda.OutOfMemoryError`

**解决方案**：

1. **使用 CPU 卸载**：
```python
from transformers import AutoModelForCausalLM, HqqConfig

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    quantization_config=HqqConfig(nbits=4, group_size=64),
    device_map="auto",
    offload_folder="./offload"
)
```

2. **逐层量化**：
```python
from hqq.models.hf.base import AutoHQQHFModel

model = AutoHQQHFModel.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    quantization_config=config,
    device_map="sequential"
)
```

3. **减少组大小**：
```python
config = HqqConfig(
    nbits=4,
    group_size=32  # 更小组在量化时使用更少内存
)
```

### 量化后出现 NaN 值

**错误**：`RuntimeWarning: invalid value encountered` 或 NaN 输出

**解决方案**：

1. **检查异常值**：
```python
import torch

def check_weight_stats(model):
    for name, param in model.named_parameters():
        if param.numel() > 0:
            has_nan = torch.isnan(param).any().item()
            has_inf = torch.isinf(param).any().item()
            if has_nan or has_inf:
                print(f"{name}: NaN={has_nan}, Inf={has_inf}")
                print(f"  min={param.min():.4f}, max={param.max():.4f}")

check_weight_stats(model)
```

2. **对问题层使用更高精度**：
```python
layer_configs = {
    "problematic_layer": BaseQuantizeConfig(nbits=8, group_size=128),
    "default": BaseQuantizeConfig(nbits=4, group_size=64)
}
```

3. **跳过 embedding/lm_head**：
```python
config = HqqConfig(
    nbits=4,
    group_size=64,
    skip_modules=["embed_tokens", "lm_head"]
)
```

### 输出形状错误

**错误**：`RuntimeError: shape mismatch`

**修复**：
```python
# 确保轴对模型正确
config = BaseQuantizeConfig(
    nbits=4,
    group_size=64,
    axis=1  # 大多数模型通常是 1，如有问题尝试 0
)
```

## 后端问题

### Marlin 后端不工作

**错误**：`RuntimeError: Marlin kernel not available`

**要求**：
- Ampere (A100) 或更新 GPU（计算能力 >= 8.0）
- 仅 4-bit 量化
- 组大小必须是 128

**修复**：
```python
# 检查 GPU 兼容性
import torch
device = torch.cuda.get_device_properties(0)
print(f"计算能力: {device.major}.{device.minor}")

# Marlin 需要 >= 8.0
if device.major >= 8:
    HQQLinear.set_backend("marlin")
else:
    HQQLinear.set_backend("aten")  # 后备
```

### TorchAO 后端错误

**错误**：`ImportError: torchao not found`

**修复**：
```bash
pip install torchao

# 验证
python -c "import torchao; print('TorchAO installed')"
```

**错误**：`RuntimeError: torchao int4 requires specific shapes`

**修复**：
```python
# TorchAO int4 有形状要求
# 确保维度可被 32 整除
config = BaseQuantizeConfig(
    nbits=4,
    group_size=64  # 必须是 2 的幂
)
```

### 回退到 PyTorch 后端

```python
from hqq.core.quantize import HQQLinear

def safe_set_backend(preferred_backend):
    """带回退的后端设置。"""
    try:
        HQQLinear.set_backend(preferred_backend)
        print(f"使用 {preferred_backend} 后端")
    except Exception as e:
        print(f"设置 {preferred_backend} 失败: {e}")
        print("回退到 pytorch 后端")
        HQQLinear.set_backend("pytorch")

safe_set_backend("marlin")
```

## 性能问题

### 推理速度慢

**问题**：推理比预期慢

**解决方案**：

1. **使用优化后端**：
```python
from hqq.core.quantize import HQQLinear

# 按速度顺序尝试后端
for backend in ["marlin", "torchao_int4", "aten", "pytorch_compile"]:
    try:
        HQQLinear.set_backend(backend)
        print(f"使用 {backend}")
        break
    except:
        continue
```

2. **启用 torch.compile**：
```python
import torch
model = torch.compile(model, mode="reduce-overhead")
```

3. **使用 CUDA graphs**（用于固定输入形状）：
```python
# 预热
for _ in range(3):
    model.generate(**inputs, max_new_tokens=100)

# 启用 CUDA graphs
torch.cuda.synchronize()
```

### 推理时内存使用高

**问题**：量化模型内存使用比预期高

**解决方案**：

1. **清理 KV 缓存**：
```python
# 使用 past_key_values 管理
outputs = model.generate(
    **inputs,
    max_new_tokens=100,
    use_cache=True,
    return_dict_in_generate=True
)
# 使用后清理
del outputs.past_key_values
torch.cuda.empty_cache()
```

2. **减少批量大小**：
```python
# 用更小批量处理
batch_size = 4  # 如 OOM 则减少
for i in range(0, len(prompts), batch_size):
    batch = prompts[i:i+batch_size]
    outputs = model.generate(...)
    torch.cuda.empty_cache()
```

3. **使用梯度检查点**（用于训练）：
```python
model.gradient_checkpointing_enable()
```

## 质量问题

### 生成质量差

**问题**：量化模型产生乱码或低质量输出

**解决方案**：

1. **增加精度**：
```python
# 尝试更高比特宽度
config = HqqConfig(nbits=8, group_size=128)  # 从高开始
# 然后逐步降低：8 -> 4 -> 3 -> 2
```

2. **使用更小组大小**：
```python
config = HqqConfig(
    nbits=4,
    group_size=32  # 更小 = 更准确，更多内存
)
```

3. **跳过敏感层**：
```python
config = HqqConfig(
    nbits=4,
    group_size=64,
    skip_modules=["embed_tokens", "lm_head", "model.layers.0"]
)
```

4. **比较输出**：
```python
def compare_outputs(original_model, quantized_model, prompt):
    """比较原始和量化模型的输出。"""
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    with torch.no_grad():
        orig_out = original_model.generate(**inputs, max_new_tokens=50)
        quant_out = quantized_model.generate(**inputs, max_new_tokens=50)

    print("原始:", tokenizer.decode(orig_out[0]))
    print("量化:", tokenizer.decode(quant_out[0]))
```

### 困惑度退化

**问题**：量化后困惑度显著增加

**诊断**：
```python
import torch
from datasets import load_dataset

def measure_perplexity(model, tokenizer, dataset_name="wikitext", split="test"):
    """测量模型困惑度。"""
    dataset = load_dataset(dataset_name, "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(dataset["text"])

    encodings = tokenizer(text, return_tensors="pt")
    max_length = 2048
    stride = 512

    nlls = []
    for i in range(0, encodings.input_ids.size(1), stride):
        begin = max(i + stride - max_length, 0)
        end = min(i + stride, encodings.input_ids.size(1))

        input_ids = encodings.input_ids[:, begin:end].to(model.device)
        target_ids = input_ids.clone()
        target_ids[:, :-stride] = -100

        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)
            nlls.append(outputs.loss)

    ppl = torch.exp(torch.stack(nlls).mean())
    return ppl.item()

# 比较
orig_ppl = measure_perplexity(original_model, tokenizer)
quant_ppl = measure_perplexity(quantized_model, tokenizer)
print(f"原始 PPL: {orig_ppl:.2f}")
print(f"量化 PPL: {quant_ppl:.2f}")
print(f"退化: {((quant_ppl - orig_ppl) / orig_ppl * 100):.1f}%")
```

## 集成问题

### HuggingFace 集成错误

**错误**：`ValueError: Unknown quantization method: hqq`

**修复**：
```bash
# 更新 transformers
pip install -U transformers>=4.36.0
```

**错误**：`AttributeError: 'HqqConfig' object has no attribute`

**修复**：
```python
from transformers import HqqConfig

# 使用正确的参数名
config = HqqConfig(
    nbits=4,           # 不是 'bits'
    group_size=64,     # 不是 'groupsize'
    axis=1             # 不是 'quant_axis'
)
```

### vLLM 集成问题

**错误**：`ValueError: HQQ quantization not supported`

**修复**：
```bash
# 更新 vLLM
pip install -U vllm>=0.3.0
```

**用法**：
```python
from vllm import LLM

# 加载预量化模型
llm = LLM(
    model="mobiuslabsgmbh/Llama-3.1-8B-HQQ-4bit",
    quantization="hqq"
)
```

### PEFT 集成问题

**错误**：`RuntimeError: Cannot apply LoRA to quantized layer`

**修复**：
```python
from peft import prepare_model_for_kbit_training

# 为训练准备模型
model = prepare_model_for_kbit_training(model)

# 然后应用 LoRA
model = get_peft_model(model, lora_config)
```

## 调试技巧

### 启用详细日志

```python
import logging

logging.basicConfig(level=logging.DEBUG)
logging.getLogger("hqq").setLevel(logging.DEBUG)
```

### 验证量化已应用

```python
def verify_quantization(model):
    """检查模型是否正确量化。"""
    from hqq.core.quantize import HQQLinear

    total_linear = 0
    quantized_linear = 0

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            total_linear += 1
        elif isinstance(module, HQQLinear):
            quantized_linear += 1
            print(f"已量化: {name} ({module.W_q.dtype}, {module.W_q.shape})")

    print(f"\n总 Linear 层: {total_linear}")
    print(f"已量化: {quantized_linear}")
    print(f"比例: {quantized_linear / max(total_linear + quantized_linear, 1) * 100:.1f}%")

verify_quantization(model)
```

### 内存分析

```python
import torch

def profile_memory():
    """分析 GPU 内存使用。"""
    print(f"已分配: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print(f"已保留: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    print(f"最大已分配: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")

# 量化前
profile_memory()

# 量化后
model = load_quantized_model(...)
profile_memory()
```

## 获取帮助

1. **GitHub Issues**: https://github.com/mobiusml/hqq/issues
2. **HuggingFace 论坛**: https://discuss.huggingface.co
3. **Discord**: 查看 HQQ 社区频道

### 报告问题

请包含：
- HQQ 版本：`pip show hqq`
- PyTorch 版本：`python -c "import torch; print(torch.__version__)"`
- CUDA 版本：`nvcc --version`
- GPU 型号：`nvidia-smi --query-gpu=name --format=csv`
- 完整错误堆栈跟踪
- 最小复现代码
