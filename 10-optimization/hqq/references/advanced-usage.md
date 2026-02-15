# HQQ 高级用法指南

## 自定义后端配置

### 按硬件选择后端

```python
from hqq.core.quantize import HQQLinear
import torch

def select_optimal_backend():
    """根据硬件选择最佳后端。"""
    device = torch.cuda.get_device_properties(0)
    compute_cap = device.major * 10 + device.minor

    if compute_cap >= 80:  # Ampere+
        return "marlin"
    elif compute_cap >= 70:  # Volta/Turing
        return "aten"
    else:
        return "pytorch_compile"

backend = select_optimal_backend()
HQQLinear.set_backend(backend)
print(f"使用后端: {backend}")
```

### 每层后端分配

```python
from hqq.core.quantize import HQQLinear

def set_layer_backends(model):
    """按层类型分配最佳后端。"""
    for name, module in model.named_modules():
        if isinstance(module, HQQLinear):
            if "attn" in name:
                module.set_backend("marlin")  # 注意力层快速
            elif "mlp" in name:
                module.set_backend("bitblas")  # MLP 灵活
            else:
                module.set_backend("aten")

set_layer_backends(model)
```

### TorchAO 集成

```python
from hqq.core.quantize import HQQLinear
import torchao

# 启用 TorchAO int4 后端
HQQLinear.set_backend("torchao_int4")

# 配置 TorchAO 选项
import torch
torch._inductor.config.coordinate_descent_tuning = True
torch._inductor.config.triton.unique_kernel_names = True
```

## 混合精度量化

### 层特定配置

```python
from hqq.core.quantize import BaseQuantizeConfig
from transformers import AutoModelForCausalLM

# 按层模式定义配置
quant_configs = {
    # 嵌入：保持全精度
    "embed_tokens": None,
    "lm_head": None,

    # 注意力：4-bit 配合更大组
    "self_attn.q_proj": BaseQuantizeConfig(nbits=4, group_size=128),
    "self_attn.k_proj": BaseQuantizeConfig(nbits=4, group_size=128),
    "self_attn.v_proj": BaseQuantizeConfig(nbits=4, group_size=128),
    "self_attn.o_proj": BaseQuantizeConfig(nbits=4, group_size=128),

    # MLP：更激进的 2-bit
    "mlp.gate_proj": BaseQuantizeConfig(nbits=2, group_size=32),
    "mlp.up_proj": BaseQuantizeConfig(nbits=2, group_size=32),
    "mlp.down_proj": BaseQuantizeConfig(nbits=3, group_size=64),
}

def quantize_with_mixed_precision(model, configs):
    """应用混合精度量化。"""
    from hqq.core.quantize import HQQLinear

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            for pattern, config in configs.items():
                if pattern in name:
                    if config is None:
                        continue  # 跳过量化的
                    parent = get_parent_module(model, name)
                    setattr(parent, name.split(".")[-1],
                            HQQLinear(module, config))
                    break
    return model
```

### 基于敏感度的量化

```python
import torch
from hqq.core.quantize import BaseQuantizeConfig, HQQLinear

def measure_layer_sensitivity(model, calibration_data, layer_name):
    """测量层的量化敏感度。"""
    original_output = None
    quantized_output = None

    # 获取原始输出
    def hook_original(module, input, output):
        nonlocal original_output
        original_output = output.clone()

    layer = dict(model.named_modules())[layer_name]
    handle = layer.register_forward_hook(hook_original)

    with torch.no_grad():
        model(calibration_data)
    handle.remove()

    # 量化并测量误差
    for nbits in [4, 3, 2]:
        config = BaseQuantizeConfig(nbits=nbits, group_size=64)
        quant_layer = HQQLinear(layer, config)

        with torch.no_grad():
            quantized_output = quant_layer(calibration_data)

        error = torch.mean((original_output - quantized_output) ** 2).item()
        print(f"{layer_name} @ {nbits}-bit: MSE = {error:.6f}")

# 基于敏感度自动选择精度
def auto_select_precision(sensitivity_results, threshold=0.01):
    """基于敏感度阈值选择精度。"""
    configs = {}
    for layer_name, errors in sensitivity_results.items():
        for nbits, error in sorted(errors.items()):
            if error < threshold:
                configs[layer_name] = BaseQuantizeConfig(nbits=nbits, group_size=64)
                break
    return configs
```

## 高级量化选项

### 自定义零点处理

```python
from hqq.core.quantize import BaseQuantizeConfig

# 对称量化（零点 = 0）
config_symmetric = BaseQuantizeConfig(
    nbits=4,
    group_size=64,
    axis=1,
    zero_point=False  # 无零点，对称
)

# 非对称量化（学习零点）
config_asymmetric = BaseQuantizeConfig(
    nbits=4,
    group_size=64,
    axis=1,
    zero_point=True  # 包含零点
)
```

### 轴选择

```python
from hqq.core.quantize import BaseQuantizeConfig

# 沿输出维度量化（默认，推理更好）
config_axis1 = BaseQuantizeConfig(
    nbits=4,
    group_size=64,
    axis=1  # 输出维度
)

# 沿输入维度量化（某些架构更好）
config_axis0 = BaseQuantizeConfig(
    nbits=4,
    group_size=64,
    axis=0  # 输入维度
)
```

### 组大小优化

```python
def find_optimal_group_size(layer, test_input, target_bits=4):
    """为层找到最佳组大小。"""
    from hqq.core.quantize import BaseQuantizeConfig, HQQLinear
    import torch

    group_sizes = [16, 32, 64, 128, 256]
    results = {}

    with torch.no_grad():
        original_output = layer(test_input)

        for gs in group_sizes:
            config = BaseQuantizeConfig(nbits=target_bits, group_size=gs)
            quant_layer = HQQLinear(layer.clone(), config)
            quant_output = quant_layer(test_input)

            mse = torch.mean((original_output - quant_output) ** 2).item()
            memory = quant_layer.W_q.numel() * target_bits / 8

            results[gs] = {"mse": mse, "memory_bytes": memory}
            print(f"组大小 {gs}: MSE={mse:.6f}, 内存={memory/1024:.1f}KB")

    return results
```

## 模型导出和部署

### 导出为 ONNX

```python
import torch
from transformers import AutoModelForCausalLM, HqqConfig

# 加载量化模型
config = HqqConfig(nbits=4, group_size=64)
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    quantization_config=config,
    device_map="cpu"
)

# 导出到 ONNX（需要反量化以兼容）
dummy_input = torch.randint(0, 32000, (1, 128))
torch.onnx.export(
    model,
    dummy_input,
    "model_hqq.onnx",
    input_names=["input_ids"],
    output_names=["logits"],
    dynamic_axes={"input_ids": {0: "batch", 1: "seq_len"}}
)
```

### SafeTensors 导出

```python
from safetensors.torch import save_file

def export_hqq_safetensors(model, output_path):
    """将 HQQ 模型导出为 safetensors 格式。"""
    tensors = {}

    for name, param in model.named_parameters():
        tensors[name] = param.data.cpu()

    # 包含量化元数据
    for name, module in model.named_modules():
        if hasattr(module, "W_q"):
            tensors[f"{name}.W_q"] = module.W_q.cpu()
            tensors[f"{name}.scale"] = module.scale.cpu()
            if hasattr(module, "zero"):
                tensors[f"{name}.zero"] = module.zero.cpu()

    save_file(tensors, output_path)

export_hqq_safetensors(model, "model_hqq.safetensors")
```

## 性能优化

### 内核融合

```python
import torch
from hqq.core.quantize import HQQLinear

# 启用 torch.compile 进行内核融合
def optimize_model(model):
    """应用推理优化。"""
    # 设置最佳后端
    HQQLinear.set_backend("marlin")

    # 带优化编译
    model = torch.compile(
        model,
        mode="reduce-overhead",
        fullgraph=True
    )

    return model

model = optimize_model(model)
```

### 批量大小优化

```python
def find_optimal_batch_size(model, tokenizer, max_batch=64):
    """找到吞吐量最佳批量大小。"""
    import time

    prompt = "Hello, world!"
    inputs = tokenizer([prompt], return_tensors="pt", padding=True)

    results = {}
    for batch_size in [1, 2, 4, 8, 16, 32, max_batch]:
        try:
            batch_inputs = {
                k: v.repeat(batch_size, 1).to(model.device)
                for k, v in inputs.items()
            }

            # 预热
            model.generate(**batch_inputs, max_new_tokens=10)

            # 基准测试
            torch.cuda.synchronize()
            start = time.time()
            for _ in range(5):
                model.generate(**batch_inputs, max_new_tokens=50)
            torch.cuda.synchronize()

            elapsed = (time.time() - start) / 5
            throughput = batch_size * 50 / elapsed

            results[batch_size] = {
                "time": elapsed,
                "throughput": throughput
            }
            print(f"批量 {batch_size}: {throughput:.1f} tokens/秒")

        except torch.cuda.OutOfMemoryError:
            print(f"批量 {batch_size}: OOM")
            break

    return results
```

### 内存高效推理

```python
import torch
from contextlib import contextmanager

@contextmanager
def low_memory_inference(model):
    """内存高效推理的上下文管理器。"""
    # 禁用梯度计算
    with torch.no_grad():
        # 启用推理模式
        with torch.inference_mode():
            # 推理前清理缓存
            torch.cuda.empty_cache()
            yield
            # 推理后清理缓存
            torch.cuda.empty_cache()

# 使用
with low_memory_inference(model):
    outputs = model.generate(**inputs, max_new_tokens=100)
```

## 基准测试

### 综合基准测试套件

```python
import time
import torch
from dataclasses import dataclass
from typing import Dict, List

@dataclass
class BenchmarkResult:
    latency_ms: float
    throughput: float
    memory_mb: float
    perplexity: float

def benchmark_hqq_model(model, tokenizer, test_texts: List[str]) -> BenchmarkResult:
    """HQQ 模型的综合基准测试。"""
    device = next(model.parameters()).device

    # 准备输入
    inputs = tokenizer(test_texts, return_tensors="pt", padding=True).to(device)

    # 内存测量
    torch.cuda.reset_peak_memory_stats()

    # 延迟测量
    torch.cuda.synchronize()
    start = time.time()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False
        )

    torch.cuda.synchronize()
    latency = (time.time() - start) * 1000

    # 计算指标
    total_tokens = outputs.shape[0] * outputs.shape[1]
    throughput = total_tokens / (latency / 1000)
    memory = torch.cuda.max_memory_allocated() / 1024 / 1024

    # 困惑度（简化）
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        perplexity = torch.exp(outputs.loss).item()

    return BenchmarkResult(
        latency_ms=latency,
        throughput=throughput,
        memory_mb=memory,
        perplexity=perplexity
    )

# 比较不同配置
def compare_quantization_configs(model_name, configs: Dict[str, dict]):
    """比较不同的 HQQ 配置。"""
    results = {}

    for name, config in configs.items():
        print(f"\n基准测试: {name}")
        model = load_hqq_model(model_name, **config)
        result = benchmark_hqq_model(model, tokenizer, test_texts)
        results[name] = result

        print(f"  延迟: {result.latency_ms:.1f}ms")
        print(f"  吞吐量: {result.throughput:.1f} tok/s")
        print(f"  内存: {result.memory_mb:.1f}MB")
        print(f"  困惑度: {result.perplexity:.2f}")

        del model
        torch.cuda.empty_cache()

    return results
```

## 集成示例

### LangChain 集成

```python
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, HqqConfig, pipeline

# 加载 HQQ 模型
config = HqqConfig(nbits=4, group_size=64)
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    quantization_config=config,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")

# 创建流水线
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=256
)

# 为 LangChain 包装
llm = HuggingFacePipeline(pipeline=pipe)

# 在链中使用
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

prompt = PromptTemplate(
    input_variables=["question"],
    template="Answer the question: {question}"
)

chain = LLMChain(llm=llm, prompt=prompt)
result = chain.run("What is machine learning?")
```

### Gradio 界面

```python
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer, HqqConfig

# 加载模型
config = HqqConfig(nbits=4, group_size=64)
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    quantization_config=config,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")

def generate(prompt, max_tokens, temperature):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=int(max_tokens),
        temperature=temperature,
        do_sample=temperature > 0
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

demo = gr.Interface(
    fn=generate,
    inputs=[
        gr.Textbox(label="提示词"),
        gr.Slider(10, 500, value=100, label="最大 Tokens"),
        gr.Slider(0, 2, value=0.7, label="温度")
    ],
    outputs=gr.Textbox(label="输出"),
    title="HQQ 量化大语言模型"
)

demo.launch()
```
