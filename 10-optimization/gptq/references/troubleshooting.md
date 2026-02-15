# GPTQ 故障排除指南

GPTQ 量化和推理的常见问题及解决方案。

## 安装问题

### CUDA 不匹配
```bash
# 检查 CUDA 版本
nvcc --version
python -c "import torch; print(torch.version.cuda)"

# 安装匹配版本
pip install auto-gptq --extra-index-url https://huggingface.github.io/autogptq-index/whl/cu118/  # CUDA 11.8
```

### 构建错误
```bash
# 安装构建依赖
pip install auto-gptq --no-build-isolation

# Ubuntu
sudo apt-get install python3-dev
```

## 运行时问题

### 推理速度慢
```python
# 尝试不同后端
model = AutoGPTQForCausalLM.from_quantized(
    model_name,
    use_exllama=True  # 最快（尝试 v1 或 v2）
)

# 或 Marlin（Ampere+ GPU）
model = AutoGPTQForCausalLM.from_quantized(
    model_name,
    use_marlin=True
)
```

### 推理时 OOM
```python
# 减少批量大小
outputs = model.generate(**inputs, batch_size=1)

# 使用 CPU 卸载
model = AutoGPTQForCausalLM.from_quantized(
    model_name,
    device_map="auto",
    max_memory={"cpu": "100GB"}
)

# 减少上下文
model.seqlen = 1024  # 而不是 2048
```

### 输出质量差
```python
# 用更好的校准重新量化
# 1. 使用更多样本（256 而不是 128）
# 2. 使用特定领域数据
# 3. 更低阻尼：damp_percent=0.005
# 4. 启用 desc_act=True
```

## 量化问题

### 量化非常慢
```bash
# 预期时间（7B 模型）：
# - A100: 10-15 分钟
# - RTX 4090: 20-30 分钟
# - CPU: 2-4 小时

# 加速方法：
# 1. 使用 GPU
# 2. 减少样本（64 而不是 256）
# 3. 禁用 desc_act
# 4. 使用多 GPU
```

### 量化崩溃
```python
# 减少内存使用
model = AutoGPTQForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    max_memory={"cpu": "100GB"}  # 卸载到 CPU
)

# 或逐层量化（更慢但可行）
model.quantize(calibration_data, batch_size=1)
```
