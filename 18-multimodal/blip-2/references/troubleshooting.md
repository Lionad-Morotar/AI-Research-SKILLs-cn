# BLIP-2 故障排除指南

## 安装问题

### 导入错误

**错误**：`ModuleNotFoundError: No module named 'transformers'`

**解决方案**：
```bash
# 安装带视觉支持的 transformers
pip install transformers[vision] accelerate

# 或安装所有可选依赖
pip install transformers accelerate torch Pillow scipy

# 验证安装
python -c "from transformers import Blip2ForConditionalGeneration; print('OK')"
```

### LAVIS 安装失败

**错误**：安装 salesforce-lavis 时出错

**解决方案**：
```bash
# 从源码安装
git clone https://github.com/salesforce/LAVIS.git
cd LAVIS
pip install -e .

# 或指定版本
pip install salesforce-lavis==1.0.2

# 如果问题持续，单独安装依赖
pip install omegaconf iopath timm webdataset
pip install salesforce-lavis --no-deps
```

### CUDA 版本不匹配

**错误**：`RuntimeError: CUDA error: no kernel image is available`

**解决方案**：
```bash
# 检查 CUDA 版本
nvcc --version
python -c "import torch; print(torch.version.cuda)"

# 安装匹配的 PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 对于 CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## 模型加载问题

### 加载时内存不足

**错误**：模型加载期间出现 `torch.cuda.OutOfMemoryError`

**解决方案**：
```python
# 使用量化
from transformers import BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(load_in_8bit=True)
model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-2.7b",
    quantization_config=quantization_config,
    device_map="auto"
)

# 或 4 位量化
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16
)

# 使用较小的模型
model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-2.7b",  # 而不是 6.7b 或 flan-t5-xxl
    torch_dtype=torch.float16,
    device_map="auto"
)

# 卸载到 CPU
model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-6.7b",
    device_map="auto",
    offload_folder="offload"
)
```

### 模型下载失败

**错误**：连接错误或下载不完整

**解决方案**：
```python
# 设置缓存目录
import os
os.environ["HF_HOME"] = "/path/to/cache"

# 恢复下载
from huggingface_hub import snapshot_download
snapshot_download(
    "Salesforce/blip2-opt-2.7b",
    resume_download=True
)

# 下载后仅使用本地文件
model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-2.7b",
    local_files_only=True
)
```

### 权重加载错误

**错误**：`RuntimeError: Error(s) in loading state_dict`

**解决方案**：
```python
# 忽略不匹配的权重
model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-2.7b",
    ignore_mismatched_sizes=True
)

# 检查模型架构是否与检查点匹配
from transformers import AutoConfig
config = AutoConfig.from_pretrained("Salesforce/blip2-opt-2.7b")
print(config.text_config.model_type)  # 应该是 'opt'
```

## 推理问题

### 图像格式错误

**错误**：`ValueError: Unable to create tensor`

**解决方案**：
```python
from PIL import Image

# 确保为 RGB 格式
image = Image.open("image.jpg").convert("RGB")

# 处理不同格式
def load_image(path):
    image = Image.open(path)

    # 将 RGBA 转换为 RGB
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[3])
        image = background
    elif image.mode != "RGB":
        image = image.convert("RGB")

    return image

# 处理 URL 图像
import requests
from io import BytesIO

def load_image_from_url(url):
    response = requests.get(url)
    image = Image.open(BytesIO(response.content))
    return image.convert("RGB")
```

### 输出为空或无意义

**问题**：模型返回空字符串或乱码

**解决方案**：
```python
# 检查输入预处理
inputs = processor(images=image, return_tensors="pt")
print(f"Pixel values shape: {inputs['pixel_values'].shape}")
# 单张图像应为 [1, 3, 224, 224]

# 确保正确的数据类型
inputs = inputs.to("cuda", torch.float16)

# 使用更好的生成参数
generated_ids = model.generate(
    **inputs,
    max_new_tokens=100,
    min_length=10,
    num_beams=5,
    do_sample=False  # 调试时使用确定性
)

# 检查解码器起始 token
print(f"Generated IDs: {generated_ids}")
```

### 生成速度慢

**问题**：生成耗时过长

**解决方案**：
```python
# 减少 max_new_tokens
generated_ids = model.generate(**inputs, max_new_tokens=30)

# 使用贪婪解码（比束搜索更快）
generated_ids = model.generate(
    **inputs,
    max_new_tokens=50,
    num_beams=1,
    do_sample=False
)

# 启用模型编译（PyTorch 2.0+）
model = torch.compile(model)

# 使用 Flash Attention
model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-2.7b",
    torch_dtype=torch.float16,
    attn_implementation="flash_attention_2",
    device_map="auto"
)
```

### 批处理错误

**错误**：批处理时维度不匹配

**解决方案**：
```python
# 使用填充确保图像大小一致
inputs = processor(
    images=images,
    return_tensors="pt",
    padding=True
)

# 处理可变大小的图像
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# 确保处理前所有图像大小相同
images = [transform(img) for img in images]

# 对于文本输入，使用填充
inputs = processor(
    images=images,
    text=questions,
    return_tensors="pt",
    padding="max_length",
    max_length=32,
    truncation=True
)
```

## 内存问题

### CUDA 内存不足

**错误**：`torch.cuda.OutOfMemoryError: CUDA out of memory`

**解决方案**：
```python
# 推理前清除缓存
torch.cuda.empty_cache()

# 使用较小的批大小
batch_size = 1  # 从 1 开始

# 顺序处理
results = []
for image in images:
    inputs = processor(images=image, return_tensors="pt").to("cuda", torch.float16)
    generated_ids = model.generate(**inputs, max_new_tokens=50)
    results.append(processor.decode(generated_ids[0], skip_special_tokens=True))
    torch.cuda.empty_cache()

# 使用梯度检查点
model.gradient_checkpointing_enable()

# 监控内存
print(f"Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
print(f"Cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
```

### 批处理时内存泄漏

**问题**：内存随时间增长

**解决方案**：
```python
import gc

# 显式删除张量
del inputs, generated_ids
gc.collect()
torch.cuda.empty_cache()

# 使用上下文管理器
with torch.inference_mode():
    inputs = processor(images=image, return_tensors="pt").to("cuda", torch.float16)
    generated_ids = model.generate(**inputs, max_new_tokens=50)
    caption = processor.decode(generated_ids[0], skip_special_tokens=True)

# 推理后移动到 CPU
caption = processor.decode(generated_ids.cpu()[0], skip_special_tokens=True)
```

## 质量问题

### 描述质量差

**问题**：描述过于笼统或不准确

**解决方案**：
```python
# 使用更大的模型
model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-flan-t5-xl",  # 比 OPT 质量更好
    torch_dtype=torch.float16,
    device_map="auto"
)

# 使用提示词获得更好的描述
inputs = processor(
    images=image,
    text="a detailed description of the image:",
    return_tensors="pt"
)

# 通过采样增加多样性
generated_ids = model.generate(
    **inputs,
    max_new_tokens=100,
    num_beams=5,
    num_return_sequences=3,  # 生成多个
    temperature=0.9,
    do_sample=True
)

# 从多个候选中选择最佳
```

### VQA 幻觉

**问题**：模型编造图像中没有的信息

**解决方案**：
```python
# 使用更具体的问题
# 而不是 "What is happening?"
# 问 "Is there a person in this image?"

# 降低温度
generated_ids = model.generate(
    **inputs,
    max_new_tokens=30,
    temperature=0.3,  # 更集中
    do_sample=True
)

# 使用束搜索（更确定性）
generated_ids = model.generate(
    **inputs,
    max_new_tokens=30,
    num_beams=5,
    do_sample=False
)

# 添加约束
generated_ids = model.generate(
    **inputs,
    max_new_tokens=30,
    no_repeat_ngram_size=3,
)
```

### 颜色/物体识别错误

**问题**：模型识别错误的颜色或物体

**解决方案**：
```python
# 确保图像是 RGB 而非 BGR
import cv2
image_cv = cv2.imread("image.jpg")
image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
image = Image.fromarray(image_rgb)

# 检查图像质量
print(f"Image size: {image.size}")
print(f"Image mode: {image.mode}")

# 如果可能，使用更高分辨率（但处理器会调整为 224x224）

# 提出更具体的问题
# 而不是 "What color is it?"
# 问 "Is the car red or blue?"
```

## 处理器问题

### 分词器警告

**警告**：`Asking to pad but the tokenizer does not have a padding token`

**解决方案**：
```python
# 设置填充 token
processor.tokenizer.pad_token = processor.tokenizer.eos_token

# 或在处理时指定
inputs = processor(
    images=image,
    text=question,
    return_tensors="pt",
    padding="max_length",
    max_length=32
)
```

### 图像归一化问题

**问题**：由于归一化导致意外结果

**解决方案**：
```python
# 检查处理器的图像归一化
print(processor.image_processor.image_mean)
print(processor.image_processor.image_std)

# 如需手动归一化
from torchvision import transforms

normalize = transforms.Normalize(
    mean=processor.image_processor.image_mean,
    std=processor.image_processor.image_std
)

# 或使用原始像素值
inputs = processor(
    images=image,
    return_tensors="pt",
    do_normalize=False  # 跳过归一化
)
```

## LAVIS 特定问题

### 配置未找到

**错误**：`ConfigError: Config file not found`

**解决方案**：
```python
# 正确使用注册表
from lavis.common.registry import registry
from lavis.models import load_model_and_preprocess

# 检查可用模型
print(registry.list_models())

# 使用显式配置加载
model, vis_processors, txt_processors = load_model_and_preprocess(
    name="blip2_opt",
    model_type="pretrain_opt2.7b",
    is_eval=True,
    device="cuda"
)
```

### 数据集加载错误

**错误**：`Dataset not found` 或下载问题

**解决方案**：
```python
from lavis.datasets.builders import load_dataset

# 设置下载目录
import os
os.environ["LAVIS_DATASETS_ROOT"] = "/path/to/datasets"

# 先手动下载
# 然后使用本地文件加载
dataset = load_dataset("coco_caption", split="val")
```

## 常见错误信息

| 错误 | 原因 | 解决方案 |
|------|------|----------|
| `CUDA out of memory` | 模型太大 | 使用量化或更小的模型 |
| `Unable to create tensor` | 无效的图像格式 | 转换为 RGB PIL 图像 |
| `padding_side must be` | 分词器配置 | 显式设置 pad_token |
| `Expected 4D input` | 错误的张量形状 | 用 unsqueeze(0) 添加批次维度 |
| `device mismatch` | 张量在不同设备上 | 全部移动到同一设备 |
| `half() not implemented` | CPU 不支持 FP16 | 在 CPU 上使用 float32 |

## 获取帮助

1. **HuggingFace 论坛**：https://discuss.huggingface.co
2. **LAVIS GitHub Issues**：https://github.com/salesforce/LAVIS/issues
3. **论文**：https://arxiv.org/abs/2301.12597
4. **模型卡片**：https://huggingface.co/Salesforce/blip2-opt-2.7b

### 报告问题时请包含

- Python 版本
- transformers/lavis 版本
- PyTorch 和 CUDA 版本
- GPU 型号和显存
- 完整的错误追踪
- 最小可复现代码
- 图像分辨率和格式
