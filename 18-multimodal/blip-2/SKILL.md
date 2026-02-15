---
name: blip-2-vision-language
description: 视觉-语言预训练框架，连接冻结的图像编码器和大语言模型。当需要图像描述、视觉问答、图文检索或具有最先进零样本性能的多模态对话时使用。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Multimodal, Vision-Language, Image Captioning, VQA, Zero-Shot]
dependencies: [transformers>=4.30.0, torch>=1.10.0, Pillow]
---

# BLIP-2: 视觉-语言预训练

使用 Salesforce 的 BLIP-2 进行视觉-语言任务的全面指南，结合冻结的图像编码器和大语言模型。

## 何时使用 BLIP-2

**在以下情况下使用 BLIP-2：**
- 需要生成自然描述的高质量图像描述
- 构建视觉问答 (VQA) 系统
- 需要零样本图文理解，无需针对特定任务训练
- 希望利用大语言模型推理能力处理视觉任务
- 构建多模态对话 AI
- 需要图文检索或匹配

**核心特性：**
- **Q-Former 架构**：轻量级查询 Transformer 连接视觉和语言
- **冻结骨干网络效率**：无需微调大型视觉/语言模型
- **多种大语言模型后端**：OPT (2.7B, 6.7B) 和 FlanT5 (XL, XXL)
- **零样本能力**：无需针对特定任务训练即可获得出色性能
- **高效训练**：仅训练 Q-Former（约 1.88 亿参数）
- **最先进结果**：在 VQA 基准测试中超越更大的模型

**使用替代方案：**
- **LLaVA**：用于指令跟随的多模态对话
- **InstructBLIP**：用于改进的指令跟随（BLIP-2 的继任者）
- **GPT-4V/Claude 3**：用于生产级多模态对话（专有）
- **CLIP**：用于简单的图文相似度计算，无需生成
- **Flamingo**：用于少样本视觉学习

## 快速开始

### 安装

```bash
# HuggingFace Transformers（推荐）
pip install transformers accelerate torch Pillow

# 或 LAVIS 库（Salesforce 官方）
pip install salesforce-lavis
```

### 基本图像描述

```python
import torch
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration

# 加载模型和处理器
processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-2.7b",
    torch_dtype=torch.float16,
    device_map="auto"
)

# 加载图像
image = Image.open("photo.jpg").convert("RGB")

# 生成描述
inputs = processor(images=image, return_tensors="pt").to("cuda", torch.float16)
generated_ids = model.generate(**inputs, max_new_tokens=50)
caption = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(caption)
```

### 视觉问答

```python
# 询问关于图像的问题
question = "What color is the car in this image?"

inputs = processor(images=image, text=question, return_tensors="pt").to("cuda", torch.float16)
generated_ids = model.generate(**inputs, max_new_tokens=50)
answer = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(answer)
```

### 使用 LAVIS 库

```python
import torch
from lavis.models import load_model_and_preprocess
from PIL import Image

# 加载模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, vis_processors, txt_processors = load_model_and_preprocess(
    name="blip2_opt",
    model_type="pretrain_opt2.7b",
    is_eval=True,
    device=device
)

# 处理图像
image = Image.open("photo.jpg").convert("RGB")
image = vis_processors["eval"](image).unsqueeze(0).to(device)

# 描述
caption = model.generate({"image": image})
print(caption)

# VQA
question = txt_processors["eval"]("What is in this image?")
answer = model.generate({"image": image, "prompt": question})
print(answer)
```

## 核心概念

### 架构概览

```
BLIP-2 Architecture:
┌─────────────────────────────────────────────────────────────┐
│                        Q-Former                              │
│  ┌─────────────────────────────────────────────────────┐    │
│  │     Learned Queries (32 queries × 768 dim)          │    │
│  └────────────────────────┬────────────────────────────┘    │
│                           │                                  │
│  ┌────────────────────────▼────────────────────────────┐    │
│  │    Cross-Attention with Image Features               │    │
│  └────────────────────────┬────────────────────────────┘    │
│                           │                                  │
│  ┌────────────────────────▼────────────────────────────┐    │
│  │    Self-Attention Layers (Transformer)               │    │
│  └────────────────────────┬────────────────────────────┘    │
└───────────────────────────┼─────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────┐
│  Frozen Vision Encoder    │      Frozen LLM                  │
│  (ViT-G/14 from EVA-CLIP) │      (OPT or FlanT5)            │
└─────────────────────────────────────────────────────────────┘
```

### 模型变体

| Model | LLM Backend | Size | Use Case |
|-------|-------------|------|----------|
| `blip2-opt-2.7b` | OPT-2.7B | ~4GB | 通用图像描述、VQA |
| `blip2-opt-6.7b` | OPT-6.7B | ~8GB | 更好的推理能力 |
| `blip2-flan-t5-xl` | FlanT5-XL | ~5GB | 指令跟随 |
| `blip2-flan-t5-xxl` | FlanT5-XXL | ~13GB | 最佳质量 |

### Q-Former 组件

| Component | Description | Parameters |
|-----------|-------------|------------|
| Learned queries | 固定的一组可学习嵌入 | 32 × 768 |
| Image transformer | 对视觉特征的交叉注意力 | ~108M |
| Text transformer | 文本的自注意力 | ~108M |
| Linear projection | 映射到大语言模型维度 | 可变 |

## 高级用法

### 批处理

```python
from PIL import Image
import torch

# 加载多张图像
images = [Image.open(f"image_{i}.jpg").convert("RGB") for i in range(4)]
questions = [
    "What is shown in this image?",
    "Describe the scene.",
    "What colors are prominent?",
    "Is there a person in this image?"
]

# 批处理
inputs = processor(
    images=images,
    text=questions,
    return_tensors="pt",
    padding=True
).to("cuda", torch.float16)

# 生成
generated_ids = model.generate(**inputs, max_new_tokens=50)
answers = processor.batch_decode(generated_ids, skip_special_tokens=True)

for q, a in zip(questions, answers):
    print(f"Q: {q}\nA: {a}\n")
```

### 控制生成

```python
# 控制生成参数
generated_ids = model.generate(
    **inputs,
    max_new_tokens=100,
    min_length=20,
    num_beams=5,              # 束搜索
    no_repeat_ngram_size=2,   # 避免重复
    top_p=0.9,                # 核采样
    temperature=0.7,          # 创造性
    do_sample=True,           # 启用采样
)

# 确定性输出
generated_ids = model.generate(
    **inputs,
    max_new_tokens=50,
    num_beams=5,
    do_sample=False,
)
```

### 内存优化

```python
# 8 位量化
from transformers import BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(load_in_8bit=True)

model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-6.7b",
    quantization_config=quantization_config,
    device_map="auto"
)

# 4 位量化（更激进）
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16
)

model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-flan-t5-xxl",
    quantization_config=quantization_config,
    device_map="auto"
)
```

### 图文匹配

```python
# 使用 LAVIS 进行 ITM（图文匹配）
from lavis.models import load_model_and_preprocess

model, vis_processors, txt_processors = load_model_and_preprocess(
    name="blip2_image_text_matching",
    model_type="pretrain",
    is_eval=True,
    device=device
)

image = vis_processors["eval"](raw_image).unsqueeze(0).to(device)
text = txt_processors["eval"]("a dog sitting on grass")

# 获取匹配分数
itm_output = model({"image": image, "text_input": text}, match_head="itm")
itm_scores = torch.nn.functional.softmax(itm_output, dim=1)
print(f"Match probability: {itm_scores[:, 1].item():.3f}")
```

### 特征提取

```python
# 使用 Q-Former 提取图像特征
from lavis.models import load_model_and_preprocess

model, vis_processors, _ = load_model_and_preprocess(
    name="blip2_feature_extractor",
    model_type="pretrain",
    is_eval=True,
    device=device
)

image = vis_processors["eval"](raw_image).unsqueeze(0).to(device)

# 获取特征
features = model.extract_features({"image": image}, mode="image")
image_embeds = features.image_embeds  # Shape: [1, 32, 768]
image_features = features.image_embeds_proj  # Projected for matching
```

## 常用工作流

### 工作流 1：图像描述流水线

```python
import torch
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from pathlib import Path

class ImageCaptioner:
    def __init__(self, model_name="Salesforce/blip2-opt-2.7b"):
        self.processor = Blip2Processor.from_pretrained(model_name)
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )

    def caption(self, image_path: str, prompt: str = None) -> str:
        image = Image.open(image_path).convert("RGB")

        if prompt:
            inputs = self.processor(images=image, text=prompt, return_tensors="pt")
        else:
            inputs = self.processor(images=image, return_tensors="pt")

        inputs = inputs.to("cuda", torch.float16)

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=50,
            num_beams=5
        )

        return self.processor.decode(generated_ids[0], skip_special_tokens=True)

    def caption_batch(self, image_paths: list, prompt: str = None) -> list:
        images = [Image.open(p).convert("RGB") for p in image_paths]

        if prompt:
            inputs = self.processor(
                images=images,
                text=[prompt] * len(images),
                return_tensors="pt",
                padding=True
            )
        else:
            inputs = self.processor(images=images, return_tensors="pt", padding=True)

        inputs = inputs.to("cuda", torch.float16)

        generated_ids = self.model.generate(**inputs, max_new_tokens=50)
        return self.processor.batch_decode(generated_ids, skip_special_tokens=True)

# 使用示例
captioner = ImageCaptioner()

# 单张图像
caption = captioner.caption("photo.jpg")
print(f"Caption: {caption}")

# 带提示词的风格描述
caption = captioner.caption("photo.jpg", "a detailed description of")
print(f"Detailed: {caption}")

# 批处理
captions = captioner.caption_batch(["img1.jpg", "img2.jpg", "img3.jpg"])
for i, cap in enumerate(captions):
    print(f"Image {i+1}: {cap}")
```

### 工作流 2：视觉问答系统

```python
class VisualQA:
    def __init__(self, model_name="Salesforce/blip2-flan-t5-xl"):
        self.processor = Blip2Processor.from_pretrained(model_name)
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        self.current_image = None
        self.current_inputs = None

    def set_image(self, image_path: str):
        """加载图像用于多个问题。"""
        self.current_image = Image.open(image_path).convert("RGB")

    def ask(self, question: str) -> str:
        """询问关于当前图像的问题。"""
        if self.current_image is None:
            raise ValueError("No image set. Call set_image() first.")

        # 为 FlanT5 格式化问题
        prompt = f"Question: {question} Answer:"

        inputs = self.processor(
            images=self.current_image,
            text=prompt,
            return_tensors="pt"
        ).to("cuda", torch.float16)

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=50,
            num_beams=5
        )

        return self.processor.decode(generated_ids[0], skip_special_tokens=True)

    def ask_multiple(self, questions: list) -> dict:
        """针对当前图像询问多个问题。"""
        return {q: self.ask(q) for q in questions}

# 使用示例
vqa = VisualQA()
vqa.set_image("scene.jpg")

# 提问
print(vqa.ask("What objects are in this image?"))
print(vqa.ask("What is the weather like?"))
print(vqa.ask("How many people are there?"))

# 批量提问
results = vqa.ask_multiple([
    "What is the main subject?",
    "What colors are dominant?",
    "Is this indoors or outdoors?"
])
```

### 工作流 3：图像搜索/检索

```python
import torch
import numpy as np
from PIL import Image
from lavis.models import load_model_and_preprocess

class ImageSearchEngine:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.vis_processors, self.txt_processors = load_model_and_preprocess(
            name="blip2_feature_extractor",
            model_type="pretrain",
            is_eval=True,
            device=self.device
        )
        self.image_features = []
        self.image_paths = []

    def index_images(self, image_paths: list):
        """从图像构建索引。"""
        self.image_paths = image_paths

        for path in image_paths:
            image = Image.open(path).convert("RGB")
            image = self.vis_processors["eval"](image).unsqueeze(0).to(self.device)

            with torch.no_grad():
                features = self.model.extract_features({"image": image}, mode="image")
                # 使用投影特征进行匹配
                self.image_features.append(
                    features.image_embeds_proj.mean(dim=1).cpu().numpy()
                )

        self.image_features = np.vstack(self.image_features)

    def search(self, query: str, top_k: int = 5) -> list:
        """通过文本查询搜索图像。"""
        # 获取文本特征
        text = self.txt_processors["eval"](query)
        text_input = {"text_input": [text]}

        with torch.no_grad():
            text_features = self.model.extract_features(text_input, mode="text")
            text_embeds = text_features.text_embeds_proj[:, 0].cpu().numpy()

        # 计算相似度
        similarities = np.dot(self.image_features, text_embeds.T).squeeze()
        top_indices = np.argsort(similarities)[::-1][:top_k]

        return [(self.image_paths[i], similarities[i]) for i in top_indices]

# 使用示例
engine = ImageSearchEngine()
engine.index_images(["img1.jpg", "img2.jpg", "img3.jpg", ...])

# 搜索
results = engine.search("a sunset over the ocean", top_k=5)
for path, score in results:
    print(f"{path}: {score:.3f}")
```

## 输出格式

### 生成输出

```python
# 直接生成返回 token IDs
generated_ids = model.generate(**inputs, max_new_tokens=50)
# Shape: [batch_size, sequence_length]

# 解码为文本
text = processor.batch_decode(generated_ids, skip_special_tokens=True)
# Returns: list of strings
```

### 特征提取输出

```python
# Q-Former 输出
features = model.extract_features({"image": image}, mode="image")

features.image_embeds          # [B, 32, 768] - Q-Former 输出
features.image_embeds_proj     # [B, 32, 256] - 投影用于匹配
features.text_embeds          # [B, seq_len, 768] - 文本特征
features.text_embeds_proj     # [B, 256] - 投影文本 (CLS)
```

## 性能优化

### GPU 内存需求

| Model | FP16 VRAM | INT8 VRAM | INT4 VRAM |
|-------|-----------|-----------|-----------|
| blip2-opt-2.7b | ~8GB | ~5GB | ~3GB |
| blip2-opt-6.7b | ~16GB | ~9GB | ~5GB |
| blip2-flan-t5-xl | ~10GB | ~6GB | ~4GB |
| blip2-flan-t5-xxl | ~26GB | ~14GB | ~8GB |

### 速度优化

```python
# 使用 Flash Attention（如果可用）
model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-2.7b",
    torch_dtype=torch.float16,
    attn_implementation="flash_attention_2",  # 需要 flash-attn
    device_map="auto"
)

# 编译模型（PyTorch 2.0+）
model = torch.compile(model)

# 使用较小的图像（如果质量允许）
processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
# 默认为 224x224，这是最优的
```

## 常见问题

| Issue | Solution |
|-------|----------|
| CUDA OOM | 使用 INT8/INT4 量化，选择较小的模型 |
| 生成速度慢 | 使用贪婪解码，减少 max_new_tokens |
| 描述质量差 | 尝试 FlanT5 变体，使用提示词 |
| 幻觉问题 | 降低 temperature，使用束搜索 |
| 回答错误 | 重新表述问题，提供更多上下文 |

## 参考资料

- **[高级用法](references/advanced-usage.md)** - 微调、集成、部署
- **[故障排除](references/troubleshooting.md)** - 常见问题和解决方案

## 资源

- **论文**: https://arxiv.org/abs/2301.12597
- **GitHub (LAVIS)**: https://github.com/salesforce/LAVIS
- **HuggingFace**: https://huggingface.co/Salesforce/blip2-opt-2.7b
- **演示**: https://huggingface.co/spaces/Salesforce/BLIP2
- **InstructBLIP**: https://arxiv.org/abs/2305.06500（继任者）
