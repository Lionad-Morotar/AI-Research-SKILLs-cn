---
name: sglang
description: 支持 RadixAttention 前缀缓存的大语言模型高性能结构化生成与服务框架。适用于 JSON/正则输出、受限解码、带工具调用的智能体工作流，或在需要前缀共享时获得比 vLLM 快 5 倍的推理速度。为 xAI、AMD、NVIDIA 和 LinkedIn 的 300,000+ GPU 提供动力。
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [推理服务, SGLang, 结构化生成, RadixAttention, 前缀缓存, 受限解码, 智能体, JSON 输出, 快速推理, 生产级规模]
dependencies: [sglang, torch, transformers]
---

# SGLang

支持大语言模型和视觉语言模型的高性能服务框架，具备 RadixAttention 自动前缀缓存功能。

## 何时使用 SGLang

**在以下情况下使用 SGLang：**
- 需要结构化输出（JSON、正则、语法）
- 构建具有重复前缀的智能体（系统提示、工具）
- 带函数调用的智能体工作流
- 具有共享上下文的多轮对话
- 需要更快的 JSON 解码（比标准快 3 倍）

**在以下情况下改用 vLLM：**
- 无需结构的简单文本生成
- 不需要前缀缓存
- 想要成熟、广泛测试的生产系统

**在以下情况下改用 TensorRT-LLM：**
- 追求最大单请求延迟（无需批处理）
- 仅 NVIDIA 部署
- 在 H100 上需要 FP8/INT4 量化

## 快速开始

### 安装

```bash
# pip 安装（推荐）
pip install "sglang[all]"

# 使用 FlashInfer（更快，CUDA 11.8/12.1）
pip install sglang[all] flashinfer -i https://flashinfer.ai/whl/cu121/torch2.4/

# 从源码安装
git clone https://github.com/sgl-project/sglang.git
cd sglang
pip install -e "python[all]"
```

### 启动服务器

```bash
# 基础服务器（Llama 3-8B）
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-8B-Instruct \
    --port 30000

# 使用 RadixAttention（自动前缀缓存）
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-8B-Instruct \
    --port 30000 \
    --enable-radix-cache  # 默认：启用

# 多 GPU（张量并行）
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-70B-Instruct \
    --tp 4 \
    --port 30000
```

### 基础推理

```python
import sglang as sgl

# 设置后端
sgl.set_default_backend(sgl.OpenAI("http://localhost:30000/v1"))

# 简单生成
@sgl.function
def simple_gen(s, question):
    s += "Q: " + question + "\n"
    s += "A:" + sgl.gen("answer", max_tokens=100)

# 运行
state = simple_gen.run(question="What is the capital of France?")
print(state["answer"])
# 输出："The capital of France is Paris."
```

### 结构化 JSON 输出

```python
import sglang as sgl

@sgl.function
def extract_person(s, text):
    s += f"Extract person information from: {text}\n"
    s += "Output JSON:\n"

    # 受限 JSON 生成
    s += sgl.gen(
        "json_output",
        max_tokens=200,
        regex=r'\{"name": "[^"]+", "age": \d+, "occupation": "[^"]+"\}'
    )

# 运行
state = extract_person.run(
    text="John Smith is a 35-year-old software engineer."
)
print(state["json_output"])
# 输出：{"name": "John Smith", "age": 35, "occupation": "software engineer"}
```

## RadixAttention（核心创新）

**功能**：自动缓存并复用跨请求的公共前缀。

**性能表现**：
- **快 5 倍**用于共享系统提示的智能体工作负载
- **快 10 倍**用于重复示例的少样本提示
- **零配置**——自动生效

**工作原理**：
1. 构建所有已处理 token 的基数树
2. 自动检测共享前缀
3. 复用匹配前缀的 KV 缓存
4. 仅计算新 token

**示例**（带系统提示的智能体）：

```
请求 1：[SYSTEM_PROMPT] + "What's the weather?"
→ 计算完整提示（1000 tokens）

请求 2：[SAME_SYSTEM_PROMPT] + "Book a flight"
→ 复用系统提示 KV 缓存（998 tokens）
→ 仅计算 2 个新 token
→ 快 5 倍！
```

## 结构化生成模式

### 带 Schema 的 JSON

```python
@sgl.function
def structured_extraction(s, article):
    s += f"Article: {article}\n\n"
    s += "Extract key information as JSON:\n"

    # JSON schema 约束
    schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "author": {"type": "string"},
            "summary": {"type": "string"},
            "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]}
        },
        "required": ["title", "author", "summary", "sentiment"]
    }

    s += sgl.gen("info", max_tokens=300, json_schema=schema)

state = structured_extraction.run(article="...")
print(state["info"])
# 输出：符合 schema 的有效 JSON
```

### 正则约束生成

```python
@sgl.function
def extract_email(s, text):
    s += f"Extract email from: {text}\n"
    s += "Email: "

    # 邮箱正则模式
    s += sgl.gen(
        "email",
        max_tokens=50,
        regex=r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    )

state = extract_email.run(text="Contact john.doe@example.com for details")
print(state["email"])
# 输出："john.doe@example.com"
```

### 基于语法的生成

```python
@sgl.function
def generate_code(s, description):
    s += f"Generate Python code for: {description}\n"
    s += "```python\n"

    # Python 的 EBNF 语法
    python_grammar = """
    ?start: function_def
    function_def: "def" NAME "(" [parameters] "):" suite
    parameters: parameter ("," parameter)*
    parameter: NAME
    suite: simple_stmt | NEWLINE INDENT stmt+ DEDENT
    """

    s += sgl.gen("code", max_tokens=200, grammar=python_grammar)
    s += "\n```"
```

## 带函数调用的智能体工作流

```python
import sglang as sgl

# 定义工具
tools = [
    {
        "name": "get_weather",
        "description": "Get weather for a location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string"}
            }
        }
    },
    {
        "name": "book_flight",
        "description": "Book a flight",
        "parameters": {
            "type": "object",
            "properties": {
                "from": {"type": "string"},
                "to": {"type": "string"},
                "date": {"type": "string"}
            }
        }
    }
]

@sgl.function
def agent_workflow(s, user_query, tools):
    # 系统提示（通过 RadixAttention 缓存）
    s += "You are a helpful assistant with access to tools.\n"
    s += f"Available tools: {tools}\n\n"

    # 用户查询
    s += f"User: {user_query}\n"
    s += "Assistant: "

    # 带函数调用的生成
    s += sgl.gen(
        "response",
        max_tokens=200,
        tools=tools,  # SGLang 处理工具调用格式
        stop=["User:", "\n\n"]
    )

# 多个查询复用系统提示
state1 = agent_workflow.run(
    user_query="What's the weather in NYC?",
    tools=tools
)
# 第一次调用：计算完整系统提示

state2 = agent_workflow.run(
    user_query="Book a flight to LA",
    tools=tools
)
# 第二次调用：复用系统提示（快 5 倍）
```

## 性能基准测试

### RadixAttention 加速

**少样本提示**（提示中包含 10 个示例）：
- vLLM：2.5 秒/请求
- SGLang：**0.25 秒/请求**（快 10 倍）
- 吞吐量：高 4 倍

**智能体工作流**（1000-token 系统提示）：
- vLLM：1.8 秒/请求
- SGLang：**0.35 秒/请求**（快 5 倍）

**JSON 解码**：
- 标准：45 tok/s
- SGLang：**135 tok/s**（快 3 倍）

### 吞吐量（Llama 3-8B，A100）

| 工作负载 | vLLM | SGLang | 加速比 |
|----------|------|--------|---------|
| 简单生成 | 2500 tok/s | 2800 tok/s | 1.12× |
| 少样本（10 个示例） | 500 tok/s | 5000 tok/s | 10× |
| 智能体（工具调用） | 800 tok/s | 4000 tok/s | 5× |
| JSON 输出 | 600 tok/s | 2400 tok/s | 4× |

## 多轮对话

```python
@sgl.function
def multi_turn_chat(s, history, new_message):
    # 系统提示（始终缓存）
    s += "You are a helpful AI assistant.\n\n"

    # 对话历史（随增长缓存）
    for msg in history:
        s += f"{msg['role']}: {msg['content']}\n"

    # 新用户消息（仅有新部分）
    s += f"User: {new_message}\n"
    s += "Assistant: "
    s += sgl.gen("response", max_tokens=200)

# 第 1 轮
history = []
state = multi_turn_chat.run(history=history, new_message="Hi there!")
history.append({"role": "User", "content": "Hi there!"})
history.append({"role": "Assistant", "content": state["response"]})

# 第 2 轮（复用第 1 轮 KV 缓存）
state = multi_turn_chat.run(history=history, new_message="What's 2+2?")
# 仅计算新消息（快得多！）

# 第 3 轮（复用第 1 轮 + 第 2 轮 KV 缓存）
state = multi_turn_chat.run(history=history, new_message="Tell me a joke")
# 随着历史增长越来越快
```

## 高级功能

### 推测解码

```bash
# 使用草稿模型启动（快 2-3 倍）
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-70B-Instruct \
    --speculative-model meta-llama/Meta-Llama-3-8B-Instruct \
    --speculative-num-steps 5
```

### 多模态（视觉模型）

```python
@sgl.function
def describe_image(s, image_path):
    s += sgl.image(image_path)
    s += "Describe this image in detail: "
    s += sgl.gen("description", max_tokens=200)

state = describe_image.run(image_path="photo.jpg")
print(state["description"])
```

### 批处理和并行请求

```python
# 自动批处理（连续批处理）
states = sgl.run_batch(
    [
        simple_gen.bind(question="What is AI?"),
        simple_gen.bind(question="What is ML?"),
        simple_gen.bind(question="What is DL?"),
    ]
)

# 所有 3 个请求在单个批次中处理（高效）
```

## OpenAI 兼容 API

```bash
# 使用 OpenAI API 启动服务器
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-8B-Instruct \
    --port 30000

# 使用 OpenAI 客户端
curl http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "messages": [
      {"role": "system", "content": "You are helpful"},
      {"role": "user", "content": "Hello"}
    ],
    "temperature": 0.7,
    "max_tokens": 100
  }'

# 兼容 OpenAI Python SDK
from openai import OpenAI
client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

response = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "Hello"}]
)
```

## 支持的模型

**文本模型**：
- Llama 2, Llama 3, Llama 3.1, Llama 3.2
- Mistral, Mixtral
- Qwen, Qwen2, QwQ
- DeepSeek-V2, DeepSeek-V3
- Gemma, Phi-3

**视觉模型**：
- LLaVA, LLaVA-OneVision
- Phi-3-Vision
- Qwen2-VL

**来自 HuggingFace 的 100+ 模型**

## 硬件支持

**NVIDIA**：A100, H100, L4, T4（CUDA 11.8+）
**AMD**：MI300, MI250（ROCm 6.0+）
**Intel**：带 GPU 的 Xeon（即将推出）
**Apple**：M1/M2/M3 通过 MPS（实验性）

## 参考资料

- **[结构化生成指南](references/structured-generation.md)** - JSON schema、正则、语法、验证
- **[RadixAttention 深入解析](references/radix-attention.md)** - 工作原理、优化、基准测试
- **[生产部署](references/deployment.md)** - 多 GPU、监控、自动扩缩容

## 资源

- **GitHub**: https://github.com/sgl-project/sglang
- **文档**: https://sgl-project.github.io/
- **论文**: RadixAttention (arXiv:2312.07104)
- **Discord**: https://discord.gg/sglang

