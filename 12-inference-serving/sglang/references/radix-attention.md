# RadixAttention 深入解析

RadixAttention 完整指南 - SGLang 用于自动前缀缓存的关键创新。

## 什么是 RadixAttention？

**RadixAttention** 是一种算法，使用基数树数据结构自动缓存和复用跨请求的公共前缀的 KV 缓存。

**核心洞察**：在真实世界的大语言模型服务中：
- 系统提示词在请求间重复
- 少样本示例被共享
- 多轮对话基于先前的上下文构建
- 智能体工具/函数只定义一次

**传统服务的问题**：
- 每个请求都重新计算整个提示词
- 对共享前缀来说是浪费的
- 比必要慢 5-10 倍

**RadixAttention 解决方案**：
- 构建所有已处理 token 的基数树
- 自动检测共享前缀
- 复用匹配 token 的 KV 缓存
- 只计算新/不同的 token

## 工作原理

### 基数树结构

```
示例请求：
1. "System: You are helpful\nUser: What's AI?"
2. "System: You are helpful\nUser: What's ML?"
3. "System: You are helpful\nUser: What's DL?"

基数树：
Root
└── "System: You are helpful\nUser: What's "
    ├── "AI?" → [请求 1 的 KV 缓存]
    ├── "ML?" → [请求 2 的 KV 缓存]
    └── "DL?" → [请求 3 的 KV 缓存]

共享前缀："System: You are helpful\nUser: What's "
→ 计算一次，复用 3 次
→ 5 倍加速！
```

### Token 级别匹配

RadixAttention 在 token 级别工作：

```python
# 请求 1："Hello world"
Tokens: [15496, 1917]  # Hello=15496, world=1917
→ KV 缓存被计算并存储在树中

# 请求 2："Hello there"
Tokens: [15496, 612]   # Hello=15496, there=612
→ 复用 token 15496 的 KV 缓存
→ 只计算 token 612
→ 2 倍加速
```

### 自动驱逐

当内存满时：
1. **LRU 策略**：驱逐最近最少使用的前缀
2. **叶子优先**：在内部节点之前移除叶子节点
3. **保留公共前缀**：频繁使用的前缀保持缓存

```
驱逐前（内存满）：
Root
├── "System A"（5 分钟前使用）
│   ├── "Task 1"（1 分钟前使用）← 保留（最近）
│   └── "Task 2"（30 分钟前使用）← 驱逐（旧 + 叶子）
└── "System B"（60 分钟前使用）← 驱逐（很旧）

驱逐后：
Root
└── "System A"
    └── "Task 1"
```

## 性能分析

### 少样本提示

**场景**：提示词中有 10 个示例（2000 token），用户查询（50 token）

**无 RadixAttention**（vLLM）：
- 请求 1：计算 2050 token（2000 示例 + 50 查询）
- 请求 2：计算 2050 token（重新计算所有示例）
- 请求 3：计算 2050 token（重新计算所有示例）
- 总计：6150 token 被计算

**有 RadixAttention**（SGLang）：
- 请求 1：计算 2050 token（初始）
- 请求 2：复用 2000 token，计算 50（仅查询）
- 请求 3：复用 2000 token，计算 50（仅查询）
- 总计：2150 token 被计算
- **加速：2.86 倍**（6150 / 2150）

### 智能体工作流

**场景**：系统提示词（1000 token）+ 工具（500 token）+ 查询（100 token）

**无 RadixAttention**：
- 请求 1：1600 token
- 请求 2：1600 token
- 请求 3：1600 token
- 总计：4800 token

**有 RadixAttention**：
- 请求 1：1600 token（初始）
- 请求 2：复用 1500，计算 100
- 请求 3：复用 1500，计算 100
- 总计：1800 token
- **加速：2.67 倍**

### 多轮对话

**场景**：对话从 100 → 500 → 1000 token 增长

| 轮次 | Token | vLLM | SGLang（RadixAttention）|
|------|--------|------|-------------------------|
| 1 | 100 | 100 | 100（初始）|
| 2 | 500 | 500 | 400（复用 100）|
| 3 | 1000 | 1000 | 500（复用 500）|
| **总计** | | **1600** | **1000** |
| **加速** | | | **1.6 倍** |

随着对话增长，加速效果增加！

## 基准测试

### 吞吐量对比（Llama 3-8B，A100）

| 工作负载 | 前缀长度 | vLLM | SGLang | 加速 |
|----------|---------------|------|--------|---------|
| 简单生成 | 0 | 2500 tok/s | 2800 tok/s | 1.12 倍 |
| 少样本（5 例）| 1000 | 800 tok/s | 3200 tok/s | 4 倍 |
| 少样本（10 例）| 2000 | 500 tok/s | 5000 tok/s | **10 倍** |
| 智能体（工具）| 1500 | 800 tok/s | 4000 tok/s | 5 倍 |
| 聊天（历史）| 500-2000 | 1200 tok/s | 3600 tok/s | 3 倍 |

**核心洞察**：更长的共享前缀 = 更大的加速

### 延迟降低

**智能体工作流**（1000 token 系统提示词）：

| 指标 | vLLM | SGLang | 改善 |
|--------|------|--------|-------------|
| 首次请求 | 1.8s | 1.8s | 相同（无缓存）|
| 后续请求 | 1.8s | **0.35s** | **快 5 倍** |
| P50 延迟（100 请求）| 1.8s | 0.42s | 快 4.3 倍 |
| P99 延迟 | 2.1s | 0.58s | 快 3.6 倍 |

### 内存效率

**无 RadixAttention**：
- 每个请求存储自己的 KV 缓存
- 100 个带有 2000 token 前缀的请求 = 200K token 被缓存
- 内存：约 1.5 GB（Llama 3-8B，FP16）

**有 RadixAttention**：
- 前缀在基数树中存储一次
- 100 个请求共享 2000 token 前缀
- 内存：约 15 MB 用于前缀 + 唯一 token
- **节省：99%** 用于共享部分

## 配置

### 启用/禁用 RadixAttention

```bash
# 默认启用
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-8B-Instruct

# 禁用（用于对比）
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-8B-Instruct \
    --disable-radix-cache
```

### 缓存大小调优

```bash
# 设置最大缓存大小（默认：90% GPU 内存）
python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3-8B-Instruct \
    --max-radix-cache-len 16384  # 最多缓存 16K token

# 为 KV 缓存预留内存
--mem-fraction-static 0.85  # 使用 85% GPU 内存作为缓存
```

### 驱逐策略

```bash
# LRU 驱逐（默认）
--eviction-policy lru

# FIFO 驱逐
--eviction-policy fifo
```

## 最佳实践

### 为前缀共享设计提示词

**差**（无前缀共享）：
```python
# 每个请求有唯一前缀
request_1 = "User Alice asks: What is AI?"
request_2 = "User Bob asks: What is ML?"
request_3 = "User Carol asks: What is DL?"

# 无公共前缀 → 无加速
```

**好**（最大化前缀共享）：
```python
# 共享系统提示词
system = "You are a helpful AI assistant.\n\n"

request_1 = system + "User: What is AI?"
request_2 = system + "User: What is ML?"
request_3 = system + "User: What is DL?"

# 共享前缀 → 5 倍加速！
```

### 构建智能体提示词

```python
# 最大化缓存的模板
@sgl.function
def agent_template(s, user_query):
    # 第 1 层：系统提示词（始终缓存）
    s += "You are a helpful assistant.\n\n"

    # 第 2 层：工具定义（始终缓存）
    s += "Available tools:\n"
    s += "- get_weather(location)\n"
    s += "- send_email(to, subject, body)\n\n"

    # 第 3 层：示例（始终缓存）
    s += "Examples:\n"
    s += "User: What's the weather?\n"
    s += "Assistant: <tool>get_weather('NYC')</tool>\n\n"

    # 第 4 层：用户查询（每个请求唯一）
    s += f"User: {user_query}\n"
    s += "Assistant: "
    s += sgl.gen("response", max_tokens=200)

# 第 1-3 层缓存，只计算第 4 层
# 典型智能体查询快 5 倍
```

### 优化少样本提示

```python
# 差：示例与查询混合
def bad_few_shot(s, query):
    s += f"Query: {query}\n"  # 唯一
    s += "Example 1: ..."     # 无法缓存
    s += "Example 2: ..."
    s += sgl.gen("answer")

# 好：示例在前，查询在后
def good_few_shot(s, query):
    # 示例（共享前缀，始终缓存）
    s += "Example 1: ...\n"
    s += "Example 2: ...\n"
    s += "Example 3: ...\n\n"

    # 查询（唯一后缀，被计算）
    s += f"Query: {query}\n"
    s += sgl.gen("answer")

# 使用 RadixAttention 快 10 倍
```

## 监控

### 缓存命中率

```python
# 检查缓存统计
import requests
response = requests.get("http://localhost:30000/stats")
stats = response.json()

print(f"缓存命中率：{stats['radix_cache_hit_rate']:.2%}")
print(f"缓存的 token 数：{stats['radix_cache_tokens']}")
print(f"缓存大小：{stats['radix_cache_size_mb']} MB")

# 目标：智能体/少样本工作流 >80% 命中率
```

### 优化指标

```bash
# 监控缓存使用
curl http://localhost:30000/metrics | grep radix

# 关键指标：
# - radix_cache_hit_tokens：从缓存复用的 token
# - radix_cache_miss_tokens：计算的 token（未缓存）
# - radix_cache_evictions：驱逐次数（应该很低）
```

## 高级模式

### 分层缓存

```python
@sgl.function
def hierarchical_agent(s, domain, task, query):
    # 第 1 层：全局系统（所有请求间缓存）
    s += "You are an AI assistant.\n\n"

    # 第 2 层：领域知识（每个领域缓存）
    s += f"Domain: {domain}\n"
    s += f"Knowledge: {get_domain_knowledge(domain)}\n\n"

    # 第 3 层：任务上下文（每个任务缓存）
    s += f"Task: {task}\n"
    s += f"Instructions: {get_task_instructions(task)}\n\n"

    # 第 4 层：用户查询（唯一）
    s += f"Query: {query}\n"
    s += sgl.gen("response")

# 示例缓存树：
# Root
# └── "You are an AI assistant\n\n"（L1）
#     ├── "Domain: Finance\n..."（L2）
#     │   ├── "Task: Analysis\n..."（L3）
#     │   │   └── "Query: ..."（L4）
#     │   └── "Task: Forecast\n..."（L3）
#     └── "Domain: Legal\n..."（L2）
```

### 带公共前缀的批量请求

```python
# 所有请求共享系统提示词
system_prompt = "You are a helpful assistant.\n\n"

queries = [
    "What is AI?",
    "What is ML?",
    "What is DL?",
]

# 批量运行（RadixAttention 自动优化）
results = sgl.run_batch([
    agent.bind(prefix=system_prompt, query=q)
    for q in queries
])

# 系统提示词只计算一次，在所有 3 个请求间共享
# 比顺序执行快 3 倍
```

## 故障排除

### 缓存命中率低（<50%）

**原因**：
1. 提示词没有公共结构
2. 前缀中有动态内容（时间戳、ID）
3. 缓存大小太小（驱逐）

**解决方案**：
1. 重构提示词（共享前缀在前）
2. 将动态内容移到后缀
3. 增加 `--max-radix-cache-len`

### 内存使用高

**原因**：缓存了太多唯一前缀

**解决方案**：
```bash
# 减少缓存大小
--max-radix-cache-len 8192

# 更激进的驱逐
--mem-fraction-static 0.75
```

### 性能不如 vLLM

**原因**：工作负载中没有前缀共享

**解决方案**：如果没有共享，RadixAttention 有少量开销。对于没有重复前缀的简单生成工作负载，使用 vLLM。

## 与其他系统对比

| 系统 | 前缀缓存 | 自动化 | 性能 |
|--------|----------------|-----------|-------------|
| **SGLang** | ✅ RadixAttention | ✅ 自动 | 智能体 5-10 倍 |
| vLLM | ❌ 无前缀缓存 | N/A | 基线 |
| Text Generation Inference | ✅ 前缀缓存 | ❌ 手动 | 2-3 倍（如配置）|
| TensorRT-LLM | ✅ 静态前缀 | ❌ 手动 | 2 倍（如配置）|

**SGLang 优势**：完全自动 - 无需配置，适用于任何有前缀共享的工作负载。
