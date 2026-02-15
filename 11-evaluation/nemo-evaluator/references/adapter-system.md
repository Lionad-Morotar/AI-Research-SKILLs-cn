# 适配器与拦截器系统

NeMo Evaluator 使用适配器系统在评估引擎和模型端点之间处理请求和响应。`nemo-evaluator` 核心库为常见用例提供内置拦截器。

## 架构概述

```
┌───────────────────────────────────────────────────────────────┐
│                     适配器流水线                                │
│                                                                │
│  请求  ───►  [拦截器 1]  ───►  [拦截器 2]  ───►                │
│                                                                │
│                              │                                 │
│                              ▼                                 │
│                  ┌───────────────────────────────────┐         │
│                  │      端点拦截器                     │        │
│                  │   (HTTP 调用模型 API)              │        │
│                  └───────────────────────────────────┘         │
│                              │                                 │
│                              ▼                                 │
│  响应  ◄───  [拦截器 3]  ◄───  [拦截器 4]  ◄───               │
│                                                                │
└───────────────────────────────────────────────────────────────┘
```

拦截器按顺序处理请求，按逆序处理响应。

## 配置适配器

适配器配置在 `target.api_endpoint.adapter_config` 部分指定：

```yaml
target:
  api_endpoint:
    model_id: meta/llama-3.1-8b-instruct
    url: https://integrate.api.nvidia.com/v1/chat/completions
    api_key_name: NGC_API_KEY
    adapter_config:
      interceptors:
        - name: system_message
          config:
            system_message: "You are a helpful assistant."
        - name: caching
          config:
            cache_dir: "./cache"
        - name: endpoint
        - name: reasoning
          config:
            start_reasoning_token: "OUSE"
            end_reasoning_token: "MOUSE"
```

## 可用拦截器

### 系统消息拦截器

向聊天请求注入系统提示词。

```yaml
- name: system_message
  config:
    system_message: "You are a helpful AI assistant. Think step by step."
```

**效果**：在消息数组前添加系统消息。

### 请求日志拦截器

记录出站 API 请求，用于调试和分析。

```yaml
- name: request_logging
  config:
    max_requests: 1000
```

### 缓存拦截器

缓存响应以避免对相同请求重复调用 API。

```yaml
- name: caching
  config:
    cache_dir: "./evaluation_cache"
    reuse_cached_responses: true
    save_requests: true
    save_responses: true
    max_saved_requests: 1000
    max_saved_responses: 1000
```

### 端点拦截器

执行与模型端点的实际 HTTP 通信。通常自动添加，无配置参数。

```yaml
- name: endpoint
```

### 推理拦截器

从模型响应中提取并移除推理 token（如 `OUSE` 标签）。

```yaml
- name: reasoning
  config:
    start_reasoning_token: "OUSE"
    end_reasoning_token: "MOUSE"
    enable_reasoning_tracking: true
```

**效果**：从响应中剥离推理内容并单独跟踪。

### 响应日志拦截器

记录 API 响应。

```yaml
- name: response_logging
  config:
    max_responses: 1000
```

### 进度跟踪拦截器

向外部 URL 报告评估进度。

```yaml
- name: progress_tracking
  config:
    progress_tracking_url: "http://localhost:3828/progress"
    progress_tracking_interval: 10
```

### 其他拦截器

其他可用拦截器包括：
- `payload_modifier`：转换请求参数
- `response_stats`：从响应收集聚合统计
- `raise_client_errors`：处理并抛出客户端错误（4xx）异常

## 拦截器链示例

典型的评估拦截器链：

```yaml
adapter_config:
  interceptors:
    # 端点前（请求处理）
    - name: system_message
      config:
        system_message: "You are a helpful AI assistant."
    - name: request_logging
      config:
        max_requests: 50
    - name: caching
      config:
        cache_dir: "./evaluation_cache"
        reuse_cached_responses: true

    # 端点（HTTP 调用）
    - name: endpoint

    # 端点后（响应处理）
    - name: response_logging
      config:
        max_responses: 50
    - name: reasoning
      config:
        start_reasoning_token: "OUSE"
        end_reasoning_token: "MOUSE"
```

## Python API 使用

您也可以通过编程方式配置适配器：

```python
from nemo_evaluator.adapters.adapter_config import AdapterConfig, InterceptorConfig
from nemo_evaluator.api.api_dataclasses import ApiEndpoint, EndpointType

adapter_config = AdapterConfig(
    interceptors=[
        InterceptorConfig(
            name="system_message",
            config={"system_message": "You are a helpful assistant."}
        ),
        InterceptorConfig(
            name="caching",
            config={
                "cache_dir": "./cache",
                "reuse_cached_responses": True
            }
        ),
        InterceptorConfig(name="endpoint"),
        InterceptorConfig(
            name="reasoning",
            config={
                "start_reasoning_token": "OUSE",
                "end_reasoning_token": "MOUSE"
            }
        )
    ]
)

api_endpoint = ApiEndpoint(
    url="http://localhost:8080/v1/chat/completions",
    type=EndpointType.CHAT,
    model_id="my_model",
    adapter_config=adapter_config
)
```

## OpenAI API 兼容性

NeMo Evaluator 支持不同端点类型的 OpenAI 兼容端点：

### 聊天补全

```yaml
target:
  api_endpoint:
    type: chat  # 或省略，chat 是默认值
    url: http://endpoint/v1/chat/completions
```

### 文本补全

```yaml
target:
  api_endpoint:
    type: completions
    url: http://endpoint/v1/completions
```

### 视觉语言模型

```yaml
target:
  api_endpoint:
    type: vlm
    url: http://endpoint/v1/chat/completions
```

## 错误处理

通过 `log_failed_requests` 选项配置错误处理：

```yaml
adapter_config:
  log_failed_requests: true
  interceptors:
    - name: raise_client_errors
    # ... 其他拦截器
```

## 调试

### 启用日志拦截器

添加请求和响应日志以调试问题：

```yaml
adapter_config:
  interceptors:
    - name: request_logging
      config:
        max_requests: 100
    - name: endpoint
    - name: response_logging
      config:
        max_responses: 100
```

### 常见问题

**问题：系统消息未应用**

确保 `system_message` 拦截器在 `endpoint` 拦截器之前列出。

**问题：缓存未使用**

检查是否设置了 `reuse_cached_responses: true` 且缓存目录存在：
```yaml
- name: caching
  config:
    cache_dir: "./cache"
    reuse_cached_responses: true
```

**问题：推理 token 未提取**

验证 token 模式与模型输出格式完全匹配：
```yaml
- name: reasoning
  config:
    start_reasoning_token: "OUSE"  # 必须与模型输出完全匹配
    end_reasoning_token: "MOUSE"
```

## 自定义拦截器发现

NeMo Evaluator 支持通过 `AdapterConfig` 中的 `DiscoveryConfig` 发现自定义拦截器。您可以指定自定义拦截器所在的模块或目录：

```yaml
adapter_config:
  discovery:
    modules:
      - "my_custom.interceptors"
      - "my_package.adapters"
    dirs:
      - "/path/to/custom/interceptors"
  interceptors:
    - name: my_custom_interceptor
      config:
        custom_option: value
```

自定义拦截器必须实现 `nemo-evaluator` 期望的标准拦截器接口。

## 其他 AdapterConfig 选项

除拦截器外，`AdapterConfig` 支持以下额外字段：

| 字段 | 描述 |
|------|------|
| `discovery` | 配置自定义拦截器发现 |
| `post_eval_hooks` | 评估后运行的钩子列表 |
| `endpoint_type` | 默认端点类型（如 "chat"）|
| `caching_dir` | 响应缓存的旧版选项 |
| `generate_html_report` | 生成结果的 HTML 报告 |
| `log_failed_requests` | 记录失败的请求 |
| `tracking_requests_stats` | 启用请求统计 |
| `html_report_size` | 报告中请求-响应对数量 |

## 注意事项

- 拦截器链顺序很重要 - 请求拦截器按顺序运行，响应拦截器按逆序运行
- 拦截器可通过 `InterceptorConfig` 中的 `enabled` 字段启用/禁用
- 对于复杂自定义逻辑，考虑打包为预安装拦截器的自定义容器
