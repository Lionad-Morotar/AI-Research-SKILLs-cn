# 配置参考

NeMo Evaluator 使用 Hydra 进行配置管理，采用分层覆盖系统。

## 配置结构

```yaml
# 完整配置结构
defaults:
  - execution: local      # 执行后端
  - deployment: none      # 模型部署方式
  - _self_

execution:
  # 执行器特定设置
  output_dir: ./results
  mode: sequential

target:
  # 模型端点设置
  api_endpoint:
    model_id: model-name
    url: http://endpoint/v1/chat/completions
    api_key_name: API_KEY
    type: chat  # chat、completions、vlm、embedding
    adapter_config:
      interceptors: []

evaluation:
  # 全局评估设置
  nemo_evaluator_config:
    config:
      params:
        temperature: 0.0
        parallelism: 4

  # 任务列表
  tasks:
    - name: task_name
      env_vars: {}
      nemo_evaluator_config: {}  # 每任务覆盖
```

## 配置部分

### 默认部分

选择执行和部署的基础配置：

```yaml
defaults:
  - execution: local    # 选项：local、slurm、lepton
  - deployment: none    # 选项：none、vllm、sglang、nim
  - _self_
```

可用执行配置：
- `local` - 基于 Docker 的本地执行
- `slurm` - 通过 SSH/sbatch 的 HPC 集群
- `lepton` - Lepton AI 云平台

可用部署配置：
- `none` - 评估现有端点
- `vllm` - 用 vLLM 部署模型
- `sglang` - 用 SGLang 部署模型
- `nim` - 用 NVIDIA NIM 部署模型

### 执行部分

控制评估运行方式和位置：

```yaml
execution:
  # 通用设置
  output_dir: ./results     # 结果写入位置
  mode: sequential          # sequential 或 parallel

  # 本地执行器特定
  docker_args:
    - "--gpus=all"
    - "--shm-size=16g"
  memory_limit: "64g"
  cpus: 8

  # Slurm 执行器特定
  hostname: cluster.example.com
  account: my_account
  partition: gpu
  qos: normal
  nodes: 1
  gpus_per_node: 8
  walltime: "04:00:00"

  # Lepton 执行器特定
  resource_shape: gpu.a100-80g
  num_replicas: 1
```

### 目标部分

指定要评估的模型端点：

```yaml
target:
  api_endpoint:
    # 必需字段
    model_id: meta/llama-3.1-8b-instruct
    url: https://integrate.api.nvidia.com/v1/chat/completions
    api_key_name: NGC_API_KEY  # 环境变量名

    # 可选字段
    type: chat           # chat、completions、vlm、embedding
    timeout: 300         # 请求超时秒数
    max_retries: 3       # 失败请求重试次数

    # 适配器配置
    adapter_config:
      interceptors:
        - name: system_message
          config:
            system_message: "You are a helpful assistant."
        - name: caching
          config:
            cache_dir: "./cache"
        - name: reasoning
          config:
            start_reasoning_token: "OUSE"
            end_reasoning_token: "MOUSE"
```

### 评估部分

配置任务和评估参数：

```yaml
evaluation:
  # 全局参数（应用于所有任务）
  nemo_evaluator_config:
    config:
      params:
        temperature: 0.0          # 采样温度
        max_new_tokens: 512       # 最大生成长度
        parallelism: 4            # 并发请求数
        limit_samples: null       # 限制样本（null = 全部）
        num_fewshot: 5            # 少样本示例数
        random_seed: 42           # 随机种子

  # 任务列表
  tasks:
    - name: ifeval

    - name: gpqa_diamond
      env_vars:
        HF_TOKEN: HF_TOKEN  # 任务特定环境变量

    - name: gsm8k_cot_instruct
      nemo_evaluator_config:  # 任务特定覆盖
        config:
          params:
            temperature: 0.0
            max_new_tokens: 1024
```

## 配置覆盖优先级

配置按以下顺序解析（从高到低）：

1. **CLI 覆盖**：`-o key=value`
2. **任务特定** `nemo_evaluator_config`
3. **全局** `evaluation.nemo_evaluator_config`
4. **框架默认值**（容器内）
5. **系统默认值**

## CLI 覆盖语法

### 基本覆盖

```bash
# 覆盖简单值
-o execution.output_dir=/custom/path
-o target.api_endpoint.model_id=my-model

# 覆盖嵌套值
-o target.api_endpoint.adapter_config.interceptors[0].name=logging
```

### 添加新值

使用 `+` 前缀添加基础配置中不存在的值：

```bash
# 添加评估参数
-o +evaluation.nemo_evaluator_config.config.params.limit_samples=100

# 添加环境变量
-o +target.api_endpoint.env_vars.CUSTOM_VAR=value
```

### 复杂值

```bash
# 覆盖列表/数组
-o 'evaluation.tasks=[{name: ifeval}, {name: gsm8k}]'

# 带特殊字符覆盖（使用引号）
-o 'target.api_endpoint.url="http://localhost:8000/v1/chat/completions"'
```

### 多重覆盖

```bash
nemo-evaluator-launcher run \
  --config-dir . \
  --config-name config \
  -o execution.output_dir=/results \
  -o target.api_endpoint.model_id=my-model \
  -o +evaluation.nemo_evaluator_config.config.params.parallelism=8 \
  -o +evaluation.nemo_evaluator_config.config.params.limit_samples=10
```

## 任务配置

### 任务发现

列出可用任务及其要求：

```bash
# 列出所有任务
nemo-evaluator-launcher ls tasks

# 输出包括：
# - 任务名
# - 容器镜像
# - 端点类型（chat/completions/vlm）
# - 必需的环境变量
```

### 任务环境变量

某些任务需要特定环境变量：

| 任务 | 必需环境变量 |
|------|-------------|
| `gpqa_diamond` | `HF_TOKEN` |
| `mmlu` | `HF_TOKEN` |
| `math_test_500_nemo` | `JUDGE_API_KEY` |
| `aime` | `JUDGE_API_KEY` |
| `slidevqa` | `OPENAI_CLIENT_ID`、`OPENAI_CLIENT_SECRET` |

在任务定义中配置：

```yaml
evaluation:
  tasks:
    - name: gpqa_diamond
      env_vars:
        HF_TOKEN: HF_TOKEN  # 映射到环境中的 $HF_TOKEN

    - name: math_test_500_nemo
      env_vars:
        JUDGE_API_KEY: MY_JUDGE_KEY  # 映射到 $MY_JUDGE_KEY
```

### 任务特定参数

为特定任务覆盖参数：

```yaml
evaluation:
  nemo_evaluator_config:
    config:
      params:
        temperature: 0.0  # 全局默认

  tasks:
    - name: ifeval
      # 使用全局温度：0.0

    - name: humaneval
      nemo_evaluator_config:
        config:
          params:
            temperature: 0.8    # 代码生成覆盖
            max_new_tokens: 1024
            n_samples: 200      # pass@k 的多样本
```

## 适配器配置

适配器拦截并处理请求/响应：

```yaml
target:
  api_endpoint:
    adapter_config:
      # 请求拦截器（API 调用前）
      interceptors:
        - name: system_message
          config:
            system_message: "You are a helpful assistant."

        - name: request_logging
          config:
            max_logged_requests: 100
            log_path: "./logs/requests.jsonl"

        - name: caching
          config:
            cache_dir: "./cache"
            cache_ttl: 3600

      # 响应拦截器（API 调用后）
        - name: reasoning
          config:
            start_reasoning_token: "OUSE"
            end_reasoning_token: "MOUSE"
            strip_reasoning: true

        - name: response_logging
          config:
            max_logged_responses: 100

      # 错误处理
      log_failed_requests: true
      retry_on_failure: true
      max_retries: 3
```

## 示例配置

### 最小本地评估

```yaml
defaults:
  - execution: local
  - deployment: none
  - _self_

execution:
  output_dir: ./results

target:
  api_endpoint:
    model_id: meta/llama-3.1-8b-instruct
    url: https://integrate.api.nvidia.com/v1/chat/completions
    api_key_name: NGC_API_KEY

evaluation:
  tasks:
    - name: ifeval
```

### 生产 Slurm 评估

```yaml
defaults:
  - execution: slurm
  - deployment: vllm
  - _self_

execution:
  hostname: cluster.example.com
  account: research_account
  partition: gpu
  nodes: 2
  gpus_per_node: 8
  walltime: "08:00:00"
  output_dir: /shared/results/$(date +%Y%m%d)

deployment:
  checkpoint_path: /models/llama-3.1-70b
  tensor_parallel_size: 8
  data_parallel_size: 2
  max_model_len: 8192

evaluation:
  nemo_evaluator_config:
    config:
      params:
        parallelism: 16
        temperature: 0.0
  tasks:
    - name: mmlu_pro
    - name: gsm8k_cot_instruct
    - name: ifeval
    - name: gpqa_diamond
      env_vars:
        HF_TOKEN: HF_TOKEN
```

### 快速测试配置

```yaml
defaults:
  - execution: local
  - deployment: none
  - _self_

execution:
  output_dir: ./test_results

target:
  api_endpoint:
    model_id: meta/llama-3.1-8b-instruct
    url: https://integrate.api.nvidia.com/v1/chat/completions
    api_key_name: NGC_API_KEY

evaluation:
  nemo_evaluator_config:
    config:
      params:
        limit_samples: 10  # 每任务仅 10 个样本
        parallelism: 2
  tasks:
    - name: ifeval
    - name: gsm8k_cot_instruct
```

## 验证

### 试运行

验证配置但不执行：

```bash
nemo-evaluator-launcher run \
  --config-dir . \
  --config-name config \
  --dry-run
```

### 常见验证错误

**缺少必需字段**：
```
ValidationError: target.api_endpoint.model_id is required
```

**无效任务名**：
```
TaskNotFoundError: Task 'invalid_task' not found in mapping.toml
```

**缺少环境变量**：
```
EnvVarError: Task 'gpqa_diamond' requires HF_TOKEN but it is not set
```
