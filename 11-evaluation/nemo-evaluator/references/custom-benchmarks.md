# 自定义基准测试集成

NeMo Evaluator 支持通过框架定义文件（FDF）和自定义容器添加自定义基准测试。

## 概述

自定义基准测试通过以下方式添加：

1. **框架定义文件（FDF）**：定义评估任务、命令和输出解析的 YAML 文件
2. **自定义容器**：将您的框架与 nemo-evaluator 打包以实现可重复执行

> **注意**：NeMo Evaluator 目前不支持编程式 harness API 或通过 Python 类的自定义指标实现。自定义通过 FDF 和容器完成。

## 框架定义文件（FDF）

FDF 是添加自定义评估的主要方式。FDF 声明框架元数据、默认命令和评估任务。

### FDF 结构

```yaml
# framework_def.yaml
framework:
  name: my-custom-framework
  package_name: my_custom_eval

defaults:
  command: "python -m my_custom_eval.run --model-id {model_id} --task {task} --output-dir {output_dir}"

evaluations:
  - name: custom_task_1
    defaults:
      temperature: 0.0
      max_new_tokens: 512
      extra:
        custom_param: value

  - name: custom_task_2
    defaults:
      temperature: 0.7
      max_new_tokens: 1024
```

### 关键 FDF 组件

**框架部分**：
- `name`：框架的可读名称
- `package_name`：Python 包名

**默认部分**：
- `command`：执行评估的命令模板
- 占位符：`{model_id}`、`{task}`、`{output_dir}` 在运行时替换

**评估部分**：
- 带默认参数的任务列表
- 每个任务可覆盖框架默认值

### 输出解析器

创建自定义 FDF 时，需要输出解析器函数将框架结果转换为 NeMo Evaluator 的标准模式：

```python
# my_custom_eval/parser.py
def parse_output(output_dir: str) -> dict:
    """
    从 output_dir 解析评估结果。

    返回 NeMo Evaluator 格式的指标字典。
    """
    # 读取框架的输出文件
    results_file = Path(output_dir) / "results.json"
    with open(results_file) as f:
        raw_results = json.load(f)

    # 转换为标准模式
    return {
        "metrics": {
            "accuracy": raw_results["score"],
            "total_samples": raw_results["num_samples"]
        }
    }
```

## 自定义容器创建

将自定义框架打包为容器以实现可重复性。

### Dockerfile 示例

```dockerfile
# Dockerfile
FROM python:3.10-slim

# 安装 nemo-evaluator
RUN pip install nemo-evaluator

# 安装自定义框架
COPY my_custom_eval/ /opt/my_custom_eval/
RUN pip install /opt/my_custom_eval/

# 复制框架定义
COPY framework_def.yaml /opt/framework_def.yaml

# 设置工作目录
WORKDIR /opt

ENTRYPOINT ["python", "-m", "nemo_evaluator"]
```

### 构建并推送

```bash
docker build -t my-registry/custom-eval:1.0 .
docker push my-registry/custom-eval:1.0
```

### 在 mapping.toml 中注册

将自定义容器添加到任务注册表：

```toml
# 添加到 mapping.toml
[my-custom-framework]
container = "my-registry/custom-eval:1.0"

[my-custom-framework.tasks.chat.custom_task_1]
required_env_vars = []

[my-custom-framework.tasks.chat.custom_task_2]
required_env_vars = ["CUSTOM_API_KEY"]
```

## 使用自定义数据集

### 数据集挂载

在运行时挂载专有数据集，而不是将其嵌入容器：

```yaml
# config.yaml
defaults:
  - execution: local
  - deployment: none
  - _self_

execution:
  output_dir: ./results

evaluation:
  tasks:
    - name: custom_task_1
      dataset_dir: /path/to/local/data
      dataset_mount_path: /data  # 可选，默认为 /datasets
```

启动器将数据集目录挂载到容器中并设置 `NEMO_EVALUATOR_DATASET_DIR` 环境变量。

### 任务特定环境变量

向特定任务传递环境变量：

```yaml
evaluation:
  tasks:
    - name: gpqa_diamond
      env_vars:
        HF_TOKEN: HF_TOKEN  # 映射到主机的 $HF_TOKEN

    - name: custom_task
      env_vars:
        CUSTOM_API_KEY: MY_CUSTOM_KEY
        DATA_PATH: /data/custom.jsonl
```

## 参数覆盖

在多个级别覆盖评估参数：

### 全局覆盖

应用于所有任务：

```yaml
evaluation:
  nemo_evaluator_config:
    config:
      params:
        temperature: 0.0
        max_new_tokens: 512
        parallelism: 4
        request_timeout: 300
```

### 任务特定覆盖

为单个任务覆盖：

```yaml
evaluation:
  tasks:
    - name: humaneval
      nemo_evaluator_config:
        config:
          params:
            temperature: 0.8
            max_new_tokens: 1024
            n_samples: 200  # 任务特定参数
```

### CLI 覆盖

运行时覆盖：

```bash
nemo-evaluator-launcher run \
  --config-dir . \
  --config-name config \
  -o +evaluation.nemo_evaluator_config.config.params.limit_samples=10
```

## 测试自定义基准测试

### 试运行

验证配置但不执行：

```bash
nemo-evaluator-launcher run \
  --config-dir . \
  --config-name custom_config \
  --dry-run
```

### 限制样本测试

先用小子集测试：

```bash
nemo-evaluator-launcher run \
  --config-dir . \
  --config-name custom_config \
  -o +evaluation.nemo_evaluator_config.config.params.limit_samples=5
```

### 检查结果

```bash
# 查看结果
cat results/<invocation_id>/<task>/artifacts/results.json

# 检查日志
cat results/<invocation_id>/<task>/artifacts/logs/eval.log
```

## 最佳实践

1. **使用 FDF**：通过框架定义文件定义自定义基准测试
2. **容器化**：将框架打包为容器以实现可重复性
3. **挂载数据**：使用卷挂载数据集而非嵌入镜像
4. **增量测试**：使用 `limit_samples` 快速验证
5. **版本化容器**：用语义版本标记容器
6. **文档化参数**：在 FDF 中包含清晰的文档

## 限制

目前**不支持**：
- 通过插件系统的自定义 Python 指标类
- 通过 Python API 的编程式 harness 注册
- 通过配置的运行时指标注入

自定义评分逻辑必须在评估框架内实现，并通过 FDF 的输出解析器暴露。

## 示例：完整自定义设置

```yaml
# custom_eval_config.yaml
defaults:
  - execution: local
  - deployment: none
  - _self_

execution:
  output_dir: ./custom_results

target:
  api_endpoint:
    model_id: my-model
    url: http://localhost:8000/v1/chat/completions
    api_key_name: ""

evaluation:
  nemo_evaluator_config:
    config:
      params:
        parallelism: 4
        request_timeout: 300

  tasks:
    - name: custom_task_1
      dataset_dir: /data/benchmarks
      env_vars:
        DATA_VERSION: v2
      nemo_evaluator_config:
        config:
          params:
            temperature: 0.0
            max_new_tokens: 256
```

运行：

```bash
nemo-evaluator-launcher run \
  --config-dir . \
  --config-name custom_eval_config
```
