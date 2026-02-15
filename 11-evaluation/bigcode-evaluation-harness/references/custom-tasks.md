# 在 BigCode Evaluation Harness 中创建自定义任务

为代码生成模型实现自定义评估任务的指南。

## 任务架构

所有任务继承自基础 `Task` 类并实现标准方法：

```python
class Task:
    DATASET_PATH: str  # HuggingFace 数据集 ID
    DATASET_NAME: str  # 数据集配置（或 None）

    def __init__(self, stop_words, requires_execution):
        """使用停止词和执行标志初始化任务。"""

    def get_dataset(self):
        """返回评估数据集。"""

    def get_prompt(self, doc):
        """将文档格式化为模型提示词。"""

    def get_reference(self, doc):
        """从文档中提取参考解决方案。"""

    def postprocess_generation(self, generation, idx):
        """清理模型输出。"""

    def process_results(self, generations, references):
        """评估并返回指标。"""
```

## 分步实现

### 第 1 步：创建任务文件

将模板复制到 `bigcode_eval/tasks/<task_name>.py`：

```python
"""
<论文标题>
<论文 URL>

<任务描述>

主页：<主页 URL>
"""

import json
from evaluate import load
from bigcode_eval.base import Task

class MyCustomTask(Task):
    """自定义代码评估任务。"""

    DATASET_PATH = "username/dataset-name"  # HuggingFace 数据集
    DATASET_NAME = None  # 或特定配置名称

    def __init__(self):
        super().__init__(
            stop_words=["\nclass", "\ndef", "\n#", "\nif", "\nprint"],
            requires_execution=True,  # 如果运行单元测试则设为 True
        )

    def get_dataset(self):
        """加载评估集。"""
        from datasets import load_dataset
        return load_dataset(
            self.DATASET_PATH,
            self.DATASET_NAME,
            split="test"
        )

    def get_prompt(self, doc):
        """将问题格式化为模型提示词。"""
        return doc["prompt"]

    def get_reference(self, doc):
        """返回测试用例或参考解决方案。"""
        return doc["test"]

    def postprocess_generation(self, generation, idx):
        """清理模型输出（移除解决方案后的额外文本）。"""
        # 常见做法：在首次出现停止词时停止
        for stop_word in self.stop_words:
            if stop_word in generation:
                generation = generation[:generation.index(stop_word)]
        return generation

    def process_results(self, generations, references):
        """执行测试并计算 pass@k。"""
        code_metric = load("code_eval")
        results, _ = code_metric.compute(
            references=references,
            predictions=generations,
            k=[1, 10, 100]
        )
        return results
```

### 第 2 步：注册任务

添加到 `bigcode_eval/tasks/__init__.py`：

```python
from bigcode_eval.tasks import my_custom_task

TASK_REGISTRY = {
    # ... 现有任务 ...
    "my-custom-task": my_custom_task.MyCustomTask,
}
```

### 第 3 步：测试任务

```bash
# 验证任务正确加载
python -c "from bigcode_eval.tasks import get_task; t = get_task('my-custom-task'); print(t)"

# 运行小规模评估
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks my-custom-task \
  --limit 5 \
  --allow_code_execution
```

## 实现模式

### 模式 1：带单元测试的代码执行

用于验证功能正确性的基准测试：

```python
class CodeExecutionTask(Task):
    def __init__(self):
        super().__init__(
            stop_words=["\nclass", "\ndef", "\n#"],
            requires_execution=True,  # 关键：启用执行
        )

    def get_reference(self, doc):
        """返回要执行的测试代码。"""
        return f"\n{doc['test']}\ncheck({doc['entry_point']})"

    def process_results(self, generations, references):
        code_metric = load("code_eval")
        results, details = code_metric.compute(
            references=references,
            predictions=generations,
            k=[1, 10, 100],
            timeout=10.0,  # 每个测试的秒数
        )
        return results
```

### 模式 2：BLEU 分数评估

用于无可执行测试的基准测试：

```python
class BLEUTask(Task):
    def __init__(self):
        super().__init__(
            stop_words=["\n\n"],
            requires_execution=False,  # 无代码执行
        )

    def get_reference(self, doc):
        """返回参考代码字符串。"""
        return doc["canonical_solution"]

    def process_results(self, generations, references):
        from evaluate import load
        bleu = load("bleu")

        # 展平生成结果（BLEU 每个问题一个）
        predictions = [g[0] for g in generations]

        results = bleu.compute(
            predictions=predictions,
            references=[[r] for r in references]
        )
        return {"bleu": results["bleu"]}
```

### 模式 3：少样本提示

用于需要上下文示例的任务：

```python
class FewShotTask(Task):
    def __init__(self):
        super().__init__(stop_words=["\n\n"], requires_execution=True)
        self.examples = self._load_examples()

    def _load_examples(self):
        """从 JSON 加载少样本示例。"""
        import os
        path = os.path.join(
            os.path.dirname(__file__),
            "few_shot_examples",
            "my_task_examples.json"
        )
        with open(path) as f:
            return json.load(f)

    def get_prompt(self, doc):
        """构建少样本提示词。"""
        prompt = ""
        for ex in self.examples[:3]:  # 3 样本
            prompt += f"Problem: {ex['problem']}\nSolution: {ex['solution']}\n\n"
        prompt += f"Problem: {doc['problem']}\nSolution:"
        return prompt
```

### 模式 4：中间填充（FIM）

用于填充任务：

```python
class FIMTask(Task):
    FIM_PREFIX = "<fim_prefix>"
    FIM_MIDDLE = "<fim_middle>"
    FIM_SUFFIX = "<fim_suffix>"

    def __init__(self):
        super().__init__(
            stop_words=["</s>", self.FIM_MIDDLE],
            requires_execution=False,
        )

    def get_prompt(self, doc):
        """格式化为 FIM 提示词。"""
        prefix = doc["prefix"]
        suffix = doc["suffix"]
        return f"{self.FIM_PREFIX}{prefix}{self.FIM_SUFFIX}{suffix}{self.FIM_MIDDLE}"

    def postprocess_generation(self, generation, idx):
        """提取中间部分。"""
        if self.FIM_MIDDLE in generation:
            generation = generation.split(self.FIM_MIDDLE)[0]
        return generation.strip()
```

### 模式 5：指令微调模型

用于聊天/指令模型：

```python
class InstructTask(Task):
    def __init__(self):
        super().__init__(
            stop_words=["</s>", "[/INST]", "```\n"],
            requires_execution=True,
        )

    def get_prompt(self, doc):
        """格式化为指令提示词。"""
        instruction = f"""Write a Python function that {doc['description']}.

Function signature: {doc['signature']}

Examples:
{doc['examples']}

Write only the function implementation:"""
        return instruction
```

## 数据集格式要求

### HuggingFace 数据集

您的数据集应包含：

```python
{
    "prompt": "def function_name(args):\n    '''Docstring'''",
    "canonical_solution": "    return result",
    "test": "assert function_name(input) == expected",
    "entry_point": "function_name"
}
```

### 创建数据集工厂

用于多配置任务：

```python
def create_all_tasks():
    """为所有语言创建任务变体。"""
    tasks = {}
    for lang in ["python", "javascript", "java", "cpp"]:
        tasks[f"my-task-{lang}"] = create_task_class(lang)
    return tasks

def create_task_class(language):
    class LanguageTask(Task):
        DATASET_PATH = "username/dataset"
        DATASET_NAME = language
        # ... 实现
    return LanguageTask

# 在 __init__.py 中：
TASK_REGISTRY = {
    **my_module.create_all_tasks(),
}
```

## 测试您的任务

### 单元测试

创建 `tests/test_my_task.py`：

```python
import pytest
from bigcode_eval.tasks import get_task

def test_task_loads():
    task = get_task("my-custom-task")
    assert task is not None

def test_dataset_loads():
    task = get_task("my-custom-task")
    dataset = task.get_dataset()
    assert len(dataset) > 0

def test_prompt_format():
    task = get_task("my-custom-task")
    dataset = task.get_dataset()
    prompt = task.get_prompt(dataset[0])
    assert isinstance(prompt, str)
    assert len(prompt) > 0

def test_postprocess():
    task = get_task("my-custom-task")
    raw = "def foo():\n    return 1\n\nclass Bar:"
    processed = task.postprocess_generation(raw, 0)
    assert "class Bar" not in processed
```

运行测试：
```bash
pytest tests/test_my_task.py -v
```

### 集成测试

```bash
# 小规模评估
accelerate launch main.py \
  --model bigcode/santacoder \
  --tasks my-custom-task \
  --limit 10 \
  --n_samples 5 \
  --allow_code_execution \
  --save_generations
```

## 常见陷阱

### 1. 缺少 `requires_execution=True`

如果您的任务使用单元测试，必须设置：
```python
super().__init__(requires_execution=True, ...)
```

### 2. 停止词不正确

停止词应匹配您的编程语言：

```python
# Python
stop_words=["\nclass", "\ndef", "\n#", "\nif __name__"]

# JavaScript
stop_words=["\nfunction", "\nconst", "\nlet", "\n//"]

# Java
stop_words=["\npublic", "\nprivate", "\nclass", "\n//"]
```

### 3. 后处理中未处理边界情况

```python
def postprocess_generation(self, generation, idx):
    # 处理空生成
    if not generation or not generation.strip():
        return ""

    # 处理多个停止词
    for sw in self.stop_words:
        if sw in generation:
            generation = generation[:generation.index(sw)]

    # 移除尾部空白
    return generation.rstrip()
```

### 4. 超时问题

对于复杂测试，增加超时：
```python
results, _ = code_metric.compute(
    references=references,
    predictions=generations,
    timeout=30.0,  # 从默认值增加
)
```

## 贡献您的任务

1. Fork 仓库
2. 创建功能分支
3. 按照上述模式实现任务
4. 添加测试
5. 更新文档
6. 提交 PR，包含：
   - 任务描述
   - 示例用法
   - 预期结果范围
