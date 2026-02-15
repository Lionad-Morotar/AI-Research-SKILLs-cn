# BigCode Evaluation Harness - 基准测试指南

BigCode Evaluation Harness 支持的所有基准测试的综合指南。

## 带单元测试的代码生成

这些基准测试通过针对单元测试执行生成的代码来测试功能正确性。

### HumanEval

**概述**：由 OpenAI 创建的 164 个手写 Python 编程问题。

**数据集**：HuggingFace 上的 `openai_humaneval`
**指标**：pass@k（k=1, 10, 100）
**问题**：带文档字符串的函数补全

**示例问题结构**：
```python
def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """Check if in given list of numbers, are any two numbers closer to each other than given threshold.
    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)
    False
    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)
    True
    """
```

**使用方法**：
```bash
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks humaneval \
  --temperature 0.2 \
  --n_samples 200 \
  --batch_size 50 \
  --allow_code_execution
```

**推荐设置**：
- `temperature`：大 n_samples 的 pass@k 使用 0.8，贪婪解码使用 0.2
- `n_samples`：200 用于准确的 pass@k 估计
- `max_length_generation`：512（对大多数问题足够）

### HumanEval+

**概述**：扩展的 HumanEval，每个问题增加 80 倍的测试用例。

**数据集**：HuggingFace 上的 `evalplus/humanevalplus`
**为何使用**：捕捉通过原始测试但在边界情况上失败的解决方案

**使用方法**：
```bash
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks humanevalplus \
  --temperature 0.2 \
  --n_samples 200 \
  --allow_code_execution
```

**注意**：由于额外的测试，执行时间更长。可能需要调整超时时间。

### MBPP（Mostly Basic Python Problems）

**概述**：1,000 个为入门级程序员设计的众包 Python 问题。

**数据集**：HuggingFace 上的 `mbpp`
**测试集**：500 个问题（索引 11-511）
**指标**：pass@k

**问题结构**：
- 英文任务描述
- 每个问题 3 个自动化测试用例
- 代码解决方案（真值）

**使用方法**：
```bash
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks mbpp \
  --temperature 0.2 \
  --n_samples 200 \
  --allow_code_execution
```

### MBPP+

**概述**：399 个精选的 MBPP 问题，增加 35 倍的测试用例。

**数据集**：HuggingFace 上的 `evalplus/mbppplus`

**使用方法**：
```bash
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks mbppplus \
  --allow_code_execution
```

### MultiPL-E（18 种语言）

**概述**：翻译为 18 种编程语言的 HumanEval 和 MBPP。

**语言**：Python、JavaScript、Java、C++、Go、Rust、TypeScript、C#、PHP、Ruby、Swift、Kotlin、Scala、Perl、Julia、Lua、R、Racket

**任务命名**：`multiple-{lang}`，其中 lang 是文件扩展名：
- `multiple-py`（Python）
- `multiple-js`（JavaScript）
- `multiple-java`（Java）
- `multiple-cpp`（C++）
- `multiple-go`（Go）
- `multiple-rs`（Rust）
- `multiple-ts`（TypeScript）
- `multiple-cs`（C#）
- `multiple-php`（PHP）
- `multiple-rb`（Ruby）
- `multiple-swift`（Swift）
- `multiple-kt`（Kotlin）
- `multiple-scala`（Scala）
- `multiple-pl`（Perl）
- `multiple-jl`（Julia）
- `multiple-lua`（Lua）
- `multiple-r`（R）
- `multiple-rkt`（Racket）

**使用 Docker**（推荐用于安全执行）：
```bash
# 第 1 步：在主机上生成
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks multiple-js,multiple-java,multiple-cpp \
  --generation_only \
  --save_generations \
  --save_generations_path generations.json

# 第 2 步：在 Docker 中评估
docker pull ghcr.io/bigcode-project/evaluation-harness-multiple
docker run -v $(pwd)/generations.json:/app/generations.json:ro \
  -it evaluation-harness-multiple python3 main.py \
  --tasks multiple-js,multiple-java,multiple-cpp \
  --load_generations_path /app/generations.json \
  --allow_code_execution
```

### APPS

**概述**：10,000 个 Python 问题，涵盖三个难度级别。

**难度级别**：
- Introductory：基础编程
- Interview：技术面试级别
- Competition：竞赛编程

**任务**：
- `apps-introductory`
- `apps-interview`
- `apps-competition`

**使用方法**：
```bash
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks apps-introductory \
  --max_length_generation 1024 \
  --allow_code_execution
```

### DS-1000

**概述**：1,000 个数据科学问题，涵盖 7 个 Python 库。

**库**：NumPy、Pandas、SciPy、Scikit-learn、PyTorch、TensorFlow、Matplotlib

**要求**：
- 特别需要 Python 3.7.10
- `pip install -e ".[ds1000]"`
- PyTorch 1.12.1

**使用方法**：
```bash
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks ds1000-all-completion \
  --allow_code_execution
```

### Mercury

**概述**：1,889 个用于评估生成代码计算效率的任务。

**要求**：`pip install lctk sortedcontainers`

**指标**：Beyond@k（基于效率）

**使用方法**：
```bash
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks mercury \
  --allow_code_execution
```

## 不带单元测试的代码生成

这些基准测试使用基于文本的指标（BLEU、精确匹配）。

### SantaCoder-FIM（中间填充）

**概述**：4,792 个 Python、JavaScript、Java 的中间填充任务。

**指标**：精确匹配
**用途**：评估 FIM/填充能力

**任务**：
- `santacoder_fim`
- `starcoder_fim`

**使用方法**：
```bash
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks santacoder_fim \
  --n_samples 1 \
  --batch_size 1
```

### CoNaLa

**概述**：自然语言到 Python 代码生成。

**指标**：BLEU 分数
**设置**：双样本

**使用方法**：
```bash
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks conala \
  --do_sample False \
  --n_samples 1
```

### Concode

**概述**：自然语言到 Java 代码生成。

**指标**：BLEU 分数

**使用方法**：
```bash
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks concode \
  --do_sample False \
  --n_samples 1
```

## 指令微调模型评估

### InstructHumanEval

**概述**：为指令跟随模型重新格式化的 HumanEval。

**使用方法**：
```bash
accelerate launch main.py \
  --model codellama/CodeLlama-7b-Instruct-hf \
  --tasks instruct-humaneval \
  --instruction_tokens "<s>[INST],</s>,[/INST]" \
  --allow_code_execution
```

### HumanEvalPack

**概述**：将 HumanEval 扩展到 6 种语言的 3 个场景。

**场景**：
- **Synthesize**：从文档字符串生成代码
- **Fix**：修复有 bug 的代码
- **Explain**：从代码生成文档字符串

**语言**：Python、JavaScript、Java、Go、C++、Rust

**任务**：
- `humanevalsynthesize-{lang}`
- `humanevalfix-{lang}`
- `humanevalexplain-{lang}`

**使用方法**：
```bash
accelerate launch main.py \
  --model codellama/CodeLlama-7b-Instruct-hf \
  --tasks humanevalsynthesize-python,humanevalfix-python \
  --prompt instruct \
  --allow_code_execution
```

## 数学与推理

### PAL（程序辅助语言模型）

**概述**：通过生成 Python 代码解决数学问题。

**数据集**：GSM8K、GSM-HARD

**任务**：
- `pal-gsm8k-greedy`：贪婪解码
- `pal-gsm8k-majority_voting`：k=40 多数投票
- `pal-gsmhard-greedy`
- `pal-gsmhard-majority_voting`

**使用方法**：
```bash
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks pal-gsm8k-greedy \
  --max_length_generation 2048 \
  --do_sample False \
  --allow_code_execution
```

**注意**：由于 8 样本提示词（约 1500 个 token），需要 `max_length_generation >= 2048`。

## 文档生成

### CodeXGLUE 代码到文本

**概述**：从代码生成文档。

**语言**：Python、Go、Ruby、Java、JavaScript、PHP

**任务**：`codexglue_code_to_text-{lang}`

**使用方法**：
```bash
accelerate launch main.py \
  --model bigcode/starcoder2-7b \
  --tasks codexglue_code_to_text-python \
  --do_sample False \
  --n_samples 1 \
  --batch_size 1
```

## 分类任务

### Java 复杂度预测

**任务**：`java-complexity`

### 代码等价性检测

**任务**：`java-clone-detection`

### C 缺陷预测

**任务**：`c-defect-detection`

## 基准测试选择指南

| 目标 | 推荐基准测试 |
|------|-------------|
| 快速完整性检查 | HumanEval（n_samples=20）|
| 标准评估 | HumanEval + MBPP |
| 严格评估 | HumanEval+ + MBPP+ |
| 多语言 | MultiPL-E |
| 指令模型 | InstructHumanEval、HumanEvalPack |
| FIM/填充 | SantaCoder-FIM、StarCoder-FIM |
| 数据科学 | DS-1000 |
| 竞赛级别 | APPS |
| 效率 | Mercury |
| 数学推理 | PAL-GSM8K |

## pass@k 计算

pass@k 估计 k 个样本中至少有一个通过所有测试的概率：

```
pass@k = E[1 - C(n-c, k) / C(n, k)]
```

其中：
- n = 生成的总样本数
- c = 通过所有测试的样本数
- k = 允许的样本数

**按 k 推荐的 n_samples**：
- pass@1：n >= 20
- pass@10：n >= 100
- pass@100：n >= 200

**温度推荐**：
- pass@1：temperature = 0.2（近贪婪）
- pass@10、pass@100：temperature = 0.8（更多样化采样）
