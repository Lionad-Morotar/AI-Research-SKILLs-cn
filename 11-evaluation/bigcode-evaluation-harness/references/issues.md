# 常见问题与故障排除

BigCode Evaluation Harness 常见问题的解决方案。

## 安装问题

### 问题：PyTorch 版本冲突

**症状**：安装后出现导入错误或 CUDA 不兼容。

**解决方案**：在安装 harness 之前单独安装 PyTorch：
```bash
# 检查您的 CUDA 版本
nvidia-smi

# 安装匹配的 PyTorch（以 CUDA 11.8 为例）
pip install torch --index-url https://download.pytorch.org/whl/cu118

# 然后安装 harness
pip install -e .
```

### 问题：DS-1000 特定要求

**症状**：运行 DS-1000 基准测试时出错。

**解决方案**：DS-1000 特别需要 Python 3.7.10：
```bash
# 创建 conda 环境
conda create -n ds1000 python=3.7.10
conda activate ds1000

# 安装特定依赖
pip install -e ".[ds1000]"
pip install torch==1.12.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116

# 设置环境变量
export TF_CPP_MIN_LOG_LEVEL=3
export TF_FORCE_GPU_ALLOW_GROWTH=true
```

### 问题：HuggingFace 认证

**症状**：访问受限模型/数据集时出现 `401 Unauthorized`。

**解决方案**：
```bash
# 登录 HuggingFace
huggingface-cli login

# 在命令中使用认证 token
accelerate launch main.py \
  --model meta-llama/CodeLlama-7b-hf \
  --use_auth_token \
  ...
```

## 内存问题

### 问题：CUDA 内存不足

**症状**：`torch.cuda.OutOfMemoryError: CUDA out of memory`

**解决方案**：

1. **使用量化**：
```bash
# 8 位量化（节省约 50% 内存）
accelerate launch main.py \
  --model bigcode/starcoder2-15b \
  --load_in_8bit \
  ...

# 4 位量化（节省约 75% 内存）
accelerate launch main.py \
  --model bigcode/starcoder2-15b \
  --load_in_4bit \
  ...
```

2. **减少批次大小**：
```bash
--batch_size 1
```

3. **设置内存限制**：
```bash
--max_memory_per_gpu "20GiB"
# 或
--max_memory_per_gpu auto
```

4. **使用半精度**：
```bash
--precision fp16
# 或
--precision bf16
```

### 问题：评估时 RAM 耗尽

**症状**：进程被终止，系统无响应。

**解决方案**：减少内存中保存的样本数量：
```bash
# 保存中间结果
--save_every_k_tasks 10

# 分批评估
--limit 50 --limit_start 0
# 然后
--limit 50 --limit_start 50
```

## 执行问题

### 问题：代码执行未允许

**症状**：关于代码执行被禁用的错误。

**解决方案**：添加执行标志：
```bash
accelerate launch main.py \
  --model ... \
  --tasks humaneval \
  --allow_code_execution  # 单元测试基准测试必需
```

### 问题：执行超时/挂起

**症状**：评估无限期挂起或超时。

**解决方案**：

1. **使用 Docker 进行隔离**：
```bash
# 不执行生成
accelerate launch main.py \
  --model ... \
  --tasks humaneval \
  --generation_only \
  --save_generations \
  --save_generations_path generations.json

# 在 Docker 中评估
docker run -v $(pwd)/generations.json:/app/generations.json:ro \
  -it evaluation-harness python3 main.py \
  --tasks humaneval \
  --load_generations_path /app/generations.json \
  --allow_code_execution
```

2. **使用子集进行调试**：
```bash
--limit 10  # 只评估前 10 个问题
```

### 问题：MultiPL-E 语言运行时错误

**症状**：执行非 Python 语言代码时出错。

**解决方案**：使用 MultiPL-E 专用 Docker 镜像：
```bash
docker pull ghcr.io/bigcode-project/evaluation-harness-multiple
docker run -it evaluation-harness-multiple ...
```

## 结果差异

### 问题：结果与论文/排行榜不匹配

**症状**：您的 pass@k 分数与报告值不同。

**常见原因及修复**：

1. **错误的 n_samples**：
```bash
# 准确的 pass@k 估计需要 n_samples >= 200
--n_samples 200
```

2. **错误的温度**：
```bash
# 论文通常使用不同的温度
# pass@1：temperature 0.2（近贪婪）
# pass@10、pass@100：temperature 0.8（更多采样）
--temperature 0.8
```

3. **任务名称不匹配**：
```bash
# 使用精确的任务名称
--tasks humaneval      # 正确
--tasks human_eval     # 错误
--tasks HumanEval      # 错误
```

4. **提示词差异**：
```bash
# 某些模型需要指令格式化
--instruction_tokens "<s>[INST],</s>,[/INST]"

# 或 HumanEvalPack 的特定提示词类型
--prompt instruct
```

5. **后处理差异**：
```bash
# 启用/禁用后处理
--postprocess True  # 默认
```

### 问题：不同运行间结果不一致

**症状**：每次运行分数不同。

**解决方案**：为可重复性：
```bash
# 使用贪婪解码获得确定性结果
--do_sample False
--temperature 0.0

# 或设置种子（如果使用采样）
# 注意：采样本身有方差
# 使用高 n_samples 减少噪声
--n_samples 200
```

## 模型加载问题

### 问题：带自定义代码的模型

**症状**：`ValueError: ... requires you to execute the configuration file`

**解决方案**：
```bash
--trust_remote_code
```

### 问题：私有/受限模型访问

**症状**：`401 Unauthorized` 或 `403 Forbidden`

**解决方案**：
```bash
# 首先登录
huggingface-cli login

# 然后使用认证 token
--use_auth_token
```

### 问题：PEFT/LoRA 适配器加载

**症状**：无法加载微调的适配器。

**解决方案**：
```bash
--model base-model-name \
--peft_model path/to/adapter
```

### 问题：Seq2Seq 模型不生成

**症状**：编码器-解码器模型输出为空或被截断。

**解决方案**：
```bash
--modeltype seq2seq
```

## 任务特定问题

### 问题：指令模型 MBPP 分数低

**症状**：指令微调模型在 MBPP 上得分低。

**解决方案**：MBPP 提示词是纯文本，不是指令格式。考虑：
1. 使用 `instruct-humaneval` 评估指令模型
2. 创建自定义指令格式化提示词

### 问题：APPS 耗时过长

**症状**：APPS 评估运行数小时。

**解决方案**：
```bash
# 使用子集
--limit 100

# 减少样本
--n_samples 10

# 仅使用入门级
--tasks apps-introductory
```

### 问题：GSM8K max_length 错误

**症状**：数学任务输出被截断、分数低。

**解决方案**：GSM8K 需要 8 样本提示词的更长上下文：
```bash
--max_length_generation 2048  # 不是默认的 512
```

## Docker 问题

### 问题：Docker 镜像拉取失败

**症状**：`Error response from daemon: manifest unknown`

**解决方案**：本地构建：
```bash
# 克隆仓库
git clone https://github.com/bigcode-project/bigcode-evaluation-harness.git
cd bigcode-evaluation-harness

# 构建镜像
sudo make DOCKERFILE=Dockerfile all

# MultiPL-E
sudo make DOCKERFILE=Dockerfile-multiple all
```

### 问题：Docker 无法访问 GPU

**症状**：容器内无 GPU 可用。

**解决方案**：使用 nvidia-docker：
```bash
docker run --gpus all -it evaluation-harness ...
```

## 调试技巧

### 启用详细输出

```bash
# 检查生成内容
--save_generations
--save_references

# 检查少量样本
--limit 5
```

### 测试参考解决方案

```bash
# 验证测试用例用真值通过
--check_references
```

### 检查中间结果

```bash
# 定期保存进度
--save_every_k_tasks 10
--save_generations_path intermediate_generations.json
```

### 常见调试工作流

```bash
# 1. 用小子集测试
accelerate launch main.py \
  --model your-model \
  --tasks humaneval \
  --limit 3 \
  --n_samples 1 \
  --save_generations \
  --allow_code_execution

# 2. 检查生成内容
cat generations.json | python -m json.tool | head -100

# 3. 如果看起来不错，扩大规模
accelerate launch main.py \
  --model your-model \
  --tasks humaneval \
  --n_samples 200 \
  --allow_code_execution
```

## 获取帮助

1. **查看现有问题**：https://github.com/bigcode-project/bigcode-evaluation-harness/issues
2. **搜索已关闭问题**：通常包含解决方案
3. **提交新问题**，包含：
   - 使用的完整命令
   - 错误信息
   - 环境详情（Python 版本、PyTorch 版本、GPU）
   - 被评估的模型
