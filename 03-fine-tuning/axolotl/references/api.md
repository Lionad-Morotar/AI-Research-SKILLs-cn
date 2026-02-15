# Axolotl - Api

**页数：** 150

---

## cli.cloud.modal_

**链接：** https://docs.axolotl.ai/docs/api/cli.cloud.modal_.html

**目录：**
- cli.cloud.modal_
- 类
  - ModalCloud
- 函数
  - run_cmd

来自 CLI 的 Modal Cloud 支持

Modal Cloud 实现。

在文件夹内运行命令，成功后重新加载 Modal Volume 并提交。

**示例：**

示例 1 (python):
```python
cli.cloud.modal_.ModalCloud(config, app=None)
```

示例 2 (python):
```python
cli.cloud.modal_.run_cmd(cmd, run_folder, volumes=None)
```

---

## core.trainers.base

**链接：** https://docs.axolotl.ai/docs/api/core.trainers.base.html

**目录：**
- core.trainers.base
- 类
  - AxolotlTrainer
    - 方法
      - log
        - 参数
      - push_to_hub
      - store_metrics
        - 参数

用于自定义训练器的模块

扩展基类 Trainer 以提供 axolotl 辅助功能

记录各种监视训练的对象的日志，包括存储的指标。

重写 push_to_hub 方法，以便在将模型推送到 Hub 时强制添加标签。更多详情请参阅 ~transformers.Trainer.push_to_hub。

存储指定归约类型的指标。

**示例：**

示例 1 (python):
```python
core.trainers.base.AxolotlTrainer(
    *_args,
    bench_data_collator=None,
    eval_data_collator=None,
    dataset_tags=None,
    **kwargs,
)
```

示例 2 (python):
```python
core.trainers.base.AxolotlTrainer.log(logs, start_time=None)
```

示例 3 (python):
```python
core.trainers.base.AxolotlTrainer.push_to_hub(*args, **kwargs)
```

示例 4 (python):
```python
core.trainers.base.AxolotlTrainer.store_metrics(
    metrics,
    train_eval='train',
    reduction='mean',
)
```

---

## prompt_strategies.input_output

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.input_output.html

**目录：**
- prompt_strategies.input_output
- 类
  - RawInputOutputPrompter
  - RawInputOutputStrategy

prompt_strategies.input_output

模块，用于纯输入/输出提示对

用于原始 I/O 数据的提示器

用于输入/输出对的提示策略类

**示例：**

示例 1 (python):
```python
prompt_strategies.input_output.RawInputOutputPrompter()
```

示例 2 (python):
```python
prompt_strategies.input_output.RawInputOutputStrategy(
    *args,
    eos_token=None,
    **kwargs,
)
```

---

## prompt_strategies.completion

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.completion.html

**目录：**
- prompt_strategies.completion
- 类
  - CompletionPromptTokenizingStrategy
  - CompletionPrompter

prompt_strategies.completion

基础补全文本

Completion 提示的分词策略。

用于补全的提示器

**示例：**

示例 1 (python):
```python
prompt_strategies.completion.CompletionPromptTokenizingStrategy(
    *args,
    max_length=None,
    **kwargs,
)
```

示例 2 (python):
```python
prompt_strategies.completion.CompletionPrompter()
```

---

## utils.collators.core

**链接：** https://docs.axolotl.ai/docs/api/utils.collators.core.html

**目录：**
- utils.collators.core

基础共享整理器常量

---

## monkeypatch.data.batch_dataset_fetcher

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.data.batch_dataset_fetcher.html

**目录：**
- monkeypatch.data.batch_dataset_fetcher
- 函数
  - apply_multipack_dataloader_patch
  - patch_fetchers
  - patched_worker_loop
  - remove_multipack_dataloader_patch

monkeypatch.data.batch_dataset_fetcher

用于数据集获取器处理打包索引批次的猴子补丁。

此补丁允许 DataLoader 正确处理包含多个打包序列 bin 的批次。

Apply patches to PyTorch’s DataLoader components.

确保补丁在工作进程中应用的工作循环。

移除猴子补丁并恢复原始 PyTorch DataLoader 行为。

**示例：**

示例 1 (python):
```python
monkeypatch.data.batch_dataset_fetcher.apply_multipack_dataloader_patch()
```

示例 2 (python):
```python
monkeypatch.data.batch_dataset_fetcher.patch_fetchers()
```

示例 3 (python):
```python
monkeypatch.data.batch_dataset_fetcher.patched_worker_loop(*args, **kwargs)
```

示例 4 (python):
```python
monkeypatch.data.batch_dataset_fetcher.remove_multipack_dataloader_patch()
```

---

## core.datasets.chat

**链接：** https://docs.axolotl.ai/docs/api/core.datasets.chat.html

**目录：**
- core.datasets.chat
- 类
  - TokenizedChatDataset

已分词的聊天数据集

**示例：**

示例 1 (python):
```python
core.datasets.chat.TokenizedChatDataset(
    data,
    model_transform,
    *args,
    message_transform=None,
    formatter=None,
    process_count=None,
    keep_in_memory=False,
    **kwargs,
)
```

---

## utils.freeze

**链接：** https://docs.axolotl.ai/docs/api/utils.freeze.html

**目录：**
- utils.freeze
- 类
  - LayerNamePattern
    - 方法
      - match
- 函数
  - freeze_layers_except

按名称冻结/解冻参数的模块

表示层名称的正则表达式模式，可能包含参数索引范围。

检查给定的层名称是否与正则表达式模式匹配。

Parameters: - name (str): The layer name to check.

Returns: - bool: True if the layer name matches the pattern, False otherwise.

冻结给定模型的所有层，但与给定正则表达式模式匹配的层除外。模式中的句点被视为字面句点，而不是通配符。

Parameters: - model (nn.Module): The PyTorch model to be modified. - regex_patterns (list of str): List of regex patterns to match layer names to keep unfrozen. Note that you cannot use a dot as a wildcard character in the patterns since it is reserved for separating layer names. Also, to match the entire layer name, the pattern should start with “^” and end with “\(", otherwise it will match any part of the layer name. The range pattern part is optional and it is not compiled as a regex pattern which means you must put "\)” before the range pattern if you want to match the entire layer name. E.g., [“^model.embed_tokens.weight\([:32000]", "layers.2[0-9]+.block_sparse_moe.gate.[a-z]+\)”]

Returns: None; the model is modified in place.

**示例：**

示例 1 (python):
```python
utils.freeze.LayerNamePattern(pattern)
```

示例 2 (python):
```python
utils.freeze.LayerNamePattern.match(name)
```

示例 3 (python):
```python
utils.freeze.freeze_layers_except(model, regex_patterns)
```

---

## monkeypatch.unsloth_

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.unsloth_.html

**目录：**
- monkeypatch.unsloth_

用于应用 unsloth 优化的补丁模块

---

## utils.schemas.datasets

**链接：** https://docs.axolotl.ai/docs/api/utils.schemas.datasets.html

**目录：**
- utils.schemas.datasets
- 类
  - DPODataset
  - KTODataset
  - PretrainingDataset
  - SFTDataset
    - 方法
      - handle_legacy_message_fields
  - StepwiseSupervisedDataset
  - UserDefinedDPOType

utils.schemas.datasets

Pydantic 模型，用于 datasets-related configuration

DPO 配置子集

KTO 配置子集

Pretraining dataset 配置子集

SFT 配置子集

处理旧版消息字段映射和新属性映射系统之间的向后兼容性。

Stepwise supervised dataset 配置子集

User defined typing for DPO

User defined typing for KTO

用户定义提示类型的结构

**示例：**

示例 1 (python):
```python
utils.schemas.datasets.DPODataset()
```

示例 2 (python):
```python
utils.schemas.datasets.KTODataset()
```

示例 3 (python):
```python
utils.schemas.datasets.PretrainingDataset()
```

示例 4 (python):
```python
utils.schemas.datasets.SFTDataset()
```

---

## core.chat.format.llama3x

**链接：** https://docs.axolotl.ai/docs/api/core.chat.format.llama3x.html

**目录：**
- core.chat.format.llama3x

core.chat.format.llama3x

用于 MessageContents 的 Llama 3.x 聊天格式化函数

---

## datasets

**链接：** https://docs.axolotl.ai/docs/api/datasets.html

**目录：**
- datasets
- 类
  - TokenizedPromptDataset
    - 参数

包含 dataset functionality. 的模块

We want this to be a wrapper for an existing dataset that we have loaded. Lets use the concept of middlewares to wrap each dataset. We’ll use the collators later on to pad the datasets.

从文本文件流返回已分词提示的数据集。

**示例：**

示例 1 (python):
```python
datasets.TokenizedPromptDataset(
    prompt_tokenizer,
    dataset,
    process_count=None,
    keep_in_memory=False,
    **kwargs,
)
```

---

## prompt_strategies.bradley_terry.llama3

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.bradley_terry.llama3.html

**目录：**
- prompt_strategies.bradley_terry.llama3
- 函数
  - icr

prompt_strategies.bradley_terry.llama3

带有 system、input、chosen、rejected 的数据集的 ChatML 转换 to match llama3 chat template

带有 system、input、chosen、rejected 的数据集的 ChatML 转换，例如 https://huggingface.co/datasets/argilla/distilabel-intel-orca-dpo-pairs

**示例：**

示例 1 (python):
```python
prompt_strategies.bradley_terry.llama3.icr(cfg, **kwargs)
```

---

## common.datasets

**链接：** https://docs.axolotl.ai/docs/api/common.datasets.html

**目录：**
- common.datasets
- 类
  - TrainDatasetMeta
- 函数
  - load_datasets
    - 参数
    - 返回
  - load_preference_datasets
    - 参数
    - 返回

数据集加载工具。

包含训练和验证数据集及元数据字段的数据类。

加载一个或多个训练或评估数据集，调用 axolotl.utils.data.prepare_datasets。可选地记录调试信息。

使用成对偏好数据加载一个或多个用于 RL 训练的训练或评估数据集，调用 axolotl.utils.data.rl.prepare_preference_datasets。可选地记录调试信息。

从数据集中有放回地随机采样 num_samples 个样本。

**示例：**

示例 1 (python):
```python
common.datasets.TrainDatasetMeta(
    train_dataset,
    eval_dataset=None,
    total_num_steps=None,
)
```

示例 2 (python):
```python
common.datasets.load_datasets(cfg, cli_args=None, debug=False)
```

示例 3 (python):
```python
common.datasets.load_preference_datasets(cfg, cli_args=None)
```

示例 4 (python):
```python
common.datasets.sample_dataset(dataset, num_samples)
```

---

## cli.train

**链接：** https://docs.axolotl.ai/docs/api/cli.train.html

**目录：**
- cli.train
- 函数
  - do_cli
    - 参数
  - do_train
    - 参数

命令行工具，用于 run training on a model.

解析 axolotl 配置、CLI 参数并调用 do_train。

Trains a transformers model by first loading the dataset(s) specified in the axolotl config, and then calling axolotl.train.train. Also runs the plugin manager’s post_train_unload once training completes.

**示例：**

示例 1 (python):
```python
cli.train.do_cli(config=Path('examples/'), **kwargs)
```

示例 2 (python):
```python
cli.train.do_train(cfg, cli_args)
```

---

## cli.utils.fetch

**链接：** https://docs.axolotl.ai/docs/api/cli.utils.fetch.html

**目录：**
- cli.utils.fetch
- 函数
  - fetch_from_github
    - 参数

工具，用于 axolotl fetch CLI command.

Sync files from a specific directory in the GitHub repository. Only downloads files that don’t exist locally or have changed.

**示例：**

示例 1 (python):
```python
cli.utils.fetch.fetch_from_github(dir_prefix, dest_dir=None, max_workers=5)
```

---

## utils.tokenization

**链接：** https://docs.axolotl.ai/docs/api/utils.tokenization.html

**目录：**
- utils.tokenization
- 函数
  - color_token_for_rl_debug
  - process_tokens_for_rl_debug

模块，用于 tokenization utilities

辅助函数，用于 color tokens based on their type.

辅助函数，用于 process and color tokens.

**示例：**

示例 1 (python):
```python
utils.tokenization.color_token_for_rl_debug(
    decoded_token,
    encoded_token,
    color,
    text_only,
)
```

示例 2 (python):
```python
utils.tokenization.process_tokens_for_rl_debug(
    tokens,
    color,
    tokenizer,
    text_only,
)
```

---

## core.trainers.grpo.sampler

**链接：** https://docs.axolotl.ai/docs/api/core.trainers.grpo.sampler.html

**目录：**
- core.trainers.grpo.sampler
- 类
  - SequenceParallelRepeatRandomSampler
    - 参数
    - 方法
      - set_epoch
        - 参数

core.trainers.grpo.sampler

重复随机采样器（类似于 https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py 中实现的），增加了序列并行功能；即在同一序列并行组中的 rank 之间复制数据。

带有序列并行的 GRPO 训练采样器。

此采样器确保： - 同一序列并行 (SP) 组中的 rank 接收相同的数据。 - 每个索引重复多次以采样不同的补全。 - 整个批次重复用于多次更新。 - 数据在 SP 组之间正确分布。

下表中，值表示数据集索引。每个 SP 组有 context_parallel_size = 2 个 GPU 共同处理相同的数据。有 2 个 SP 组（SP0 和 SP1），world_size = 4 个总 GPU。

grad_accum=2 ▲ ▲ 0 0 [0 0 0 1 1 1] [2 2 2 3 3 3] <- SP groups get different data ▼ | 0 1 [0 0 0 1 1 1] [2 2 2 3 3 3] <- Same data for each SP group GPU | | 1 2 [0 0 0 1 1 1] [2 2 2 3 3 3] <- Repeat same indices for iterations num_iterations=2 ▼ 1 3 [0 0 0 1 1 1] [2 2 2 3 3 3] <- When using gradient accumulation

为此采样器设置 epoch。

**示例：**

示例 1 (python):
```python
core.trainers.grpo.sampler.SequenceParallelRepeatRandomSampler(
    dataset,
    mini_repeat_count,
    world_size,
    rank,
    batch_size=1,
    repeat_count=1,
    context_parallel_size=1,
    shuffle=True,
    seed=0,
    drop_last=False,
)
```

示例 2 (unknown):
```unknown
Sequence Parallel Groups
                                |       SP0        |       SP1        |
                                |  GPU 0  |  GPU 1 |  GPU 2  |  GPU 3 |
            global_step  step    <---> mini_repeat_count=3
                                    <----------> batch_size=2 per SP group
```

示例 3 (unknown):
```unknown
2       4         [4 4 4  5 5 5]     [6 6 6  7 7 7]   <- New batch of data indices
                 2       5         [4 4 4  5 5 5]     [6 6 6  7 7 7]
                                    ...
```

示例 4 (python):
```python
core.trainers.grpo.sampler.SequenceParallelRepeatRandomSampler.set_epoch(epoch)
```

---

## evaluate

**链接：** https://docs.axolotl.ai/docs/api/evaluate.html

**目录：**
- evaluate
- 函数
  - evaluate
    - 参数
    - 返回
  - evaluate_dataset
    - 参数
    - 返回

模块，用于 evaluating models.

在训练和验证数据集上评估模型。

辅助函数，用于 evaluate a single dataset.

**示例：**

示例 1 (python):
```python
evaluate.evaluate(cfg, dataset_meta)
```

示例 2 (python):
```python
evaluate.evaluate_dataset(trainer, dataset, dataset_type, flash_optimum=False)
```

---

## utils.optimizers.adopt

**链接：** https://docs.axolotl.ai/docs/api/utils.optimizers.adopt.html

**目录：**
- utils.optimizers.adopt
- 函数
  - adopt

utils.optimizers.adopt

复制自 https://github.com/iShohei220/adopt

ADOPT: Modified Adam Can Converge with Any β2 with the Optimal Rate (2024) Taniguchi, Shohei and Harada, Keno and Minegishi, Gouki and Oshima, Yuta and Jeong, Seong Cheol and Nagahara, Go and Iiyama, Tomoshi and Suzuki, Masahiro and Iwasawa, Yusuke and Matsuo, Yutaka

执行 ADOPT 算法计算的函数式 API。

**示例：**

示例 1 (python):
```python
utils.optimizers.adopt.adopt(
    params,
    grads,
    exp_avgs,
    exp_avg_sqs,
    state_steps,
    foreach=None,
    capturable=False,
    differentiable=False,
    fused=None,
    grad_scale=None,
    found_inf=None,
    has_complex=False,
    *,
    beta1,
    beta2,
    lr,
    clip_lambda,
    weight_decay,
    decouple,
    eps,
    maximize,
)
```

---

## prompt_tokenizers

**链接：** https://docs.axolotl.ai/docs/api/prompt_tokenizers.html

**目录：**
- prompt_tokenizers
- 类
  - AlpacaMultipleChoicePromptTokenizingStrategy
  - AlpacaPromptTokenizingStrategy
  - AlpacaReflectionPTStrategy
  - DatasetWrappingStrategy
  - GPTeacherPromptTokenizingStrategy
  - InstructionPromptTokenizingStrategy
  - InvalidDataException
  - JeopardyPromptTokenizingStrategy

包含 PromptTokenizingStrategy and Prompter classes 的模块

Alpaca 多选题提示的分词策略。

Alpaca 提示的分词策略。

Alpaca Reflection 提示的分词策略。

用于包装聊天消息数据集的抽象类

GPTeacher 提示的分词策略。

基于指令的提示的分词策略。

数据无效时抛出的异常

Jeopardy 提示的分词策略。

NomicGPT4All 提示的分词策略。

OpenAssistant 提示的分词策略。

分词策略的抽象类

Reflection 提示的分词策略。

SummarizeTLDR 提示的分词策略。

解析已分词的提示并将分词后的 input_ids、attention_mask 和 labels 附加到结果中

返回分词提示函数的默认值

**示例：**

示例 1 (python):
```python
prompt_tokenizers.AlpacaMultipleChoicePromptTokenizingStrategy(
    prompter,
    tokenizer,
    train_on_inputs=False,
    sequence_len=2048,
)
```

示例 2 (python):
```python
prompt_tokenizers.AlpacaPromptTokenizingStrategy(
    prompter,
    tokenizer,
    train_on_inputs=False,
    sequence_len=2048,
)
```

示例 3 (python):
```python
prompt_tokenizers.AlpacaReflectionPTStrategy(
    prompter,
    tokenizer,
    train_on_inputs=False,
    sequence_len=2048,
)
```

示例 4 (python):
```python
prompt_tokenizers.DatasetWrappingStrategy()
```

---

## cli.art

**链接：** https://docs.axolotl.ai/docs/api/cli.art.html

**目录：**
- cli.art
- 函数
  - print_axolotl_text_art

Axolotl ASCII 标志工具。

打印 axolotl ASCII 艺术。

**示例：**

示例 1 (python):
```python
cli.art.print_axolotl_text_art()
```

---

## utils.callbacks.perplexity

**链接：** https://docs.axolotl.ai/docs/api/utils.callbacks.perplexity.html

**目录：**
- utils.callbacks.perplexity
- 类
  - Perplexity
    - 方法
      - compute

utils.callbacks.perplexity

作为评估指标计算困惑度的回调。

Calculate perplexity as defined in https://huggingface.co/docs/transformers/en/perplexity. This is a custom variant that doesn’t re-tokenize the input or re-load the model.

在序列上的固定长度滑动窗口中计算困惑度。

**示例：**

示例 1 (python):
```python
utils.callbacks.perplexity.Perplexity(tokenizer, max_seq_len, stride=512)
```

示例 2 (python):
```python
utils.callbacks.perplexity.Perplexity.compute(model, references=None)
```

---

## cli.utils.train

**链接：** https://docs.axolotl.ai/docs/api/cli.utils.train.html

**目录：**
- cli.utils.train
- 函数
  - build_command
    - 参数
    - 返回
  - generate_config_files
    - 参数
  - launch_training

工具，用于 axolotl train CLI command.

从基础命令和选项构建命令列表。

生成要处理的配置文件列表。返回配置文件名和布尔值的元组，布尔值指示这是否是一组配置（即扫描）。

使用给定配置执行训练。

**示例：**

示例 1 (python):
```python
cli.utils.train.build_command(base_cmd, options)
```

示例 2 (python):
```python
cli.utils.train.generate_config_files(config, sweep)
```

示例 3 (python):
```python
cli.utils.train.launch_training(
    cfg_file,
    launcher,
    cloud,
    kwargs,
    launcher_args=None,
    use_exec=False,
)
```

---

## cli.vllm_serve

**链接：** https://docs.axolotl.ai/docs/api/cli.vllm_serve.html

**目录：**
- cli.vllm_serve
- 类
  - AxolotlScriptArguments
- 函数
  - do_vllm_serve
    - 返回

命令行工具，用于 start the vllm server for online RL

的额外参数 the VLLM server

启动 VLLM 服务器，用于为在线 RL 服务的 LLM 模型

Args :param cfg: Parsed doct of the YAML config :param cli_args: dict of additional command-line arguments of type VllmServeCliArgs

**示例：**

示例 1 (python):
```python
cli.vllm_serve.AxolotlScriptArguments(
    reasoning_parser='',
    enable_reasoning=None,
)
```

示例 2 (python):
```python
cli.vllm_serve.do_vllm_serve(config, cli_args)
```

---

## convert

**链接：** https://docs.axolotl.ai/docs/api/convert.html

**目录：**
- convert
- 类
  - FileReader
  - FileWriter
  - JsonParser
  - JsonToJsonlConverter
  - JsonlSerializer
  - StdoutWriter

包含 File Reader, File Writer, Json Parser, and Jsonl Serializer classes 的模块

读取文件并以字符串形式返回其内容

将字符串写入文件

将字符串解析为 JSON 并返回结果

将 JSON 文件转换为 JSONL

将 JSON 对象列表序列化为 JSONL 字符串

将字符串写入标准输出

**示例：**

示例 1 (python):
```python
convert.FileReader()
```

示例 2 (python):
```python
convert.FileWriter(file_path)
```

示例 3 (python):
```python
convert.JsonParser()
```

示例 4 (python):
```python
convert.JsonToJsonlConverter(
    file_reader,
    file_writer,
    json_parser,
    jsonl_serializer,
)
```

---

## monkeypatch.utils

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.utils.html

**目录：**
- monkeypatch.utils
- 函数
  - get_cu_seqlens
  - get_cu_seqlens_from_pos_ids
  - mask_2d_to_4d

猴子补丁的共享工具

使用注意力掩码为 flash attention 生成累积序列长度掩码

使用位置 ID 为 flash attention 生成累积序列长度掩码

将 attention_mask 从 [bsz, seq_len] 扩展为 [bsz, 1, tgt_seq_len, src_seq_len]。此扩展处理打包序列，使得序列在同一序列内相互关注时共享相同的注意力掩码整数值。此扩展将掩码转换为下三角形式以防止未来偷看。

**示例：**

示例 1 (python):
```python
monkeypatch.utils.get_cu_seqlens(attn_mask)
```

示例 2 (python):
```python
monkeypatch.utils.get_cu_seqlens_from_pos_ids(position_ids)
```

示例 3 (python):
```python
monkeypatch.utils.mask_2d_to_4d(mask, dtype, tgt_len=None)
```

---

## prompt_strategies.pygmalion

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.pygmalion.html

**目录：**
- prompt_strategies.pygmalion
- 类
  - PygmalionPromptTokenizingStrategy
  - PygmalionPrompter

prompt_strategies.pygmalion

包含 the PygmalionPromptTokenizingStrategy and PygmalionPrompter class 的模块

Pygmalion 的分词策略。

Pygmalion 的提示器。

**示例：**

示例 1 (python):
```python
prompt_strategies.pygmalion.PygmalionPromptTokenizingStrategy(
    prompter,
    tokenizer,
    *args,
    **kwargs,
)
```

示例 2 (python):
```python
prompt_strategies.pygmalion.PygmalionPrompter(*args, **kwargs)
```

---

## utils.callbacks.mlflow_

**链接：** https://docs.axolotl.ai/docs/api/utils.callbacks.mlflow_.html

**目录：**
- utils.callbacks.mlflow_
- 类
  - SaveAxolotlConfigtoMlflowCallback

utils.callbacks.mlflow_

用于训练器回调的 MLFlow 模块

回调，用于 save axolotl config to mlflow

**示例：**

示例 1 (python):
```python
utils.callbacks.mlflow_.SaveAxolotlConfigtoMlflowCallback(axolotl_config_path)
```

---

## loaders.adapter

**链接：** https://docs.axolotl.ai/docs/api/loaders.adapter.html

**目录：**
- loaders.adapter
- 函数
  - setup_quantized_meta_for_peft
  - setup_quantized_peft_meta_for_training

适配器加载功能，包括 LoRA / QLoRA 及相关工具

用虚拟函数替换 quant_state.to，防止 PEFT 将 quant_state 移动到 meta 设备

用原始函数替换虚拟 quant_state.to 方法，以允许训练继续

**示例：**

示例 1 (python):
```python
loaders.adapter.setup_quantized_meta_for_peft(model)
```

示例 2 (python):
```python
loaders.adapter.setup_quantized_peft_meta_for_training(model)
```

---

## cli.cloud.base

**链接：** https://docs.axolotl.ai/docs/api/cli.cloud.base.html

**目录：**
- cli.cloud.base
- 类
  - Cloud

CLI 云平台的基类

抽象基类，用于 cloud platforms.

**示例：**

示例 1 (python):
```python
cli.cloud.base.Cloud()
```

---

## monkeypatch.llama_attn_hijack_flash

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.llama_attn_hijack_flash.html

**目录：**
- monkeypatch.llama_attn_hijack_flash
- 函数
  - flashattn_forward_with_s2attn

monkeypatch.llama_attn_hijack_flash

Llama 模型的 Flash attention 猴子补丁

输入形状：Batch x Time x Channel

From: https://github.com/dvlab-research/LongLoRA/blob/main/llama_attn_replace.py

attention_mask: [bsz, q_len]

如果提供了 cu_seqlens 将被忽略 如果提供了 max_seqlen 将被忽略

**示例：**

示例 1 (python):
```python
monkeypatch.llama_attn_hijack_flash.flashattn_forward_with_s2attn(
    self,
    hidden_states,
    attention_mask=None,
    position_ids=None,
    past_key_value=None,
    output_attentions=False,
    use_cache=False,
    padding_mask=None,
    cu_seqlens=None,
    max_seqlen=None,
)
```

---

## monkeypatch.llama_patch_multipack

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.llama_patch_multipack.html

**目录：**
- monkeypatch.llama_patch_multipack

monkeypatch.llama_patch_multipack

使用 torch.nn.functional.scaled_dot_product_attention 的补丁 LlamaAttention

---

## cli.inference

**链接：** https://docs.axolotl.ai/docs/api/cli.inference.html

**目录：**
- cli.inference
- 函数
  - do_cli
    - 参数
  - do_inference
    - 参数
  - do_inference_gradio
    - 参数
  - get_multi_line_input
    - 返回

命令行工具，用于 run inference on a trained model.

解析 axolotl 配置、CLI 参数并调用 do_inference 或 do_inference_gradio。

在命令行上循环运行推理。接受用户输入，（可选）应用聊天模板，并使用 axolotl 配置中指定的模型根据默认生成配置生成补全。

在 Gradio 界面中运行推理。接受用户输入，（可选）应用聊天模板，并使用 axolotl 配置中指定的模型根据默认生成配置生成补全。

从终端获取多行输入。

**示例：**

示例 1 (python):
```python
cli.inference.do_cli(config=Path('examples/'), gradio=False, **kwargs)
```

示例 2 (python):
```python
cli.inference.do_inference(cfg, cli_args)
```

示例 3 (python):
```python
cli.inference.do_inference_gradio(cfg, cli_args)
```

示例 4 (python):
```python
cli.inference.get_multi_line_input()
```

---

## loaders.tokenizer

**链接：** https://docs.axolotl.ai/docs/api/loaders.tokenizer.html

**目录：**
- loaders.tokenizer
- 函数
  - load_tokenizer
  - modify_tokenizer_files
    - 参数
    - 返回

分词器加载功能及相关工具

根据提供的配置加载并配置分词器。

修改分词器文件以替换 added_tokens 字符串，保存到输出目录，并返回修改后的分词器路径。

这只适用于添加到分词器的保留令牌，不适用于已经是词汇表一部分的令牌。

Ref: https://github.com/huggingface/transformers/issues/27974#issuecomment-1854188941

**示例：**

示例 1 (python):
```python
loaders.tokenizer.load_tokenizer(cfg)
```

示例 2 (python):
```python
loaders.tokenizer.modify_tokenizer_files(
    tokenizer_path,
    token_mappings,
    output_dir,
)
```

---

## cli.utils.sweeps

**链接：** https://docs.axolotl.ai/docs/api/cli.utils.sweeps.html

**目录：**
- cli.utils.sweeps
- 函数
  - generate_sweep_configs
    - 参数
    - 返回
    - 示例

工具，用于 handling sweeps over configs for axolotl train CLI command

通过对基础配置应用扫描来递归生成所有可能的配置。

sweeps_config = { ‘learning_rate’: [0.1, 0.01], ’_’: [ {‘load_in_8bit’: True, ‘adapter’: ‘lora’}, {‘load_in_4bit’: True, ‘adapter’: ‘qlora’} ] }

**示例：**

示例 1 (python):
```python
cli.utils.sweeps.generate_sweep_configs(base_config, sweeps_config)
```

---

## prompt_strategies.dpo.chatml

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.dpo.chatml.html

**目录：**
- prompt_strategies.dpo.chatml
- 函数
  - argilla_chat
  - icr
  - intel
  - ultra

prompt_strategies.dpo.chatml

ChatML 的 DPO 策略

用于 argilla/dpo-mix-7k 对话

带有 system、input、chosen、rejected 的数据集的 ChatML 转换，例如 https://huggingface.co/datasets/argilla/distilabel-intel-orca-dpo-pairs

用于 Intel Orca DPO 对

用于 ultrafeedback 二值化对话

**示例：**

示例 1 (python):
```python
prompt_strategies.dpo.chatml.argilla_chat(cfg, **kwargs)
```

示例 2 (python):
```python
prompt_strategies.dpo.chatml.icr(cfg, **kwargs)
```

示例 3 (python):
```python
prompt_strategies.dpo.chatml.intel(cfg, **kwargs)
```

示例 4 (python):
```python
prompt_strategies.dpo.chatml.ultra(cfg, **kwargs)
```

---

## cli.quantize

**链接：** https://docs.axolotl.ai/docs/api/cli.quantize.html

**目录：**
- cli.quantize
- 函数
  - do_quantize
    - 参数

命令行工具，用于 post-training quantize a model using torchao

Quantizes a model’s model’s weights

**示例：**

示例 1 (python):
```python
cli.quantize.do_quantize(config, cli_args)
```

---

## utils.dict

**链接：** https://docs.axolotl.ai/docs/api/utils.dict.html

**目录：**
- utils.dict
- 类
  - DictDefault
- 函数
  - remove_none_values

包含 the DictDefault class 的模块

对于缺失的键返回 None 而不是返回空 Dict 的字典。

从类似字典的对象或列表中删除 null。这些可能是由于数据集加载导致模式合并而出现的。 See https://github.com/axolotl-ai-cloud/axolotl/pull/2909

**示例：**

示例 1 (python):
```python
utils.dict.DictDefault()
```

示例 2 (python):
```python
utils.dict.remove_none_values(obj)
```

---

## API Reference

**链接：** https://docs.axolotl.ai/docs/api/

**目录：**
- API Reference
- Core
- CLI
- Trainers
- Model Loading
- Mixins
- Context Managers
- Prompt Strategies
- Kernels
- Monkey Patches

核心训练功能

命令行接口

训练实现

加载和修补模型、分词器等的功能

用于增强训练器的 Mixin 类

用于改变训练器行为的上下文管理器

提示格式化策略

底层性能优化

模型优化的运行时补丁

Pydantic 数据模型，用于 Axolotl config

第三方集成和扩展

公共工具和共享功能

自定义模型实现

数据处理工具

---

## monkeypatch.lora_kernels

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.lora_kernels.html

**目录：**
- monkeypatch.lora_kernels
- 类
  - FakeMLP
- 函数
  - apply_lora_kernel_patches
    - 参数
    - 返回
    - 异常
    - 注意
  - get_attention_cls_from_config

monkeypatch.lora_kernels

模块，用于修补自定义 LoRA Triton 内核和 torch.autograd 函数。

用于 triton 修补的占位符 MLP

将优化的 Triton 内核补丁应用到 PEFT 模型。

用优化的 MLP 和注意力计算实现修补 PEFT 模型。优化包括用于激活函数的自定义 Triton 内核和用于 LoRA 计算的专用 autograd 函数。

The optimizations require LoRA adapters with no dropout and no bias terms. The function will skip patching if these conditions aren’t met.

通过检查模型配置获取适当的注意力类。使用动态导入支持任何遵循标准 transformers 命名约定的模型架构。

获取模型的层。处理纯文本和多模态模型。

没有优化的输出投影的原始实现。

没有优化的 QKV 投影的原始实现。

给定 axolotl 配置，此方法用优化的 LoRA 实现修补推断的注意力类前向传递。

它修改注意力类以使用优化的 QKV 和输出投影。原始实现被保留，如果需要可以恢复。

**示例：**

示例 1 (python):
```python
monkeypatch.lora_kernels.FakeMLP(gate_proj, up_proj, down_proj)
```

示例 2 (python):
```python
monkeypatch.lora_kernels.apply_lora_kernel_patches(model, cfg)
```

示例 3 (python):
```python
monkeypatch.lora_kernels.get_attention_cls_from_config(cfg)
```

示例 4 (python):
```python
monkeypatch.lora_kernels.get_layers(model)
```

---

## monkeypatch.stablelm_attn_hijack_flash

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.stablelm_attn_hijack_flash.html

**目录：**
- monkeypatch.stablelm_attn_hijack_flash
- 函数
  - repeat_kv
  - rotate_half

monkeypatch.stablelm_attn_hijack_flash

PyTorch StableLM Epoch 模型。

这相当于 torch.repeat_interleave(x, dim=1, repeats=n_rep)。隐藏状态从 (batch, num_key_value_heads, seqlen, head_dim) 变为 (batch, num_attention_heads, seqlen, head_dim)

旋转输入的隐藏维度的一半。

**示例：**

示例 1 (python):
```python
monkeypatch.stablelm_attn_hijack_flash.repeat_kv(hidden_states, n_rep)
```

示例 2 (python):
```python
monkeypatch.stablelm_attn_hijack_flash.rotate_half(x)
```

---

## core.trainers.mixins.rng_state_loader

**链接：** https://docs.axolotl.ai/docs/api/core.trainers.mixins.rng_state_loader.html

**目录：**
- core.trainers.mixins.rng_state_loader
- 类
  - RngLoaderMixin

core.trainers.mixins.rng_state_loader

从检查点恢复中的错误的临时修复/覆盖

See https://github.com/huggingface/transformers/pull/37162

TODO: Remove when upstream added PR to release

用于从检查点加载 RNG 状态的方法覆盖的 mixin

**示例：**

示例 1 (python):
```python
core.trainers.mixins.rng_state_loader.RngLoaderMixin()
```

---

## core.trainers.utils

**链接：** https://docs.axolotl.ai/docs/api/core.trainers.utils.html

**目录：**
- core.trainers.utils

Axolotl 训练器的工具

---

## core.training_args

**链接：** https://docs.axolotl.ai/docs/api/core.training_args.html

**目录：**
- core.training_args
- 类
  - AxolotlCPOConfig
  - AxolotlKTOConfig
  - AxolotlORPOConfig
  - AxolotlPRMConfig
  - AxolotlRewardConfig
  - AxolotlTrainingArguments

额外的 axolotl 特定训练参数

CPO 训练的 CPO 配置

KTO 训练的 KTO 配置

ORPO 训练的 ORPO 配置

PRM 训练的 PRM 配置

Reward 训练的 Reward 配置

Causal 训练器的训练参数

This code is duplicated due to HF TrainingArguments not setting output_dir with a default value so it can’t be used as a mixin.

**示例：**

示例 1 (python):
```python
core.training_args.AxolotlCPOConfig(simpo_gamma=None)
```

示例 2 (python):
```python
core.training_args.AxolotlKTOConfig()
```

示例 3 (python):
```python
core.training_args.AxolotlORPOConfig()
```

示例 4 (python):
```python
core.training_args.AxolotlPRMConfig()
```

---

## monkeypatch.btlm_attn_hijack_flash

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.btlm_attn_hijack_flash.html

**目录：**
- monkeypatch.btlm_attn_hijack_flash

monkeypatch.btlm_attn_hijack_flash

Cerebras BTLM 模型的 Flash attention 猴子补丁

---

## prompt_strategies.dpo.passthrough

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.dpo.passthrough.html

**目录：**
- prompt_strategies.dpo.passthrough

prompt_strategies.dpo.passthrough

DPO 提示策略直通/零处理策略

---

## kernels.swiglu

**链接：** https://docs.axolotl.ai/docs/api/kernels.swiglu.html

**目录：**
- kernels.swiglu
- 函数
  - swiglu_backward
    - 参数
    - 返回
  - swiglu_forward
    - 参数
    - 返回

模块，用于 definition of SwiGLU Triton kernels.

See “GLU Variants Improve Transformer” (https://arxiv.org/abs/2002.05202).

Credit to unsloth (https://unsloth.ai/) for inspiration for this implementation.

使用原地操作的 SwiGLU 反向传递。

SwiGLU 前向传递。计算 SwiGLU 激活：x * sigmoid(x) * up，其中 x 是门控张量。

**示例：**

示例 1 (python):
```python
kernels.swiglu.swiglu_backward(grad_output, gate, up)
```

示例 2 (python):
```python
kernels.swiglu.swiglu_forward(gate, up)
```

---

## core.trainers.grpo.trainer

**链接：** https://docs.axolotl.ai/docs/api/core.trainers.grpo.trainer.html

**目录：**
- core.trainers.grpo.trainer
- 类
  - AxolotlGRPOSequenceParallelTrainer
    - 方法
      - get_train_dataloader
  - AxolotlGRPOTrainer

core.trainers.grpo.trainer

Axolotl GRPO 训练器（带和不带序列并行处理）

扩展基类 GRPOTrainer 以处理序列并行

获取用于训练的数据加载器

扩展基类 GRPOTrainer 以提供 axolotl 辅助功能

**示例：**

示例 1 (python):
```python
core.trainers.grpo.trainer.AxolotlGRPOSequenceParallelTrainer(
    model,
    reward_funcs,
    args=None,
    train_dataset=None,
    eval_dataset=None,
    processing_class=None,
    reward_processing_classes=None,
    callbacks=None,
    optimizers=(None, None),
    peft_config=None,
    optimizer_cls_and_kwargs=None,
)
```

示例 2 (python):
```python
core.trainers.grpo.trainer.AxolotlGRPOSequenceParallelTrainer.get_train_dataloader(
)
```

示例 3 (python):
```python
core.trainers.grpo.trainer.AxolotlGRPOTrainer(*args, **kwargs)
```

---

## prompt_strategies.user_defined

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.user_defined.html

**目录：**
- prompt_strategies.user_defined
- 类
  - UserDefinedDatasetConfig
  - UserDefinedPromptTokenizationStrategy

prompt_strategies.user_defined

使用 YML 配置的用户定义提示

表示用户定义数据集类型的数据类配置

用户定义提示的分词策略

**示例：**

示例 1 (python):
```python
prompt_strategies.user_defined.UserDefinedDatasetConfig(
    system_prompt='',
    field_system='system',
    field_instruction='instruction',
    field_input='input',
    field_output='output',
    format='{instruction} {input} ',
    no_input_format='{instruction} ',
    system_format='{system}',
)
```

示例 2 (python):
```python
prompt_strategies.user_defined.UserDefinedPromptTokenizationStrategy(
    prompter,
    tokenizer,
    train_on_inputs=False,
    sequence_len=2048,
)
```

---

## utils.schemas.training

**链接：** https://docs.axolotl.ai/docs/api/utils.schemas.training.html

**目录：**
- utils.schemas.training
- 类
  - HyperparametersConfig
  - JaggedLRConfig
  - LrGroup

utils.schemas.training

Pydantic 模型，用于 training hyperparameters

Training hyperparams 配置子集

JaggedLR 配置子集, can be used w/ ReLoRA training

自定义学习率组配置

**示例：**

示例 1 (python):
```python
utils.schemas.training.HyperparametersConfig()
```

示例 2 (python):
```python
utils.schemas.training.JaggedLRConfig()
```

示例 3 (python):
```python
utils.schemas.training.LrGroup()
```

---

## utils.quantization

**链接：** https://docs.axolotl.ai/docs/api/utils.quantization.html

**目录：**
- utils.quantization
- 函数
  - convert_qat_model
  - get_quantization_config
    - 参数
    - 返回
    - 异常
  - prepare_model_for_qat
    - 参数
    - 异常

工具，用于 quantization including QAT and PTQ using torchao.

此函数将具有伪量化层的 QAT 模型转换回原始模型。

此函数用于构建训练后量化配置。

This function is used to prepare a model for QAT by swapping the model’s linear layers with fake quantized linear layers, and optionally the embedding weights with fake quantized embedding weights.

此函数用于量化模型。

**示例：**

示例 1 (python):
```python
utils.quantization.convert_qat_model(model, quantize_embedding=False)
```

示例 2 (python):
```python
utils.quantization.get_quantization_config(
    weight_dtype,
    activation_dtype=None,
    group_size=None,
)
```

示例 3 (python):
```python
utils.quantization.prepare_model_for_qat(
    model,
    weight_dtype,
    group_size=None,
    activation_dtype=None,
    quantize_embedding=False,
)
```

示例 4 (python):
```python
utils.quantization.quantize_model(
    model,
    weight_dtype,
    group_size=None,
    activation_dtype=None,
    quantize_embedding=None,
)
```

---

## logging_config

**链接：** https://docs.axolotl.ai/docs/api/logging_config.html

**目录：**
- logging_config
- 类
  - AxolotlLogger
  - AxolotlOrWarnErrorFilter
  - ColorfulFormatter
- 函数
  - configure_logging

axolotl 的公共日志模块。

对非 axolotl 日志器应用过滤的日志器。

允许任何 WARNING 或更高级别（除非被 LOG_LEVEL 覆盖）。允许 axolotl.* 的 INFO 或更高级别（除非被 AXOLOTL_LOG_LEVEL 覆盖）。丢弃所有其他记录（即默认情况下非 axolotl 的 INFO、DEBUG 等）。

根据日志类型为日志消息添加颜色的格式化器

使用默认日志配置

**示例：**

示例 1 (python):
```python
logging_config.AxolotlLogger(name, level=logging.NOTSET)
```

示例 2 (python):
```python
logging_config.AxolotlOrWarnErrorFilter(**kwargs)
```

示例 3 (python):
```python
logging_config.ColorfulFormatter()
```

示例 4 (python):
```python
logging_config.configure_logging()
```

---

## prompt_strategies.stepwise_supervised

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.stepwise_supervised.html

**目录：**
- prompt_strategies.stepwise_supervised
- 类
  - StepwiseSupervisedPromptTokenizingStrategy

prompt_strategies.stepwise_supervised

模块，用于 stepwise datasets, typically including a prompt and reasoning traces, and (optionally) per-step, or per-prompt-trace labels for reward modelling.

用于监督逐步数据集的分词策略，通常用于 COT 推理。这些数据集应包含以下列： - prompt: 提示文本 - completions：n 个补全步骤的列表 - labels: a list of n labels indicating the “correctness” of each step

**示例：**

示例 1 (python):
```python
prompt_strategies.stepwise_supervised.StepwiseSupervisedPromptTokenizingStrategy(
    tokenizer,
    sequence_len=2048,
    step_separator='\n',
    max_completion_length=None,
    train_on_last_step_only=False,
)
```

---

## utils.schemas.model

**链接：** https://docs.axolotl.ai/docs/api/utils.schemas.model.html

**目录：**
- utils.schemas.model
- 类
  - ModelInputConfig
  - ModelOutputConfig
  - SpecialTokensConfig

Pydantic 模型，用于 model input / output, etc. configuration

Model 配置子集

model save 配置子集

Special tokens 配置子集

**示例：**

示例 1 (python):
```python
utils.schemas.model.ModelInputConfig()
```

示例 2 (python):
```python
utils.schemas.model.ModelOutputConfig()
```

示例 3 (python):
```python
utils.schemas.model.SpecialTokensConfig()
```

---

## utils.schemas.enums

**链接：** https://docs.axolotl.ai/docs/api/utils.schemas.enums.html

**目录：**
- utils.schemas.enums
- 类
  - ChatTemplate
  - CustomSupportedOptimizers
  - RLType
  - RingAttnFunc

Axolotl 输入配置的枚举

Chat templates 配置子集

自定义支持的优化器

RL trainer type 配置子集

支持的 ring-flash-attn 实现的枚举类

**示例：**

示例 1 (python):
```python
utils.schemas.enums.ChatTemplate()
```

示例 2 (python):
```python
utils.schemas.enums.CustomSupportedOptimizers()
```

示例 3 (python):
```python
utils.schemas.enums.RLType()
```

示例 4 (python):
```python
utils.schemas.enums.RingAttnFunc()
```

---

## core.trainers.trl

**链接：** https://docs.axolotl.ai/docs/api/core.trainers.trl.html

**目录：**
- core.trainers.trl
- 类
  - AxolotlCPOTrainer
  - AxolotlKTOTrainer
  - AxolotlORPOTrainer
  - AxolotlPRMTrainer
  - AxolotlRewardTrainer

模块，用于 TRL RL trainers

扩展基类 CPOTrainer 以提供 axolotl 辅助功能

扩展基类 KTOTrainer 以提供 axolotl 辅助功能

扩展基类 ORPOTrainer 以提供 axolotl 辅助功能

扩展基类 trl.PRMTrainer 以提供 axolotl 辅助功能

扩展基类 RewardTrainer 以提供 axolotl 辅助功能

**示例：**

示例 1 (python):
```python
core.trainers.trl.AxolotlCPOTrainer(*args, **kwargs)
```

示例 2 (python):
```python
core.trainers.trl.AxolotlKTOTrainer(*args, **kwargs)
```

示例 3 (python):
```python
core.trainers.trl.AxolotlORPOTrainer(*args, **kwargs)
```

示例 4 (python):
```python
core.trainers.trl.AxolotlPRMTrainer(*args, **kwargs)
```

---

## utils.schedulers

**链接：** https://docs.axolotl.ai/docs/api/utils.schedulers.html

**目录：**
- utils.schedulers
- 类
  - InterpolatingLogScheduler
  - JaggedLRRestartScheduler
  - RexLR
    - 参数
- 函数
  - get_cosine_schedule_with_min_lr
    - Create a learning rate schedule which has
  - get_cosine_schedule_with_quadratic_warmup

模块，用于 custom LRScheduler class

以对数方式插值学习率的调度器

包装另一个调度器以应用每个 lora 重启的学习率预热。

反射指数 (REX) 学习率调度器。

创建一个学习率调度，在预热期间从 0 到优化器中设置的初始 lr 线性增加后，按照余弦函数的值从优化器中设置的初始 lr 降到 0。

torch.optim.lr_scheduler.LambdaLR with the appropriate schedule.

大语言模型持续预训练的实现：如何（重新）预热你的模型？ (https://arxiv.org/pdf/2308.04014.pdf) Create a schedule with a learning rate that decreases following the values of the cosine function between the initial lr set in the optimizer to min_lr_ratio until num_training_steps * constant_lr_ratio, after constant_rate returns constant value of min_rate , after a warmup period during which it increases linearly between 0 and the initial lr set in the optimizer.

torch.optim.lr_scheduler.LambdaLR with the appropriate schedule.

**示例：**

示例 1 (python):
```python
utils.schedulers.InterpolatingLogScheduler(
    optimizer,
    num_steps,
    min_lr,
    max_lr,
    last_epoch=-1,
)
```

示例 2 (python):
```python
utils.schedulers.JaggedLRRestartScheduler(
    optimizer,
    inner_schedule,
    jagged_restart_steps,
    jagged_restart_warmup_steps,
    jagged_restart_anneal_steps=1,
    min_lr_scale=0.001,
)
```

示例 3 (python):
```python
utils.schedulers.RexLR(
    optimizer,
    max_lr,
    min_lr,
    total_steps=0,
    num_warmup_steps=0,
    last_step=0,
)
```

示例 4 (python):
```python
utils.schedulers.get_cosine_schedule_with_min_lr(
    optimizer,
    num_warmup_steps,
    num_training_steps,
    min_lr_ratio=0.0,
)
```

---

## cli.merge_lora

**链接：** https://docs.axolotl.ai/docs/api/cli.merge_lora.html

**目录：**
- cli.merge_lora
- 函数
  - do_cli
    - 参数
    - 异常
  - do_merge_lora
    - 参数

命令行工具，用于 merge a trained LoRA into a base model.

Parses axolotl config, CLI args, and calls do_merge_lora. Note that various config values will be overwritten to allow the LoRA merge logic to work as expected (load_in_8bit=False, load_in4bit=False, flash_attention=False, etc.).

Calls transformers’ merge_and_unload on the model given in the axolotl config along with the LoRA adapters to combine them into a single base model.

**示例：**

示例 1 (python):
```python
cli.merge_lora.do_cli(config=Path('examples/'), **kwargs)
```

示例 2 (python):
```python
cli.merge_lora.do_merge_lora(cfg)
```

---

## prompt_strategies.alpaca_w_system

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.alpaca_w_system.html

**目录：**
- prompt_strategies.alpaca_w_system
- 类
  - InstructionWSystemPromptTokenizingStrategy
  - OpenOrcaPromptTokenizingStrategy
  - OpenOrcaSystemDataPrompter
  - SystemDataPrompter

prompt_strategies.alpaca_w_system

带有系统提示的 alpaca 指令数据集的提示策略加载器

基于指令的提示的分词策略。

OpenOrca 数据集的分词策略

使用数据集中的系统提示的 Alpaca 风格提示器，带有 OpenOrca 提示

使用数据集中的系统提示的 Alpaca 风格提示器

**示例：**

示例 1 (python):
```python
prompt_strategies.alpaca_w_system.InstructionWSystemPromptTokenizingStrategy(
    prompter,
    tokenizer,
    train_on_inputs=False,
    sequence_len=2048,
)
```

示例 2 (python):
```python
prompt_strategies.alpaca_w_system.OpenOrcaPromptTokenizingStrategy(
    prompter,
    tokenizer,
    train_on_inputs=False,
    sequence_len=2048,
)
```

示例 3 (python):
```python
prompt_strategies.alpaca_w_system.OpenOrcaSystemDataPrompter(
    prompt_style=PromptStyle.INSTRUCT.value,
)
```

示例 4 (python):
```python
prompt_strategies.alpaca_w_system.SystemDataPrompter(
    prompt_style=PromptStyle.INSTRUCT.value,
)
```

---

## loaders.patch_manager

**链接：** https://docs.axolotl.ai/docs/api/loaders.patch_manager.html

**目录：**
- loaders.patch_manager
- 类
  - PatchManager
    - 属性
    - 方法
      - apply_post_model_load_patches
      - apply_post_plugin_pre_model_load_patches
      - apply_pre_model_load_patches

loaders.patch_manager

补充 axolotl.loaders.ModelLoader 的补丁管理器类实现。

应用预和后模型加载补丁以进行各种修复和优化。

管理模型加载过程中补丁的应用。

应用需要模型实例的补丁。

根据配置应用后插件预模型加载补丁。

根据配置应用预模型加载补丁。

**示例：**

示例 1 (python):
```python
loaders.patch_manager.PatchManager(cfg, model_config, inference=False)
```

示例 2 (python):
```python
loaders.patch_manager.PatchManager.apply_post_model_load_patches(model)
```

示例 3 (python):
```python
loaders.patch_manager.PatchManager.apply_post_plugin_pre_model_load_patches()
```

示例 4 (python):
```python
loaders.patch_manager.PatchManager.apply_pre_model_load_patches()
```

---

## utils.schemas.peft

**链接：** https://docs.axolotl.ai/docs/api/utils.schemas.peft.html

**目录：**
- utils.schemas.peft
- 类
  - LoftQConfig
  - LoraConfig
  - PeftConfig
  - ReLoRAConfig

Pydantic 模型，用于 PEFT-related configuration

LoftQ 配置子集

Peft / LoRA 配置子集

peftq 配置子集

ReLoRA 配置子集

**示例：**

示例 1 (python):
```python
utils.schemas.peft.LoftQConfig()
```

示例 2 (python):
```python
utils.schemas.peft.LoraConfig()
```

示例 3 (python):
```python
utils.schemas.peft.PeftConfig()
```

示例 4 (python):
```python
utils.schemas.peft.ReLoRAConfig()
```

---

## common.const

**链接：** https://docs.axolotl.ai/docs/api/common.const.html

**目录：**
- common.const

Various shared constants

---

## prompt_strategies.kto.user_defined

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.kto.user_defined.html

**目录：**
- prompt_strategies.kto.user_defined

prompt_strategies.kto.user_defined

用户定义的 KTO 策略

---

## prompt_strategies.base

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.base.html

**目录：**
- prompt_strategies.base

prompt_strategies.base

module for base dataset transform strategies

---

## cli.delinearize_llama4

**链接：** https://docs.axolotl.ai/docs/api/cli.delinearize_llama4.html

**目录：**
- cli.delinearize_llama4
- 函数
  - do_cli
    - 参数

cli.delinearize_llama4

去线性化量化/线性化 Llama-4 模型的 CLI 工具。

将修补的 HF 格式 Llama4 模型（带有分离的投影）转换回原始 HF 格式（带有融合的投影）。

**示例：**

示例 1 (python):
```python
cli.delinearize_llama4.do_cli(model, output)
```

---

## integrations.base

**链接：** https://docs.axolotl.ai/docs/api/integrations.base.html

**目录：**
- integrations.base
- 类
  - BaseOptimizerFactory
    - 方法
      - get_decay_parameter_names
  - BasePlugin
    - 注意
    - 方法
      - add_callbacks_post_trainer
        - 参数

基类，用于 all plugins.

插件是可重用、模块化和独立的代码片段，用于扩展 Axolotl 的功能。插件可用于集成第三方模型、修改训练过程或添加新功能。

要创建新插件，你需要继承 BasePlugin 类并实现所需的方法。

基类，用于 factories to create custom optimizers

获取将应用权重衰减的所有参数名称。

此函数以两种方式过滤参数： 1. 按层类型（ALL_LAYERNORM_LAYERS 中指定的层实例） 2. By parameter name patterns (containing ‘bias’, or variation of ‘norm’)

基类，用于 all plugins. Defines the interface for plugin methods.

插件是可重用、模块化和独立的代码片段，用于扩展 Axolotl 的功能。插件可用于集成第三方模型、修改训练过程或添加新功能。

要创建新插件，你需要继承 BasePlugin 类并实现所需的方法。

插件方法包括： - register(cfg): 使用给定配置注册插件。 - load_datasets(cfg): 加载并预处理训练数据集。 - pre_model_load(cfg): 在加载模型之前执行操作。 - post_model_build(cfg, model): Performs actions after the model is loaded, but before LoRA adapters are applied. - pre_lora_load(cfg, model): 在加载 LoRA 权重之前执行操作。 - post_lora_load(cfg, model): 在加载 LoRA 权重之后执行操作。 - post_model_load(cfg, model): Performs actions after the model is loaded, inclusive of any adapters. - post_trainer_create(cfg, trainer): 在创建训练器之后执行操作。 - create_optimizer(cfg, trainer): 创建并返回用于训练的优化器。 - create_lr_scheduler(cfg, trainer, optimizer, num_training_steps): 创建并返回学习率调度器。 - add_callbacks_pre_trainer(cfg, model): 在训练之前向训练器添加回调。 - add_callbacks_post_trainer(cfg, trainer): Adds callbacks to the trainer after training.

在创建训练器之后向训练器添加回调。这对于需要访问模型或训练器的回调很有用。

在创建训练器之前设置回调。

创建并返回学习率调度器。

创建并返回用于训练的优化器。

返回整理器的自定义类。

Returns a pydantic model for the plugin’s input arguments.

返回训练器的自定义类。

返回要在 TrainingArgs 上设置的自定义训练参数。

Returns a dataclass model for the plugin’s training arguments.

加载并预处理训练数据集。

在加载 LoRA 权重之后执行操作。

在构建/加载模型之后、应用任何适配器之前执行操作。

在加载模型之后执行操作。

训练完成后执行操作。

训练完成且模型卸载后执行操作。

在创建训练器之后执行操作。

在加载 LoRA 权重之前执行操作。

在加载模型之前执行操作。

Registers the plugin with the given configuration as an unparsed dict.

PluginManager 类负责加载和管理插件。它应该是单例的，以便可以从代码库的任何地方访问它。

Key methods include: - get_instance(): 获取 PluginManager 单例实例的静态方法。 - register(plugin_name: str): 按名称注册新插件。 - pre_model_load(cfg): 调用所有已注册插件的 pre_model_load 方法。

调用所有已注册插件的 add_callbacks_post_trainer 方法。

调用所有已注册插件的 add_callbacks_pre_trainer 方法。

调用所有已注册插件的 create_lr_scheduler 方法并返回第一个非 None 的调度器。

调用所有已注册插件的 create_optimizer 方法并返回第一个非 None 的优化器。

调用所有已注册插件的 get_collator_cls_and_kwargs 方法并返回第一个非 None 的整理器类。

Parameters: cfg (dict): The configuration for the plugins. is_eval (bool): Whether this is an eval split.

Returns: object: The collator class, or None if none was found.

Returns a list of Pydantic classes for all registered plugins’ input arguments.’

Returns the singleton instance of PluginManager. If the instance doesn’t exist, it creates a new one.

调用所有已注册插件的 get_trainer_cls 方法并返回第一个非 None 的训练器类。

调用所有已注册插件的 get_training_args 方法并返回组合的训练参数。

Parameters: cfg (dict): The configuration for the plugins.

Returns: object: The training arguments

Returns a list of dataclasses for all registered plugins’ training args mixins’

Returns: list[str]: A list of dataclsses

调用每个已注册插件的 load_datasets 方法。

调用所有已注册插件的 post_lora_load 方法。

在构建/加载模型之后、应用任何适配器之前，调用所有已注册插件的 post_model_build 方法。

在加载模型（包括任何适配器）之后，调用所有已注册插件的 post_model_load 方法。

调用所有已注册插件的 post_train 方法。

调用所有已注册插件的 post_train_unload 方法。

调用所有已注册插件的 post_trainer_create 方法。

调用所有已注册插件的 pre_lora_load 方法。

调用所有已注册插件的 pre_model_load 方法。

按名称注册新插件。

根据给定的插件名称加载插件。

The plugin name should be in the format “module_name.class_name”. This function splits the plugin name into module and class, imports the module, retrieves the class from the module, and creates an instance of the class.

**示例：**

示例 1 (python):
```python
integrations.base.BaseOptimizerFactory()
```

示例 2 (python):
```python
integrations.base.BaseOptimizerFactory.get_decay_parameter_names(model)
```

示例 3 (python):
```python
integrations.base.BasePlugin()
```

示例 4 (python):
```python
integrations.base.BasePlugin.add_callbacks_post_trainer(cfg, trainer)
```

---

## prompt_strategies.chat_template

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.chat_template.html

**目录：**
- prompt_strategies.chat_template
- 类
  - ChatTemplatePrompter
    - 方法
      - build_prompt
        - 参数
  - ChatTemplateStrategy
    - 方法
      - find_first_eot_token
      - find_turn

prompt_strategies.chat_template

HF 聊天模板提示策略

HF 聊天模板的提示器

从对话构建提示。

基于指令的提示的分词策略。

从 start_idx 开始在 input_ids 中查找第一个 EOT 令牌。

定位对话中指定轮次的起始和结束索引。

可以处理单个提示或一批提示的公共方法。

聊天模板的 Mistral 提示器。

聊天模板的 Mistral 策略。

从 start_idx 开始在 input_ids 中查找第一个 EOT 令牌。

根据配置加载聊天模板策略。

**示例：**

示例 1 (python):
```python
prompt_strategies.chat_template.ChatTemplatePrompter(
    tokenizer,
    chat_template,
    processor=None,
    max_length=2048,
    message_property_mappings=None,
    message_field_training=None,
    message_field_training_detail=None,
    field_messages='messages',
    field_system='system',
    field_tools='tools',
    field_thinking='reasoning_content',
    roles=None,
    template_thinking_key='reasoning_content',
    chat_template_kwargs=None,
    drop_system_message=False,
)
```

示例 2 (python):
```python
prompt_strategies.chat_template.ChatTemplatePrompter.build_prompt(
    conversation,
    add_generation_prompt=False,
    images=None,
    tools=None,
)
```

示例 3 (python):
```python
prompt_strategies.chat_template.ChatTemplateStrategy(
    prompter,
    tokenizer,
    train_on_inputs,
    sequence_len,
    roles_to_train=None,
    train_on_eos=None,
    train_on_eot=None,
    eot_tokens=None,
    split_thinking=False,
)
```

示例 4 (python):
```python
prompt_strategies.chat_template.ChatTemplateStrategy.find_first_eot_token(
    input_ids,
    start_idx,
)
```

---

## kernels.quantize

**链接：** https://docs.axolotl.ai/docs/api/kernels.quantize.html

**目录：**
- kernels.quantize
- 函数
  - dequantize
    - 参数
    - 返回
    - 异常
    - 注意

bitsandbytes 集成的反量化工具。

使用 bitsandbytes CUDA 内核的快速 NF4 反量化。

Performs efficient dequantization of weights from NF4 format using bitsandbytes’ optimized CUDA implementations. Supports both legacy list and new QuantState formats.

在较新的 bitsandbytes 版本（>0.43.3）中可用时，使用 CUDA 流以获得更好的性能。

**示例：**

示例 1 (python):
```python
kernels.quantize.dequantize(W, quant_state=None, out=None)
```

---

## integrations.spectrum.args

**链接：** https://docs.axolotl.ai/docs/api/integrations.spectrum.args.html

**目录：**
- integrations.spectrum.args
- 类
  - SpectrumArgs

integrations.spectrum.args

模块，用于 handling Spectrum input arguments.

的输入参数 Spectrum.

**示例：**

示例 1 (python):
```python
integrations.spectrum.args.SpectrumArgs()
```

---

## prompt_strategies.alpaca_chat

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.alpaca_chat.html

**目录：**
- prompt_strategies.alpaca_chat
- 类
  - AlpacaChatPrompter
  - AlpacaConcisePrompter
  - AlpacaQAPromptTokenizingStrategy
  - CamelAIPromptTokenizingStrategy
  - NoSystemPrompter

prompt_strategies.alpaca_chat

模块，用于 Alpaca prompt strategy classes

扩展系统提示以用于聊天指令回答的 Alpaca 聊天提示器

扩展系统提示以请求简洁聊天指令回答的 Alpaca 提示器

AlpacaQA 的分词策略

CamelAI 数据集的分词策略

没有系统提示的空提示器

**示例：**

示例 1 (python):
```python
prompt_strategies.alpaca_chat.AlpacaChatPrompter()
```

示例 2 (python):
```python
prompt_strategies.alpaca_chat.AlpacaConcisePrompter(
    prompt_style=PromptStyle.INSTRUCT.value,
)
```

示例 3 (python):
```python
prompt_strategies.alpaca_chat.AlpacaQAPromptTokenizingStrategy(
    prompter,
    tokenizer,
    train_on_inputs=False,
    sequence_len=2048,
)
```

示例 4 (python):
```python
prompt_strategies.alpaca_chat.CamelAIPromptTokenizingStrategy(
    prompter,
    tokenizer,
    train_on_inputs=False,
    sequence_len=2048,
)
```

---

## utils.collators.mamba

**链接：** https://docs.axolotl.ai/docs/api/utils.collators.mamba.html

**目录：**
- utils.collators.mamba
- 类
  - MambaDataCollator

utils.collators.mamba

状态空间模型 (Mamba) 的整理器

**示例：**

示例 1 (python):
```python
utils.collators.mamba.MambaDataCollator(tokenizer)
```

---

## prompt_strategies.messages.chat

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.messages.chat.html

**目录：**
- prompt_strategies.messages.chat
- 类
  - ChatMessageDatasetWrappingStrategy

prompt_strategies.messages.chat

用于新内部消息表示的聊天数据集包装策略

用于新内部消息表示的聊天数据集包装策略

**示例：**

示例 1 (python):
```python
prompt_strategies.messages.chat.ChatMessageDatasetWrappingStrategy(
    processor,
    message_transform=None,
    formatter=None,
    **kwargs,
)
```

---

## train

**链接：** https://docs.axolotl.ai/docs/api/train.html

**目录：**
- train
- 函数
  - create_model_card
    - 参数
  - execute_training
    - 参数
  - handle_untrained_tokens_fix
    - 参数
  - save_initial_configs
    - 参数

在数据集上准备和训练模型。也可以从模型推理或合并 lora

如果需要，为训练的模型创建模型卡。

使用适当的 SDP 内核配置执行训练过程。

如果配置，应用未训练令牌的修复。

在训练前保存初始配置。

根据配置和训练设置保存训练的模型。

根据配置加载分词器、处理器（用于多模态模型）和模型。

加载模型、分词器、训练器等。封装完整训练器设置的辅助函数。

设置 Axolotl 徽章，如果可用，将 Axolotl 配置添加到模型卡。

如果需要，为 RL 训练设置参考模型。

设置信号处理程序以进行优雅终止。

在给定数据集上训练模型。

**示例：**

示例 1 (python):
```python
train.create_model_card(cfg, trainer)
```

示例 2 (python):
```python
train.execute_training(cfg, trainer, resume_from_checkpoint)
```

示例 3 (python):
```python
train.handle_untrained_tokens_fix(
    cfg,
    model,
    tokenizer,
    train_dataset,
    safe_serialization,
)
```

示例 4 (python):
```python
train.save_initial_configs(cfg, tokenizer, model, peft_config, processor)
```

---

## cli.utils.load

**链接：** https://docs.axolotl.ai/docs/api/cli.utils.load.html

**目录：**
- cli.utils.load
- 函数
  - load_model_and_tokenizer
    - 参数
    - 返回

工具，用于 model, tokenizer, etc. loading.

用于加载给定 axolotl 配置中指定的模型、分词器和处理器的辅助函数。

**示例：**

示例 1 (python):
```python
cli.utils.load.load_model_and_tokenizer(cfg, inference=False)
```

---

## loaders.model

**链接：** https://docs.axolotl.ai/docs/api/loaders.model.html

**目录：**
- loaders.model
- 类
  - ModelLoader
    - The loading process includes
    - 属性
    - 方法
      - load
        - 返回

用于加载、配置和修补各种模型的模型加载器类实现。

管理模型加载期间的模型配置、初始化和补丁应用。

此类协调从配置到最终准备加载模型的整个过程。它处理设备映射、量化、注意力机制、适配器集成和各种优化。

使用所有配置和补丁加载和准备模型。

**示例：**

示例 1 (python):
```python
loaders.model.ModelLoader(
    cfg,
    tokenizer,
    *,
    inference=False,
    reference_model=False,
    **kwargs,
)
```

示例 2 (python):
```python
loaders.model.ModelLoader.load()
```

---

## utils.distributed

**链接：** https://docs.axolotl.ai/docs/api/utils.distributed.html

**目录：**
- utils.distributed
- 函数
  - barrier
  - cleanup_distributed
  - compute_and_broadcast
  - gather_from_all_ranks
  - gather_scalar_from_all_ranks
  - is_distributed
  - is_main_process
    - 返回

工具，用于 distributed functionality.

作为屏障等待所有进程。这确保所有进程在继续之前都到达屏障。

如果 torch 分布式已初始化，则销毁进程组。在训练早期终止或训练成功完成时调用。

Compute a value using the function ‘fn’ only on the specified rank (default is 0). The value is then broadcasted to all other ranks.

Args: - fn (callable): A function that computes the value. This should not have any side effects. - rank (int, optional): The rank that computes the value. Default is 0.

Returns: - The computed value (int or float).

Run a callable ‘fn’ on all ranks and gather the results on the specified rank.

Args: - fn (callable): A function that computes the value. This should not have any side effects. - rank (int, optional): The rank that gathers the values. Default is 0. - world_size (int, optional): Total number of processes in the current distributed setup.

Returns: - A list of computed values from all ranks if on the gathering rank, otherwise None.

Run a callable ‘fn’ on all ranks and gather the results on the specified rank.

Args: - fn (callable): A function that computes the value. This should not have any side effects. - rank (int, optional): The rank that gathers the values. Default is 0. - world_size (int, optional): Total number of processes in the current distributed setup.

Returns: - A list of computed values from all ranks if on the gathering rank, otherwise None.

检查分布式训练是否已初始化。

检查当前进程是否是主进程。如果不在分布式模式下，始终返回 True。

当分布式状态未初始化时，我们使用更简单的逻辑：我们只在第 0 个本地 rank 上记录。

Run a callable ‘fn1’ on all ranks, gather the results, reduce them using ‘fn2’, and then broadcast the reduced result to all ranks.

Args: - fn1 (callable): A function that computes the value on each rank. - fn2 (callable): A reduction function that takes a list of values and returns a single value. - world_size (int, optional): Total number of processes in the current distributed setup.

Returns: - The reduced and broadcasted value.

运行包装的上下文，以便 rank 0 在其他 rank 之前首先运行

**示例：**

示例 1 (python):
```python
utils.distributed.barrier()
```

示例 2 (python):
```python
utils.distributed.cleanup_distributed()
```

示例 3 (python):
```python
utils.distributed.compute_and_broadcast(fn)
```

示例 4 (python):
```python
utils.distributed.gather_from_all_ranks(fn, world_size=1)
```

---

## cli.config

**链接：** https://docs.axolotl.ai/docs/api/cli.config.html

**目录：**
- cli.config
- 函数
  - check_remote_config
    - 参数
    - 返回
    - 异常
  - choose_config
    - 参数
    - 返回
    - 异常

配置加载和处理。

首先，确定传递的配置是否是有效的 HTTPS URL。然后，尝试查询并解析其内容，首先是 JSON，然后是 YAML（YAML 是首选）。最后，将解析的内容写入本地文件并返回其路径。

辅助方法，用于 choosing a axolotl config YAML file (considering only files ending with .yml or .yaml). If more than one config file exists in the passed path, the user is prompted to choose one.

加载存储在 config 中的 axolotl 配置，验证它，并执行各种设置。

为给定配置注册插件。

**示例：**

示例 1 (python):
```python
cli.config.check_remote_config(config)
```

示例 2 (python):
```python
cli.config.choose_config(path)
```

示例 3 (python):
```python
cli.config.load_cfg(config=Path('examples/'), **kwargs)
```

示例 4 (python):
```python
cli.config.prepare_plugins(cfg)
```

---

## cli.checks

**链接：** https://docs.axolotl.ai/docs/api/cli.checks.html

**目录：**
- cli.checks
- 函数
  - check_accelerate_default_config
  - check_user_token
    - 返回
    - 异常

Axolotl CLI 的各种检查。

如果未找到 accelerate 配置文件，则在警告级别记录。

检查 HF 用户信息。如果 HF_HUB_OFFLINE=1 则跳过检查。

**示例：**

示例 1 (python):
```python
cli.checks.check_accelerate_default_config()
```

示例 2 (python):
```python
cli.checks.check_user_token()
```

---

## prompt_strategies.llama2_chat

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.llama2_chat.html

**目录：**
- prompt_strategies.llama2_chat
- 类
  - LLama2ChatTokenizingStrategy
  - Llama2ChatConversation
    - 方法
      - append_message
      - get_prompt
  - Llama2ChatPrompter

prompt_strategies.llama2_chat

提示策略，用于 finetuning Llama2 chat models see also https://github.com/facebookresearch/llama/blob/6c7fe276574e78057f917549435a2554000a876d/llama/generation.py#L213 for ma reference implementation.

This implementation is based on the Vicuna PR and the fastchat repo, see also: https://github.com/lm-sys/FastChat/blob/cdd7730686cb1bf9ae2b768ee171bdf7d1ff04f3/fastchat/conversation.py#L847

使用数据集类型： “llama2_chat” in conig.yml to use this prompt style.

例如在 config.yml 中：

数据集本身应该如下所示：

in a jsonl file. The first message should be from the human, the second from gpt. For a custom system message, the first “from” can be “system” (followed by alternating “human” and “gpt” turns).

Important: Don’t use “special_tokens:” in your config.yml if you are not sure what you are doing!

Llama2 提示的分词策略。改编自 https://github.com/lm-sys/FastChat/blob/main/fastchat/train/train.py

管理提示模板并保留所有对话历史的类。复制自 https://github.com/lm-sys/FastChat/blob/main/fastchat/conversation.py

追加新消息。

获取用于生成的提示。

为 Llama2 模型生成提示的提示器。

**示例：**

示例 1 (unknown):
```unknown
datasets:
  - path: llama_finetune_train.jsonl
    type: llama2_chat
```

示例 2 (unknown):
```unknown
{'conversations':[{"from": "human", "value": "Who are you?"}, {"from": "gpt", "value": "I am Vicuna"},...]}
```

示例 3 (python):
```python
prompt_strategies.llama2_chat.LLama2ChatTokenizingStrategy(*args, **kwargs)
```

示例 4 (python):
```python
prompt_strategies.llama2_chat.Llama2ChatConversation(
    name='llama2',
    system="[INST] <<SYS>>\nYou are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\nIf a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.\n<</SYS>>\n\n",
    roles=('[INST]', '[/INST]'),
    messages=list(),
    offset=0,
)
```

---

## cli.utils

**链接：** https://docs.axolotl.ai/docs/api/cli.utils.html

**目录：**
- cli.utils

axolotl.cli.utils 模块的初始化。

---

## cli.utils.args

**链接：** https://docs.axolotl.ai/docs/api/cli.utils.args.html

**目录：**
- cli.utils.args
- 函数
  - add_options_from_config
    - 参数
    - 返回
  - add_options_from_dataclass
    - 参数
    - 返回
  - filter_none_kwargs
    - 参数

工具，用于 axolotl CLI args.

从 Pydantic 模型的字段创建 Click 选项。

从数据类的字段创建 Click 选项。

包装函数以删除值为 None 的 kwargs。

**示例：**

示例 1 (python):
```python
cli.utils.args.add_options_from_config(config_class)
```

示例 2 (python):
```python
cli.utils.args.add_options_from_dataclass(config_class)
```

示例 3 (python):
```python
cli.utils.args.filter_none_kwargs(func)
```

---

## integrations.grokfast.optimizer

**链接：** https://docs.axolotl.ai/docs/api/integrations.grokfast.optimizer.html

**目录：**
- integrations.grokfast.optimizer

integrations.grokfast.optimizer

---

## core.builders.causal

**链接：** https://docs.axolotl.ai/docs/api/core.builders.causal.html

**目录：**
- core.builders.causal
- 类
  - HFCausalTrainerBuilder

构建器，用于 causal trainers

使用 TRL 为 causal 模型和奖励建模构建 HuggingFace 训练参数/训练器。

**示例：**

示例 1 (python):
```python
core.builders.causal.HFCausalTrainerBuilder(
    cfg,
    model,
    tokenizer,
    processor=None,
)
```

---

## prompt_strategies.dpo.user_defined

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.dpo.user_defined.html

**目录：**
- prompt_strategies.dpo.user_defined

prompt_strategies.dpo.user_defined

用户定义的 DPO 策略

---

## cli.evaluate

**链接：** https://docs.axolotl.ai/docs/api/cli.evaluate.html

**目录：**
- cli.evaluate
- 函数
  - do_cli
    - 参数
  - do_evaluate
    - 参数

命令行工具，用于 run evaluation on a model.

Parses axolotl config, CLI args, and calls do_evaluate.

Evaluates a transformers model by first loading the dataset(s) specified in the axolotl config, and then calling axolotl.evaluate.evaluate, which computes evaluation metrics on the given dataset(s) and writes them to disk.

**示例：**

示例 1 (python):
```python
cli.evaluate.do_cli(config=Path('examples/'), **kwargs)
```

示例 2 (python):
```python
cli.evaluate.do_evaluate(cfg, cli_args)
```

---

## utils.schemas.utils

**链接：** https://docs.axolotl.ai/docs/api/utils.schemas.utils.html

**目录：**
- utils.schemas.utils
- 函数
  - handle_legacy_message_fields_logic
    - 参数
    - 返回
    - 异常

工具，用于 Axolotl Pydantic models

处理旧版消息字段映射和新属性映射系统之间的向后兼容性。

Previously, the config only supported mapping ‘role’ and ‘content’ fields via dedicated config options: - message_field_role: 映射到 role 字段 - message_field_content: 映射到 content 字段

新系统使用 message_property_mappings 支持任意字段映射： message_property_mappings: role: 源角色字段 content: 源内容字段 additional_field: 源字段

**示例：**

示例 1 (python):
```python
utils.schemas.utils.handle_legacy_message_fields_logic(data)
```

---

## prompt_strategies.alpaca_instruct

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.alpaca_instruct.html

**目录：**
- prompt_strategies.alpaca_instruct

prompt_strategies.alpaca_instruct

加载 AlpacaInstructPromptTokenizingStrategy 类的模块

---

## utils.callbacks.lisa

**链接：** https://docs.axolotl.ai/docs/api/utils.callbacks.lisa.html

**目录：**
- utils.callbacks.lisa

改编自 https://github.com/OptimalScale/LMFlow/pull/701 for HF transformers & Axolotl Arxiv: https://arxiv.org/abs/2403.17919 License: Apache 2.0

---

## models.mamba.modeling_mamba

**链接：** https://docs.axolotl.ai/docs/api/models.mamba.modeling_mamba.html

**目录：**
- models.mamba.modeling_mamba

models.mamba.modeling_mamba

---

## prompt_strategies.metharme

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.metharme.html

**目录：**
- prompt_strategies.metharme
- 类
  - MetharmePromptTokenizingStrategy
  - MetharmePrompter

prompt_strategies.metharme

包含 the MetharmenPromptTokenizingStrategy and MetharmePrompter class 的模块

Tokenizing strategy for the Metharme models

Prompter for the Metharme models.

**示例：**

示例 1 (python):
```python
prompt_strategies.metharme.MetharmePromptTokenizingStrategy(
    prompter,
    tokenizer,
    train_on_inputs=False,
    sequence_len=2048,
)
```

示例 2 (python):
```python
prompt_strategies.metharme.MetharmePrompter(*args, **kwargs)
```

---

## core.trainers.mamba

**链接：** https://docs.axolotl.ai/docs/api/core.trainers.mamba.html

**目录：**
- core.trainers.mamba
- 类
  - AxolotlMambaTrainer

模块，用于 mamba trainer

处理损失计算的 Mamba 特定训练器

**示例：**

示例 1 (python):
```python
core.trainers.mamba.AxolotlMambaTrainer(
    *_args,
    bench_data_collator=None,
    eval_data_collator=None,
    dataset_tags=None,
    **kwargs,
)
```

---

## utils.ctx_managers.sequence_parallel

**链接：** https://docs.axolotl.ai/docs/api/utils.ctx_managers.sequence_parallel.html

**目录：**
- utils.ctx_managers.sequence_parallel
- 类
  - AllGatherWithGrad
    - 方法
      - backward
        - 参数
        - 返回
      - forward
        - 参数
        - 返回

utils.ctx_managers.sequence_parallel

模块，用于 Axolotl trainer sequence parallelism manager and utilities

用于 all-gather 以保留梯度的自定义 autograd 函数。

all-gather 操作的反向传递。

Extracts the gradient slice corresponding to this rank’s original input from the full gradient tensor.

带有序列维度的数据的 all-gather 前向传递。

序列并行操作的上下文管理器。

此类提供一个上下文，它将使用前向钩子在模型前向传递期间自动应用序列并行，并使用后向钩子从序列并行组中收集输出。

将序列并行切片应用于批次。

对整数 logits_to_keep 实现了特殊处理，它指示在生成期间只保留序列中的最后 N 个令牌。

**示例：**

示例 1 (python):
```python
utils.ctx_managers.sequence_parallel.AllGatherWithGrad()
```

示例 2 (python):
```python
utils.ctx_managers.sequence_parallel.AllGatherWithGrad.backward(
    ctx,
    grad_output,
)
```

示例 3 (python):
```python
utils.ctx_managers.sequence_parallel.AllGatherWithGrad.forward(
    ctx,
    input_tensor,
    group,
)
```

示例 4 (python):
```python
utils.ctx_managers.sequence_parallel.SequenceParallelContextManager(
    models,
    context_parallel_size,
    gradient_accumulation_steps,
    ring_attn_func,
    heads_k_stride,
    gather_outputs,
    device_mesh=None,
)
```

---

## utils.callbacks.qat

**链接：** https://docs.axolotl.ai/docs/api/utils.callbacks.qat.html

**目录：**
- utils.callbacks.qat
- 类
  - QATCallback
- 函数
  - toggle_fake_quant
    - 参数

HF Causal 训练器的 QAT 回调

回调，用于 toggle fake quantization for the model.

为模型中的任何伪量化线性或嵌入层切换伪量化。

**示例：**

示例 1 (python):
```python
utils.callbacks.qat.QATCallback(cfg)
```

示例 2 (python):
```python
utils.callbacks.qat.toggle_fake_quant(mod, enable)
```

---

## prompt_strategies.dpo.zephyr

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.dpo.zephyr.html

**目录：**
- prompt_strategies.dpo.zephyr

prompt_strategies.dpo.zephyr

Zephyr 的 DPO 策略

---

## kernels.utils

**链接：** https://docs.axolotl.ai/docs/api/kernels.utils.html

**目录：**
- kernels.utils

工具，用于 axolotl.kernels submodules.

---

## monkeypatch.multipack

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.multipack.html

**目录：**
- monkeypatch.multipack

monkeypatch.multipack

样本打包 v2 的 multipack 补丁

---

## cli.main

**链接：** https://docs.axolotl.ai/docs/api/cli.main.html

**目录：**
- cli.main
- 函数
  - cli
  - evaluate
    - 参数
  - fetch
    - 参数
  - inference
    - 参数
  - merge_lora

各种 axolotl 命令的 Click CLI 定义。

Axolotl CLI - 训练和微调大语言模型

获取示例配置或其他资源。

可用目录： - examples: 示例配置文件 - deepspeed_configs: DeepSpeed 配置文件

使用训练的模型运行推理。

将训练的 LoRA 适配器合并到基础模型中。

合并分片 FSDP 模型权重。

在训练前预处理数据集。

训练或微调模型。

**示例：**

示例 1 (python):
```python
cli.main.cli()
```

示例 2 (python):
```python
cli.main.evaluate(ctx, config, launcher, **kwargs)
```

示例 3 (python):
```python
cli.main.fetch(directory, dest)
```

示例 4 (python):
```python
cli.main.inference(ctx, config, launcher, gradio, **kwargs)
```

---

## core.trainers.mixins.optimizer

**链接：** https://docs.axolotl.ai/docs/api/core.trainers.mixins.optimizer.html

**目录：**
- core.trainers.mixins.optimizer
- 类
  - OptimizerInitMixin
  - OptimizerMixin

core.trainers.mixins.optimizer

模块，用于 Axolotl trainer optimizer mixin

处理不接受 optimizer_cls_and_kwargs 作为构造函数中 kwarg 的训练器（主要是 TRL）的公共优化器初始化逻辑的 Mixin。

用于共享处理构建自定义优化器的 Mixin 类

**示例：**

示例 1 (python):
```python
core.trainers.mixins.optimizer.OptimizerInitMixin(*args, **kwargs)
```

示例 2 (python):
```python
core.trainers.mixins.optimizer.OptimizerMixin()
```

---

## integrations.kd.trainer

**链接：** https://docs.axolotl.ai/docs/api/integrations.kd.trainer.html

**目录：**
- integrations.kd.trainer
- 类
  - AxolotlKDTrainer
    - 方法
      - compute_loss

integrations.kd.trainer

自定义训练器子类，用于 Knowledge Distillation (KD)

训练器如何计算损失。默认情况下，所有模型在第一个元素中返回损失。

子类化并覆盖以实现自定义行为。

**示例：**

示例 1 (python):
```python
integrations.kd.trainer.AxolotlKDTrainer(*args, **kwargs)
```

示例 2 (python):
```python
integrations.kd.trainer.AxolotlKDTrainer.compute_loss(
    model,
    inputs,
    return_outputs=False,
    num_items_in_batch=None,
)
```

---

## integrations.lm_eval.args

**链接：** https://docs.axolotl.ai/docs/api/integrations.lm_eval.args.html

**目录：**
- integrations.lm_eval.args
- 类
  - LMEvalArgs

integrations.lm_eval.args

模块，用于 handling lm eval harness input arguments.

的输入参数 lm eval harness

**示例：**

示例 1 (python):
```python
integrations.lm_eval.args.LMEvalArgs()
```

---

## integrations.cut_cross_entropy.args

**链接：** https://docs.axolotl.ai/docs/api/integrations.cut_cross_entropy.args.html

**目录：**
- integrations.cut_cross_entropy.args
- 类
  - CutCrossEntropyArgs

integrations.cut_cross_entropy.args

模块，用于 handling Cut Cross Entropy input arguments.

的输入参数 Cut Cross Entropy.

**示例：**

示例 1 (python):
```python
integrations.cut_cross_entropy.args.CutCrossEntropyArgs()
```

---

## monkeypatch.mistral_attn_hijack_flash

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.mistral_attn_hijack_flash.html

**目录：**
- monkeypatch.mistral_attn_hijack_flash

monkeypatch.mistral_attn_hijack_flash

Mistral 模型的 Flash attention 猴子补丁

---

## loaders.constants

**链接：** https://docs.axolotl.ai/docs/api/loaders.constants.html

**目录：**
- loaders.constants

axolotl.loaders 模块的共享常量

---

## utils.bench

**链接：** https://docs.axolotl.ai/docs/api/utils.bench.html

**目录：**
- utils.bench
- 函数
  - check_cuda_device

基准测试和测量工具

wraps a function and returns the default value instead of running the wrapped function if cuda isn’t available or the device is auto :param default_value: :return:

**示例：**

示例 1 (python):
```python
utils.bench.check_cuda_device(default_value)
```

---

## utils.trainer

**链接：** https://docs.axolotl.ai/docs/api/utils.trainer.html

**目录：**
- utils.trainer
- 函数
  - add_pose_position_ids
  - add_position_ids
  - drop_long_seq
  - setup_trainer
    - 参数
    - 返回

包含 the Trainer class and related functions 的模块

use the PoSE technique to extend the context length by randomly skipping positions in the context. We only want to skip right before tokens in the split_on_token_ids list. We should attempt to randomly distribute the skips, but we don’t need the final position_ids to be the full context_len. There may be multiple turns in the context, so we want to make sure we take into account the maximum possible number of skips remaining in each sample.

处理单示例和批处理数据。 - single example: sample[‘input_ids’] is a list[int] - batched data: sample[‘input_ids’] is a list[list[int]]

丢弃序列长度太长（> sequence_len）或太短（< min_sequence_len）的样本。

适用于单示例（list[int]）或批处理（list[list[int]]）。

辅助方法，用于 instantiating and building a (causal or RLHF) trainer.

**示例：**

示例 1 (python):
```python
utils.trainer.add_pose_position_ids(
    sample,
    max_context_len=32768,
    split_on_token_ids=None,
    chunks=2,
)
```

示例 2 (python):
```python
utils.trainer.add_position_ids(sample)
```

示例 3 (python):
```python
utils.trainer.drop_long_seq(sample, sequence_len=2048, min_sequence_len=2)
```

示例 4 (python):
```python
utils.trainer.setup_trainer(
    cfg,
    train_dataset,
    eval_dataset,
    model,
    tokenizer,
    processor,
    total_num_steps,
    model_ref=None,
    peft_config=None,
)
```

---

## utils.schemas.config

**链接：** https://docs.axolotl.ai/docs/api/utils.schemas.config.html

**目录：**
- utils.schemas.config
- 类
  - AxolotlConfigWCapabilities
  - AxolotlInputConfig

Module with Pydantic 模型，用于 configuration.

用配置的选项验证 GPU 能力的包装器

所有配置选项的包装器。

**示例：**

示例 1 (python):
```python
utils.schemas.config.AxolotlConfigWCapabilities()
```

示例 2 (python):
```python
utils.schemas.config.AxolotlInputConfig()
```

---

## cli.args

**链接：** https://docs.axolotl.ai/docs/api/cli.args.html

**目录：**
- cli.args
- 类
  - EvaluateCliArgs
  - InferenceCliArgs
  - PreprocessCliArgs
  - QuantizeCliArgs
  - TrainerCliArgs
  - VllmServeCliArgs

模块，用于 axolotl CLI command arguments.

axolotl evaluate 命令的 CLI 参数的数据类。

axolotl inference 命令的 CLI 参数的数据类。

axolotl preprocess 命令的 CLI 参数的数据类。

axolotl quantize 命令的 CLI 参数的数据类。

axolotl train 命令的 CLI 参数的数据类。

axolotl vllm-serve 命令的 CLI 参数的数据类。

**示例：**

示例 1 (python):
```python
cli.args.EvaluateCliArgs(
    debug=False,
    debug_text_only=False,
    debug_num_examples=0,
)
```

示例 2 (python):
```python
cli.args.InferenceCliArgs(prompter=None)
```

示例 3 (python):
```python
cli.args.PreprocessCliArgs(
    debug=False,
    debug_text_only=False,
    debug_num_examples=1,
    prompter=None,
    download=True,
    iterable=False,
)
```

示例 4 (python):
```python
cli.args.QuantizeCliArgs(
    base_model=None,
    weight_dtype=None,
    activation_dtype=None,
    quantize_embedding=None,
    group_size=None,
    output_dir=None,
    hub_model_id=None,
)
```

---

## common.architectures

**链接：** https://docs.axolotl.ai/docs/api/common.architectures.html

**目录：**
- common.architectures

特定于通用架构的常量

---

## cli.merge_sharded_fsdp_weights

**链接：** https://docs.axolotl.ai/docs/api/cli.merge_sharded_fsdp_weights.html

**目录：**
- cli.merge_sharded_fsdp_weights
- 类
  - BFloat16CastPlanner
- 函数
  - do_cli
    - 参数
  - merge_fsdp_weights
    - 参数
    - 异常

cli.merge_sharded_fsdp_weights

命令行工具，用于 merge sharded FSDP model checkpoints into a single combined checkpoint.

在加载期间动态将张量转换为 bfloat16 的自定义规划器。

Parses axolotl config, CLI args, and calls merge_fsdp_weights.

将分片 FSDP 模型检查点的权重合并为单个组合检查点。如果模型使用了 SHARDED_STATE_DICT，则应使用此方法。权重将保存到 {output_path}/model.safetensors（如果 safe_serialization）否则保存到 pytorch_model.bin。

注意：这是一个 CPU 密集型进程。

**示例：**

示例 1 (python):
```python
cli.merge_sharded_fsdp_weights.BFloat16CastPlanner()
```

示例 2 (python):
```python
cli.merge_sharded_fsdp_weights.do_cli(config=Path('examples/'), **kwargs)
```

示例 3 (python):
```python
cli.merge_sharded_fsdp_weights.merge_fsdp_weights(
    checkpoint_dir,
    output_path,
    safe_serialization=False,
    remove_checkpoint_dir=False,
)
```

---

## utils.data.streaming

**链接：** https://docs.axolotl.ai/docs/api/utils.data.streaming.html

**目录：**
- utils.data.streaming

流式数据集专用数据处理。

---

## core.chat.format.chatml

**链接：** https://docs.axolotl.ai/docs/api/core.chat.format.chatml.html

**目录：**
- core.chat.format.chatml

core.chat.format.chatml

用于 MessageContents 的 ChatML 转换函数

---

## prompt_strategies.kto.chatml

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.kto.chatml.html

**目录：**
- prompt_strategies.kto.chatml
- 函数
  - argilla_chat
  - intel
  - ultra

prompt_strategies.kto.chatml

ChatML 的 KTO 策略

用于 argilla/kto-mix-15k 对话

For Intel Orca KTO ex: argilla/distilabel-intel-orca-kto

用于 ultrafeedback 二值化对话 ex: argilla/ultrafeedback-binarized-preferences-cleaned-kto

**示例：**

示例 1 (python):
```python
prompt_strategies.kto.chatml.argilla_chat(cfg, **kwargs)
```

示例 2 (python):
```python
prompt_strategies.kto.chatml.intel(cfg, **kwargs)
```

示例 3 (python):
```python
prompt_strategies.kto.chatml.ultra(cfg, **kwargs)
```

---

## utils.schemas.trl

**链接：** https://docs.axolotl.ai/docs/api/utils.schemas.trl.html

**目录：**
- utils.schemas.trl
- 类
  - TRLConfig

Pydantic 模型，用于 TRL trainer configuration

**示例：**

示例 1 (python):
```python
utils.schemas.trl.TRLConfig()
```

---

## monkeypatch.llama_attn_hijack_xformers

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.llama_attn_hijack_xformers.html

**目录：**
- monkeypatch.llama_attn_hijack_xformers

monkeypatch.llama_attn_hijack_xformers

直接复制的代码来自 https://raw.githubusercontent.com/oobabooga/text-generation-webui/main/modules/llama_attn_hijack.py 并做了一些调整

---

## kernels.geglu

**链接：** https://docs.axolotl.ai/docs/api/kernels.geglu.html

**目录：**
- kernels.geglu
- 函数
  - geglu_backward
    - 参数
    - 返回
    - 注意
  - geglu_forward
    - 参数
    - 返回

模块，用于 definition of GEGLU Triton kernels.

See “GLU Variants Improve Transformer” (https://arxiv.org/abs/2002.05202).

Credit to unsloth (https://unsloth.ai/) for inspiration for this implementation.

使用原地操作的 GEGLU 反向传递。

此函数就地修改其输入张量以存储结果。

**示例：**

示例 1 (python):
```python
kernels.geglu.geglu_backward(grad_output, gate, up)
```

示例 2 (python):
```python
kernels.geglu.geglu_forward(gate, up)
```

---

## utils.callbacks.profiler

**链接：** https://docs.axolotl.ai/docs/api/utils.callbacks.profiler.html

**目录：**
- utils.callbacks.profiler
- 类
  - PytorchProfilerCallback

utils.callbacks.profiler

用于创建 pytorch 分析快照的 HF 训练器回调

在指定步骤创建 GPU 内存使用快照的 PyTorch 分析器回调。

**示例：**

示例 1 (python):
```python
utils.callbacks.profiler.PytorchProfilerCallback(
    steps_to_profile=5,
    profiler_steps_start=0,
)
```

---

## kernels.lora

**链接：** https://docs.axolotl.ai/docs/api/kernels.lora.html

**目录：**
- kernels.lora
- 类
  - LoRA_MLP
    - 方法
      - backward
        - 参数
        - 返回
      - forward
        - 参数
        - 返回

模块，用于 definition of Low-Rank Adaptation (LoRA) Triton kernels.

See “LoRA: Low-Rank Adaptation of Large Language Models” (https://arxiv.org/abs/2106.09685).

Credit to unsloth (https://unsloth.ai/) for inspiration for this implementation.

优化的 LoRA MLP 实现。

执行 LoRA MLP 的反向传递计算。

LoRA MLP 的前向传递。

输出投影的优化 LoRA 实现。

计算 LoRA 输出投影梯度的反向传递。

带有 LoRA 的输出投影的前向传递。

带有量化支持的优化 LoRA QKV 实现。

实现带有 LoRA 的 query、key、value 投影的高效计算，支持量化和内存优化。

计算 LoRA QKV 梯度的反向传递。

使用 LoRA 计算 Q、K、V 投影的前向传递。

将 LoRA 应用于带有 GEGLU 激活的 MLP 层。

将 LoRA 应用于带有 SwiGLU 激活的 MLP 层。

将 LoRA 应用于输出投影层。

将 LoRA 应用于计算 Query、Key、Value 投影。

从投影模块获取 LoRA 参数。

高效的融合 matmul + LoRA 计算。

**示例：**

示例 1 (python):
```python
kernels.lora.LoRA_MLP()
```

示例 2 (python):
```python
kernels.lora.LoRA_MLP.backward(ctx, grad_output)
```

示例 3 (python):
```python
kernels.lora.LoRA_MLP.forward(
    ctx,
    X,
    gate_weight,
    gate_bias,
    gate_quant,
    gate_A,
    gate_B,
    gate_scale,
    up_weight,
    up_bias,
    up_quant,
    up_A,
    up_B,
    up_scale,
    down_weight,
    down_bias,
    down_quant,
    down_A,
    down_B,
    down_scale,
    activation_fn,
    activation_fn_backward,
    inplace=True,
)
```

示例 4 (python):
```python
kernels.lora.LoRA_O()
```

---

## monkeypatch.trainer_fsdp_optim

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.trainer_fsdp_optim.html

**目录：**
- monkeypatch.trainer_fsdp_optim
- 函数
  - patch_training_loop_for_fsdp

monkeypatch.trainer_fsdp_optim

trainer w 4.47.0 中 FSDP 优化器保存的修复

用于修复带有优化器保存的 fsdp 训练循环的猴子补丁

**示例：**

示例 1 (python):
```python
monkeypatch.trainer_fsdp_optim.patch_training_loop_for_fsdp()
```

---

## utils.schemas.multimodal

**链接：** https://docs.axolotl.ai/docs/api/utils.schemas.multimodal.html

**目录：**
- utils.schemas.multimodal
- 类
  - MultiModalConfig
    - 方法
      - convert_image_resize_algorithm

utils.schemas.multimodal

Pydantic 模型，用于 multimodal-related configuration

Multi-modal 配置子集

将图像调整大小算法转换为 PIL.Image.Resampling 枚举。

**示例：**

示例 1 (python):
```python
utils.schemas.multimodal.MultiModalConfig()
```

示例 2 (python):
```python
utils.schemas.multimodal.MultiModalConfig.convert_image_resize_algorithm(
    image_resize_algorithm,
)
```

---

## prompt_strategies.dpo.llama3

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.dpo.llama3.html

**目录：**
- prompt_strategies.dpo.llama3
- 函数
  - argilla_chat
  - icr
  - intel
  - ultra

prompt_strategies.dpo.llama3

Llama-3 聊天模板的 DPO 策略

用于 argilla/dpo-mix-7k 对话

带有 system、input、chosen、rejected 的数据集的 ChatML 转换，例如 https://huggingface.co/datasets/argilla/distilabel-intel-orca-dpo-pairs

用于 Intel Orca DPO 对

用于 ultrafeedback 二值化对话

**示例：**

示例 1 (python):
```python
prompt_strategies.dpo.llama3.argilla_chat(cfg, **kwargs)
```

示例 2 (python):
```python
prompt_strategies.dpo.llama3.icr(cfg, **kwargs)
```

示例 3 (python):
```python
prompt_strategies.dpo.llama3.intel(cfg, **kwargs)
```

示例 4 (python):
```python
prompt_strategies.dpo.llama3.ultra(cfg, **kwargs)
```

---

## core.chat.format.shared

**链接：** https://docs.axolotl.ai/docs/api/core.chat.format.shared.html

**目录：**
- core.chat.format.shared

core.chat.format.shared

格式转换的共享函数

---

## monkeypatch.llama_expand_mask

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.llama_expand_mask.html

**目录：**
- monkeypatch.llama_expand_mask

monkeypatch.llama_expand_mask

按照 https://arxiv.org/pdf/2107.02027.pdf 的 3.2.2 扩展二进制注意力掩码

---

## core.chat.messages

**链接：** https://docs.axolotl.ai/docs/api/core.chat.messages.html

**目录：**
- core.chat.messages
- 类
  - ChatFormattedChats
  - Chats
  - MessageContentTypes
  - MessageContents
  - MessageRoles
  - Messages
  - PreferenceChats
  - SpecialToken

聊天消息的内部消息表示

带有格式化器的聊天格式化聊天，可选在输入上训练

聊天对话的顶级数据结构

文本、图像、音频、工具调用和工具响应的消息内容类型

带有类型、值、元数据、权重、换行符和内容结尾的消息内容

系统、用户、助手和工具的消息角色

带有角色、内容、元数据、权重和聊天格式的消息

聊天偏好数据的表示

字符串开头和结尾的特殊令牌

带有描述、函数和参数的工具

带有名称、参数和可选 id 的工具调用内容

带有名称和参数的工具调用函数

带有名称、内容和可选 id 的工具响应内容

**示例：**

示例 1 (python):
```python
core.chat.messages.ChatFormattedChats()
```

示例 2 (python):
```python
core.chat.messages.Chats()
```

示例 3 (python):
```python
core.chat.messages.MessageContentTypes()
```

示例 4 (python):
```python
core.chat.messages.MessageContents()
```

---

## core.datasets.transforms.chat_builder

**链接：** https://docs.axolotl.ai/docs/api/core.datasets.transforms.chat_builder.html

**目录：**
- core.datasets.transforms.chat_builder
- 函数
  - chat_message_transform_builder
    - 参数
    - 返回

core.datasets.transforms.chat_builder

此模块包含一个函数，该函数构建一个转换，从数据集中获取一行并将其转换为 Chat。

构建一个从数据集中获取一行并将其转换为 Chat 的转换

**示例：**

示例 1 (python):
```python
core.datasets.transforms.chat_builder.chat_message_transform_builder(
    train_on_inputs=False,
    conversations_field='messages',
    message_field_role=None,
    message_field_content=None,
    message_field_training=None,
)
```

---

## utils.chat_templates

**链接：** https://docs.axolotl.ai/docs/api/utils.chat_templates.html

**目录：**
- utils.chat_templates

此模块提供根据用户选择选择聊天模板的功能。这些模板用于格式化对话中的消息。

---

## core.trainers.dpo.trainer

**链接：** https://docs.axolotl.ai/docs/api/core.trainers.dpo.trainer.html

**目录：**
- core.trainers.dpo.trainer
- 类
  - AxolotlDPOTrainer
    - 方法
      - push_to_hub

core.trainers.dpo.trainer

axolotl 的 DPO 训练器

扩展基类 DPOTrainer 以提供 axolotl 辅助功能。

重写 push_to_hub 方法，以便在将模型推送到 Hub 时强制添加标签。更多详情请参阅 ~transformers.Trainer.push_to_hub。

**示例：**

示例 1 (python):
```python
core.trainers.dpo.trainer.AxolotlDPOTrainer(*args, dataset_tags=None, **kwargs)
```

示例 2 (python):
```python
core.trainers.dpo.trainer.AxolotlDPOTrainer.push_to_hub(*args, **kwargs)
```

---

## monkeypatch.gradient_checkpointing.offload_disk

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.gradient_checkpointing.offload_disk.html

**目录：**
- monkeypatch.gradient_checkpointing.offload_disk
- 类
  - Disco
    - 方法
      - backward
      - forward
      - get_instance
  - DiskOffloadManager
    - 方法
      - cleanup

monkeypatch.gradient_checkpointing.offload_disk

DISCO - 具有优化预取的基于磁盘的存储和检查点

Disco：具有优化预取的基于磁盘的存储和检查点 高级基于磁盘的梯度检查点器，具有预取功能。

从磁盘加载激活的反向传递，具有预取功能

将激活异步卸载到磁盘的前向传递

获取或创建卸载管理器

在单独的线程中管理卸载的张量并处理预取。包括同步以防止竞争条件。

清理所有临时文件并通过适当的同步停止预取线程

Clean up a specific tensor file after it’s been used

通过适当的同步从磁盘或预取缓存加载张量

异步将张量保存到磁盘并通过线程安全操作返回文件路径

通过适当的同步触发下一个 N 个张量的预取

等待张量保存到磁盘

**示例：**

示例 1 (python):
```python
monkeypatch.gradient_checkpointing.offload_disk.Disco()
```

示例 2 (python):
```python
monkeypatch.gradient_checkpointing.offload_disk.Disco.backward(
    ctx,
    *grad_outputs,
)
```

示例 3 (python):
```python
monkeypatch.gradient_checkpointing.offload_disk.Disco.forward(
    ctx,
    forward_function,
    hidden_states,
    *args,
    prefetch_size=1,
    prefetch_to_gpu=True,
    save_workers=4,
)
```

示例 4 (python):
```python
monkeypatch.gradient_checkpointing.offload_disk.Disco.get_instance(
    prefetch_size=1,
    prefetch_to_gpu=True,
    save_workers=4,
)
```

---

## utils.samplers.multipack

**链接：** https://docs.axolotl.ai/docs/api/utils.samplers.multipack.html

**目录：**
- utils.samplers.multipack
- 类
  - MultipackBatchSampler
    - 方法
      - efficiency
      - gather_efficiency
        - 返回
      - gather_len_batches
      - generate_batches
        - 参数

utils.samplers.multipack

Multipack 批次采样器 - 一种高效的批次采样器，用于将可变长度序列打包到固定容量批次中，以优化内存使用和训练吞吐量。

用于高效打包可变长度序列的批次采样器类

此采样器将序列打包到固定容量 bin（批次）中，通过减少填充来最大化 GPU 内存利用率和训练吞吐量。

它支持并行打包（使用 FFD 算法）和顺序打包（保留原始序列顺序）。

计算打包效率（使用的令牌与总令牌槽的比率）。越高越好 - 1.0 意味着完美打包，没有浪费的空间。

收集并同步所有分布式 rank 的打包效率估计。

收集并同步所有分布式 rank 的批次计数。返回任何 rank 上可用的最小批次数。

生成用于训练的打包批次。

设置 epoch 编号，用于跨 epoch 的可重现洗牌

保留示例顺序的顺序分配器。

首次适应递减 bin 打包算法检查。

检查具有给定长度的序列是否适合指定数量的 bin。

使用首次适应递减算法将一组序列打包到 bin 中。

使用并行处理将序列打包到 bin 中。

返回：bin 列表，其中每个 bin 包含分配给它的序列索引。

**示例：**

示例 1 (python):
```python
utils.samplers.multipack.MultipackBatchSampler(
    sampler,
    batch_size,
    batch_max_len,
    lengths,
    packing_efficiency_estimate=1.0,
    drop_last=True,
    num_count_samples=4,
    sequential=False,
    group_size=100000,
    bin_size=200,
    num_processes=None,
    safe_mode=True,
    mp_start_method='fork',
    **kwargs,
)
```

示例 2 (python):
```python
utils.samplers.multipack.MultipackBatchSampler.efficiency()
```

示例 3 (python):
```python
utils.samplers.multipack.MultipackBatchSampler.gather_efficiency()
```

示例 4 (python):
```python
utils.samplers.multipack.MultipackBatchSampler.gather_len_batches(num)
```

---

## core.trainers.mixins.scheduler

**链接：** https://docs.axolotl.ai/docs/api/core.trainers.mixins.scheduler.html

**目录：**
- core.trainers.mixins.scheduler
- 类
  - SchedulerMixin
    - 方法
      - create_scheduler
        - 参数

core.trainers.mixins.scheduler

模块，用于 Axolotl trainer scheduler mixin

CausalTrainer 中调度器设置的 Mixin 类。

设置调度器。训练器的优化器必须在此方法调用之前设置或作为参数传递。

**示例：**

示例 1 (python):
```python
core.trainers.mixins.scheduler.SchedulerMixin()
```

示例 2 (python):
```python
core.trainers.mixins.scheduler.SchedulerMixin.create_scheduler(
    num_training_steps,
    optimizer=None,
)
```

---

## utils.collators.batching

**链接：** https://docs.axolotl.ai/docs/api/utils.collators.batching.html

**目录：**
- utils.collators.batching
- 类
  - BatchSamplerDataCollatorForSeq2Seq
  - DataCollatorForSeq2Seq
    - 参数
  - PretrainingBatchSamplerDataCollatorForSeq2Seq
  - V2BatchSamplerDataCollatorForSeq2Seq

utils.collators.batching

axolotl 的数据整理器，用于为打包序列填充 labels 和 position_ids

专门用于 BatchSampler 的 multipack 整理器

将动态填充接收到的输入以及 labels 和 position_ids 的数据整理器

专门用于 BatchSampler 的 multipack 整理器

专门用于 BatchSampler 的 multipack 整理器

**示例：**

示例 1 (python):
```python
utils.collators.batching.BatchSamplerDataCollatorForSeq2Seq(
    tokenizer,
    model=None,
    padding=True,
    max_length=None,
    pad_to_multiple_of=None,
    label_pad_token_id=-100,
    position_pad_token_id=0,
    return_tensors='pt',
)
```

示例 2 (python):
```python
utils.collators.batching.DataCollatorForSeq2Seq(
    tokenizer,
    model=None,
    padding=True,
    max_length=None,
    pad_to_multiple_of=None,
    label_pad_token_id=-100,
    position_pad_token_id=0,
    return_tensors='pt',
)
```

示例 3 (python):
```python
utils.collators.batching.PretrainingBatchSamplerDataCollatorForSeq2Seq(
    *args,
    multipack_attn=True,
    **kwargs,
)
```

示例 4 (python):
```python
utils.collators.batching.V2BatchSamplerDataCollatorForSeq2Seq(
    tokenizer,
    model=None,
    padding=True,
    max_length=None,
    pad_to_multiple_of=None,
    label_pad_token_id=-100,
    position_pad_token_id=0,
    return_tensors='pt',
    squash_position_ids=False,
)
```

---

## prompt_strategies.orcamini

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.orcamini.html

**目录：**
- prompt_strategies.orcamini
- 类
  - OrcaMiniPrompter

prompt_strategies.orcamini

提示策略，用于 finetuning Orca Mini (v2) models see also https://huggingface.co/psmathur/orca_mini_v2_7b for more information

使用数据集类型： orcamini in conig.yml to use this prompt style.

与 the alpaca_w_system.open_orca dataset type, this one specifies the system prompt with “### System:”.

不适用于/未测试 multiple-turn conversations without further adjustments.

调整后的提示器，用于 Orca Mini (v2) datasets

**示例：**

示例 1 (python):
```python
prompt_strategies.orcamini.OrcaMiniPrompter(
    prompt_style=PromptStyle.INSTRUCT.value,
)
```

---

## prompt_strategies.dpo.chat_template

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.dpo.chat_template.html

**目录：**
- prompt_strategies.dpo.chat_template
- 函数
  - argilla_chat
    - 参数
    - 返回
    - 数据集格式

prompt_strategies.dpo.chat_template

DPO prompt strategies for using tokenizer chat templates.

Argilla 风格数据集的 DPO 聊天模板策略。

对于 chosen/rejected 包含完整对话而不是单个响应消息的 argilla 风格数据集。从 chosen 字段中提取对话历史，并使用配置的聊天模板格式化 chosen/rejected 响应。

{ “chosen”: [ {“role”: “user”, “content”: “…”}, {“role”: “assistant”, “content”: “…”} ], “rejected”: [ {“role”: “user”, “content”: “…”}, {“role”: “assistant”, “content”: “…”} ] }

**示例：**

示例 1 (python):
```python
prompt_strategies.dpo.chat_template.argilla_chat(cfg, dataset_idx=0, **kwargs)
```

---

## monkeypatch.relora

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.relora.html

**目录：**
- monkeypatch.relora
- 类
  - ReLoRACallback

实现 ReLoRA training procedure from https://arxiv.org/abs/2307.05695, minus the initial full fine-tune.

回调，用于 merge LoRA weights into the base model and save full-weight checkpoints

**示例：**

示例 1 (python):
```python
monkeypatch.relora.ReLoRACallback(cfg)
```

---

## monkeypatch.transformers_fa_utils

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.transformers_fa_utils.html

**目录：**
- monkeypatch.transformers_fa_utils
- 函数
  - fixed_fa_peft_integration_check
    - 参数

monkeypatch.transformers_fa_utils

参见 https://github.com/huggingface/transformers/pull/35834

PEFT 通常出于训练稳定性原因将层归一化转换为 float32，因此输入隐藏状态会被静默转换为 float32。因此，我们需要将它们转换回 float16 / bfloat16 以确保一切按预期工作。这可能会减慢训练和推理，因此建议不要转换 LayerNorm！

**示例：**

示例 1 (python):
```python
monkeypatch.transformers_fa_utils.fixed_fa_peft_integration_check(
    query,
    key,
    value,
    target_dtype=None,
    preferred_dtype=None,
)
```

---

## utils.collators.mm_chat

**链接：** https://docs.axolotl.ai/docs/api/utils.collators.mm_chat.html

**目录：**
- utils.collators.mm_chat
- 类
  - MultiModalChatDataCollator

utils.collators.mm_chat

多模态聊天消息和打包的整理器

多模态聊天消息的整理器

**示例：**

示例 1 (python):
```python
utils.collators.mm_chat.MultiModalChatDataCollator(
    tokenizer,
    processing_strategy,
    packing=False,
    return_tensors='pt',
    padding=True,
    pad_to_multiple_of=None,
)
```

---

## utils.lora

**链接：** https://docs.axolotl.ai/docs/api/utils.lora.html

**目录：**
- utils.lora
- 函数
  - get_lora_merged_state_dict
    - 参数
    - 返回

获取合并的 lora 模型状态字典的模块

Create and return a state_dict that has the LoRA deltas merged into the base model’s weights, without modifying model in place.

**示例：**

示例 1 (python):
```python
utils.lora.get_lora_merged_state_dict(model)
```

---

## utils.model_shard_quant

**链接：** https://docs.axolotl.ai/docs/api/utils.model_shard_quant.html

**目录：**
- utils.model_shard_quant
- 函数
  - load_and_quantize

utils.model_shard_quant

处理在 cpu/meta 设备上为 FSDP 加载模型的模块

将值张量加载到模块的子模块中，可选地跳过 skip_names 并转换为 dtype。

Quantizes Params4bit on device then places on “cpu” if to_cpu=True or “meta” if to_meta=True.

**示例：**

示例 1 (python):
```python
utils.model_shard_quant.load_and_quantize(
    module,
    name,
    value,
    device=None,
    dtype=None,
    skip_names=None,
    to_cpu=False,
    to_meta=False,
    verbose=False,
    quant_method='bnb',
)
```

---

## monkeypatch.gradient_checkpointing.offload_cpu

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.gradient_checkpointing.offload_cpu.html

**目录：**
- monkeypatch.gradient_checkpointing.offload_cpu
- 类
  - CPU_Offloaded_Gradient_Checkpointer

monkeypatch.gradient_checkpointing.offload_cpu

CPU 卸载检查点

通过智能卸载到 RAM 来节省 VRAM。对性能的影响很小，因为我们通过非阻塞调用来掩盖移动。

**示例：**

示例 1 (python):
```python
monkeypatch.gradient_checkpointing.offload_cpu.CPU_Offloaded_Gradient_Checkpointer(
)
```

---

## core.builders.base

**链接：** https://docs.axolotl.ai/docs/api/core.builders.base.html

**目录：**
- core.builders.base
- 类
  - TrainerBuilderBase
    - 方法
      - get_post_trainer_create_callbacks

基类，用于 trainer builder

基类，用于 trainer builder.

在创建训练器之后添加的回调，通常是因为这些需要访问训练器

**示例：**

示例 1 (python):
```python
core.builders.base.TrainerBuilderBase(cfg, model, tokenizer, processor=None)
```

示例 2 (python):
```python
core.builders.base.TrainerBuilderBase.get_post_trainer_create_callbacks(trainer)
```

---

## core.builders.rl

**链接：** https://docs.axolotl.ai/docs/api/core.builders.rl.html

**目录：**
- core.builders.rl
- 类
  - HFRLTrainerBuilder

构建器，用于 RLHF trainers

基于 TRL 的 RLHF 训练器（例如 DPO）的训练器工厂类

**示例：**

示例 1 (python):
```python
core.builders.rl.HFRLTrainerBuilder(cfg, model, tokenizer, processor=None)
```

---

## utils.schemas.integrations

**链接：** https://docs.axolotl.ai/docs/api/utils.schemas.integrations.html

**目录：**
- utils.schemas.integrations
- 类
  - CometConfig
  - GradioConfig
  - LISAConfig
  - MLFlowConfig
  - OpenTelemetryConfig
  - RayConfig
  - WandbConfig

utils.schemas.integrations

Pydantic 模型，用于 Axolotl integrations

Comet 配置子集

Gradio 配置子集

LISA 配置子集

MLFlow 配置子集

OpenTelemetry 配置子集

Ray launcher 配置子集

Wandb 配置子集

**示例：**

示例 1 (python):
```python
utils.schemas.integrations.CometConfig()
```

示例 2 (python):
```python
utils.schemas.integrations.GradioConfig()
```

示例 3 (python):
```python
utils.schemas.integrations.LISAConfig()
```

示例 4 (python):
```python
utils.schemas.integrations.MLFlowConfig()
```

---

## utils.data.sft

**链接：** https://docs.axolotl.ai/docs/api/utils.data.sft.html

**目录：**
- utils.data.sft
- 函数
  - prepare_datasets
    - 参数
    - 返回

SFT 专用数据处理。

根据配置准备训练和评估数据集。

**示例：**

示例 1 (python):
```python
utils.data.sft.prepare_datasets(cfg, tokenizer, processor=None)
```

---

## integrations.liger.args

**链接：** https://docs.axolotl.ai/docs/api/integrations.liger.args.html

**目录：**
- integrations.liger.args
- 类
  - LigerArgs

integrations.liger.args

模块，用于 handling LIGER input arguments.

的输入参数 LIGER.

**示例：**

示例 1 (python):
```python
integrations.liger.args.LigerArgs()
```

---

## monkeypatch.mixtral

**链接：** https://docs.axolotl.ai/docs/api/monkeypatch.mixtral.html

**目录：**
- monkeypatch.mixtral

支持 Mixtral multipack 的补丁

---

## cli.preprocess

**链接：** https://docs.axolotl.ai/docs/api/cli.preprocess.html

**目录：**
- cli.preprocess
- 函数
  - do_cli
    - 参数
  - do_preprocess
    - 参数

命令行工具，用于 run preprocessing of a dataset.

Parses axolotl config, CLI args, and calls do_preprocess.

预处理 axolotl 配置中指定的数据集。

**示例：**

示例 1 (python):
```python
cli.preprocess.do_cli(config=Path('examples/'), **kwargs)
```

示例 2 (python):
```python
cli.preprocess.do_preprocess(cfg, cli_args)
```

---

## prompt_strategies.kto.llama3

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.kto.llama3.html

**目录：**
- prompt_strategies.kto.llama3
- 函数
  - argilla_chat
  - intel
  - ultra

prompt_strategies.kto.llama3

Llama-3 聊天模板的 KTO 策略

用于 argilla/kto-mix-15k 对话

For Intel Orca KTO ex: argilla/distilabel-intel-orca-kto

用于 ultrafeedback 二值化对话 ex: argilla/ultrafeedback-binarized-preferences-cleaned-kto

**示例：**

示例 1 (python):
```python
prompt_strategies.kto.llama3.argilla_chat(cfg, **kwargs)
```

示例 2 (python):
```python
prompt_strategies.kto.llama3.intel(cfg, **kwargs)
```

示例 3 (python):
```python
prompt_strategies.kto.llama3.ultra(cfg, **kwargs)
```

---

## prompt_strategies.orpo.chat_template

**链接：** https://docs.axolotl.ai/docs/api/prompt_strategies.orpo.chat_template.html

**目录：**
- prompt_strategies.orpo.chat_template
- 类
  - Message
  - MessageList
  - ORPODatasetParsingStrategy
    - 方法
      - get_chosen_conversation_thread
      - get_prompt
      - get_rejected_conversation_thread
  - ORPOPrompter

prompt_strategies.orpo.chat_template

ORPO 的 ChatML 提示分词策略

策略，用于 parse chosen rejected dataset into messagelist

Dataset structure mappings

映射数据以提取到最后一轮的所有内容

Dataset structure mappings

ORPO 的单轮提示器

rejected_input_ids input_ids rejected_attention_mask attention_mask rejected_labels labels

带有 system、input、chosen、rejected 的数据集的 ChatML 转换

**示例：**

示例 1 (python):
```python
prompt_strategies.orpo.chat_template.Message()
```

示例 2 (python):
```python
prompt_strategies.orpo.chat_template.MessageList()
```

示例 3 (python):
```python
prompt_strategies.orpo.chat_template.ORPODatasetParsingStrategy()
```

示例 4 (python):
```python
prompt_strategies.orpo.chat_template.ORPODatasetParsingStrategy.get_chosen_conversation_thread(
    prompt,
)
```

---

## loaders.processor

**链接：** https://docs.axolotl.ai/docs/api/loaders.processor.html

**目录：**
- loaders.processor

多模态模型的处理器加载功能

---

## utils.callbacks.comet_

**链接：** https://docs.axolotl.ai/docs/api/utils.callbacks.comet_.html

**目录：**
- utils.callbacks.comet_
- 类
  - SaveAxolotlConfigtoCometCallback

utils.callbacks.comet_

用于训练器回调的 Comet 模块

回调，用于 save axolotl config to comet

**示例：**

示例 1 (python):
```python
utils.callbacks.comet_.SaveAxolotlConfigtoCometCallback(axolotl_config_path)
```

---
