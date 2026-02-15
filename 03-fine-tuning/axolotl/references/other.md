# Axolotl - 其他

**页面数：** 26

---

## 混合精度训练

**URL：** https://docs.axolotl.ai/docs/mixed_precision.html

**内容：**
- 混合精度训练
- 1 FP16 混合精度
  - 1.1 概述
  - 1.2 配置
  - 1.3 FP16 注意事项
- 2 BF16 混合精度
  - 2.1 概述
  - 2.2 配置
- 3 FP8 混合精度
  - 3.1 什么是 FP8？

混合精度训练使用较低精度的数据类型来减少内存使用并提高训练速度，同时保持模型质量。Axolotl 支持多种混合精度格式：

FP16 是传统的半精度格式，在较旧的 GPU 上受支持，但数值稳定性可能不如 BF16。

BF16（Brain Float 16）比 FP16 提供更好的数值稳定性，是现代 GPU 推荐的混合精度格式。它与 FP32 提供相同的动态范围，同时使用一半的内存。

FP8 支持是实验性的，需要兼容的硬件（H100、H200）和带有 TorchAO 的较新 PyTorch 版本。

FP8（8 位浮点）相比 FP16/BF16 可以提供显著的时间节省，同时保持训练稳定性。Axolotl 的实现使用 PyTorch 的 TorchAO 库和"tensorwise"缩放策略。

添加到你的 YAML 配置中：

torch.compile 对 FP8 性能至关重要

FP8 训练需要 torch_compile: true 才能看到显著的加速。如果不编译，FP8 实际上可能比 FP16/BF16 更慢并使用更多内存。

对于 FSDP（完全分片数据并行）训练：

始终验证你的混合精度设置：

有关多 GPU 训练的更多信息，请参阅我们的多 GPU 指南。

**示例：**

示例 1 (yaml):
```yaml
# 自动 BF16 检测（推荐）
bf16: auto

# 或者显式启用
bf16: true

# 用于 BF16 评估
bf16: full  # 等同于 HF trainer 中的 bf16_full_eval
```

示例 2 (yaml):
```yaml
# 启用 FP8 混合精度
fp8: true

# 可选：为 FSDP all-gather 操作启用 FP8
fp8_enable_fsdp_float8_all_gather: true

# 启用 torch.compile（对于 FP8 加速几乎是必需的）
torch_compile: true
```

示例 3 (yaml):
```yaml
fp8: true
fp8_enable_fsdp_float8_all_gather: true

torch_compile: true

# FSDP 配置
fsdp_version: 2
fsdp_config:
  offload_params: false
  cpu_ram_efficient_loading: true
  auto_wrap_policy: TRANSFORMER_BASED_WRAP
  transformer_layer_cls_to_wrap: LlamaDecoderLayer
  state_dict_type: FULL_STATE_DICT
  reshard_after_forward: true
```

---

## 常见问题

**URL：** https://docs.axolotl.ai/docs/faq.html

**内容：**
- 常见问题
  - 通用
  - 对话模板

问：训练器停止了，几分钟内没有进展。

答：通常是 GPU 之间通信的问题。请参阅 NCCL 文档

答：这通常发生在系统内存不足时。

问：使用 deepspeed 时出现 exitcode: -7

答：尝试升级 deepspeed：pip install -U deepspeed

问：AttributeError: 'DummyOptim' object has no attribute 'step'

问：使用单 GPU 和 deepspeed 时出现 ModuleNotFoundError: No module named 'mpi4py'

答：你可能正在单 GPU 上使用 deepspeed。请删除 yaml 文件中的 deepspeed: 部分或 --deepspeed CLI 标志。

问：代码卡在保存预处理数据集上。

答：这通常是 GPU 的问题。可以通过设置环境变量 CUDA_VISIBLE_DEVICES=0 来解决。如果你在 runpod 上，这通常是 pod 的问题。启动一个新的 pod 应该可以解决。

问：合并适配器/加载适配器时收到 torch.Size 不匹配错误。

答：这可能是由于词表大小不匹配。默认情况下，如果分词器的 token 数量多于模型，Axolotl 会扩展模型的嵌入。请使用 axolotl merge-lora 命令来合并适配器，而不是使用自己的脚本。

另一方面，如果模型的 token 数量多于分词器，除非在配置中设置 shrink_embeddings: true，否则 Axolotl 不会缩小模型的嵌入。

问：如何通过自定义 Python 脚本调用 Axolotl？

答：由于 Axolotl 只是 Python，请参阅 src/axolotl/cli/main.py 了解每个命令是如何调用的。

问：如何知道 fsdp_transformer_layer_cls_to_wrap 应该使用什么值？

答：这是要用 FSDP 包装的 transformer 层的类名。例如，对于 LlamaForCausalLM，值是 LlamaDecoderLayer。要为特定模型找到这个值，请检查模型的 PreTrainedModel 定义，并在 transformers 库中的 modeling_<model_name>.py 文件中查找 _no_split_modules 变量。

问：ValueError: Asking to pad but the tokenizer does not have a padding token. Please select a token to use as pad_token

答：这是因为分词器没有填充 token。请通过以下方式为分词器添加填充 token：

问：使用 preprocess CLI 时出现 IterableDataset 错误或 KeyError: 'input_ids'

答：这可能是因为你分别在 preprocess CLI 中使用了 pretraining_dataset: 或 skip_prepare_dataset: true。请直接使用 axolotl train CLI，因为这些数据集是按需准备的。

问：vLLM 无法与 Axolotl 一起工作

答：我们目前推荐使用 torch 2.6.0 配合 vllm。请确保使用正确的版本。对于 Docker，请使用 main-py3.11-cu124-2.6.0 标签。

问：在 CUDA 12.4 上出现 FA2 2.8.0 undefined symbol 运行时错误

答：CUDA 12.4 上的 FA2 2.8.0 似乎有 wheel 问题。请尝试使用 CUDA 12.6 或降级到 FA2 2.7.4。请参阅上游问题：https://github.com/Dao-AILab/flash-attention/issues/1717。

问：我们可以为 VLM 训练混合文本和文本+图像数据集吗？

答：是的，对于较新的 VLM 架构可以。不适用的是 LLaVA / Pixtral 架构。如果你发现某个不能工作，请告诉我们！

问：为什么 memory/max_* 与 nvidia-smi 不同？

答：我们使用 torch API 来检索此信息。你可以查看 https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-memory-management 了解更多信息。

问：jinja2.exceptions.UndefinedError: 'dict object' has no attribute 'content' / 'role' / ____

答：这意味着在构建 chat_template 提示词时，所声明属性的属性映射不存在。例如，如果没有 'content' 属性，请检查你是否在 message_property_mappings 下为 content 添加了正确的映射。

问：为 turn ___ 生成了空模板

答：该轮的内容为空。

问：Could not find content start/end boundary for turn __

答：无法检测到特定轮次的开始/结束。请确保你已按照 chat_template 设置了 eos_token。否则，这可能是 chat_template 没有为每轮使用适当的边界（如 system）。在极少数情况下，确保你的内容不是 [[dummy_message]]。请告诉我们这种情况。

问：Content end boundary is before start boundary for turn ___

答：这是不应该发生的边缘情况。如果发生这种情况，请创建一个 Issue。

问：Content end boundary is the same as start boundary for turn ___. This is likely an empty turn.

答：这可能是一个空轮次。

问：EOS token 被错误地屏蔽或未屏蔽 / EOS token __ not found in chat template.

答：可能有两个原因：

问："chat_template choice is tokenizer_default but tokenizer's chat_template is null. Please add a chat_template in tokenizer config"

答：这是因为分词器没有对话模板。请在分词器配置中添加对话模板。有关更多详细信息，请参阅 chat_template。

问：EOT token(s) 被错误地屏蔽或未屏蔽 / EOT token __ not found in chat template.

答：可能有两个原因：

问：EOT token encoding failed. Please check if the token is valid and can be encoded.

答：可能是分词器或 unicode 编码的问题。请提出一个 Issue，附上导致问题的 EOT token 和分词器示例。

问：EOT token __ is encoded as multiple tokens.

答：这是因为 EOT token 被编码为多个 token，可能导致意外行为。请将其添加到 tokens: 下或（推荐）通过 added_tokens_overrides: 覆盖未使用的 added_tokens。

问：train_on_eos 和 train_on_eot 之间的冲突。eos_token 在 eot_tokens 中且 train_on_eos != train_on_eot

答：这是因为 EOS token 在 eot_tokens: 中，而 train_on_eos: 和 train_on_eot: 之间存在不匹配。这将导致一个覆盖另一个。请确保 train_on_eos: 和 train_on_eot: 相同，或从 eot_tokens: 中删除 EOS token。

问：如果未提供 eot_tokens:，会发生什么？

答：如果未提供 eot_tokens:，默认行为与之前相同。用于分隔轮次的 EOS token 根据该轮是否可训练来被屏蔽/取消屏蔽。

在内部，eot_tokens: tokenizer.eos_token 和 train_on_eot: train_on_eos（默认为 turn）。此转换有助于澄清 EOT/EOS token 的命名和行为。

问：Data processing error: CAS service error

答：尝试使用 export HF_HUB_DISABLE_XET=1 禁用 XET

问：torch._inductor.exc.LoweringException: NoValidChoicesError: No choices to select, please consider adding ATEN into max_autotune_gemm_backends config (defined in torch/_inductor/config.py) to allow at least one choice.

答：根据 torch 版本，你可能需要在 YAML 中包含以下内容：

**问：ValueError("Backward pass should have cleared tracker of all tensors")

答：这可能是由于使用现代 OffloadActivations 上下文管理器处理 CUDA 流的边缘情况导致的。如果遇到此错误，你可以尝试在 YAML 中使用 naive 实现，设置 offload_activations: legacy。

**问：Error parsing tool_calls arguments as JSON.

答：将字符串参数解析为字典时出错。请检查你的数据集和错误消息以获取更多详细信息。

**示例：**

示例 1 (yaml):
```yaml
special_tokens:
  # 字符串。如果不确定，设置为与 `eos_token` 相同。
  pad_token: "..."
```

示例 2 (yaml):
```yaml
flex_attn_compile_kwargs:
  dynamic: false
  mode: max-autotune-no-cudagraphs
```

---

## 安装

**URL：** https://docs.axolotl.ai/docs/installation.html

**内容：**
- 安装
- 1 要求
- 2 安装方式
  - 2.1 PyPI 安装（推荐）
  - 2.2 uv 安装
  - 2.3 Edge/开发版本
  - 2.4 Docker
- 3 云环境
  - 3.1 云 GPU 提供商
  - 3.2 Google Colab

本指南涵盖了在你的环境中安装和设置 Axolotl 的所有方式。

请确保在本地环境中安装 Axolotl 之前已安装 Pytorch。

请按照以下地址的说明操作：https://pytorch.org/get-started/locally/

对于 Blackwell GPU，请使用 Pytorch 2.7.0 和 CUDA 12.8。

我们使用 --no-build-isolation 以检测已安装的 PyTorch 版本（如果已安装），以免覆盖它，并为我们设置特定于 PyTorch 版本或其他已安装的共依赖项的正确依赖版本。

uv 是一个用 Rust 构建的快速、可靠的 Python 包安装器和解析器。它比 pip 提供显著的性能改进，并提供更好的依赖解析，是复杂环境的绝佳选择。

安装 uv（如果尚未安装）

选择你要与 PyTorch 一起使用的 CUDA 版本；例如 cu124、cu126、cu128，然后创建 venv 并激活

安装 PyTorch - 推荐 PyTorch 2.6.0

从 PyPi 安装 axolotl

对于版本之间的最新功能：

使用 Docker 进行开发：

对于 Blackwell GPU，请使用 axolotlai/axolotl:main-py3.11-cu128-2.7.0 或云变体 axolotlai/axolotl-cloud:main-py3.11-cu128-2.7.0。

有关可用的不同 Docker 镜像的更多信息，请参阅 Docker 文档。

对于支持 Docker 的提供商：

有关 Mac 特定问题，请参阅第 6 节。

我们推荐使用 WSL2（Windows Subsystem for Linux）或 Docker。

安装 PyTorch：https://pytorch.org/get-started/locally/

（可选）登录 Hugging Face：

如果遇到安装问题，请参阅我们的常见问题和调试指南。

**示例：**

示例 1 (bash):
```bash
pip3 install -U packaging setuptools wheel ninja
pip3 install --no-build-isolation axolotl[flash-attn,deepspeed]
```

示例 2 (bash):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

示例 3 (bash):
```bash
export UV_TORCH_BACKEND=cu126
uv venv --no-project --relocatable
source .venv/bin/activate
```

示例 4 (bash):
```bash
uv pip install packaging setuptools wheel
uv pip install torch==2.6.0
uv pip install awscli pydantic
```

---

## 数据集预处理

**URL：** https://docs.axolotl.ai/docs/dataset_preprocessing.html

**内容：**
- 数据集预处理
- 概述
  - 预处理有什么好处？
  - 有哪些边缘情况？

数据集预处理是 Axolotl 根据你配置的每个数据集以及数据集格式和提示词策略进行处理的步骤：

数据集的处理可以以两种方式之一发生：

当交互式训练或进行扫描时（例如，你经常重新启动训练器），处理数据集通常会令人沮丧地缓慢。预处理将根据相关训练参数的哈希值缓存标记化/格式化的数据集，以便在可能的情况下智能地从缓存中提取。

缓存的路径由 dataset_prepared_path: 控制，在示例 YAML 中通常留空，因为这会导致更健壮的解决方案，防止意外重用缓存数据。

如果 dataset_prepared_path: 留空，在训练时，处理后的数据集将缓存在默认路径 ./last_run_prepared/ 中，但会忽略其中已缓存的任何内容。通过显式设置 dataset_prepared_path: ./last_run_prepared，训练器将使用缓存中的任何预处理数据。

假设你正在编写自定义提示词策略或使用用户定义的提示词模板。由于训练器无法轻易检测到这些更改，我们无法更改预处理数据集的计算哈希值。

如果你设置了 dataset_prepared_path: ... 并更改了提示词模板逻辑，它可能不会获取你所做的更改，你将在旧提示词上进行训练。

---

## 推理和合并

**URL：** https://docs.axolotl.ai/docs/inference.html

**内容：**
- 推理和合并
- 1 快速开始
  - 1.1 基本推理
- 2 高级用法
  - 2.1 Gradio 界面
  - 2.2 基于文件的提示词
  - 2.3 内存优化
- 3 合并 LoRA 权重
  - 3.1 合并的内存管理
- 4 分词

本指南涵盖了如何使用训练好的模型进行推理，包括模型加载、交互式测试、合并适配器和常见故障排除步骤。

使用与训练相同的配置进行推理/合并。

启动交互式 Web 界面：

从文本文件处理提示词：

对于大模型或有限内存：

将 LoRA 适配器与基础模型合并：

训练和推理之间的分词不匹配是常见的问题来源。

在模型输入前解码 token 以验证推理分词

比较训练和推理之间的 token ID

在你的 YAML 中配置特殊 token：

有关更多详细信息，请参阅我们的调试指南。

**示例：**

示例 1 (bash):
```bash
axolotl inference your_config.yml --lora-model-dir="./lora-output-dir"
```

示例 2 (bash):
```bash
axolotl inference your_config.yml --base-model="./completed-model"
```

示例 3 (bash):
```bash
axolotl inference your_config.yml --gradio
```

示例 4 (bash):
```bash
cat /tmp/prompt.txt | axolotl inference your_config.yml \
  --base-model="./completed-model" --prompter=None
```

---

## 多模态 / 视觉语言模型（测试版）

**URL：** https://docs.axolotl.ai/docs/multimodal.html

**内容：**
- 多模态 / 视觉语言模型（测试版）
- 支持的模型
- 用法
  - Mllama
  - Llama4
  - Pixtral
  - Llava-1.5
  - Mistral-Small-3.1
  - Magistral-Small-2509
  - Voxtral

多模态支持有限，没有完整的功能对等性。

以下是微调多模态模型所需的超参数。

有关完整配置，请参阅 examples 文件夹。

我们的一些 chat_template 已扩展以支持更广泛的数据集类型。这不应该破坏任何现有配置。

目前，我们不根据 sequence_len 截断或丢弃样本，因为每种架构处理非文本 token 的方式不同。我们正在寻求帮助。

请确保通过 pip install 'mistral-common[opencv]==1.8.5' 安装视觉库

请确保通过 pip install 'mistral-common[opencv]==1.8.5' 安装视觉库

请确保通过 pip3 install librosa==0.11.0 'mistral_common[audio]==1.8.3' 安装音频库

Gemma3-1B 模型是纯文本模型，因此请作为常规文本模型进行训练。

对于多模态 4B/12B/27B 模型，请使用以下配置：

模型的初始损失和梯度范数将非常高。我们怀疑这是由于视觉层中的 Conv 导致的。

请确保通过 pip3 install timm==1.0.17 安装 timm

请确保通过 pip3 install num2words==0.5.14 安装 num2words

请通过 pip3 uninstall -y causal-conv1d 卸载 causal-conv1d

对于多模态数据集，我们采用类似于 OpenAI 消息格式的扩展 chat_template 格式。

为了向后兼容：

对于图像加载，你可以在 content 中与 "type": "image" 一起使用以下键：

对于音频加载，你可以在 content 中与 "type": "audio" 一起使用以下键：

你可能需要通过 pip3 install librosa==0.11.0 安装 librosa。

目前这没有得到很好的测试。欢迎贡献者！

对于视频加载，你可以在 content 中与 "type": "video" 一起使用以下键：

以下是多模态数据集的示例：

PIL 无法使用 requests 检索 URL 处的文件。请检查是否有拼写错误。一个替代原因是请求被服务器阻止。

**示例：**

示例 1 (yaml):
```yaml
processor_type: AutoProcessor

skip_prepare_dataset: true
remove_unused_columns: false  # 保留列，因为训练期间需要它们来处理图像嵌入
sample_packing: false  # 多模态尚不支持

chat_template:  # 如果指定，请参见下一节

# 示例数据集
datasets:
  - path: HuggingFaceH4/llava-instruct-mix-vsft
    type: chat_template
    split: train[:1%]

# （可选）如果使用 lora，只微调语言模型，
# 保持视觉模型和视觉塔冻结
```
