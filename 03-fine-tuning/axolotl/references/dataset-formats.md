# Axolotl - 数据集格式

**页面数：** 9

---

## 自定义预分词数据集

**URL：** https://docs.axolotl.ai/docs/dataset-formats/tokenized.html

**内容：**
- 自定义预分词数据集

**示例：**

示例 1 (yaml):
```yaml
datasets:
  - path: /path/to/your/file.jsonl
    ds_type: json
    type:
```

示例 2 (json):
```json
{"input_ids":[271,299,99],"attention_mask":[1,1,1],"labels":[271,-100,99]}
{"input_ids":[87,227,8383,12],"attention_mask":[1,1,1,1],"labels":[87,227,8383,12]}
```

---

## 数据集格式

**URL：** https://docs.axolotl.ai/docs/dataset-formats/index.html

**内容：**
- 数据集格式
- 预训练
  - 从 Hugging Face hub 数据集预训练
  - 从本地数据集文件预训练
  - 不使用流式预训练
  - 预训练数据集配置技巧
    - 设置 max_steps
    - Group_by_length
  - 参考
- 有监督微调 (SFT)

Axolotl 是一个训练框架，旨在通过简单地传递一个配置 yaml 文件，使训练过程既便捷又灵活。

由于 Axolotl 中有很多可用选项，本指南旨在简化用户体验，帮助选择合适的选项。

Axolotl 支持 3 种训练方法：预训练、有监督微调和基于偏好的后训练（如 DPO、ORPO、PRMs）。每种方法都有自己的数据集格式，将在下面描述。

本指南将主要以 JSONL 作为介绍。请参阅数据集加载文档了解如何从其他来源加载数据集。

对于 pretraining_dataset：具体请参阅预训练部分。

当目标是训练大规模文本语料库时，预训练是您的首选。由于这些数据集的规模，在开始训练之前下载整个数据集将非常耗时。Axolotl 支持流式传输，一次只加载批次到内存中。

预训练数据集的示例格式如下：

通常建议将数据集保存为 .jsonl，因为它具有灵活性和简单性。

Axolotl 支持从 Hugging Face hub 仓库或本地文件加载。

例如，要使用 Hugging Face 数据集 hf_org/name 进行训练，您可以传递以下配置：

给定几个语料库文件：A.jsonl、B.jsonl 和 C.jsonl，您的配置将如下所示：

虽然我们推荐 .jsonl，您也可以使用 Dataset.load_dataset 支持的其他格式（csv、parquet、arrow、SQL、Webdataset）

如果数据集较小并且可以完全加载到内存中，另一种运行预训练的方法是使用 completion 格式。这意味着整个数据集是预分词的，而不是在流式传输中按需分词。

这样做的一个好处是，分词可以单独在仅 CPU 的机器上执行，然后传输到 GPU 机器进行训练以节省成本。

仅对于 completion，如果文本超过上下文长度，Axolotl 会将其拆分为多个较小的提示。如果您有兴趣将此功能也用于 pretraining_dataset，请告诉我们或帮助提交 PR！

当对大型数据集使用流式传输时，Axolotl 不会预先知道数据集有多大，也不知道何时停止。

因此，有必要在配置中设置 max_steps: int 以运行预训练，以便 Axolotl 知道何时停止训练。

一个步骤等于 sequence_len * micro_batch_size * gradient_accumulation_steps * total_num_gpus 个 token。

如果从 Hugging Face hub 下载，建议关闭此选项，因为它会下载整个数据集，这可能非常大。

请参阅此处的文档。

有监督微调是训练模型响应指令或聊天输入的过程。

由于数据集格式多种多样，Axolotl 尝试支持公共数据集中可用的大多数格式。

Axolotl 提供了四种加载数据集的方法，但是，从您可用的数据集反向推导来确定使用哪种方法会更容易。

流程图如下：

您是否已经对数据集进行了分词？如果是，请查看预分词数据集。

您想自己格式化数据集并手动选择要屏蔽的每个部分吗？如果是，请查看无模板数据集

您的数据集是否采用"对话"格式，包含 list[messages]？如果是，请查看对话数据集

您的数据集是否采用"指令"格式，包含 { instruction, response }？如果是，请查看指令数据集

如果您通过了流程图但没有找到匹配的，建议将数据集预处理为上述格式之一，或在 Github Discussion 上创建一个帖子。

您可以在每种方法内部或跨方法混合搭配，在各种数据集上训练模型。

当您想自带已分词的数据集时，我们建议使用此方法。

Axolotl 期望数据集有三个键：

确保在提示中添加 BOS/EOS token 并适当屏蔽。

此配置如下所示：

参考：预分词数据集文档。

当您想要对提示格式、特殊 token 和屏蔽进行精细控制，同时让 Axolotl 处理分词时，我们推荐此方法。如果您的数据集具有跨样本不同的独特提示，并且单一通用模板无法满足需求，这非常有用。

在下面的示例中，您可以看到没有适当的结构。同时，它非常灵活，因为对提示的外观没有任何限制。

每个提示必须有一个名为 segments 的键，它是 { text, label } 的列表。

参考：无模板文档。

对话消息是消息列表，通常包含 role 和 content 键。

有趣的事实：Axolotl 将"聊天"消息同义地称为对话消息，因为 FastChat 最初使用此术语构建了广泛使用的 fastchat 对话方法来格式化聊天消息，这早于 chat_templates 的创建。

当前最流行和便捷的推理方法是使用 chat_templates 来格式化提示。Axolotl 支持使用 chat_templates 进行训练，以确保模型在训练环境中的表现与推理环境相同。

以下是 chat_template 的快速概述：chat_template 是一个 Jinja2 模板，它将消息列表格式化为提示。

一个格式化为名为 ChatML 的流行模板的提示示例可以在下面看到：

单个提示（漂亮打印）：

ChatML 模板如下：

上述提示格式化到此模板将产生：

通过使用分隔符（<|im_start|> 和 <|im_end|>），提示分隔不同的发言者，这有助于模型识别哪个部分属于谁。

具有以下格式的较旧对话数据集被通俗地称为 sharegpt 数据集。

较新的对话数据集通常遵循 OpenAI 格式。

Axolotl 支持这两种格式，也允许自定义任何类型的键。

要正确使用此方法，确定三件事很重要：

您要使用哪个 chat_template？

数据集中的键是什么，可能的角色有哪些？例如，在 OpenAI 格式中，键分别是 messages、role 和 content，而可能的角色是 system、user 和 assistant。

您想屏蔽什么？例如，仅助手消息、仅最后一条消息，或什么都不屏蔽。

有很多 chat_template。Axolotl 支持常见的那些：支持的聊天模板。例如，要使用 ChatML，它将是 chat_template: chatml。

但是，也可以通过指定 chat_template: tokenizer_default 来使用 tokenizer 中已配置的模板。如果您想要回退（以防某些 tokenizer 没有预配置），您可以执行 chat_template: tokenizer_default_fallback_chatml 以在找不到 tokenizer 模板时回退到 ChatML 模板。

最后但同样强大的方法是自带模板。这可以通过以下方式设置：

我们目前默认使用 OpenAI 格式作为数据集键，所以如果那是您当前的数据集格式，这里没有什么要做的。

如果您的数据集格式不同，以下是您应该检查的键（及其默认值）：

在某些 chat_templates（例如 Gemma）中，角色被硬编码为 user 和 assistant。因此，您可能会发现有必要将数据集中的角色映射到这些角色。我们目前有一些适用于常见数据集的默认值，但如果您收到 KeyError，则需要为您的角色添加映射。以下是它的示例：

在上面的示例中，所有 gpt 和 model 值都转换为 assistant。所有 human 值都转换为 user。

chat_template 的常见用例是用于聊天消息，因此，屏蔽所有非助手消息是常见的。助手消息是指您希望模型学习的机器人消息。

要训练所有助手消息，您需要设置以下配置。

train_on_eos 配置意味着它将屏蔽所有非助手轮次的 EOS token。其他选项是：all 和 last 来选择要训练的 EOS。

也许，您想训练助手和旁白角色，您可以简单地将 narrator 添加到 roles_to_train 列表中。您还需要将其添加到上面的角色映射中。

由于 chat_templates 可能使用与 tokenizer 的 EOS 不同的硬编码 EOS/EOT token，强烈建议设置它们。例如，ChatML 使用 <|im_end|> 来结束轮次。

完成上述所有步骤后，您可以将所有这些配置组合在一起，为您的自定义数据集形成一个定制配置。

如果将此配置应用于上面的示例数据集，输出将如下所示（可以通过 axolotl preprocess config.yaml --debug 检索）：

第一个数字指的是标签，第二个指的是 token_id。例如，-100 标签出现在非助手部分，意味着它们在训练期间被屏蔽。对于助手部分，标签与 token_id 相同。

如果在预处理期间有很多无法找到内容 __ 边界的警告，请查看 chat_templates 的常见问题部分。

请参阅此处的文档。

指令数据集用于训练指令遵循模型，包含一个提示（包含指令）和单个响应。与可能是多轮的聊天数据集相比，指令数据集通常是单轮的。

一个示例是称为 Alpaca 的常见格式：

使用这些键，可以基于它构建提示。

可以如下配置：

Axolotl 支持多种指令数据集。所有这些都可以在指令数据集文档中找到，以及它们各自的类型和样本行格式。

由于指令格式的无数可能性，Axolotl 允许自定义您自己的指令格式，而无需直接深入代码。

在下面的示例中，使用样本行以 mistral_v1 格式输出。

配置设置 field_instruction 实际上名为 input，而 field_input 为空，因为我们在本示例中没有输入。通常，instruction 可以被认为是向模型提出的问题，input 是附加信息，output 是响应。不必有 input 或 system。最后，最重要的部分是了解您希望它看起来是什么格式，以及如何根据您的用例进行自定义。

参考：自定义指令提示格式文档。

由于有多种 RLHF 方法及其各自的数据集要求。请参阅 RLHF 文档了解更多详情。

**示例：**

示例 1 (json):
```json
{"text": "first row"}
{"text": "second row"}
...
```

示例 2 (yaml):
```yaml
pretraining_dataset: hf_org/name
```

示例 3 (yaml):
```yaml
pretraining_dataset:
  - path: json
    data_files:
      - A.jsonl
      - B.jsonl
      - C.jsonl
```

示例 4 (yaml):
```yaml
datasets:
  - path: hf_org/name
    type: completion
```

---

## 对话

**URL：** https://docs.axolotl.ai/docs/dataset-formats/conversation.html

**内容：**
- 对话
- chat_template
  - 从 sharegpt 迁移
  - 示例
    - 训练最后一条消息
    - 覆盖默认聊天模板
    - 使用带回退的默认聊天模板
    - 自定义 Jinja 模板
    - 使用 EOT 和 EOS 不同 token 的模板
    - 使用工具调用

聊天模板策略使用 jinja2 模板，将消息列表转换为提示。支持使用 tokenizer 的模板、支持的模板或自定义 jinja2。

有关完整配置和支持的模板，请参阅配置。

大多数配置可以如下调整：

我们建议检查以下示例以了解其他用例。

（传统）在 OpenAI 消息格式上使用 tokenizer_config.json 中的默认聊天模板，仅训练最后一条消息。

如果您收到类似"chat_template choice is tokenizer_default but tokenizer's chat_template is null."的错误，这意味着 tokenizer 没有默认的 chat_template。请按照下面的示例设置自定义 chat_template。

在 OpenAI 消息格式上使用 gemma 聊天模板覆盖 tokenizer_config.json 的聊天模板，训练所有助手消息。

如果您想使用内置的 chat_template，请使用 chat_template: tokenizer_default（这是默认设置）。

在 OpenAI 消息格式上使用 tokenizer_config.json 的聊天模板或 chatml 作为回退（如果前者的聊天模板不存在），训练所有助手消息。

在 OpenAI 消息格式上使用自定义 jinja 模板，训练所有助手消息。

请确保您的 tokenizer.eos_token 与模板中的 EOS（序列结束）token 相同。否则，请在 special_tokens: 下设置 eos_token。

有关训练 token 的"turn"、"last"和"all"选项的详细说明，请参阅配置文档。

使用 eot_tokens 要求 chat_template 中存在的每个 token 在 tokenizer 中都是单个 token。否则，tokenizer 将拆分 token 并导致意外行为。

您可以在 tokens: 下将这些 token 添加为新 token，或（推荐）通过 added_tokens_overrides: 覆盖未使用的 added_tokens。有关更多详细信息，请参阅配置。

如果 EOS token 仅出现在提示的末尾，则 train_on_eos: last 等同于 train_on_eos: turn。因此，通常您可以将它们保留为默认值并省略它们。

不是通过系统提示传递工具，另一种方法是将工具放在单独的列中，并通过 chat_template 加载，让模板动态构建它。

工具需要遵循 JSON schema。

如果您有同名但不同数据类型的工具参数（如 "time": string 和 "time": number），请将 arguments: 保存为 JSON 字符串，以防止数据集出现类型转换问题。

Llama4 的示例配置：

查看您正在使用的 chat_template 是否支持工具以及工具答案的预期角色。在上面的示例中，llama4 模板的工具答案预期在 tool 或 ipython 角色中。

（高级）使用精细的 token 和轮次控制在对话中训练

对于看起来像这样的数据样本：

配置将如下所示：

不必同时设置 message_field_training 和 message_field_training_detail。

（仅适用于 Qwen3 模板）启用推理拆分，其中推理从内容中拆分并作为单独的字段传递到模板中。

例如，内容可能如下所示：

拆分后，它将如下所示：

ShareGPT 已弃用！请查看 chat_template 部分。

**示例：**

示例 1 (json):
```json
{"messages": [{"role": "...", "content": "..."}, {"role": "...", "content": "..."}, ...]}
```

示例 2 (yaml):
```yaml
# 旧
chat_template: chatml
datasets:
  - path: ...
    type: sharegpt
    conversation: chatml

# 新（如果使用 tokenizer 的 chat_template）
datasets:
  - path: ...
    type: chat_template

    field_messages: conversations
    message_property_mappings:
      role: from
      content: value

# 新（如果设置新的 chat_template 如 chatml、gemma 等）
chat_template: chatml
datasets:
  - path: ...
    type: chat_template

    field_messages: conversations
    message_property_mappings:
      role: from
      content: value
```

示例 3 (yaml):
```yaml
datasets:
  - path: ...
    type: chat_template
    roles_to_train:
    train_on_eos:
```

示例 4 (yaml):
```yaml
chat_template: gemma # 这会覆盖 tokenizer 的 chat_template
datasets:
  - path: ...
    type: chat_template
    roles_to_train: ["assistant"]  # 默认值
```

---

## 预训练

**URL：** https://docs.axolotl.ai/docs/dataset-formats/pretraining.html

**内容：**
- 预训练

对于预训练，没有提示模板或角色。唯一需要的字段是 text：

Axolotl 通常将整个数据集加载到内存中。这对于大型数据集来说将是挑战性的。使用以下配置启用流式传输：

**示例：**

示例 1 (json):
```json
{"text": "first row"}
{"text": "second row"}
...
```

示例 2 (yaml):
```yaml
pretraining_dataset:
  - name:
    path:
    split:
    text_column: # 数据集中包含数据的列，通常是 `text`
    type: pretrain
    trust_remote_code:
    skip: # 从开头跳过的数据行数
```

---

## 无模板

**URL：** https://docs.axolotl.ai/docs/dataset-formats/template_free.html

**内容：**
- 无模板
- 背景
  - 屏蔽输入
  - 您可能不需要提示模板
  - input_output 格式
- 使用
  - 1. 准备数据
  - 2. 使用 type: input_output
  - 3. 检查提示

axolotl 最受欢迎的功能之一是设置以下配置值：

如果您声明数据集格式如 alpaca 或 chatml，axolotl 知道什么是输入（即人类）与什么是输出（即助手），并屏蔽输入标签，以便您的模型可以专注于预测输出。

但是，在很多情况下，您不想使用这些格式或模板之一。这是因为它们可能：

您可以通过使用 input_output 格式构建提示而不使用模板，方法是在配置文件中设置 type: input_output，如下所示：

与 type: completion（也是无模板的）不同，type: input_output 允许您屏蔽文本的某些部分。有关其工作原理的更多详细信息在下面描述。

这是您可以使用 input_output 格式的方式：

要使用 input_output 格式，请将数据按以下格式收集到 jsonl 文件中（下面是 output.jsonl` 文件的第一行，漂亮打印）：

当您想屏蔽一段文本以便模型不在其上训练时，设置 label:false。需要记住的一些事项：

[!重要] 1. EOS、BOS、空格、换行符等完全由您决定。Axolotl 按原样连接所有段。tokenizer 不会添加任何额外内容。注意我自己添加了空格、换行符、<s> (BOS) 和 </s> (EOS)。2. 确保检查具体化输出以验证提示是否按照您喜欢的方式组装。

让我们通过在 axolotl 配置中设置 type: input_output 来使用 output.jsonl 文件具体化数据：

您可以使用以下命令具体化数据。--debug 标志将打印 token 以及标签，以便您可以验证正确的项目正在被忽略：

格式是 decoded_token(label, token_id)，例如，<s>(1, 1) 意味着 token 是 <s>，标签是 1，token_id 是 1。当标签为 -100 时，该 token 在训练中被忽略。

这是检查具体化输出的另一种方法：

我们可以通过将标签与每个 token 进行比较来检查正确的 token 是否被忽略：

如果我们查看输入数据，上面的表格似乎是正确的！（下面重复了 jsonl 版本以供参考）：

**示例：**

示例 1 (yaml):
```yaml
train_on_inputs: false
```

示例 2 (yaml):
```yaml
train_on_inputs: false # 屏蔽数据的某些部分
datasets:
  - path: output.jsonl
    type: input_output  # 使用无模板提示构建
```

示例 3 (bash):
```bash
$ head -n1 output.jsonl | python -m json.tool
```

示例 4 (unknown):
```unknown
{
    "segments": [
        {
            "label": true,
            "text": "<s>Hello\n"
        },
        {
            "label": true,
            "text": "hi there!. "
        },
        {
            "label": false,
            "text": "goodbye "
        },
        {
            "label": true,
            "text": "farewell</s>"
        }
    ]
}
```

---

## 数据集格式

**URL：** https://docs.axolotl.ai/docs/dataset-formats/

**内容：**
- 数据集格式
- 预训练
  - 从 Hugging Face hub 数据集预训练
  - 从本地数据集文件预训练
  - 不使用流式预训练
  - 预训练数据集配置技巧
    - 设置 max_steps
    - Group_by_length
  - 参考
- 有监督微调 (SFT)

Axolotl 是一个训练框架，旨在通过简单地传递一个配置 yaml 文件，使训练过程既便捷又灵活。

由于 Axolotl 中有很多可用选项，本指南旨在简化用户体验，帮助选择合适的选项。

Axolotl 支持 3 种训练方法：预训练、有监督微调和基于偏好的后训练（如 DPO、ORPO、PRMs）。每种方法都有自己的数据集格式，将在下面描述。

本指南将主要以 JSONL 作为介绍。请参阅数据集加载文档了解如何从其他来源加载数据集。

对于 pretraining_dataset：具体请参阅预训练部分。

当目标是训练大规模文本语料库时，预训练是您的首选。由于这些数据集的规模，在开始训练之前下载整个数据集将非常耗时。Axolotl 支持流式传输，一次只加载批次到内存中。

预训练数据集的示例格式如下：

通常建议将数据集保存为 .jsonl，因为它具有灵活性和简单性。

Axolotl 支持从 Hugging Face hub 仓库或本地文件加载。

例如，要使用 Hugging Face 数据集 hf_org/name 进行训练，您可以传递以下配置：

给定几个语料库文件：A.jsonl、B.jsonl 和 C.jsonl，您的配置将如下所示：

虽然我们推荐 .jsonl，您也可以使用 Dataset.load_dataset 支持的其他格式（csv、parquet、arrow、SQL、Webdataset）

如果数据集较小并且可以完全加载到内存中，另一种运行预训练的方法是使用 completion 格式。这意味着整个数据集是预分词的，而不是在流式传输中按需分词。

这样做的一个好处是，分词可以单独在仅 CPU 的机器上执行，然后传输到 GPU 机器进行训练以节省成本。

仅对于 completion，如果文本超过上下文长度，Axolotl 会将其拆分为多个较小的提示。如果您有兴趣将此功能也用于 pretraining_dataset，请告诉我们或帮助提交 PR！

当对大型数据集使用流式传输时，Axolotl 不会预先知道数据集有多大，也不知道何时停止。

因此，有必要在配置中设置 max_steps: int 以运行预训练，以便 Axolotl 知道何时停止训练。

一个步骤等于 sequence_len * micro_batch_size * gradient_accumulation_steps * total_num_gpus 个 token。

如果从 Hugging Face hub 下载，建议关闭此选项，因为它会下载整个数据集，这可能非常大。

请参阅此处的文档。

有监督微调是训练模型响应指令或聊天输入的过程。

由于数据集格式多种多样，Axolotl 尝试支持公共数据集中可用的大多数格式。

Axolotl 提供了四种加载数据集的方法，但是，从您可用的数据集反向推导来确定使用哪种方法会更容易。

流程图如下：

您是否已经对数据集进行了分词？如果是，请查看预分词数据集。

您想自己格式化数据集并手动选择要屏蔽的每个部分吗？如果是，请查看无模板数据集

您的数据集是否采用"对话"格式，包含 list[messages]？如果是，请查看对话数据集

您的数据集是否采用"指令"格式，包含 { instruction, response }？如果是，请查看指令数据集

如果您通过了流程图但没有找到匹配的，建议将数据集预处理为上述格式之一，或在 Github Discussion 上创建一个帖子。

您可以在每种方法内部或跨方法混合搭配，在各种数据集上训练模型。

当您想自带已分词的数据集时，我们建议使用此方法。

Axolotl 期望数据集有三个键：

确保在提示中添加 BOS/EOS token 并适当屏蔽。

此配置如下所示：

参考：预分词数据集文档。

当您想要对提示格式、特殊 token 和屏蔽进行精细控制，同时让 Axolotl 处理分词时，我们推荐此方法。如果您的数据集具有跨样本不同的独特提示，并且单一通用模板无法满足需求，这非常有用。

在下面的示例中，您可以看到没有适当的结构。同时，它非常灵活，因为对提示的外观没有任何限制。

每个提示必须有一个名为 segments 的键，它是 { text, label } 的列表。

参考：无模板文档。

对话消息是消息列表，通常包含 role 和 content 键。

有趣的事实：Axolotl 将"聊天"消息同义地称为对话消息，因为 FastChat 最初使用此术语构建了广泛使用的 fastchat 对话方法来格式化聊天消息，这早于 chat_templates 的创建。

当前最流行和便捷的推理方法是使用 chat_templates 来格式化提示。Axolotl 支持使用 chat_templates 进行训练，以确保模型在训练环境中的表现与推理环境相同。

以下是 chat_template 的快速概述：chat_template 是一个 Jinja2 模板，它将消息列表格式化为提示。

一个格式化为名为 ChatML 的流行模板的提示示例可以在下面看到：

单个提示（漂亮打印）：

ChatML 模板如下：

上述提示格式化到此模板将产生：

通过使用分隔符（<|im_start|> 和 <|im_end|>），提示分隔不同的发言者，这有助于模型识别哪个部分属于谁。

具有以下格式的较旧对话数据集被通俗地称为 sharegpt 数据集。

较新的对话数据集通常遵循 OpenAI 格式。

Axolotl 支持这两种格式，也允许自定义任何类型的键。

要正确使用此方法，确定三件事很重要：

您要使用哪个 chat_template？

数据集中的键是什么，可能的角色有哪些？例如，在 OpenAI 格式中，键分别是 messages、role 和 content，而可能的角色是 system、user 和 assistant。

您想屏蔽什么？例如，仅助手消息、仅最后一条消息，或什么都不屏蔽。

有很多 chat_template。Axolotl 支持常见的那些：支持的聊天模板。例如，要使用 ChatML，它将是 chat_template: chatml。

但是，也可以通过指定 chat_template: tokenizer_default 来使用 tokenizer 中已配置的模板。如果您想要回退（以防某些 tokenizer 没有预配置），您可以执行 chat_template: tokenizer_default_fallback_chatml 以在找不到 tokenizer 模板时回退到 ChatML 模板。

最后但同样强大的方法是自带模板。这可以通过以下方式设置：

我们目前默认使用 OpenAI 格式作为数据集键，所以如果那是您当前的数据集格式，这里没有什么要做的。

如果您的数据集格式不同，以下是您应该检查的键（及其默认值）：

在某些 chat_templates（例如 Gemma）中，角色被硬编码为 user 和 assistant。因此，您可能会发现有必要将数据集中的角色映射到这些角色。我们目前有一些适用于常见数据集的默认值，但如果您收到 KeyError，则需要为您的角色添加映射。以下是它的示例：

在上面的示例中，所有 gpt 和 model 值都转换为 assistant。所有 human 值都转换为 user。

chat_template 的常见用例是用于聊天消息，因此，屏蔽所有非助手消息是常见的。助手消息是指您希望模型学习的机器人消息。

要训练所有助手消息，您需要设置以下配置。

train_on_eos 配置意味着它将屏蔽所有非助手轮次的 EOS token。其他选项是：all 和 last 来选择要训练的 EOS。

也许，您想训练助手和旁白角色，您可以简单地将 narrator 添加到 roles_to_train 列表中。您还需要将其添加到上面的角色映射中。

由于 chat_templates 可能使用与 tokenizer 的 EOS 不同的硬编码 EOS/EOT token，强烈建议设置它们。例如，ChatML 使用 <|im_end|> 来结束轮次。

完成上述所有步骤后，您可以将所有这些配置组合在一起，为您的自定义数据集形成一个定制配置。

如果将此配置应用于上面的示例数据集，输出将如下所示（可以通过 axolotl preprocess config.yaml --debug 检索）：

第一个数字指的是标签，第二个指的是 token_id。例如，-100 标签出现在非助手部分，意味着它们在训练期间被屏蔽。对于助手部分，标签与 token_id 相同。

如果在预处理期间有很多无法找到内容 __ 边界的警告，请查看 chat_templates 的常见问题部分。

请参阅此处的文档。

指令数据集用于训练指令遵循模型，包含一个提示（包含指令）和单个响应。与可能是多轮的聊天数据集相比，指令数据集通常是单轮的。

一个示例是称为 Alpaca 的常见格式：

使用这些键，可以基于它构建提示。

可以如下配置：

Axolotl 支持多种指令数据集。所有这些都可以在指令数据集文档中找到，以及它们各自的类型和样本行格式。

由于指令格式的无数可能性，Axolotl 允许自定义您自己的指令格式，而无需直接深入代码。

在下面的示例中，使用样本行以 mistral_v1 格式输出。

配置设置 field_instruction 实际上名为 input，而 field_input 为空，因为我们在本示例中没有输入。通常，instruction 可以被认为是向模型提出的问题，input 是附加信息，output 是响应。不必有 input 或 system。最后，最重要的部分是了解您希望它看起来是什么格式，以及如何根据您的用例进行自定义。

参考：自定义指令提示格式文档。

由于有多种 RLHF 方法及其各自的数据集要求。请参阅 RLHF 文档了解更多详情。

**示例：**

示例 1 (json):
```json
{"text": "first row"}
{"text": "second row"}
...
```

示例 2 (yaml):
```yaml
pretraining_dataset: hf_org/name
```

示例 3 (yaml):
```yaml
pretraining_dataset:
  - path: json
    data_files:
      - A.jsonl
      - B.jsonl
      - C.jsonl
```

示例 4 (yaml):
```yaml
datasets:
  - path: hf_org/name
    type: completion
```

---

## 数据集格式

**URL：** https://docs.axolotl.ai/docs/dataset-formats

**内容：**
- 数据集格式
- 预训练
  - 从 Hugging Face hub 数据集预训练
  - 从本地数据集文件预训练
  - 不使用流式预训练
  - 预训练数据集配置技巧
    - 设置 max_steps
    - Group_by_length
  - 参考
- 有监督微调 (SFT)

Axolotl 是一个训练框架，旨在通过简单地传递一个配置 yaml 文件，使训练过程既便捷又灵活。

由于 Axolotl 中有很多可用选项，本指南旨在简化用户体验，帮助选择合适的选项。

Axolotl 支持 3 种训练方法：预训练、有监督微调和基于偏好的后训练（如 DPO、ORPO、PRMs）。每种方法都有自己的数据集格式，将在下面描述。

本指南将主要以 JSONL 作为介绍。请参阅数据集加载文档了解如何从其他来源加载数据集。

对于 pretraining_dataset：具体请参阅预训练部分。

当目标是训练大规模文本语料库时，预训练是您的首选。由于这些数据集的规模，在开始训练之前下载整个数据集将非常耗时。Axolotl 支持流式传输，一次只加载批次到内存中。

预训练数据集的示例格式如下：

通常建议将数据集保存为 .jsonl，因为它具有灵活性和简单性。

Axolotl 支持从 Hugging Face hub 仓库或本地文件加载。

例如，要使用 Hugging Face 数据集 hf_org/name 进行训练，您可以传递以下配置：

给定几个语料库文件：A.jsonl、B.jsonl 和 C.jsonl，您的配置将如下所示：

虽然我们推荐 .jsonl，您也可以使用 Dataset.load_dataset 支持的其他格式（csv、parquet、arrow、SQL、Webdataset）

如果数据集较小并且可以完全加载到内存中，另一种运行预训练的方法是使用 completion 格式。这意味着整个数据集是预分词的，而不是在流式传输中按需分词。

这样做的一个好处是，分词可以单独在仅 CPU 的机器上执行，然后传输到 GPU 机器进行训练以节省成本。

仅对于 completion，如果文本超过上下文长度，Axolotl 会将其拆分为多个较小的提示。如果您有兴趣将此功能也用于 pretraining_dataset，请告诉我们或帮助提交 PR！

当对大型数据集使用流式传输时，Axolotl 不会预先知道数据集有多大，也不知道何时停止。

因此，有必要在配置中设置 max_steps: int 以运行预训练，以便 Axolotl 知道何时停止训练。

一个步骤等于 sequence_len * micro_batch_size * gradient_accumulation_steps * total_num_gpus 个 token。

如果从 Hugging Face hub 下载，建议关闭此选项，因为它会下载整个数据集，这可能非常大。

请参阅此处的文档。

有监督微调是训练模型响应指令或聊天输入的过程。

由于数据集格式多种多样，Axolotl 尝试支持公共数据集中可用的大多数格式。

Axolotl 提供了四种加载数据集的方法，但是，从您可用的数据集反向推导来确定使用哪种方法会更容易。

流程图如下：

您是否已经对数据集进行了分词？如果是，请查看预分词数据集。

您想自己格式化数据集并手动选择要屏蔽的每个部分吗？如果是，请查看无模板数据集

您的数据集是否采用"对话"格式，包含 list[messages]？如果是，请查看对话数据集

您的数据集是否采用"指令"格式，包含 { instruction, response }？如果是，请查看指令数据集

如果您通过了流程图但没有找到匹配的，建议将数据集预处理为上述格式之一，或在 Github Discussion 上创建一个帖子。

您可以在每种方法内部或跨方法混合搭配，在各种数据集上训练模型。

当您想自带已分词的数据集时，我们建议使用此方法。

Axolotl 期望数据集有三个键：

确保在提示中添加 BOS/EOS token 并适当屏蔽。

此配置如下所示：

参考：预分词数据集文档。

当您想要对提示格式、特殊 token 和屏蔽进行精细控制，同时让 Axolotl 处理分词时，我们推荐此方法。如果您的数据集具有跨样本不同的独特提示，并且单一通用模板无法满足需求，这非常有用。

在下面的示例中，您可以看到没有适当的结构。同时，它非常灵活，因为对提示的外观没有任何限制。

每个提示必须有一个名为 segments 的键，它是 { text, label } 的列表。

参考：无模板文档。

对话消息是消息列表，通常包含 role 和 content 键。

有趣的事实：Axolotl 将"聊天"消息同义地称为对话消息，因为 FastChat 最初使用此术语构建了广泛使用的 fastchat 对话方法来格式化聊天消息，这早于 chat_templates 的创建。

当前最流行和便捷的推理方法是使用 chat_templates 来格式化提示。Axolotl 支持使用 chat_templates 进行训练，以确保模型在训练环境中的表现与推理环境相同。

以下是 chat_template 的快速概述：chat_template 是一个 Jinja2 模板，它将消息列表格式化为提示。

一个格式化为名为 ChatML 的流行模板的提示示例可以在下面看到：

单个提示（漂亮打印）：

ChatML 模板如下：

上述提示格式化到此模板将产生：

通过使用分隔符（<|im_start|> 和 <|im_end|>），提示分隔不同的发言者，这有助于模型识别哪个部分属于谁。

具有以下格式的较旧对话数据集被通俗地称为 sharegpt 数据集。

较新的对话数据集通常遵循 OpenAI 格式。

Axolotl 支持这两种格式，也允许自定义任何类型的键。

要正确使用此方法，确定三件事很重要：

您要使用哪个 chat_template？

数据集中的键是什么，可能的角色有哪些？例如，在 OpenAI 格式中，键分别是 messages、role 和 content，而可能的角色是 system、user 和 assistant。

您想屏蔽什么？例如，仅助手消息、仅最后一条消息，或什么都不屏蔽。

有很多 chat_template。Axolotl 支持常见的那些：支持的聊天模板。例如，要使用 ChatML，它将是 chat_template: chatml。

但是，也可以通过指定 chat_template: tokenizer_default 来使用 tokenizer 中已配置的模板。如果您想要回退（以防某些 tokenizer 没有预配置），您可以执行 chat_template: tokenizer_default_fallback_chatml 以在找不到 tokenizer 模板时回退到 ChatML 模板。

最后但同样强大的方法是自带模板。这可以通过以下方式设置：

我们目前默认使用 OpenAI 格式作为数据集键，所以如果那是您当前的数据集格式，这里没有什么要做的。

如果您的数据集格式不同，以下是您应该检查的键（及其默认值）：

在某些 chat_templates（例如 Gemma）中，角色被硬编码为 user 和 assistant。因此，您可能会发现有必要将数据集中的角色映射到这些角色。我们目前有一些适用于常见数据集的默认值，但如果您收到 KeyError，则需要为您的角色添加映射。以下是它的示例：

在上面的示例中，所有 gpt 和 model 值都转换为 assistant。所有 human 值都转换为 user。

chat_template 的常见用例是用于聊天消息，因此，屏蔽所有非助手消息是常见的。助手消息是指您希望模型学习的机器人消息。

要训练所有助手消息，您需要设置以下配置。

train_on_eos 配置意味着它将屏蔽所有非助手轮次的 EOS token。其他选项是：all 和 last 来选择要训练的 EOS。

也许，您想训练助手和旁白角色，您可以简单地将 narrator 添加到 roles_to_train 列表中。您还需要将其添加到上面的角色映射中。

由于 chat_templates 可能使用与 tokenizer 的 EOS 不同的硬编码 EOS/EOT token，强烈建议设置它们。例如，ChatML 使用 <|im_end|> 来结束轮次。

完成上述所有步骤后，您可以将所有这些配置组合在一起，为您的自定义数据集形成一个定制配置。

如果将此配置应用于上面的示例数据集，输出将如下所示（可以通过 axolotl preprocess config.yaml --debug 检索）：

第一个数字指的是标签，第二个指的是 token_id。例如，-100 标签出现在非助手部分，意味着它们在训练期间被屏蔽。对于助手部分，标签与 token_id 相同。

如果在预处理期间有很多无法找到内容 __ 边界的警告，请查看 chat_templates 的常见问题部分。

请参阅此处的文档。

指令数据集用于训练指令遵循模型，包含一个提示（包含指令）和单个响应。与可能是多轮的聊天数据集相比，指令数据集通常是单轮的。

一个示例是称为 Alpaca 的常见格式：

使用这些键，可以基于它构建提示。

可以如下配置：

Axolotl 支持多种指令数据集。所有这些都可以在指令数据集文档中找到，以及它们各自的类型和样本行格式。

由于指令格式的无数可能性，Axolotl 允许自定义您自己的指令格式，而无需直接深入代码。

在下面的示例中，使用样本行以 mistral_v1 格式输出。

配置设置 field_instruction 实际上名为 input，而 field_input 为空，因为我们在本示例中没有输入。通常，instruction 可以被认为是向模型提出的问题，input 是附加信息，output 是响应。不必有 input 或 system。最后，最重要的部分是了解您希望它看起来是什么格式，以及如何根据您的用例进行自定义。

参考：自定义指令提示格式文档。

由于有多种 RLHF 方法及其各自的数据集要求。请参阅 RLHF 文档了解更多详情。

**示例：**

示例 1 (json):
```json
{"text": "first row"}
{"text": "second row"}
...
```

示例 2 (yaml):
```yaml
pretraining_dataset: hf_org/name
```

示例 3 (yaml):
```yaml
pretraining_dataset:
  - path: json
    data_files:
      - A.jsonl
      - B.jsonl
      - C.jsonl
```

示例 4 (yaml):
```yaml
datasets:
  - path: hf_org/name
    type: completion
```

---

## 指令微调

**URL：** https://docs.axolotl.ai/docs/dataset-formats/inst_tune.html

**内容：**
- 指令微调
- alpaca
- jeopardy
- oasst
- gpteacher
- reflection
- explainchoice
- concisechoice
- summarizetldr
- alpaca_chat

instruction; input(可选)

instruction; input(可选)

带反思的 instruction; input(可选)

question, choices, (solution OR explanation)

question, choices, (solution OR explanation)

alpaca chat 的基本指令

alpaca chat 的问答

alpaca chat 的问答，用于简洁答案

alpaca chat 的问答，用于 load_camel_ai

支持包含系统提示的 open orca 数据集，instruct

从文章中进行上下文问答

上下文问答（备选）

从文章中进行上下文问答，对于上下文中没有答案的情况有默认响应

instruction 和 revision

instruction，添加额外的 eos token

对于为指令目的预处理的数据集：

您可以在 YAML 配置中使用此示例：

在此处查看完整的配置选项。

**示例：**

示例 1 (json):
```json
{"instruction": "...", "input": "...", "output": "..."}
```

示例 2 (json):
```json
{"question": "...", "category": "...", "answer": "..."}
```

示例 3 (json):
```json
{"INSTRUCTION": "...", "RESPONSE": "..."}
```

示例 4 (json):
```json
{"instruction": "...", "input": "...", "response": "..."}
```

---

## 逐步监督格式

**URL：** https://docs.axolotl.ai/docs/dataset-formats/stepwise_supervised.html

**内容：**
- 逐步监督格式
- 逐步监督
  - 示例

逐步监督格式专为思维链 (COT) 推理数据集设计，其中每个示例包含多个完成步骤和每个步骤的偏好标签。

这是一个逐步监督数据集条目的简单示例：

**示例：**

示例 1 (json):
```json
{
  "prompt": "Which number is larger, 9.8 or 9.11?",
  "completions": [
    "The fractional part of 9.8 is 0.8, while the fractional part of 9.11 is 0.11.",
    "Since 0.11 is greater than 0.8, the number 9.11 is larger than 9.8."
  ],
  "labels": [true, false]
}
```

---
