# Deepspeed - Tutorials

**页数：** 59

---

## DeepNVMe

**URL:** https://www.deepspeed.ai/tutorials/deepnvme/

**目录：**
- DeepNVMe
    - 目录
- 要求
- 创建 DeepNVMe 句柄
- 使用 DeepNVMe 句柄
  - 阻塞式文件写入
  - 非阻塞式文件写入
  - 并行文件写入
  - 固定张量
- 整合使用

本教程将展示如何使用 DeepNVMe 在持久存储和驻留在主机或设备内存中的张量之间进行数据传输。DeepNVMe 通过基于非易失性内存高速（NVMe）固态硬盘（SSD）、Linux 异步 I/O（libaio）和 NVIDIA Magnum IOTM GPUDirect(R) Storage（GDS）构建的强大优化，提高深度学习应用中 I/O 操作的性能和效率。

确保你的环境已正确配置以使用 DeepNVMe。首先，你需要安装 DeepSpeed 版本 >= 0.15.0。接下来，确保 DeepNVMe 操作符在 DeepSpeed 安装中可用。async_io 操作符是任何 DeepNVMe 功能所必需的，而 gds 操作符仅用于 GDS 功能。你可以通过检查 ds_report 的输出来确认每个操作符的可用性，以检查兼容状态是否为 [OKAY]。下面是 ds_report 输出的片段，确认 async_io 和 gds 操作符的可用性。

如果 async_io 操作符不可用，你需要为你的 Linux 发行版安装适当的 libaio 库二进制文件。例如，Ubuntu 用户需要运行 apt install libaio-dev。通常，你应该仔细检查 ds_report 输出以获取有用的提示，例如：

要启用 gds 操作符，你需要按照裸机系统或 Azure VM（即将推出）的相应指南安装 NVIDIA GDS。

DeepNVMe 功能可以通过两个抽象访问：aio_handle 和 gds_handle。aio_handle 可用于主机和设备张量，而 gds_handle 仅适用于 CUDA 张量，但效率更高。使用 DeepNVMe 的第一步是创建所需的句柄。aio_handle 需要 async_io 操作符，而 gds_handle 需要 async_io 和 gds 操作符。以下代码片段分别说明了 aio_handle 和 gds_handle 的创建。

为简单起见，上面的示例使用默认参数说明句柄创建。我们期望使用默认参数创建的句柄在大多数环境中提供良好的性能。但是，你可以在下面查看高级句柄创建。

aio_handle 和 gds_handle 提供相同的 API，用于将张量存储到文件或从文件加载张量。这些 API 的一个共同特点是，它们将要执行 I/O 操作的张量和文件路径作为参数。为获得最佳性能，应使用固定的设备或主机张量进行 I/O 操作（详见此处）。为简洁起见，本教程将使用 aio_handle 进行说明，但请记住 gds_handle 的工作方式类似。

你可以在 Python shell 中通过对 aio_handle 对象使用 tab 补全来查看可用的 API。这通过 h.. 的 tab 补全来说明。

用于执行 I/O 操作的感兴趣的 API 是那些带有 pread 和 pwrite 子字符串的 API。为简洁起见，我们将重点介绍文件写入 API，即 sync_pwrite、async_pwrite 和 pwrite。我们将只讨论 sync_pwrite 和 async_pwrite，因为它们是 pwrite 的特化。

sync_pwrite 提供 Python 文件写入的标准阻塞语义。下面的示例说明使用 sync_pwrite 将 1GB CUDA 张量存储到本地 NVMe 文件。

DeepNVMe 的一个重要优化是非阻塞 I/O 语义，它使 Python 线程能够将计算与 I/O 操作重叠。async_pwrite 为文件写入提供非阻塞语义。Python 线程稍后可以使用 wait() 与 I/O 操作同步。async_write 还可用于提交多个连续的非阻塞 I/O 操作，然后可以使用单个 wait() 进行阻塞。下面的示例说明使用 async_pwrite 将 1GB CUDA 张量存储到本地 NVMe 文件。

非阻塞 I/O 操作警告：为避免数据竞争和损坏，必须仔细使用 .wait() 来序列化源张量的写入和目标张量的读取。例如，在非阻塞文件写入期间以下更新 t 是不安全的，可能会损坏 /local_nvme/test_1GB.pt。

类似的安全问题适用于在没有 .wait() 同步的情况下读取非阻塞文件读取的目标张量。

DeepNVMe 的一个重要优化是能够并行化单个 I/O 操作。此优化通过在构造 DeepNVMe 句柄时指定所需的并行度来启用。使用该句柄的后续 I/O 操作会自动在请求的主机或设备线程数上并行化（视情况而定）。I/O 并行性可与阻塞或非阻塞 I/O API 组合使用。下面的示例说明使用 async_pwrite 进行 4 路并行文件写入。请注意使用 intra_op_parallelism 参数在句柄创建时指定所需的并行度。

DeepNVMe 优化的一个关键部分是使用直接内存访问（DMA）进行 I/O 操作，这需要固定主机或设备张量。要固定主机张量，你可以使用 Pytorch 或 DeepSpeed Accelerators 提供的机制。以下示例说明将固定的 CPU 张量写入本地 NVMe 文件。

另一方面，gds_handle 提供 new_pinned_device_tensor() 和 pin_device_tensor() 函数用于固定 CUDA 张量。以下示例说明将固定的 CUDA 张量写入本地 NVMe 文件。

我们希望上述材料能帮助你开始使用 DeepNVMe。你还可以使用以下链接在真实的深度学习应用中查看 DeepNVMe 的使用。

本教程通过 Guanhua Wang、Masahiro Tanaka 和 Stas Bekman 的反馈得到了显著改进。

使用 DeepNVMe 实现峰值 I/O 性能需要仔细配置句柄创建。特别是，aio_handle 和 gds_handle 构造函数的参数对性能至关重要，因为它们决定了 DeepNVMe 与底层存储子系统（即 libaio、GDS、PCIe 和 SSD）交互的效率。为方便起见，我们使使用默认参数值创建句柄成为可能，这将在大多数场景中提供不错的性能。但是，在环境中挤出每个可用的性能可能需要调整构造函数参数，即 block_size、queue_depth、single_submit、overlap_events 和 intra_op_parallelism。aio_handle 构造函数参数和默认值如下所示：

如前所述，为目标工作负载或环境实现峰值 DeepNVMe 性能需要使用优化配置的 aio_handle 或 gds_handle 句柄。为方便配置，我们提供了一个名为 ds_nvme_tune 的实用程序来自动发现最佳 DeepNVMe 配置。ds_nvme_tune 自动探索用户指定或默认的配置空间，并推荐提供最佳读取和写入性能的选项。以下是使用 ds_nvme_tune 调整 GPU 内存和挂载在 /local_nvme 的本地 NVVMe SSD 之间的 aio_handle 数据传输的示例。此示例使用 ds_nvme_tune 的默认配置空间进行调整。

上述调整在配备两个 NVIDIA A6000-48GB GPU、252GB DRAM 和 CS3040 NVMe 2TB SDD 的 Lambda 工作站上执行，其峰值读取和写入速度分别为 5.6 GB/s 和 4.3 GB/s。调整需要大约四分半钟。根据结果，可以期望通过使用如下配置的 aio_handle 实现分别为 3.69 GB/sec 和 3.18 GB/sec 的读取和写入传输速度。

可以通过普通的 -h 或 --help 获取 ds_nvme_tune 的完整命令行选项。

为方便起见，我们提供 DeepNVMe API 的列表和简要描述。

以下函数用于 aio_handle 和 gds_handle 的 I/O 操作。

以下函数仅适用于 gds_handle

以下 API 可用于探测句柄配置。

更新日期：2025 年 11 月 5 日

**示例：**

示例 1 (unknown):
```unknown
[WARNING]  async_io requires the dev libaio .so object and headers but these were not found.
[WARNING]  async_io: please install the libaio-dev package with apt
[WARNING]  If libaio is already installed (perhaps from source), try setting the CFLAGS and LDFLAGS environment variables to where it can be found.
```

示例 2 (python):
```python
### Create aio_handle
from deepspeed.ops.op_builder import AsyncIOBuilder
aio_handle = AsyncIOBuilder().load().aio_handle()
```

示例 3 (python):
```python
### Create gds_handle
from deepspeed.ops.op_builder import GDSBuilder
gds_handle = GDSBuilder().load().gds_handle()
```

示例 4 (python):
```python
>python
Python 3.10.12 (main, Jul 29 2024, 16:56:48) [GCC 11.4.0] on linux
Type "help", "copyright", "credits" or "license" for more information.
>>> from deepspeed.ops.op_builder import AsyncIOBuilder
>>> h = AsyncIOBuilder().load().aio_handle()
>>> h.
h.async_pread(             h.free_cpu_locked_tensor(  h.get_overlap_events(      h.get_single_submit(       h.new_cpu_locked_tensor(   h.pwrite(                  h.sync_pread(              h.wait(
h.async_pwrite(            h.get_block_size(          h.get_queue_depth(         h.get_intra_op_parallelism(        h.pread(                   h.read(                    h.sync_pwrite(             h.write(
```

---

## DeepSpeed 数据效率：可组合库，更好地利用数据、提高训练效率并改善模型质量

**URL:** https://www.deepspeed.ai/tutorials/data-efficiency

**目录：**
- DeepSpeed 数据效率：可组合库，更好地利用数据、提高训练效率并改善模型质量
    - 目录
- 1. 课程学习
  - 1.1 什么是课程学习
  - 1.2 何时使用课程学习
  - 1.3 如何使用课程学习
    - 1.3.1 GPT-3 和 BERT 预训练
    - 1.3.2 GPT-2 微调
- 2. 随机分层标记丢弃（random-LTD）
  - 2.1 什么是 random-LTD

什么是 DeepSpeed 数据效率：DeepSpeed 数据效率是一个专门构建的库，旨在更好地利用数据、提高训练效率并改善模型质量。

为什么使用 DeepSpeed 数据效率：DeepSpeed 数据效率提供新颖的数据效率技术，以实现更好的训练效率和/或更好的模型质量。DeepSpeed 数据效率考虑了可扩展性、灵活性和可组合性，使定制技术、将技术应用于各种训练任务以及组合多种技术变得更加容易。我们强烈建议你也阅读我们的博客，以了解更多（在高层面上）为什么我们构建 DeepSpeed 数据效率以及它为用户提供了什么好处。更多技术细节可以在我们的论文中找到，"Random-LTD: Random and Layerwise Token Dropping Brings Efficient Training for Large-scale Transformers" 描述了 random-LTD 技术，以及"DeepSpeed Data Efficiency: Improving Deep Learning Model Quality and Training Efficiency via Efficient Data Sampling and Routing" 描述了课程学习技术和整体 DeepSpeed 数据效率框架。

如何使用 DeepSpeed 数据效率：在以下教程中，前两个部分将描述库支持的数据效率技术。第三部分将描述如何组合这两种技术以实现更好的训练效率/模型质量。

课程学习（由 Yoshua Bengio 等人提出）旨在通过在训练期间较早地呈现相对更容易或更简单的示例来提高训练收敛速度。构建课程学习解决方案通常需要两个组件：难度指标（即，如何量化每个数据样本的难度）和步调函数（即，如何在采样下一个训练数据批次时确定课程难度范围）。

课程学习已成功应用于各种训练任务（例如参见这篇综述论文），去年我们还发布了一种特定的课程学习技术（序列长度预热）用于 GPT 风格模型预训练（参见我们在 NeurIPS 2022 发表的论文"The Stability-Efficiency Dilemma: Investigating Sequence Length Warmup for Training GPT Models"中的技术细节以及此旧版课程学习功能的教程）。DeepSpeed 数据效率中的这个新通用课程学习库使用户能够以最大的可扩展性将课程学习应用于他们的模型：用户可以轻松地根据各种可定制策略分析、索引和采样他们的训练数据。使用此库，我们能够探索 GPT-3 和 BERT 预训练的不同 CL 策略，并识别出最佳解决方案，在保持相似模型质量的同时提供高达 1.5 倍的数据节省。

我们 Megatron-DeepSpeed 仓库中的 examples_deepspeed/data_efficiency 目录包括我们如何将课程学习应用于 GPT-3 和 BERT 预训练的示例。有 3 个步骤：数据分析、预训练和评估/微调。

数据分析：课程学习需要在预训练之前进行数据分析，计算每个数据样本的难度（基于用户提供的指标），并建立将难度值映射到相应数据样本的索引。（有例外：例如基于截断的序列长度指标可以通过数据后处理实现，无需数据分析。）我们提供数据分析器来执行离线仅 CPU 的数据分析。

examples_deepspeed/data_efficiency/gpt/ds_analyze_*.sh 和 examples_deepspeed/data_efficiency/bert/ds_analyze_*.sh 是 GPT-3 和 BERT 数据分析的示例脚本。我们的数据分析器采用简单的 Map-Reduce 方案。首先，在 Map 阶段，ds_analyze_*_data_map.sh 用于分割数据集并计算每个数据样本的难度值。用户需要提供一个函数来计算指标（我们在 examples_deepspeed/data_efficiency/analyze_data.py 中实现了我们的函数）、原始训练数据集以及其他配置，如 CPU 节点数和每节点线程数。然后数据分析器将根据工作者数量自动分割数据集，以批处理方式计算难度值，并将结果写入两个索引：一个索引将每个数据样本映射到其难度值，另一个索引将每个不同的难度值映射到相应的样本。其次，在 Reduce 阶段，ds_analyze_*_data_reduce.sh 用于合并所有工作者生成的索引文件。需要注意的一点是，为了通过分布实现加速但仍能合并所有输出，Map 阶段可能会生成大量输出文件，这与 CPU 节点数、每节点线程数和可能的指标值数量成正比。因此，为避免生成过多的输出文件，我们建议从较少的节点/线程开始（我们在输出日志中提供估计所需时间，供用户判断是否要增加工作者数量），并且我们建议在设计难度指标时限制可能的难度值数量（我们的经验表明，几千个不同的值已经足够享受课程学习的好处）。

预训练 examples_deepspeed/data_efficiency/gpt/pretrain 和 examples_deepspeed/data_efficiency/bert/pretrain 包括带有课程学习功能的示例预训练脚本。在预训练期间启用课程学习需要进行几项更改：(1) 用户需要提供包含课程学习配置的 DeepSpeed json 配置文件（详见配置列表）。我们在 examples_deepspeed/data_efficiency/gpt/pretrain/ds_pretrain_gpt_1.3B_dense_run.sh 和 examples_deepspeed/data_efficiency/bert/pretrain/ds_pretrain_bert_336M_run.sh 中提供经过测试的示例配置。(2) 通过 deepspeed.initialize 初始化 DeepSpeed 引擎时，用户需要提供训练数据集并使用初始化返回的数据加载器（此数据加载器包含课程学习功能）。我们在 megatron/training.py 函数 setup_model_and_optimizer 中提供此更改的示例实现。(3) 如果课程学习指标需要数据后处理（如基于截断的序列长度），用户需要使用 DeepSpeed 引擎的 set_data_post_process_func API 提供后处理函数。我们在 megatron/training.py、pretrain_bert.py 和 pretrain_gpt.py 中提供此更改的示例实现。(4) 如果课程学习指标需要自定义调度策略（步调函数），用户需要使用 DeepSpeed 引擎的 set_custom_curriculum_learning_schedule API 提供在训练期间更新最大接受难度的函数。DeepSpeed 引擎将向此回调函数提供全局训练步骤输入。

评估/微调 examples_deepspeed/data_efficiency/gpt/eval/ 和 examples_deepspeed/data_efficiency/bert/finetune 包括 GPT-3 模型的零样本/少样本评估和 BERT 模型微调的示例脚本。如果你按照我们的示例脚本执行预训练/评估/微调，我们的论文包括参考评估/微调结果。

我们 DeepSpeedExamples 仓库中的 data_efficiency/gpt_finetuning 目录包括我们如何将课程学习应用于 GPT-2 微调的示例。data_efficiency/gpt_finetuning/finetune/ds_finetune_gpt2_run.sh 是示例微调脚本。对于需要数据分析的 CL 指标（例如词汇稀有度指标），你需要首先使用 data_efficiency/gpt_finetuning/finetune/ds_analyze_gpt_data_* 来分析和索引数据集，类似于上面 1.3.1 中描述的 GPT-3 预训练情况。

Random-LTD 是一种应用于每一层的高效标记丢弃方法，具有随机分配。具体而言，对于每一层，与基准相比，random-LTD 随机选择标记子集并将其输入到 transformer 层。然后，我们将 transformer 层的输出与丢弃的标记结合以恢复完整序列长度。因此，下一层仍然接收完整序列并可以重复此过程。有关更多技术细节，请阅读我们的 random-LTD 论文。

当你想要预训练/微调基于 transformer 的模型时，尝试 random-LTD 总是个好主意，因为在相同的计算成本下，它可以比标准基准训练实现更好的性能。如果你的资源有限，random-LTD 可以以高达 33.3% 的理论成本节省和高达 25.6% 的实际时间节省实现与原始基准方法相似的精度。特别是，如果你需要训练一个层数 >=24 且序列长度 >=2048 的更大模型，我们的方法将比基准高效得多。

我们 Megatron-DeepSpeed 仓库中的 examples_deepspeed/data_efficiency 目录包括我们如何将 random-LTD 应用于 GPT-3 和 BERT 预训练的示例。

examples_deepspeed/data_efficiency/gpt/pretrain 和 examples_deepspeed/data_efficiency/bert/pretrain 包括带有 random-LTD 功能的示例预训练脚本。在预训练期间启用 random-LTD 需要进行几项更改：(1) 用户需要提供包含 random-LTD 配置的 DeepSpeed json 配置文件（详见配置列表）。我们在 examples_deepspeed/data_efficiency/gpt/pretrain/ds_pretrain_gpt_1.3B_dense_run.sh 和 examples_deepspeed/data_efficiency/bert/pretrain/ds_pretrain_bert_336M_dense_run.sh 中提供经过测试的示例配置。(2) 通过 deepspeed.initialize 初始化 DeepSpeed 引擎后，用户需要使用 convert_to_random_ltd API 转换和包装模型层以启用 random-LTD 功能。我们在 megatron/training.py 函数 setup_model_and_optimizer 中提供此更改的示例实现。(3) 为了让 random-LTD 理解 forward 函数的输入参数映射，用户需要将所有输入参数（hidden_states 输入除外）更改为关键字/命名参数。例如，在 megatron/model/transformer.py 中，我们将 forward 函数从 def forward(self, hidden_states, attention_mask, encoder_output=None, enc_dec_attn_mask=None, layer_past=None, get_key_value=False): 更改为 def forward(self, hidden_states, attention_mask=None, encoder_output=None, enc_dec_attn_mask=None, layer_past=None, get_key_value=False):。(4) 保存模型检查点时，（特别是如果状态字典具有非传统结构）用户需要使用 remove_random_ltd_state_dict API 将 random-LTD 包装的层转换回原始模型层。我们在 megatron/model/language_model.py 中提供此更改的示例实现。

有关预训练模型的评估/微调，请参阅上一节关于如何使用我们的示例脚本。

我们 DeepSpeedExamples 仓库中的 data_efficiency 目录包括我们如何将 random-LTD 应用于 GPT-2 和 ViT 微调的示例。

就像预训练一样，启用 random-LTD 进行微调也需要类似的更改：(1) DeepSpeed json 配置文件。(2) 使用 convert_to_random_ltd API 转换和包装模型层。(3) 保存模型检查点时，使用 remove_random_ltd_state_dict API 将 random-LTD 包装的层转换回原始模型层。

可以通过以下方式运行我们的 GPT 微调示例：

参考最终结果是：

可以通过以下方式运行我们的 ViT 微调示例：

参考最终结果是：

我们 Megatron-DeepSpeed 仓库中的 examples_deepspeed/data_efficiency 目录包括我们如何组合课程学习 random-LTD 并将它们都应用于 GPT-3 和 BERT 预训练的示例。

所需的更改与前两节描述的相同，因为 DeepSpeed 数据效率已经处理了组合这两种技术时的复杂性。但是，需要注意的一点是，由于 random-LTD 和某些课程学习指标都会更改序列长度，因此可能需要一些额外的代码来计算每步的有效序列长度。我们在 megatron/training.py 函数 train 中提供此更改的示例实现，我们在其中计算 actual_seq_length。

我们 DeepSpeedExamples 仓库中的 data_efficiency/gpt_finetuning 目录包括我们如何为 GPT-2 微调组合课程学习 random-LTD 的示例。data_efficiency/gpt_finetuning/finetune/ds_finetune_gpt2_run.sh 是示例微调脚本。

更新日期：2025 年 11 月 5 日

**示例：**

示例 1 (unknown):
```unknown
DeepSpeedExamples/data_efficiency/gpt_finetuning$ pip install -r requirement.txt
DeepSpeedExamples/data_efficiency/gpt_finetuning$ bash ./bash_script/run_base_random_ltd.sh
DeepSpeedExamples/data_efficiency/gpt_finetuning$ bash ./bash_script/run_medium_random_ltd.sh
```

示例 2 (unknown):
```unknown
For run_base_random_ltd.sh:
End of training epoch 3 step 1344 consumed_token 2148032 best perplexity 22.552324221233757 time 0.17486039188173083 hr

For run_medium_random_ltd.sh:
End of training epoch 3 step 1373 consumed_token 2147024 best perplexity 17.332243199130996 time 0.4661190489927928 hr
```

示例 3 (unknown):
```unknown
DeepSpeedExamples/data_efficiency/vit_finetuning$ pip install -r requirement.txt
DeepSpeedExamples/data_efficiency/vit_finetuning$ bash ./bash_script/run_cifar.sh
DeepSpeedExamples/data_efficiency/vit_finetuning$ bash ./bash_script/run_imagenet.sh
```

示例 4 (unknown):
```unknown
For run_cifar.sh:
13 epoch at time 480.6546013355255s | reserved_length 197
iter 5474 | LR [0.0001]| val_acc 97.97000122070312 | layer_token 305784192
```

---

## NLG 模型的混合专家

**URL:** https://www.deepspeed.ai/tutorials/mixture-of-experts-nlg

**目录：**
- NLG 模型的混合专家
    - 目录
- 1. 安装
- 2. 训练 NLG+MoE 模型
  - 2.1. 对模型的更改
  - 2.2. 预训练标准 MoE 模型
  - 2.3. 预训练 PR-MoE 模型
  - 2.4. 使用缩小的模型尺寸训练 MoS

在本教程中，我们介绍如何将 DeepSpeed 混合专家（MoE）应用于 NLG 模型，这可以将训练成本降低 5 倍，并将 MoE 模型尺寸缩小 3 倍（详见我们的博客）。我们使用 Megatron-LM 框架中的 GPT-3 类似模型作为示例。在阅读本教程之前，我们建议先阅读关于混合专家和 Megatron-LM GPT 预训练的教程。

你需要安装 DeepSpeed v0.6.0 或更高版本才能使用 MoE 功能。NLG 模型的 MoE 示例位于 Megatron-DeepSpeed 仓库的 MoE 文件夹中。

要将 MoE 应用于 GPT 风格的模型，我们在 Megatron 框架中进行了一些更改，主要在 megatron/model/ 中，我们将 MoE 层添加到模型中。

我们在 examples_deepspeed/MoE 下提供了示例训练脚本，我们在博客中使用这些脚本进行实验。标准 MoE 模型有一些新的超参数：

--num-experts：每个 MoE 层的专家数量。在我们的实验中，我们将其设置为 128。更多的专家数量往往提供更好的收敛性，但收益递减。

--moe-expert-parallel-size：MoE 专家并行的程度。换句话说，每个 GPU 上将有 num-experts/moe-expert-parallel-size 个专家。因此 --moe-expert-parallel-size 应该不超过 GPU 数量和 --num-experts。

--moe-loss-coeff：将 MoE 损失添加到模型损失的缩放系数。在我们的实验中，我们发现 0.01 是一个很好的设置。

--moe-train-capacity-factor、--moe-eval-capacity-factor、--moe-min-capacity：这些配置决定单个专家可以处理多少标记。较大的数字可能导致更好的收敛性，但也会导致训练变慢，因为不同专家之间的负载会更不平衡。

--disable-moe-token-dropping：这将完全取消单个专家可以处理多少标记的限制。出于上述相同的原因，我们只在推理/评估期间推荐使用此选项。

PR-MoE 是一种新设计的 MoE 模型，代表金字塔-残差-MoE（Pyramid-Residual-MoE），与标准 MoE 相比，参数效率提高高达 3 倍。请参阅我们的博客了解更多详细信息。我们在 examples_deepspeed/MoE 下提供了示例训练脚本。与标准 MoE 相比，PR-MoE 模型有一些不同的超参数：

--num-experts：要启用 Pyramid-MoE，你需要提供一个列表，而不是提供单个数字，其长度与 MoE 层数相同。我们建议在模型的后期阶段（接近输出）使用更多专家。

--mlp-type：从 [standard, residual] 中选择。当为 residual 时，启用 Residual-MoE。

除了上述标准 MoE 和 PR-MoE 的新超参数外，对于 NLG+MoE 模型，我们发现与基础密集模型相比，降低学习率并增加学习率衰减持续时间是有帮助的。我们的调优详细信息可以在示例训练脚本中找到。

关于训练数据，我们无法发布我们的内部数据，但任何用于 Megatron-LM 预训练的公共数据都可以直接用于训练 MoE 模型（需要注意的是，它可能无法提供与我们实验完全相同的模型质量）。例如，我们评估了密集和 MoE 模型的 The Pile 数据集（pile.eleuther.ai, github.com/EleutherAI/the-pile）。下面的表 1 显示，此公共数据提供与我们内部数据相似的评估结果。

表 1：不同密集和 MoE NLG 模型的零样本评估结果（最后六列）。所有零样本评估结果使用准确率指标。

MoS，代表学生混合（Mixture-of-Students），是一种基于分阶段蒸馏的技术，用于压缩大型 MoE 模型。MoS 进一步将模型尺寸减小 12.5%，与标准 MoE 相比，当与 PR-MoE 结合时，模型尺寸减小高达 3.7 倍。减小的模型尺寸有助于减少推理期间的延迟和成本。要训练 MoS 模型，需要指定一些额外参数。我们将以 PR-MoE 为例：

--mos：这将通过知识蒸馏启用 Mixture-of-Students。

--load-teacher：这指定教师模型检查点的路径。这是使用 MoS 的强制参数，教师模型检查点可以通过训练标准 MoE 或 PR-MoE 获得。

num-layers-teacher、--hidden-size-teacher、--hidden-size-teacher、--num-experts-teacher：除了教师模型检查点路径外，我们还需要指定教师模型的模型架构，如其层数、隐藏维度大小和每个 MoE 层的专家数。对于 PR-MoE，我们还需要为教师模型提供专家列表，其中我们从教师模型中删除一些专家层。

除了上述新参数外，我们观察到在整个训练过程中使用教师 PR-MoE 可能会对最终学生模型精度产生不利影响。在我们的实验中，我们使用分阶段蒸馏方法，通过在训练过程中提前停止蒸馏（例如，在 400K 步后）并对剩余的训练仅针对标准语言建模损失进行优化。

我们在 examples_deepspeed/MoE 下提供示例训练脚本。我们的参数设置的详细信息可以在示例训练脚本中找到。MoS 的性能结果可以从我们的博客文章和论文中看到。

更新日期：2025 年 11 月 5 日

---

## DeepSpeed Transformer 内核

**URL:** https://www.deepspeed.ai/tutorials/transformer_kernel/

**目录：**
- DeepSpeed Transformer 内核
    - 目录
- DeepSpeed Transformer 内核
- 先决条件
  - 集成 Transformer 内核
  - Transformer 内核参数
  - 内存优化标志
  - 启用 Transformer 内核

本教程展示如何启用 DeepSpeed transformer 内核并设置其不同的配置参数。

Transformer 层在许多最近的序列处理模型中无处不在，例如自然语言处理。因此，训练基于 transformer 的网络需要在性能方面高度高效，以便科学家能够在合理的时间内探索各种应用领域的不同模型。为此，我们为 transformer 网络开发了一个新内核，其中包括针对这些层的几种优化，提高了单个 GPU 上的训练吞吐量，并且随着我们增加 GPU 数量具有良好的扩展性。有关 transformer 内核详细信息的更多信息，请访问我们关于最快 BERT 训练的最新博客文章。

要使用 transformer 内核训练模型，你应该使用入门指南将 DeepSpeed 集成到你的训练脚本中。

注意：目前 DeepSpeed Transformer 内核不支持稀疏注意力。要使用稀疏注意力，你需要禁用 Transformer 内核！

首先，你需要将 transformer 内核集成到顶层模型中。在这里，我们展示一个使用 Pre-LN BERT-Large 配置设置实例化 transformer 内核的示例。此配置有 24 层，隐藏维度为 1024，使用序列长度 128 和批量大小 64。要添加所有这些层，我们将相同的层规范复制 num_hidden_layer 次，并在 ModuleList 中使用不同的 ID。

transformer 内核由许多参数配置，允许用户探索不同的设置。我们将这些参数分为四类：

配置 transformer 内核的常规参数包括：

transformer 内核的环境参数包括：

高性能优化标志：

内存优化标志包括：

为了说明使用 transformer 内核进行模型训练所需的模型配置更改，我们使用 BERT 模型并查看不同的配置以支持不同的序列长度和批量大小。请参阅 BERT 训练教程中的说明。

我们在 transformer 内核中提供多种技术，以节省层中不同部分的内存。我们将它们公开为可配置的设置，可以在调用内核时启用。通过打开这些优化标志中的每一个，我们可以支持更大的批量大小。尽管我们使用其中一些技术以内存换取性能，但使用更大的批量大小可以提高端到端的训练效率。

通过设置 normalize_invertible 标志，我们强制内核丢弃 normalize 层的输入激活。我们可以这样做，因为内核包含一个优化，仅使用输出激活来计算参数梯度和该层的输入。

attn_dropout_checkpoint 和 gelu_checkpoint 标志指的是检查点方法，其中我们丢弃 transformer 层某些部分的输入，即注意力 dropout 和 Gelu，以节省激活内存的重要部分。根据我们的性能分析，重新计算这两个的性能成本可以忽略不计，最终我们从运行更大的批量大小获得的性能收益补偿了这一点。

下表显示在 NVIDIA V100 GPU 上运行 BERT-Large 时需要开启哪些内存优化标志，考虑不同的微批量大小和序列长度，GPU 具有 32GB 内存。对于我们实验中使用的两个序列长度 128 和 512，我们发现更大的批量大小可以提高两者的整体训练性能。请参阅我们的博客文章，了解有关这些配置的性能评估的更多信息。

如前所述，为了使用自定义 DeepSpeed 内核运行 transformer 网络，我们只需要在运行训练脚本时传递 deepspeed_transformer_kernel 选项。下面，我们展示如何将此参数传递给 deepspeed 启动器的示例，以及 BERT 预训练任务的其余参数。

除了 transformer 内核标志外，我们可以指定前面讨论的内存优化设置。作为示例，我们在这里使用 attention_dropout_checkpoint 选项运行序列长度 512，以便在每个 GPU 上运行微批量大小 16。如果需要更大的批量大小，我们也可以打开其余的内存优化标志。

更新日期：2025 年 11 月 5 日

**示例：**

示例 1 (unknown):
```unknown
config = DeepSpeedTransformerConfig(batch_size = 64,
                                    max_seq_length = 128,
                                    hidden_size = 1024,
                                    heads = 16,
                                    attn_dropout_ratio = 0.1,
                                    hidden_dropout_ratio = 0.1,
                                    num_hidden_layers = 24,
                                    initializer_range = 0.02,
                                    local_rank = 0,
                                    seed = 1234,
                                    fp16 = True,
                                    pre_layer_norm=True,
                                    attn_dropout_checkpoint=False,
                                    normalize_invertible=False,
                                    gelu_checkpoint=False)
self.layer = nn.ModuleList([
    copy.deepcopy(DeepSpeedTransformerLayer(cuda_config))
    for _ in range(config.num_hidden_layers)
])
```

示例 2 (unknown):
```unknown
deepspeed deepspeed_train.py \
--cf bert_large_lamb.json \
--max_seq_length 512 \
--print_steps 100 \
--deepspeed \
--deepspeed_transformer_kernel \
--deepspeed_config deepspeed_bsz32K_lamb_config_seq512.json \
--rewarmup \
--lr_schedule "EE" \
--lr_offset 0.0 \
--attention_dropout_checkpoint \
--load_training_checkpoint ${CHECKPOINT_BASE_PATH} \
--load_checkpoint_id ${CHECKPOINT_EPOCH150_NAME}
```

---

## Domino

**URL:** https://www.deepspeed.ai/tutorials/domino/

**目录：**
- Domino
    - 目录

Domino 为张量并行训练实现了近乎完全的通信隐藏。请在 DeepSpeedExample 仓库中找到我们的 Domino-tutorial。

更新日期：2025 年 11 月 5 日

---

## 流水线并行

**URL:** https://www.deepspeed.ai/tutorials/pipeline/

**目录：**
- 流水线并行
    - 目录
- 流水线并行入门
  - 表达流水线模型
  - AlexNet
  - 输入和输出
  - 训练循环
  - 处理数据
- 高级主题
  - 流水线模块的负载均衡

DeepSpeed v0.3 包含对流水线并行的新支持！流水线并行通过将模型的层划分为可以并行处理的阶段来提高深度学习训练的内存和计算效率。DeepSpeed 的训练引擎提供混合数据和流水线并行，并且可以进一步与模型并行（如 Megatron-LM）结合。下面展示了 3D 并行的图示。我们的最新结果表明，这种 3D 并行使得训练超过一万亿参数的模型成为可能。

DeepSpeed 使用梯度累积来提取流水线并行（如下所示）。每批训练数据被划分为可以由流水线阶段并行处理的微批量。一旦一个阶段完成微批量的前向传播，激活内存就会传达给流水线中的下一个阶段。类似地，当下一阶段完成微批量的反向传播时，相对于激活的梯度会向后通过流水线传达。每个反向传播在本地累积梯度。接下来，所有数据并行组并行执行梯度归约。最后，优化器更新模型权重。

下面是 DeepSpeed 如何使用混合双向数据并行和两阶段流水线并行训练包含八个微批量的批次的图示。GPU 0 和 2 安排在流水线中，将交替前向（F）和反向（B）传播。然后它们将与各自的数据并行对应方 GPU 1 和 3 进行 all-reduce（AR）梯度。最后，两个流水线阶段更新其模型权重。

DeepSpeed 致力于加速和简化流水线并行训练的过程。本节通过准备 torchvision 的 AlexNet 模型提供混合数据和流水线并行训练的第一步。

流水线并行要求模型表示为一系列层。在前向传播中，每一层消耗上一层的输出。事实上，不需要为流水线并行模型指定 forward()！流水线并行模型的前向传播隐式采用以下形式：

PyTorch 的 torch.nn.Sequential 是表达流水线并行模型的便捷容器，DeepSpeed 可以无需修改地并行化：

PipelineModule 使用其 layers 参数作为组成模型的层序列。初始化后，net 被划分为两个流水线阶段，其层移动到相应的 GPU。如果存在超过两个 GPU，DeepSpeed 还将使用混合数据并行。

注意：GPU 总数必须能被流水线阶段数整除。

注意：对于大模型训练，请参阅内存高效的模型构建。

让我们看看 torchvision AlexNet 的简化实现：

AlexNet 主要是几个 Sequential 子模块的组合。我们可以通过将其子模块展平为单层序列将其转换为 PipelineModule：

注意：上面层中间的 lambda 不是 torch.nn.Module 类型。任何实现 __call__() 的对象都可以是 PipelineModule 中的层：这允许在流水线中进行方便的数据转换。

遵循 torch.nn.Sequential，每层的输入和输出必须是单个 torch.Tensor 或张量元组。在实践中，某些模型可能需要修改其前向传播以打包和解包 forward() 的参数。考虑 Transformer 块堆栈的简化实现：

需要对 TransformerBlock 进行两项修改：

这些修改可以通过一个简短的子类完成：

流水线并行交替前向和反向传播，因此训练循环不能分为 forward()、backward() 和 step() 的单独阶段。相反，DeepSpeed 的流水线引擎提供 train_batch() 方法，该方法推进流水线引擎直到消耗下一批训练数据并更新模型权重。

上面的 train_batch() 示例等效于以下传统数据并行 DeepSpeed：

数据并行训练通常让每个工作器在每批开始时独立执行 IO。然而，在流水线并行环境中，只有第一阶段使用输入数据，只有最后阶段使用标签进行损失计算。

注意：流水线引擎期望数据加载器返回两项的元组。第一个返回项是输入批量数据，第二个项是用于损失计算的数据。如前所述，输入和标签应该是 torch.Tensor 类型或张量元组。

为方便起见，当向 deepspeed.initialize() 提供数据集时，DeepSpeed 流水线引擎可以构建分布式数据加载器。DeepSpeed 处理数据加载的其余复杂性，因此流水线训练循环变为：

当然，DeepSpeed 将与你希望使用的任何数据加载器一起工作。数据加载器应由流水线中的第一阶段和最后阶段构建。每个工作器应加载大小为 engine.train_micro_batch_size_per_gpu() 的微批量，并且每个 train_batch() 总共查询 engine.gradient_accumulation_steps() 次。

注意！流水线引擎从迭代器拉取数据而不是遍历它。数据流在训练批次的中间不会空至关重要。每次调用 train_batch() 将从数据迭代器总共拉取 engine.gradient_accumulation_steps() 个微批量数据。

DeepSpeed 提供一个便捷类 deepspeed.utils.RepeatingLoader，它简单地包装可迭代对象（如数据加载器）并在到达末尾时重新启动：

流水线并行训练的性能强烈依赖于负载均衡。DeepSpeed 提供几种机制在 GPU 之间划分模型。这些策略可以通过 PipelineModule 的 partition_method 关键字参数设置。以下是 DeepSpeed 当前提供的划分方法：

构建 Sequential 容器并将其提供给 PipelineModule 是指定流水线并行模型的便捷方式。然而，这种方法对于大规模模型会遇到可扩展性问题，因为每个工作器在 CPU 内存中复制整个模型。例如，配备 16 个 GPU 的机器必须拥有 16 倍模型大小的本地 CPU 内存。

DeepSpeed 提供 LayerSpec 类，延迟模块的构建直到模型层在工作器之间划分。然后每个工作器将只分配给它分配的层。因此，与上一段示例相比，使用 LayerSpec，配备 16 个 GPU 的机器只需要在其 CPU 内存上分配总共 1 倍模型大小，而不是 16 倍。

以下是简化 AlexNet 模型的示例，但仅使用 LayerSpecs 表达。请注意语法几乎不变：nn.ReLU(inplace=True) 简单地变为 LayerSpec(nn.ReLU, inplace=True)。

某些模型无法完全表示为流水线并行模型，因为某些层在流水线中被重用。例如，基于 Transformer 的语言模型通常在流水线早期使用嵌入层将词汇映射到隐藏状态，然后在流水线末尾使用嵌入将隐藏状态映射回词汇。如果模型被限制为纯流水线并行，这种嵌入重用将禁止流水线并行。

DeepSpeed 提供 TiedLayerSpec，它是 LayerSpec 的扩展。TiedLayerSpec 需要一个额外参数：key。每次重用层都用 TiedLayerSpec 指定，key 字段用于标识层在哪里被重用。

绑定层在拥有重用实例的每个流水线阶段上复制。然后训练正常进行，但在所有反向传播完成后添加绑定梯度的额外 all-reduce。all-reduce 确保绑定层的权重在流水线阶段之间保持同步。

更新日期：2025 年 11 月 5 日

**示例：**

示例 1 (python):
```python
def forward(self, inputs):
    x = inputs
    for layer in self.layers:
        x = layer(x)
    return x
```

示例 2 (python):
```python
net = nn.Sequential(
    nn.Linear(in_features, hidden_dim),
    nn.ReLU(inplace=True),
    nn.Linear(hidden_dim, out_features)
)
from deepspeed.pipe import PipelineModule
net = PipelineModule(layers=net, num_stages=2)
```

示例 3 (python):
```python
class AlexNet(nn.Module):
    def __init__(self, num_classes=1000):
        super(AlexNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            ...
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(),
            ...
            nn.Linear(4096, num_classes),
        )
```
