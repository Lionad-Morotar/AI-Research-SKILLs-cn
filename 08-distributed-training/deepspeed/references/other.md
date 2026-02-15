# Deepspeed - Other

**页数：** 15

---

## 训练概述与功能

**URL:** https://www.deepspeed.ai/training/

**目录：**
- 训练概述与功能
    - 目录
- 概述
- 轻松实现分布式、高效且有效的训练
- 速度
- 内存效率
- 可扩展性
- 通信效率
- 数据效率
- 支持长序列长度

训练高级深度学习模型具有挑战性。除了模型设计之外，模型科学家还需要设置最先进的训练技术，如分布式训练、混合精度、梯度累积和检查点。然而，科学家们可能仍然无法获得期望的系统性能和收敛速度。大模型尺寸更具挑战性：纯数据并行的大模型很容易耗尽内存，而且难以使用模型并行。DeepSpeed 解决了这些挑战，以加速模型开发和训练。

DeepSpeed API 是 PyTorch 的轻量级封装。这意味着你可以使用 PyTorch 中你喜欢的一切，而无需学习新平台。此外，DeepSpeed 管理所有样板最先进的训练技术，如分布式训练、混合精度、梯度累积和检查点，让你可以专注于模型开发。最重要的是，你只需对 PyTorch 模型进行几行代码更改，就可以利用 DeepSpeed 独特的效率和有效性优势来提升速度和规模。

DeepSpeed 通过计算/通信/内存/IO 上的效率优化以及高级超参数调整和优化器上的有效性优化的组合来实现高性能和快速收敛。例如：

DeepSpeed 使用 1024 个 V100 GPU（64 个 DGX-2 机箱）在 44 分钟内将 BERT-large 训练至同等水平，使用 256 个 GPU（16 个 DGX-2 机箱）在 2.4 小时内完成。

BERT-large 训练时间

BERT 代码和教程即将推出。

DeepSpeed 在 Azure GPU 上训练 GPT2（15 亿参数）的速度比最先进的 NVIDIA Megatron 快 3.75 倍。

了解更多：GPT 教程

DeepSpeed 提供内存高效的数据并行，并支持无需模型并行即可训练模型。例如，DeepSpeed 可以在单个 GPU 上训练最多 130 亿参数的模型。相比之下，现有框架（如 PyTorch 的分布式数据并行）在 14 亿参数模型上就会耗尽内存。

DeepSpeed 通过一种称为零冗余优化器（ZeRO）的新颖解决方案减少训练内存占用。与在数据并行进程中复制内存状态的基本数据并行不同，ZeRO 对模型状态和梯度进行分区以节省大量内存。此外，它还减少激活内存和碎片内存。当前实现（ZeRO-2）相对于最先进技术减少了高达 8 倍的内存。你可以在我们的论文以及与 ZeRO-1 和 ZeRO-2 相关的博客文章中了解更多关于 ZeRO 的内容。

凭借这一令人印象深刻的内存减少，DeepSpeed 的早期采用者已经创建了一个超过 17B 参数的语言模型（LM），称为 Turing-NLG，在 LM 类别中建立了新的 SOTA。

对于 GPU 资源有限的模型科学家，ZeRO-Offload 利用 CPU 和 GPU 内存来训练大模型。使用配备单个 GPU 的机器，我们的用户可以运行最多 130 亿参数的模型而不会耗尽内存，比现有方法大 10 倍，同时获得有竞争力的吞吐量。这一功能使数十亿参数模型训练民主化，为许多深度学习从业者打开了探索更大更好模型的窗口。

DeepSpeed 支持高效的数据并行、模型并行、流水线并行及其组合，我们称之为 3D 并行。

DeepSpeed 可以更高效地运行大模型，对于 1.5B 到千亿级别的各种大小的模型，速度提升高达 10 倍。具体而言，由 ZeRO 驱动的数据并行与不同类型的模型并行互补并且可以组合。它允许 DeepSpeed 使用较低程度的模型并行和较大的批量大小来适应模型，与单独使用模型并行相比提供显著的性能提升。

了解更多：ZeRO 论文和 GPT 教程。

该图展示了 DeepSpeed（结合 ZeRO 驱动的数据并行与 NVIDIA Megatron-LM 的模型并行）相对于单独使用 Megatron-LM 的系统吞吐量改进。

DeepSpeed 的流水线并行减少了分布式训练期间的通信量，允许用户在网络带宽有限的集群上以 2-7 倍的速度训练数十亿参数的模型。

1-bit Adam、0/1 Adam 和 1-bit LAMB 将通信量减少高达 26 倍，同时实现与 Adam 相似的收敛效率，允许扩展到不同类型的 GPU 集群和网络。1-bit Adam 博客文章、1-bit Adam 教程、0/1 Adam 教程、1-bit LAMB 教程。

DeepSpeed 数据效率库通过课程学习提供高效的数据采样，通过随机分层标记丢弃（random layerwise token dropping）提供高效的数据路由。组合解决方案在 GPT-3/BERT 预训练和 GPT/ViT 微调期间实现高达 2 倍的数据和 2 倍的时间节省，或在相同数据/时间下进一步提高模型质量。详见教程。

DeepSpeed 提供稀疏注意力内核——这是支持模型长序列输入的关键技术，无论是文本、图像还是声音。与经典的密集 Transformer 相比，它支持数量级更长的输入序列，并以相当的精度获得高达 6 倍的更快执行速度。它还以 1.5-3 倍的更快执行速度超越最先进的稀疏实现。此外，我们的稀疏内核支持高效执行灵活的稀疏格式，使用户能够创新其自定义稀疏结构。在此阅读更多内容。

DeepSpeed 支持高级超参数调整和大批量优化器，如 LAMB。这些提高了模型训练的有效性，并减少了收敛到所需精度所需的样本数量。

了解更多：调优教程。

只需几行代码更改即可使 PyTorch 模型使用 DeepSpeed 和 ZeRO。与当前的模型并行库相比，DeepSpeed 不需要代码重新设计或模型重构。它也不对模型维度（如注意力头数、隐藏大小等）、批量大小或任何其他训练参数施加限制。对于最多 130 亿参数的模型，你可以方便地使用 ZeRO 驱动的数据并行而无需模型并行，相比之下，标准数据并行在超过 14 亿参数的模型上就会耗尽内存。此外，DeepSpeed 方便地支持 ZeRO 驱动的数据并行与自定义模型并行的灵活组合，如 NVIDIA Megatron-LM 的张量切片。

下面我们提供简要的功能列表，请参阅我们的详细功能概述以获取描述和用法。

title: "功能概述" layout: single permalink: /features/ toc: true toc_label: "目录" —

在 deepspeed_config JSON 中启用 16 位（FP16）训练。

通过使用 hostfile 指定资源，轻松在单 GPU、单节点多 GPU 或多节点多 GPU 执行之间切换。

脚本 <client_entry.py> 将在 <hostfile> 中指定的资源上执行。

DeepSpeed 为内存和通信高效的训练提供流水线并行。DeepSpeed 支持数据、模型和流水线并行的混合组合，并使用 3D 并行扩展到超过一万亿参数。流水线并行还可以提高通信效率，并在低带宽集群上加速训练高达 7 倍。

DeepSpeed 支持所有形式的模型并行，包括基于张量切片的方法，如 Megatron-LM。它只需要模型并行框架提供实现少量簿记功能的模型并行单元（mpu）：

DeepSpeed 与 Megatron 完全兼容。请参阅 Megatron-LM 教程了解详情。

零冗余优化器（ZeRO）是 DeepSpeed 的核心，使得仅靠模型并行无法实现的大规模模型训练成为可能。启用后，ZeRO 允许在没有任何模型并行的情况下训练超过 130 亿参数的模型，并在当前一代硬件上使用模型并行训练最多 2000 亿参数的模型。

有关更多详细信息，请参阅 ZeRO 论文和与 DeepSpeed 集成的 GPT 教程。

ZeRO 中的优化器状态和梯度分区通过跨数据并行进程分区这些状态而不是复制它们，将模型状态（优化器状态、梯度和参数）的内存消耗相比标准数据并行减少 8 倍。

激活分区是 ZeRO 中的一项内存优化，可以减少模型并行训练（MP）期间激活消耗的内存。在 MP 中，某些激活可能被所有 MP 进程需要，导致激活在 MP GPU 之间复制。激活分区在前向传播中用于计算后立即将这些激活以分区状态存储。在反向传播期间再次需要它们之前，这些激活会被 allgather。通过以分区状态存储激活，DeepSpeed 中的 ZeRO 可以按 MP 程度成比例减少激活内存占用。

CBO 在限制内存使用为恒定大小的同时实现高网络和内存吞吐量。对于内存和网络受限的操作（如归一化或 allreduce 集合），性能取决于操作数的大小。简单地将所有操作数融合为单个大操作数可以以不必要的内存开销为代价实现良好的吞吐量。DeepSpeed 中的 CBO 将较小的操作数融合为大约预定义大小的缓冲区，该缓冲区足够大以实现良好的性能而没有不必要的内存开销。

CMO 减少训练期间的内存碎片，防止由于缺少连续内存而导致的内存不足错误。内存碎片是短生命周期和长生命周期内存对象交错的结果。在前向传播期间，激活检查点是长生命周期的，但重新计算的激活是短生命周期的。同样，在反向计算期间，激活梯度是短生命周期的，而参数梯度是长生命周期的。CMO 将激活检查点和参数梯度传输到连续缓冲区，防止内存碎片。

ZeRO-Offload 通过利用 GPU 及其主机 CPU 上的计算和内存资源，推动使用最小 GPU 资源可以高效训练的最大模型尺寸的边界。它允许在单个 NVIDIA V100 GPU 上训练最多 130 亿参数的模型，比最先进技术大 10 倍，同时保持每个 GPU 超过 30 teraflops 的高训练吞吐量。

有关更多详细信息，请参阅 ZeRO-Offload 发布博客和与 DeepSpeed 集成的教程。

梯度累积允许通过将有效批量分解为多个顺序微批量，并跨这些微批量平均参数梯度，在有限内存下运行更大的批量大小。此外，不是对每个微批量在所有 GPU 上平均梯度，而是在序列的每一步本地平均梯度，在序列结束时执行单个 allreduce 以生成跨所有 GPU 的有效批量的平均梯度。这种策略显著减少了涉及的通信，特别是当每个有效批量的微批量数量很大时。

在反向传播期间，DeepSpeed 可以将已计算参数梯度的平均所需通信与正在进行的梯度计算重叠。这种计算-通信重叠允许 DeepSpeed 即使在适度的批量大小下也能实现更高的吞吐量。

DeepSpeed 核心 API 仅包含少量方法：

DeepSpeed 通过使用这些 API 以及用于启用和禁用功能的 deepspeed_config JSON 文件，支持本文档中描述的大部分功能。请参阅核心 API 文档了解更多详细信息。

DeepSpeed 的激活检查点 API 支持激活检查点分区、CPU 检查点和连续内存优化，同时允许分层分析。请参阅核心 API 文档了解更多详细信息。

DeepSpeed 根据用户指定的最大梯度范数在底层处理梯度裁剪。请参阅核心 API 文档了解更多详细信息。

DeepSpeed 内部处理混合精度训练的损失缩放。损失缩放的参数可以在 deepspeed_config JSON 文件中指定。请参阅核心 API 文档了解更多详细信息。

DeepSpeed 有三种通信高效优化器，称为 1-bit Adam、0/1 Adam 和 1-bit LAMB。它们提供与 Adam/LAMB 相同的收敛性，通信量减少高达 26 倍，在带宽有限的集群上为 BERT-Large 预训练提供高达 6.6 倍的吞吐量提升，为 SQuAD 微调提供高达 2.7 倍的吞吐量提升。有关用法和性能的更多详细信息，请参阅 1-bit Adam 教程、1-bit Adam 博客文章、0/1 Adam 教程和 1-bit LAMB 教程。有关技术详细信息，请参阅 1-bit Adam 论文、0/1 Adam 论文和 1-bit LAMB 论文。

使用 DeepSpeed，用户可以选择使用 NVIDIA 的高性能 ADAM 实现，或任何扩展 torch 的 torch.optim.Optimizer 类的训练优化器。

我们介绍了在 CPU 上高效实现的 Adam 优化器，将参数更新性能提高近一个数量级。我们在 Intel-x86 架构上使用 AVX SIMD 指令实现 CPU-Adam。我们支持 AVX-512 和 AVX-2 指令集。DeepSpeed 默认使用 AVX-2，可以通过在安装 DeepSpeed 时将构建标志 DS_BUILD_AVX512 设置为 1 来切换到 AVX-512。使用 AVX-512，我们观察到对于 1 到 100 亿参数的模型大小，相对于 torch-adam 有 5.1 倍到 6.5 倍的加速。

混合精度训练由 DeepSpeed FP16 优化器处理。该优化器不仅处理 FP16 训练，而且非常高效。权重更新的性能主要由内存带宽主导，实现的内存带宽取决于输入操作数的大小。FP16 优化器旨在通过将模型的所有参数合并为单个大缓冲区并在单个内核中应用权重更新来最大化可实现的内存带宽，从而实现高内存带宽。

DeepSpeed 通过启用 LAMB 优化器使大批量训练变得容易。有关 LAMB 的更多详细信息，请参阅 LAMB 论文。

DeepSpeed 可以在没有模型并行的情况下训练最多 130 亿参数的模型，使用 16 路模型并行可以训练最多 2000 亿参数的模型。这种模型尺寸的飞跃是通过 ZeRO 优化器实现的内存效率实现的。有关更多详细信息，请参阅 ZeRO 论文。

无论你是使用数据并行训练、模型并行训练、混合精度训练、这三种的混合，还是使用零优化器来启用更大的模型尺寸，DeepSpeed 都可以为你简化检查点。请参阅入门指南和核心 API 文档了解更多详细信息。

DeepSpeed 支持多种学习率调度，以实现大批量扩展的更快收敛。

请参阅学习率范围测试教程。

请参阅 1Cycle 学习率调度教程。

DeepSpeed 在数据加载方面为用户抽象了数据并行和模型并行。用户只需提供 PyTorch 数据集，DeepSpeed 数据加载器可以自动适当地处理批量创建。

请参阅数据效率教程。

请参阅课程学习教程。请注意，上面的数据效率库提供了更通用的课程学习支持。此旧版课程学习功能仍受支持，但我们建议使用数据效率库。

DeepSpeed 提供一组用于性能分析和调试的工具。

DeepSpeed 提供训练中不同部分花费时间的详细分解。可以通过在 deepspeed_config 文件中设置以下内容来启用此功能。

启用激活检查点时，可以在 deepspeed_config 文件中启用对每个检查点函数的前向和反向时间的分析。

DeepSpeed flops profiler 测量 PyTorch 模型的时间、flops 和参数，并显示哪些模块或层是瓶颈。与 DeepSpeed 运行时一起使用时，可以在 deepspeed_config 文件中配置 flops profiler，如下所示：

flops profiler 也可以作为独立包使用。请参阅 Flops Profiler 教程了解更多详细信息。

DeepSpeed Autotuner 使用模型信息、系统信息和启发式方法来高效调整 Zero 阶段、微批量大小和其他 Zero 配置。使用自动调整功能不需要 DeepSpeed 用户进行代码更改。虽然 "autotuning": {"enabled": true} 是启用自动调整的最低要求，但用户可以定义其他参数来配置自动调整过程。下面显示了自动调整配置中的主要参数及其默认值。请参阅自动调整教程了解更多详细信息。

flops profiler 也可以作为独立包使用。请参阅 Flops Profiler 教程了解更多详细信息。

DeepSpeed Monitor 将实时训练指标记录到一个或多个监控后端，包括 PyTorch 的 TensorBoard、WandB，或简单地记录到 CSV 文件。可以在 deepspeed_config 文件中使用一个或多个后端配置 Monitor，如下所示：

Monitor 也可以添加到日志自定义指标和客户端代码中。请参阅 Monitor 教程了解更多详细信息。

DeepSpeed 提供 deepspeed.comm 中启动的所有通信操作的日志记录。可以在 deepspeed_config 文件中配置通信日志记录器，如下所示：

然后客户端代码可以通过调用 deepspeed.comm.log_summary() 打印摘要。有关更多详细信息和示例用法，请参阅通信日志记录教程。

DeepSpeed 提供稀疏注意力以支持长序列。请参阅稀疏注意力教程。

要了解更多关于使用 DeepSpeed 训练混合专家（MoE）模型的信息，请参阅我们的教程了解更多详细信息。

**示例：**

示例 1 (unknown):
```unknown
"fp16": {
    "enabled": true,
    "loss_scale": 0,
    "loss_scale_window": 1000,
    "hysteresis": 2,
    "consecutive_hysteresis": false,
    "min_loss_scale": 1
}
```

示例 2 (unknown):
```unknown
deepspeed --hostfile=<hostfile> \
	<client_entry.py> <client args> \
	--deepspeed --deepspeed_config ds_config.json
```

示例 3 (unknown):
```unknown
mpu.get_model_parallel_rank()
mpu.get_model_parallel_group()
mpu.get_model_parallel_world_size()

mpu.get_data_parallel_rank()
mpu.get_data_parallel_group()
mpu.get_data_parallel_world_size()
```

示例 4 (unknown):
```unknown
{
  "gradient_clipping": 1.0
}
```

---

## 最新消息

**URL:** https://www.deepspeed.ai/

**目录：**
- 最新消息
    - 目录
- 深度学习训练的极致速度和规模
- DeepSpeed 采用
- 贡献
- 贡献者许可协议
- 行为准则
- 出版物
- 视频

[2025/10] SuperOffload：在超级芯片上释放大规模 LLM 训练的力量

[2025/10] ZenFlow 和 ZeRO offload 与 DeepSpeed CPU 核心绑定的性能研究

[2025/08] ZenFlow：LLM 训练的无停顿卸载引擎

[2025/06] 使用 DeepSpeed 的 Arctic 长序列训练（ALST）：多百万标记序列的可扩展高效训练

[2025/06] DeepNVMe：深度学习应用的经济高效 I/O 扩展

DeepSpeed 支持了世界上最强大的语言模型（截至本文撰写时），如 MT-530B 和 BLOOM。DeepSpeed 提供了一系列系统创新的融合，使大规模深度学习训练变得有效和高效，大大提高了易用性，并重新定义了深度学习训练在可能规模方面的格局。这些创新包括 ZeRO、3D-Parallelism、DeepSpeed-MoE、ZeRO-Infinity 等。

DeepSpeed 已被用于训练许多不同的大规模模型。以下是我们知道的几个示例列表（如果你想包含你的模型，请提交 PR）：

DeepSpeed 已与几个不同的流行开源深度学习框架集成：

DeepSpeed 是 Microsoft 的 AI at Scale 计划的核心部分，旨在大规模实现下一代 AI 能力。

DeepSpeed 欢迎你的贡献！有关格式、测试等的更多详细信息，请参阅我们的贡献指南。

该项目欢迎贡献和建议。大多数贡献需要你同意贡献者许可协议（CLA），声明你有权并且确实授予我们使用你的贡献的权利。有关详细信息，请访问 https://cla.opensource.microsoft.com。

当你提交拉取请求时，CLA 机器人将自动确定你是否需要提供 CLA 并适当地装饰 PR（例如，状态检查、评论）。只需按照机器人提供的说明操作即可。你只需要在使用我们 CLA 的所有仓库中执行一次此操作。

该项目采用了 Microsoft 开源行为准则。有关更多信息，请参阅行为准则常见问题解答或联系 opencode@microsoft.com 提出任何其他问题或评论。

Xinyu Lian, Sam Ade Jacobs, Lev Kurilenko, Masahiro Tanaka, Stas Bekman, Olatunji Ruwase, Minjia Zhang. (2024) Universal Checkpointing: Efficient and Flexible Checkpointing for Large Scale Distributed Training arXiv:2406.18820

---

## 在 AMD Instinct GPU 上使用 DeepSpeed 支持高效大模型训练

**URL:** https://www.deepspeed.ai/2022/03/20/amd-support.html

**目录：**
- 在 AMD Instinct GPU 上使用 DeepSpeed 支持高效大模型训练
    - 目录

更新日期：2022 年 3 月 20 日

---

## DeepSpeed 配置 JSON

**URL:** https://www.deepspeed.ai/docs/config-json/

**目录：**
- DeepSpeed 配置 JSON
    - 目录
  - 批量大小相关参数
  - 优化器参数
  - 调度器参数
  - 通信选项
  - FP16 训练选项
  - BFLOAT16 训练选项
  - 自动混合精度（AMP）训练选项
  - 梯度裁剪

注意：train_batch_size 必须等于 train_micro_batch_size_per_gpu * gradient_accumulation_steps * GPU 数量。为简单起见，你可以选择只指定三个参数中的两个，最后一个将由 DeepSpeed 自动推断。

train_batch_size: [整数]

train_micro_batch_size_per_gpu: [整数]

gradient_accumulation_steps: [整数]

optimizer: [字典]

使用 Adam 的优化器示例

Adam 优化器除了 torch.optim.Adam 的标准参数外，还支持以下两个 params 键/值：

另一个使用 1-bit Adam 特定参数的优化器示例如下。

1-bit Adam 优化器除了标准 Adam 外还支持以下三个 params 键/值（在我们的教程中了解更多）：

1-bit Adam 的变体优化器是 0/1 Adam，它通过自适应方差冻结和优化器状态的 1-bit 同步进一步优化 1-bit Adam。

0/1 Adam 除了标准 Adam 外还支持以下 params 键/值（在我们的教程中了解更多）。

另一个使用 1-bit LAMB 的优化器示例

1-bit LAMB 优化器除了标准 LAMB 外还支持以下 params 键/值（在我们的教程中了解更多）：

当执行 model_engine.step() 时，DeepSpeed 在每个训练步骤调用调度器的 step() 方法。

scheduler: [字典]

communication_data_type: [字符串]

prescale_gradients: [布尔值]

gradient_predivide_factor: [浮点数]

sparse_gradients: [布尔值]

注意：此模式不能与下面描述的 amp 模式结合使用。

fp16:enabled: [布尔值]

fp16:auto_cast: [布尔值]

fp16:loss_scale: [浮点数]

fp16:initial_scale_power: [整数]

fp16:loss_scale_window: [整数]

fp16:hysteresis: [整数]

fp16:consecutive_hysteresis: [布尔值]

fp16:min_loss_scale: [整数]

注意：此模式不能与下面描述的 amp 模式结合使用。

注意：此模式不能与上面描述的 fp16 模式结合使用。

bf16:enabled: [布尔值]

注意：此模式不能与上面描述的 fp16 模式结合使用。此外，此模式目前与 ZeRO 不兼容。

amp:enabled: [布尔值]

amp params: [各种类型]

gradient_clipping: [浮点数]

启用和配置 ZeRO 内存优化

zero_optimization: [字典]

allgather_partitions: [布尔值]

allgather_bucket_size: [整数]

overlap_comm: [布尔值]

reduce_scatter: [布尔值]

reduce_bucket_size: [整数]

contiguous_gradients: [布尔值]

load_from_fp32_weights: [布尔值]

grad_hooks: [布尔值]

round_robin_gradients: [布尔值]

offload_param: [字典]

offload_optimizer: [字典]

stage3_max_live_parameters: [整数]

stage3_max_reuse_distance: [整数]

stage3_prefetch_bucket_size: [整数]

stage3_param_persistence_threshold: [整数]

stage3_gather_16bit_weights_on_model_save: [布尔值]

stage3_module_granularity_threshold: [整数] | 描述 | 默认值 | |——————————————————————————————————————————————————————————————————————————————————————————–| ——- | | 模块的粒度由参数计数 / (1 + 后代计数) 的比率确定。ZeRO3 将粒度低于阈值的模块分类为细粒度，在参数获取期间将它们视为整体单元。这减少了来自单独钩子的主机和通信开销。| 0 |

zero_hpz_partition_size: [整数]

zero_quantized_weights: [布尔值]

zero_quantized_gradients: [布尔值]

log_trace_cache_warnings: [布尔值]

cpu_offload: [布尔值]

已弃用：cpu_offload 已弃用，将来会被删除，请改用 offload_optimizer。

启用和配置参数卸载到 CPU/NVMe 的 ZeRO 优化。仅适用于 ZeRO 阶段 3。请注意，如果未指定或不支持"device"的值，将触发断言。

pin_memory: [布尔值]

buffer_count: [整数]

buffer_size: [整数]

max_in_cpu: [整数]

启用和配置优化器计算卸载到 CPU 和状态卸载到 CPU/NVMe 的 ZeRO 优化。CPU 卸载适用于 ZeRO 阶段 1、2、3。NVMe 卸载仅适用于 ZeRO 阶段 3。请注意，如果未指定或不支持"device"的值，将触发断言。

pin_memory: [布尔值]

buffer_count: [整数]

配置用于将参数和优化器状态卸载到持久（NVMe）存储的异步 I/O 模块。此模块使用 Linux 原生异步 I/O（libaio）。

block_size: [整数]

queue_depth: [整数]

thread_count: [整数]

single_submit: [布尔值]

overlap_events: [布尔值]

ignore_unused_parameters: [布尔值]

steps_per_print: [整数]

wall_clock_breakdown: [布尔值]

dump_state: [布尔值]

results_dir: [字符串]

start_profile_step: [整数]

end_profile_step: [整数]

max_train_batch_size: [整数]

num_tuning_micro_batch_sizes: [整数]

tuner_early_stopping: [整数]

tuner_num_trials: [整数]

profile_step: [整数]

module_depth: [整数]

top_modules: [整数]

output_file: [字符串]

partition_activations: [布尔值]

cpu_checkpointing: [布尔值]

contiguous_memory_optimization: [布尔值]

number_checkpoints: [整数]

synchronize_checkpoint_boundary: [布尔值]

sparse_attention: [字典]

sparse_attention 示例

DeepSpeed 数据效率库包括两种技术：课程学习和随机分层标记丢弃（random-LTD）。在我们的教程中阅读更多关于如何使用 DeepSpeed 数据效率库的信息。

data_efficiency: [字典]

data_routing: [字典]

data_sampling: [字典]

random_ltd: [字典]

curriculum_learning: [字典]

注意：2022 年 12 月 12 日，我们发布了 DeepSpeed 数据效率库，提供更通用的课程学习支持。下面的旧版课程学习功能仍受支持，但我们建议使用数据效率库。

curriculum_type: [字符串]

min_difficulty: [整数]

max_difficulty: [整数]

schedule_type: [字符串]

total_curriculum_step: [整数]

difficulty_step: [整数]

root_degree: [整数]
