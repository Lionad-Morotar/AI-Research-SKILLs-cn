# Deepspeed - Mii

**页数：** 1

---

## DeepSpeed-MII：为 24,000+ 开源深度学习模型提供即时加速，推理成本降低高达 40 倍

**URL:** https://www.deepspeed.ai/2022/10/10/mii.html

**目录：**
- DeepSpeed-MII：为 24,000+ 开源深度学习模型提供即时加速，推理成本降低高达 40 倍
    - 目录
- MII 如何工作？
- 支持的模型和任务
- 使用 MII 进行推理优化
- MII-Public 和 MII-Azure
- 量化延迟和成本降低
- 延迟敏感场景
- 成本敏感场景
- 部署选项

在过去几个月里，深度学习（DL）开源社区经历了巨大的增长。强大的文本生成模型如 Bloom 176B，或图像生成模型如 Stable Diffusion，现在通过 Hugging Face 等平台，任何拥有少量甚至单个 GPU 的人都可以使用。虽然开源使 AI 能力民主化，但其应用仍受两个关键因素限制：1）推理延迟和 2）成本。

深度学习模型推理的系统优化已经取得了显著进展，可以大幅降低延迟和成本，但这些优化并不容易获得。这种有限可访问性的主要原因是深度学习模型推理场景的多样性，模型在大小、架构、系统性能特征、硬件需求等方面各不相同。识别适用于给定模型的适当系统优化集并正确应用它们，通常超出了大多数数据科学家的能力范围，使得低延迟和低成本推理对大多数人来说难以企及。

DeepSpeed 模型推理实现（MII）是 DeepSpeed 推出的新开源 Python 库，旨在让强大模型的低延迟、低成本推理不仅可行，而且易于获得。

图 1：MII 架构，展示 MII 如何在使用 GRPC 本地部署之前，使用 DS-Inference 自动优化开源模型，或使用 AML Inference 在 Microsoft Azure 上部署。

MII 的底层由 DeepSpeed-Inference 提供支持。根据模型类型、模型大小、批处理大小和可用硬件资源，MII 自动从 DeepSpeed-Inference 中应用适当的系统优化集，以最小化延迟并最大化吞吐量。它通过使用多种预定义的模型注入策略之一来实现这一点，该策略允许 MII 和 DeepSpeed-Inference 识别底层 PyTorch 模型架构并将其替换为优化实现（见图 1）。通过这样做，MII 使 DeepSpeed-Inference 中的广泛优化自动适用于它支持的数千个流行模型。

MII 支持越来越多的任务，如文本生成、问答、文本分类等，涵盖通过 Hugging Face、FairSeq、EluetherAI 等多个开源模型库可用的数千个 transformer 模型。它支持基于 BERT、RoBERTa、GPT、OPT 和 BLOOM 架构的密集模型，大小从数亿参数到数千亿参数不等。同时，它还支持 Stable Diffusion 等最新的图像生成模型。

请参阅 MII GitHub 仓库以获取 MII 支持的模型和任务的最新列表。

这里我们提供通过 MII 提供的 DeepSpeed-inference 广泛优化集的摘要。有关更多详细信息，请参阅 [1, 2]：

**DeepFusion for Transformers**：对于基于 transformer 的模型，如 Bert、Roberta、GPT-2 和 GPT-J，MII 利用 DeepSpeed-Inference 中的 transformer 内核，这些内核经过优化，可在小批量时实现低延迟，在大批量时通过 DeepFusion 实现高吞吐量。

**使用 Tensor-Slicing 的多 GPU 推理**：对于 Bloom 176B 等大规模模型，MII 自动在节点内启用张量并行，以利用多个 GPU 的聚合内存带宽和计算能力，实现目前可用的最低延迟和吞吐量。

**使用 ZeroQuant 的 INT8 推理**：对于拥有数百亿或数千亿参数的大规模模型，MII 支持使用 ZeroQuant 进行 INT8 推理。使用此功能不仅可以减少内存占用和推理所需的 GPU 数量，还可以通过支持更大的批量和使用 INT8 计算来提高推理吞吐量，从而与 FP16 相比降低成本。

**资源受限系统的 ZeRO-Inference**：Bloom 176B 等模型即使在支持 INT8 的情况下，仅适应模型也需要超过 176 GB 的内存。在缺少部署此类模型所需的多个 GPU 的聚合 GPU 内存时，MII 启用 ZeRO-Inference，可以利用系统 CPU 内存在内存有限的单个 GPU 上部署这些大规模模型。

**编译器优化**：在适用的情况下，MII 除了上述优化外，还通过 TorchScript、nvFuser 和 CUDA graph 自动应用基于编译器的优化，以进一步降低延迟并提高吞吐量。

MII 可以与两种 DeepSpeed-Inference 变体配合使用。第一种称为 ds-public，包含上述讨论的大部分优化，也可以通过我们的开源 DeepSpeed 库获得。第二种称为 ds-azure，与 Azure 集成更紧密，通过 MII 提供给所有 Microsoft Azure 客户。我们将运行两种 DeepSpeed-Inference 变体的 MII 分别称为 MII-Public 和 MII-Azure。

与开源 PyTorch 实现（基准）相比，MII-Public 和 MII-Azure 都提供显著的延迟和成本降低。但对于某些生成工作负载，它们的性能可能有所不同：MII-Azure 在 MII-Public 之上提供进一步的改进。我们将在下一节量化两种变体的延迟和成本降低。

推理工作负载可能是延迟敏感的，主要目标是最小化延迟；也可能是成本敏感的，主要目标是最小化成本。在本节中，我们量化在这两种场景下使用 MII 的收益。

对于延迟敏感场景，通常使用小批量大小 1，MII 可以在多个任务的广泛开源模型中将延迟降低高达 6 倍。具体而言，我们展示了模型延迟降低：

- 对于使用 Bloom、Facebook OPT 和 EluetherAI NeoX 等大规模模型进行多 GPU 文本生成推理，延迟降低高达 5.7 倍（图 2（左））

- 对于使用 Stable Diffusion 的图像生成任务，延迟降低高达 1.9 倍（图 2（右））

- 对于在单个 GPU 上运行的基于 OPT、BLOOM 和 GPT 架构的相对较小的文本生成模型（最多 7B 参数），延迟降低高达 3 倍（图 3 和 4）

- 对于使用 RoBERTa 和 BERT 模型的各种文本表示任务（如填充掩码、文本分类、问答和标记分类），延迟降低高达 9 倍（图 5 和 6）。

图 2：（左）大规模模型的最佳可达到延迟。对于 Bloom-176B，MII-Azure (int8) 的延迟比基准低 5.7 倍。（右）Stable Diffusion 文本到图像生成延迟比较。

图 3：OPT 和 BLOOM 模型的延迟比较。MII-Azure 比基准快高达 2.8 倍。

图 4：GPT 模型的延迟比较。MII-Azure 比基准快高达 3 倍。

图 5：RoBERTa 模型的延迟比较。在多个任务和 RoBERTa 变体上，MII 提供的模型延迟比基准低高达 9 倍，端到端延迟低高达 3 倍。

图 6：BERT 模型的延迟比较。在多个任务和 BERT 变体上，MII 提供的模型延迟比基准低高达 8.9 倍，端到端延迟低高达 4.5 倍。

MII 可以显著降低 Bloom、OPT 等昂贵语言模型的推理成本。为了获得最低成本，我们使用大批量大小来最大化基准和 MII 的吞吐量。这里我们使用两个不同的指标来看 MII 的成本降低：i) 每个 GPU 每秒生成的标记数，ii) 生成 100 万个标记的美元成本。

图 7 和 8 显示，与基准相比，MII-Public 提供超过 10 倍的吞吐量提升和成本降低。此外，与基准相比，MII-Azure 提供超过 30 倍的吞吐量和成本改进。

图 7：每个 A100-80GB GPU 的大规模模型吞吐量比较。MII-Public 提供超过 15 倍的吞吐量提升，而 MII-Azure 提供超过 40 倍的吞吐量提升。

图 8：在 Azure 上使用不同模型类型生成 100 万个标记的成本。MII-Azure 将生成成本降低超过 40 倍。

MII 支持的模型可以通过两种不同的方式部署，如图 1 所示，只需几行代码。

MII-Public 可以在本地或任何云服务上部署。MII 创建轻量级 GRPC 服务器来支持这种部署形式，并提供 GRPC 推理端点用于查询。以下代码展示了如何使用 MII-Public 部署支持的模型。

MII 支持通过 AML Inference 在 Azure 上部署。为此，MII 为给定模型生成 AML 部署资产，可以使用 Azure-CLI 部署，如下面的代码所示。此外，在 Azure 上部署允许 MII 利用 DeepSpeed-Azure 作为其优化后端，这比 DeepSpeed-Public 提供更好的延迟和成本降低。

要了解更多关于这些部署选项并开始使用 MII，请参阅 MII 入门指南。

我们很高兴与社区分享 MII，并通过您的反馈来改进它。我们将继续在 MII 中添加更多模型的支持，并为本地和 Azure 用户增强 MII-Public 和 MII-Azure。我们的希望是，虽然开源使强大的 AI 能力对许多人开放，但 MII 将通过即时降低推理的延迟和成本，使这些能力能够更广泛地融入各种应用和产品中。

下表显示了图 3、4、5 和 6 中使用的模型别名与真实模型名称之间的映射。

推理工作负载的端到端延迟由两个组件组成：i) 实际模型执行，ii) 模型执行前后的预处理/后处理。MII 优化实际模型执行，但将预处理/后处理流程留待未来优化。我们注意到文本表示任务有显著的预处理/后处理开销（图 G 和 H）。我们计划在未来的更新中解决这些问题。

更新日期：2022 年 10 月 10 日

**示例：**

示例 1 (unknown):
```unknown
import mii
mii.deploy(task="text-to-image",
           model="CompVis/stable-diffusion-v1-4",
           deployment_name="sd-deployment")
```

示例 2 (unknown):
```unknown
import mii
mii.deploy(task="text-to-image",
           model="CompVis/stable-diffusion-v1-4",
           deployment_name="sd-deployment",
           deployment_type=DeploymentType.AML)
```

---
