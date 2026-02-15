# SAELens 参考文档

本目录包含 SAELens 的综合参考资料。

## 目录

- [api.md](api.md) - SAE、TrainingSAE 和配置类的完整 API 参考
- [tutorials.md](tutorials.md) - 训练和分析 SAE 的分步教程
- [papers.md](papers.md) - 稀疏自编码器的关键研究论文

## 快速链接

- **GitHub 仓库**: https://github.com/jbloomAus/SAELens
- **Neuronpedia**: https://neuronpedia.org（浏览预训练的 SAE 特征）
- **HuggingFace SAEs**: 搜索标签 `saelens`

## 安装

```bash
pip install sae-lens
```

要求：Python 3.10+，transformer-lens>=2.0.0

## 基本用法

```python
from transformer_lens import HookedTransformer
from sae_lens import SAE

# Load model and SAE
model = HookedTransformer.from_pretrained("gpt2-small", device="cuda")
sae, cfg_dict, sparsity = SAE.from_pretrained(
    release="gpt2-small-res-jb",
    sae_id="blocks.8.hook_resid_pre",
    device="cuda"
)

# Encode activations to sparse features
tokens = model.to_tokens("Hello world")
_, cache = model.run_with_cache(tokens)
activations = cache["resid_pre", 8]

features = sae.encode(activations)  # Sparse feature activations
reconstructed = sae.decode(features)  # Reconstructed activations
```

## 核心概念

### 稀疏自编码器
SAE 将密集的神经激活分解为稀疏的、可解释的特征：
- **编码器**: 将 d_model → d_sae（通常扩展 4-16 倍）
- **ReLU/TopK**: 强制稀疏性
- **解码器**: 重构原始激活

### 训练损失
`Loss = MSE(original, reconstructed) + L1_coefficient × L1(features)`

### 关键指标
- **L0**: 活跃特征的平均数量（目标：50-200）
- **CE Loss Score**: 交叉熵恢复率与原始模型对比（目标：80-95%）
- **死亡特征**: 从未激活的特征（目标：<5%）

## 可用的预训练 SAE

| 发布版本 | 模型 | 描述 |
|---------|-------|-------------|
| `gpt2-small-res-jb` | GPT-2 Small | 残差流 SAE |
| `gemma-2b-res` | Gemma 2B | 残差流 SAE |
| Various | 搜索 HuggingFace | 社区训练的 SAE |
