# SAELens 教程

## 教程 1：加载和分析预训练 SAE

### 目标
加载一个预训练的 SAE，并分析哪些特征在特定输入上被激活。

### 分步指南

```python
from transformer_lens import HookedTransformer
from sae_lens import SAE
import torch

# 1. 加载模型和 SAE
model = HookedTransformer.from_pretrained("gpt2-small", device="cuda")
sae, cfg_dict, sparsity = SAE.from_pretrained(
    release="gpt2-small-res-jb",
    sae_id="blocks.8.hook_resid_pre",
    device="cuda"
)

print(f"SAE input dim: {sae.cfg.d_in}")
print(f"SAE hidden dim: {sae.cfg.d_sae}")
print(f"Expansion factor: {sae.cfg.d_sae / sae.cfg.d_in:.1f}x")

# 2. 获取模型激活
prompt = "The capital of France is Paris"
tokens = model.to_tokens(prompt)
_, cache = model.run_with_cache(tokens)
activations = cache["resid_pre", 8]  # [1, seq_len, 768]

# 3. 编码为 SAE 特征
features = sae.encode(activations)  # [1, seq_len, d_sae]

# 4. 分析稀疏性
active_per_token = (features > 0).sum(dim=-1)
print(f"Average active features per token: {active_per_token.float().mean():.1f}")

# 5. 找出每个 token 的 top 特征
str_tokens = model.to_str_tokens(prompt)
for pos in range(len(str_tokens)):
    top_features = features[0, pos].topk(5)
    print(f"\nToken '{str_tokens[pos]}':")
    for feat_idx, feat_val in zip(top_features.indices, top_features.values):
        print(f"  Feature {feat_idx.item()}: {feat_val.item():.3f}")

# 6. 检查重建质量
reconstructed = sae.decode(features)
mse = ((activations - reconstructed) ** 2).mean()
print(f"\nReconstruction MSE: {mse.item():.6f}")
```

---

## 教程 2：训练自定义 SAE

### 目标
在 GPT-2 激活上训练稀疏自编码器。

### 分步指南

```python
from sae_lens import LanguageModelSAERunnerConfig, SAETrainingRunner

# 1. 配置训练
cfg = LanguageModelSAERunnerConfig(
    # 模型
    model_name="gpt2-small",
    hook_name="blocks.6.hook_resid_pre",
    hook_layer=6,
    d_in=768,

    # SAE 架构
    architecture="standard",
    d_sae=768 * 8,  # 8x 扩展
    activation_fn="relu",

    # 训练
    lr=4e-4,
    l1_coefficient=8e-5,
    l1_warm_up_steps=1000,
    train_batch_size_tokens=4096,
    training_tokens=10_000_000,  # 演示用的小规模运行

    # 数据
    dataset_path="monology/pile-uncopyrighted",
    streaming=True,
    context_size=128,

    # 死特征预防
    use_ghost_grads=True,
    dead_feature_window=5000,

    # 日志
    log_to_wandb=True,
    wandb_project="sae-training-demo",

    # 硬件
    device="cuda",
    dtype="float32",
)

# 2. 训练
runner = SAETrainingRunner(cfg)
sae = runner.run()

# 3. 保存
sae.save_model("./my_trained_sae")
```

### 超参数调优指南

| 如果你看到... | 尝试... |
|---------------|--------|
| 高 L0 (>200) | 增加 `l1_coefficient` |
| 低 CE 恢复率 (<80%) | 降低 `l1_coefficient`，增加 `d_sae` |
| 许多死特征 (>5%) | 启用 `use_ghost_grads`，增加 `l1_warm_up_steps` |
| 训练不稳定 | 降低 `lr`，增加 `lr_warm_up_steps` |

---

## 教程 3：特征归因和引导

### 目标
识别哪些 SAE 特征对特定预测有贡献，并使用它们进行引导。

### 分步指南

```python
from transformer_lens import HookedTransformer
from sae_lens import SAE
import torch

model = HookedTransformer.from_pretrained("gpt2-small", device="cuda")
sae, _, _ = SAE.from_pretrained(
    release="gpt2-small-res-jb",
    sae_id="blocks.8.hook_resid_pre",
    device="cuda"
)

# 1. 对特定预测进行特征归因
prompt = "The capital of France is"
tokens = model.to_tokens(prompt)
_, cache = model.run_with_cache(tokens)
activations = cache["resid_pre", 8]
features = sae.encode(activations)

# 目标 token
target_token = model.to_single_token(" Paris")

# 计算特征对目标 logit 的贡献
# contribution = feature_activation * decoder_weight * unembedding
W_dec = sae.W_dec  # [d_sae, d_model]
W_U = model.W_U    # [d_model, d_vocab]

# 特征方向投影到词表
feature_to_logit = W_dec @ W_U  # [d_sae, d_vocab]

# 每个特征对最后位置 "Paris" 的贡献
feature_acts = features[0, -1]  # [d_sae]
contributions = feature_acts * feature_to_logit[:, target_token]

# 贡献最大的特征
top_features = contributions.topk(10)
print("Top features contributing to 'Paris':")
for idx, val in zip(top_features.indices, top_features.values):
    print(f"  Feature {idx.item()}: {val.item():.3f}")

# 2. 特征引导
def steer_with_feature(feature_idx, strength=5.0):
    """将特征方向添加到残差流。"""
    feature_direction = sae.W_dec[feature_idx]  # [d_model]

    def hook(activation, hook_obj):
        activation[:, -1, :] += strength * feature_direction
        return activation

    output = model.generate(
        tokens,
        max_new_tokens=10,
        fwd_hooks=[("blocks.8.hook_resid_pre", hook)]
    )
    return model.to_string(output[0])

# 尝试用 top 特征进行引导
top_feature_idx = top_features.indices[0].item()
print(f"\nSteering with feature {top_feature_idx}:")
print(steer_with_feature(top_feature_idx, strength=10.0))
```

---

## 教程 4：特征消融

### 目标
通过消融来测试特征的因果重要性。

### 分步指南

```python
from transformer_lens import HookedTransformer
from sae_lens import SAE
import torch

model = HookedTransformer.from_pretrained("gpt2-small", device="cuda")
sae, _, _ = SAE.from_pretrained(
    release="gpt2-small-res-jb",
    sae_id="blocks.8.hook_resid_pre",
    device="cuda"
)

prompt = "The capital of France is"
tokens = model.to_tokens(prompt)

# 基线预测
baseline_logits = model(tokens)
target_token = model.to_single_token(" Paris")
baseline_prob = torch.softmax(baseline_logits[0, -1], dim=-1)[target_token].item()
print(f"Baseline P(Paris): {baseline_prob:.4f}")

# 获取要消融的特征
_, cache = model.run_with_cache(tokens)
activations = cache["resid_pre", 8]
features = sae.encode(activations)
top_features = features[0, -1].topk(10).indices

# 逐个消融 top 特征
for feat_idx in top_features:
    def ablation_hook(activation, hook, feat_idx=feat_idx):
        # 编码 → 将特征置零 → 解码
        feats = sae.encode(activation)
        feats[:, :, feat_idx] = 0
        return sae.decode(feats)

    ablated_logits = model.run_with_hooks(
        tokens,
        fwd_hooks=[("blocks.8.hook_resid_pre", ablation_hook)]
    )
    ablated_prob = torch.softmax(ablated_logits[0, -1], dim=-1)[target_token].item()
    change = (ablated_prob - baseline_prob) / baseline_prob * 100
    print(f"Ablate feature {feat_idx.item()}: P(Paris)={ablated_prob:.4f} ({change:+.1f}%)")
```

---

## 教程 5：比较不同提示词之间的特征

### 目标
找出哪些特征对某个概念一致地激活。

### 分步指南

```python
from transformer_lens import HookedTransformer
from sae_lens import SAE
import torch

model = HookedTransformer.from_pretrained("gpt2-small", device="cuda")
sae, _, _ = SAE.from_pretrained(
    release="gpt2-small-res-jb",
    sae_id="blocks.8.hook_resid_pre",
    device="cuda"
)

# 测试关于同一概念的提示词
prompts = [
    "The Eiffel Tower is located in",
    "Paris is the capital of",
    "France's largest city is",
    "The Louvre museum is in",
]

# 收集特征激活
all_features = []
for prompt in prompts:
    tokens = model.to_tokens(prompt)
    _, cache = model.run_with_cache(tokens)
    activations = cache["resid_pre", 8]
    features = sae.encode(activations)
    # 取各位置的最大激活
    max_features = features[0].max(dim=0).values
    all_features.append(max_features)

all_features = torch.stack(all_features)  # [n_prompts, d_sae]

# 找出一致激活的特征
mean_activation = all_features.mean(dim=0)
min_activation = all_features.min(dim=0).values

# 在所有提示词中都激活的特征
consistent_features = (min_activation > 0.5).nonzero().squeeze(-1)
print(f"Features active in all prompts: {len(consistent_features)}")

# 最一致的特征
top_consistent = mean_activation[consistent_features].topk(min(10, len(consistent_features)))
print("\nTop consistent features (possibly 'France/Paris' related):")
for idx, val in zip(top_consistent.indices, top_consistent.values):
    feat_idx = consistent_features[idx].item()
    print(f"  Feature {feat_idx}: mean activation {val.item():.3f}")
```

---

## 外部资源

### 官方教程
- [基础加载与分析](https://github.com/jbloomAus/SAELens/blob/main/tutorials/basic_loading_and_analysing.ipynb)
- [训练 SAE](https://github.com/jbloomAus/SAELens/blob/main/tutorials/training_a_sparse_autoencoder.ipynb)
- [使用特征的 Logits Lens](https://github.com/jbloomAus/SAELens/blob/main/tutorials/logits_lens_with_features.ipynb)

### ARENA 课程
综合 SAE 课程：https://www.lesswrong.com/posts/LnHowHgmrMbWtpkxx/intro-to-superposition-and-sparse-autoencoders-colab

### 关键论文
- [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features) - Anthropic (2023)
- [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/) - Anthropic (2024)
- [Sparse Autoencoders Find Interpretable Features](https://arxiv.org/abs/2309.08600) - ICLR 2024
