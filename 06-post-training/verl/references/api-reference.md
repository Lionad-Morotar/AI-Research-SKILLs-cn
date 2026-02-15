# verl API 参考

## 核心类

### RayPPOTrainer

训练循环的中央控制器。管理资源分配并协调工作组。

```python
from verl import RayPPOTrainer

trainer = RayPPOTrainer(
    config=config,
    resource_pool_manager=resource_manager,
    ray_worker_group_cls=RayWorkerGroup,
)
trainer.init_workers()
trainer.fit()
```

### ResourcePoolManager

使用 Ray PlacementGroups 管理不同工作组之间的 GPU 分配。

```python
from verl.trainer.ppo.resource_pool import ResourcePoolManager

manager = ResourcePoolManager(
    resource_pool_spec={
        "actor_rollout_ref": {"gpu": 4},
        "critic": {"gpu": 2},
    }
)
```

### RayWorkerGroup

分布式方法执行的抽象。生成 Ray actors 并分发方法调用。

```python
from verl.trainer.ppo.ray_worker_group import RayWorkerGroup

worker_group = RayWorkerGroup(
    num_workers=8,
    worker_cls=ActorRolloutRefWorker,
    resource_pool=pool,
)
```

### ActorRolloutRefWorker

实现策略训练、生成和参考模型计算的工作器类。管理混合引擎模式切换。

```python
# 通常通过 YAML 配置，不直接实例化
# 请参阅下面的配置部分
```

### RolloutReplica

推理后端接口，支持 vLLM、SGLang、TensorRT-LLM 和 HuggingFace 实现。

```python
from verl.workers.rollout import RolloutReplica

# 通过配置选择后端
rollout:
  name: vllm  # 或: sglang, hf, tensorrt-llm
```

## 配置模式

### PPO 配置 (`verl/trainer/config/ppo_trainer.yaml`)

```yaml
# 数据配置
data:
  train_files: /path/to/train.parquet
  val_files: /path/to/val.parquet
  train_batch_size: 256        # 提示词的全局批大小
  max_prompt_length: 512
  max_response_length: 2048

# 算法配置
algorithm:
  adv_estimator: gae           # gae, grpo, rloo, reinforce_plus_plus
  gamma: 0.99                  # 折扣因子
  lam: 0.95                    # GAE lambda
  use_kl_in_reward: false      # 在奖励中添加 KL 项

# Actor 配置
actor_rollout_ref:
  model:
    path: Qwen/Qwen2.5-7B-Instruct
    backend: fsdp              # fsdp, fsdp2, megatron
  actor:
    ppo_mini_batch_size: 64    # actor 更新的小批大小
    ppo_epochs: 1              # actor 更新轮数
    clip_ratio: 0.2            # PPO 裁剪范围
    use_kl_loss: true          # 在 actor 中使用 KL 损失
    kl_loss_coef: 0.001        # KL 损失系数
    kl_loss_type: low_var      # KL 散度计算方法
    loss_agg_mode: token-mean  # token-mean 或 sequence-mean
    gradient_checkpointing: true
    max_grad_norm: 1.0         # 梯度裁剪
    lr: 1e-6                   # 学习率
  rollout:
    name: vllm                 # vllm, sglang, hf
    n: 8                       # 每个提示词的样本数
    temperature: 0.7
    top_p: 0.95
    log_prob_micro_batch_size: 8

# Critic 配置（仅 PPO）
critic:
  model:
    path: Qwen/Qwen2.5-7B-Instruct
  ppo_mini_batch_size: 64
  ppo_epochs: 1                # 默认为 actor 轮数

# 训练器配置
trainer:
  total_epochs: 3
  n_gpus_per_node: 8
  nnodes: 1
  save_freq: 100
  experiment_name: my_experiment
  async_weight_update: false
```

### GRPO 配置 (`docs/algo/grpo.md`)

```yaml
algorithm:
  adv_estimator: grpo          # 启用 GRPO
  gamma: 1.0
  lam: 1.0

actor_rollout_ref:
  rollout:
    n: 8                       # GRPO 必须大于 1
  actor:
    use_kl_loss: true          # GRPO 必需
    kl_loss_coef: 0.001
    kl_loss_type: low_var      # 或: k1, k2, k3
    loss_agg_mode: token-mean
```

### 多轮配置 (`verl/trainer/config/rollout/rollout.yaml`)

```yaml
actor_rollout_ref:
  rollout:
    name: sglang               # 多轮必需
    multi_turn:
      enable: true
      tool_config_path: /path/to/tools.yaml
      interaction_config_path: /path/to/interaction.yaml
```

## 奖励函数

### 内置奖励类型

```yaml
# 基于模型的奖励
reward_model:
  path: OpenRLHF/Llama-3-8b-rm-700k

# 自定义函数奖励
custom_reward_function:
  path: /path/to/reward.py
  name: compute_score          # 函数名，默认: compute_score
```

### 自定义奖励函数签名

```python
# reward.py
def compute_score(responses: list[str], ground_truths: list[str], **kwargs) -> list[float]:
    """
    为一批响应计算奖励。

    参数:
        responses: 生成的补全
        ground_truths: 数据中的预期答案
        **kwargs: 额外元数据

    返回:
        奖励分数列表（浮点数）
    """
    rewards = []
    for response, gt in zip(responses, ground_truths):
        # 你的奖励逻辑
        score = 1.0 if correct(response, gt) else 0.0
        rewards.append(score)
    return rewards
```

## 后端特定配置

### FSDP 配置

```yaml
actor_rollout_ref:
  actor:
    strategy: fsdp
    fsdp_config:
      mixed_precision: bf16
      sharding_strategy: FULL_SHARD
      offload_policy: false
```

### FSDP2 配置

```yaml
actor_rollout_ref:
  actor:
    strategy: fsdp2
    fsdp_config:
      offload_policy: true     # CPU 卸载
      reshard_after_forward: true
```

### Megatron 配置

```yaml
actor_rollout_ref:
  model:
    backend: megatron
  actor:
    strategy: megatron
    tensor_model_parallel_size: 8
    pipeline_model_parallel_size: 2
    megatron:
      use_mbridge: true        # 格式转换必需
```

### vLLM Rollout 配置

```yaml
actor_rollout_ref:
  rollout:
    name: vllm
    tensor_parallel_size: 2
    gpu_memory_utilization: 0.9
    max_num_seqs: 256
    enforce_eager: false
```

### SGLang Rollout 配置

```yaml
actor_rollout_ref:
  rollout:
    name: sglang
    tp_size: 2
    mem_fraction_static: 0.8
    context_length: 8192
```

## 算法参考

| 算法 | `adv_estimator` | 需要 Critic | 适用场景 |
|------|-----------------|-------------|----------|
| PPO | `gae` | 是 | 稠密奖励，价值估计 |
| GRPO | `grpo` | 否 | 稀疏奖励，数学/推理 |
| RLOO | `rloo` | 否 | 留一基线 |
| REINFORCE++ | `reinforce_plus_plus` | 否 | 方差缩减 |
| DAPO | `dapo` | 否 | 双重自适应优化 |

## 视觉语言模型支持

```yaml
actor_rollout_ref:
  model:
    path: Qwen/Qwen2.5-VL-7B-Instruct
  rollout:
    name: vllm
    enable_vision: true
    max_model_len: 32768
```

## LoRA 配置

```yaml
actor_rollout_ref:
  actor:
    lora:
      enabled: true
      r: 16
      alpha: 32
      target_modules: ["q_proj", "v_proj", "k_proj", "o_proj"]
      dropout: 0.05
```

## 资源

- 文档: https://verl.readthedocs.io/
- GitHub: https://github.com/volcengine/verl
- 论文: https://arxiv.org/abs/2409.19256 (HybridFlow)
