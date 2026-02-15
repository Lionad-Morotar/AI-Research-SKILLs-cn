# PyTorch Lightning 超参数调优

## 与调优框架集成

Lightning 与流行的超参数调优库无缝集成。

### 1. Ray Tune 集成

**安装**：
```bash
pip install ray[tune]
pip install lightning
```

**基础 Ray Tune 示例**：

```python
import lightning as L
from ray import tune
from ray.tune.integration.pytorch_lightning import TuneReportCallback

class LitModel(L.LightningModule):
    def __init__(self, lr, batch_size):
        super().__init__()
        self.lr = lr
        self.batch_size = batch_size
        self.model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 1))

    def training_step(self, batch, batch_idx):
        loss = self.model(batch).mean()
        self.log('train_loss', loss)
        return loss

    def validation_step(self, batch, batch_idx):
        val_loss = self.model(batch).mean()
        self.log('val_loss', val_loss)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

def train_fn(config):
    """Ray Tune 的训练函数。"""
    model = LitModel(lr=config["lr"], batch_size=config["batch_size"])

    # 添加回调以向 Tune 报告指标
    trainer = L.Trainer(
        max_epochs=10,
        callbacks=[TuneReportCallback({"loss": "val_loss"}, on="validation_end")]
    )

    trainer.fit(model, train_loader, val_loader)

# 定义搜索空间
config = {
    "lr": tune.loguniform(1e-5, 1e-1),
    "batch_size": tune.choice([16, 32, 64, 128])
}

# 运行超参数搜索
analysis = tune.run(
    train_fn,
    config=config,
    num_samples=20,  # 20 次试验
    resources_per_trial={"gpu": 1}
)

# 最佳超参数
best_config = analysis.get_best_config(metric="loss", mode="min")
print(f"最佳配置：{best_config}")
```

**高级：基于种群的训练 (PBT)**：

```python
from ray.tune.schedulers import PopulationBasedTraining

# PBT 调度器
scheduler = PopulationBasedTraining(
    time_attr='training_iteration',
    metric='val_loss',
    mode='min',
    perturbation_interval=5,  # 每 5 个 epoch 扰动一次
    hyperparam_mutations={
        "lr": tune.loguniform(1e-5, 1e-1),
        "batch_size": [16, 32, 64, 128]
    }
)

analysis = tune.run(
    train_fn,
    config=config,
    num_samples=8,  # 种群大小
    scheduler=scheduler,
    resources_per_trial={"gpu": 1}
)
```

### 2. Optuna 集成

**安装**：
```bash
pip install optuna
pip install optuna-integration
```

**Optuna 示例**：

```python
import optuna
from optuna.integration import PyTorchLightningPruningCallback

def objective(trial):
    # 建议超参数
    lr = trial.suggest_loguniform('lr', 1e-5, 1e-1)
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64, 128])
    n_layers = trial.suggest_int('n_layers', 1, 3)
    hidden_size = trial.suggest_int('hidden_size', 64, 512, step=64)

    # 创建模型
    model = LitModel(lr=lr, n_layers=n_layers, hidden_size=hidden_size)

    # 剪枝回调（对差试验的早停）
    pruning_callback = PyTorchLightningPruningCallback(trial, monitor="val_loss")

    trainer = L.Trainer(
        max_epochs=20,
        callbacks=[pruning_callback],
        enable_progress_bar=False,
        logger=False
    )

    trainer.fit(model, train_loader, val_loader)

    return trainer.callback_metrics["val_loss"].item()

# 创建研究
study = optuna.create_study(
    direction='minimize',
    pruner=optuna.pruners.MedianPruner()  # 早期剪枝差试验
)

# 优化
study.optimize(objective, n_trials=50, timeout=3600)

# 最佳参数
print(f"最佳试验：{study.best_trial.params}")
print(f"最佳值：{study.best_value}")

# 可视化
optuna.visualization.plot_optimization_history(study).show()
optuna.visualization.plot_param_importances(study).show()
```

**Optuna 分布式训练**：

```python
import optuna

# 分布式优化的共享数据库
storage = optuna.storages.RDBStorage(
    url='postgresql://user:pass@localhost/optuna'
)

study = optuna.create_study(
    study_name='distributed_study',
    storage=storage,
    load_if_exists=True,
    direction='minimize'
)

# 在多台机器上运行
study.optimize(objective, n_trials=50)
```

### 3. Weights & Biases (WandB) Sweeps

**安装**：
```bash
pip install wandb
```

**WandB sweep 配置**（`sweep.yaml`）：
```yaml
program: train.py
method: bayes
metric:
  name: val_loss
  goal: minimize
parameters:
  lr:
    distribution: log_uniform_values
    min: 0.00001
    max: 0.1
  batch_size:
    values: [16, 32, 64, 128]
  optimizer:
    values: ['adam', 'sgd', 'adamw']
  dropout:
    distribution: uniform
    min: 0.0
    max: 0.5
```

**训练脚本**（`train.py`）：
```python
import wandb
import lightning as L
from lightning.pytorch.loggers import WandbLogger

def train():
    # 初始化 wandb
    wandb.init()
    config = wandb.config

    # 使用 sweep 参数创建模型
    model = LitModel(
        lr=config.lr,
        batch_size=config.batch_size,
        optimizer=config.optimizer,
        dropout=config.dropout
    )

    # WandB 日志记录器
    wandb_logger = WandbLogger(project='hyperparameter-sweep')

    trainer = L.Trainer(
        max_epochs=20,
        logger=wandb_logger
    )

    trainer.fit(model, train_loader, val_loader)

if __name__ == '__main__':
    train()
```

**启动 sweep**：
```bash
# 初始化 sweep
wandb sweep sweep.yaml
# 输出：wandb: Created sweep with ID: abc123

# 运行智能体（可在多台机器上运行）
wandb agent your-entity/your-project/abc123
```

### 4. Hyperopt 集成

**安装**：
```bash
pip install hyperopt
```

**Hyperopt 示例**：

```python
from hyperopt import hp, fmin, tpe, Trials

def objective(params):
    model = LitModel(
        lr=params['lr'],
        batch_size=int(params['batch_size']),
        hidden_size=int(params['hidden_size'])
    )

    trainer = L.Trainer(
        max_epochs=10,
        enable_progress_bar=False,
        logger=False
    )

    trainer.fit(model, train_loader, val_loader)

    # 返回损失（最小化）
    return trainer.callback_metrics["val_loss"].item()

# 定义搜索空间
space = {
    'lr': hp.loguniform('lr', np.log(1e-5), np.log(1e-1)),
    'batch_size': hp.quniform('batch_size', 16, 128, 16),
    'hidden_size': hp.quniform('hidden_size', 64, 512, 64)
}

# 优化
trials = Trials()
best = fmin(
    fn=objective,
    space=space,
    algo=tpe.suggest,  # 树形 Parzen 估计器
    max_evals=50,
    trials=trials
)

print(f"最佳超参数：{best}")
```

## Lightning 内置调优

### 自动学习率查找器

```python
class LitModel(L.LightningModule):
    def __init__(self, lr=1e-3):
        super().__init__()
        self.lr = lr
        self.model = nn.Linear(10, 1)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    def training_step(self, batch, batch_idx):
        loss = self.model(batch).mean()
        return loss

# 查找最优学习率
model = LitModel()
trainer = L.Trainer(auto_lr_find=True)

# 在训练前运行学习率查找器
trainer.tune(model, train_loader)

# 或手动
from lightning.pytorch.tuner import Tuner
tuner = Tuner(trainer)
lr_finder = tuner.lr_find(model, train_loader)

# 绘制结果
fig = lr_finder.plot(suggest=True)
fig.show()

# 获取建议的学习率
suggested_lr = lr_finder.suggestion()
print(f"建议的学习率：{suggested_lr}")

# 更新模型
model.lr = suggested_lr

# 使用最优学习率训练
trainer.fit(model, train_loader)
```

### 自动批次大小查找器

```python
class LitModel(L.LightningModule):
    def __init__(self, batch_size=32):
        super().__init__()
        self.batch_size = batch_size
        self.model = nn.Linear(10, 1)

    def train_dataloader(self):
        return DataLoader(dataset, batch_size=self.batch_size)

model = LitModel()
trainer = L.Trainer(auto_scale_batch_size='binsearch')

# 查找最优批次大小
trainer.tune(model)

print(f"最优批次大小：{model.batch_size}")

# 使用最优批次大小训练
trainer.fit(model, train_loader)
```

## 高级调优策略

### 1. 多保真度优化（连续减半）

```python
from ray.tune.schedulers import ASHAScheduler

# ASHA：异步连续减半算法
scheduler = ASHAScheduler(
    max_t=100,  # 最大 epoch
    grace_period=10,  # 停止前的最小 epoch
    reduction_factor=2  # 每轮资源减半
)

analysis = tune.run(
    train_fn,
    config=config,
    num_samples=64,
    scheduler=scheduler,
    resources_per_trial={"gpu": 1}
)
```

**工作原理**：
- 启动 64 个试验
- 10 个 epoch 后，停止后 50%（剩余 32 个试验）
- 20 个 epoch 后，停止后 50%（剩余 16 个试验）
- 40 个 epoch 后，停止后 50%（剩余 8 个试验）
- 80 个 epoch 后，停止后 50%（剩余 4 个试验）
- 剩余 4 个试验运行到完成（100 个 epoch）

### 2. 贝叶斯优化

```python
from ray.tune.search.bayesopt import BayesOptSearch

search = BayesOptSearch(
    metric="val_loss",
    mode="min"
)

analysis = tune.run(
    train_fn,
    config=config,
    num_samples=50,
    search_alg=search,
    resources_per_trial={"gpu": 1}
)
```

### 3. 网格搜索

```python
from ray import tune

# 穷举网格搜索
config = {
    "lr": tune.grid_search([1e-5, 1e-4, 1e-3, 1e-2]),
    "batch_size": tune.grid_search([16, 32, 64, 128]),
    "optimizer": tune.grid_search(['adam', 'sgd', 'adamw'])
}

# 总试验数：4 × 4 × 3 = 48
analysis = tune.run(train_fn, config=config)
```

### 4. 随机搜索

```python
config = {
    "lr": tune.loguniform(1e-5, 1e-1),
    "batch_size": tune.choice([16, 32, 64, 128]),
    "dropout": tune.uniform(0.0, 0.5),
    "hidden_size": tune.randint(64, 512)
}

# 随机采样
analysis = tune.run(
    train_fn,
    config=config,
    num_samples=100  # 100 个随机样本
)
```

## 最佳实践

### 1. 从简单开始

```python
# 阶段 1：粗搜索（快速）
coarse_config = {
    "lr": tune.loguniform(1e-5, 1e-1),
    "batch_size": tune.choice([32, 64])
}
coarse_analysis = tune.run(train_fn, config=coarse_config, num_samples=10, max_epochs=5)

# 阶段 2：在最佳值附近精调（慢速）
best_lr = coarse_analysis.best_config["lr"]
fine_config = {
    "lr": tune.uniform(best_lr * 0.5, best_lr * 2),
    "batch_size": tune.choice([16, 32, 64, 128])
}
fine_analysis = tune.run(train_fn, config=fine_config, num_samples=20, max_epochs=20)
```

### 2. 使用检查点

```python
def train_fn(config, checkpoint_dir=None):
    model = LitModel(lr=config["lr"])

    trainer = L.Trainer(
        max_epochs=100,
        callbacks=[
            TuneReportCheckpointCallback(
                metrics={"loss": "val_loss"},
                filename="checkpoint",
                on="validation_end"
            )
        ]
    )

    # 如果存在则从检查点恢复
    ckpt_path = None
    if checkpoint_dir:
        ckpt_path = os.path.join(checkpoint_dir, "checkpoint")

    trainer.fit(model, train_loader, val_loader, ckpt_path=ckpt_path)
```

### 3. 监控资源使用

```python
import GPUtil

def train_fn(config):
    # 训练前
    GPUs = GPUtil.getGPUs()
    print(f"训练前 GPU 内存：{GPUs[0].memoryUsed} MB")

    # 训练
    model = LitModel(lr=config["lr"], batch_size=config["batch_size"])
    trainer.fit(model, train_loader)

    # 训练后
    GPUs = GPUtil.getGPUs()
    print(f"训练后 GPU 内存：{GPUs[0].memoryUsed} MB")
```

## 常见问题

### 问题：试验内存不足

**解决方案**：减少并发试验或批次大小
```python
analysis = tune.run(
    train_fn,
    config=config,
    resources_per_trial={"gpu": 0.5},  # 每 GPU 2 个试验
    max_concurrent_trials=2  # 限制并发试验
)
```

### 问题：超参数搜索太慢

**解决方案**：使用早停调度器
```python
from ray.tune.schedulers import ASHAScheduler

scheduler = ASHAScheduler(
    max_t=100,
    grace_period=5,  # 5 个 epoch 后停止差试验
    reduction_factor=3
)
```

### 问题：无法复现最佳试验

**解决方案**：在训练函数中设置种子
```python
def train_fn(config):
    L.seed_everything(42, workers=True)
    # 其余训练...
```

## 资源

- Ray Tune + Lightning：https://docs.ray.io/en/latest/tune/examples/tune-pytorch-lightning.html
- Optuna：https://optuna.readthedocs.io/
- WandB Sweeps：https://docs.wandb.ai/guides/sweeps
- Lightning Tuner：https://lightning.ai/docs/pytorch/stable/tuning.html
