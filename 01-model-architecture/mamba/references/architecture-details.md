# Mamba 架构细节

## 选择性状态空间机制

Mamba 的核心创新是 **选择性 SSM（S6）** 层，它使状态空间模型参数依赖于输入。

### S6 的工作原理

**传统 SSM**（非选择性）：
```python
# 对所有输入使用固定的 A、B、C 矩阵
h(t) = A * h(t-1) + B * x(t)  # 状态更新
y(t) = C * h(t)                # 输出
```

**Mamba 的选择性 SSM**：
```python
# 依赖于输入的参数
B(t) = Linear_B(x(t))  # 选择机制
C(t) = Linear_C(x(t))  # 输出投影
Δ(t) = Linear_Δ(x(t))  # 离散化步长

# 选择性状态更新
h(t) = discretize(A, Δ(t)) * h(t-1) + Δ(t) * B(t) * x(t)
y(t) = C(t) * h(t)
```

### 关键优势

**1. 基于内容的推理**：
- 可以根据输入选择性地记忆或遗忘
- 解决了传统 SSM 在离散模态上的弱点
- 示例：记住重要的 token，遗忘填充内容

**2. 输入依赖的选择**：
```python
# Mamba 对每个 token 决定要记住什么
if is_important(x(t)):
    Δ(t) = large_value   # 保持在状态中
else:
    Δ(t) = small_value   # 快速遗忘
```

**3. 无需注意力机制**：
- 用 O(n) 的状态更新替代 O(n²) 的注意力
- 状态维度是常数（通常为 16）

## 模型配置

### 核心参数

```python
from mamba_ssm import Mamba

model = Mamba(
    d_model=256,      # 隐藏维度（256、512、768、1024、2048）
    d_state=16,       # SSM 状态维度（固定为 16 最优）
    d_conv=4,         # 局部卷积宽度（4 是标准值）
    expand=2,         # 扩展因子（1.5-2.0）
    dt_rank="auto",   # Δ 投影的秩（auto = d_model / 16）
    dt_min=0.001,     # Δ 初始化最小值（控制遗忘速率）
    dt_max=0.1,       # Δ 初始化最大值
    dt_init="random", # Δ 初始化方式（random、constant）
    dt_scale=1.0,     # Δ 缩放因子
    conv_bias=True,   # 在卷积中使用偏置
    bias=False        # 在线性投影中使用偏置
)
```

### 参数影响

**d_state**（SSM 状态维度）：
- 标准：16（消融实验证明最优）
- 较小（8）：更快但容量较小
- 较大（32、64）：改进最小，速度慢 2 倍

**expand**（块扩展）：
- 标准：2.0
- 范围：1.5-2.0
- 控制内部维度 = expand * d_model

**d_conv**（卷积宽度）：
- 标准：4
- SSM 之前的局部上下文窗口
- 有助于位置信息处理

**dt_rank**（Δ 投影秩）：
- 自动：d_model / 16（推荐）
- 控制 Δ 参数效率
- 较低秩 = 更高效但表达能力较弱

## Mamba 块结构

```python
# Mamba 块（替代 Transformer 块）
class MambaBlock(nn.Module):
    def __init__(self, d_model):
        self.norm = RMSNorm(d_model)
        self.mamba = Mamba(d_model, d_state=16, d_conv=4, expand=2)

    def forward(self, x):
        return x + self.mamba(self.norm(x))  # 残差连接

# 完整模型（Mamba 块堆叠）
model = nn.Sequential(
    Embedding(...),
    *[MambaBlock(d_model) for _ in range(n_layers)],
    RMSNorm(d_model),
    LMHead(...)
)
```

**与 Transformer 的关键区别**：
- 没有多头注意力（MHA）
- 没有前馈网络（FFN）
- 每个块只有一个 Mamba 层
- 层数是同等 Transformer 的 2 倍

## 硬件感知实现

### 并行算法

Mamba 使用 **基于扫描的并行算法** 进行训练：

```python
# 并行模式（训练）
# GPU 内核融合操作
y = parallel_scan(A, B, C, x)  # O(n log n) 并行

# 顺序模式（推理）
# 常量内存的 RNN 风格
h = 0
for x_t in sequence:
    h = A*h + B*x_t
    y_t = C*h
```

### 内存效率

**训练**：
- 在反向传播中重新计算激活值
- 类似 FlashAttention 策略
- 内存：O(batch_size * seq_len * d_model)

**推理**：
- RNN 风格的顺序处理
- 状态大小：O(d_model * d_state) = 常量
- 不需要 KV 缓存（巨大优势！）

### CUDA 内核优化

```python
# 融合内核操作
- 离散化（连续 → 离散 A、B）
- SSM 递归（并行扫描）
- 卷积（高效 1D 卷积）
- 全部在单个 GPU 内核中完成
```

## 层数扩展

Mamba 模型使用的层数是 Transformer 的 **2 倍**：

| 模型 | d_model | n_layers | 参数量 |
|-------|---------|----------|--------|
| Mamba-130M | 768 | 24 | 130M |
| Mamba-370M | 1024 | 48 | 370M |
| Mamba-790M | 1536 | 48 | 790M |
| Mamba-1.4B | 2048 | 48 | 1.4B |
| Mamba-2.8B | 2560 | 64 | 2.8B |

**为什么是 2 倍层数？**
- Mamba 块更简单（没有 MHA、没有 FFN）
- 每层参数少约 50%
- 层数翻倍以匹配计算预算

## 初始化策略

```python
# Δ（离散化步长）初始化
dt_init_floor = 1e-4
dt = torch.exp(
    torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min))
    + math.log(dt_min)
).clamp(min=dt_init_floor)

# A（状态转移）初始化
A = -torch.exp(torch.rand(d_inner, d_state))  # 负值以保持稳定性

# B、C（输入/输出）初始化
B = torch.randn(d_inner, d_state)
C = torch.randn(d_inner, d_state)
```

**对稳定性至关重要**：
- A 必须为负值（指数衰减）
- Δ 在 [dt_min, dt_max] 范围内
- 随机初始化有助于多样性

## 资源

- 论文：https://arxiv.org/abs/2312.00752 (Mamba-1)
- 论文：https://arxiv.org/abs/2405.21060 (Mamba-2)
- GitHub：https://github.com/state-spaces/mamba
- 模型：https://huggingface.co/state-spaces
- CUDA 内核：https://github.com/state-spaces/mamba/tree/main/csrc
