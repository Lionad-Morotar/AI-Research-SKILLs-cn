# 参考：DeviceMesh 入门（PyTorch 教程）

**来源（官方）：** PyTorch Recipes — "Getting Started with DeviceMesh"
https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html
创建时间：2024年1月24日 • 最后更新：2025年7月18日 • 最后验证：2024年11月5日

## DeviceMesh 是什么（教程定义）
DeviceMesh 是一个更高层的抽象，用于**管理 ProcessGroups**，使多维并行的通信组设置更加简单。

教程动机：
- 没有 DeviceMesh 时，用户必须手动计算 rank 分组（复制/分片组）并创建多个进程组。
- 有 DeviceMesh 时，你用形状（如 2D mesh）描述拓扑，并按维度名称切分子 mesh。

## 对 FSDP2 的意义
FSDP2 `fully_shard(..., mesh=...)` 接受一个 `DeviceMesh`：
- 1D mesh：在 DP worker 之间进行标准的完整分片。
- 2D mesh：混合分片（HSDP），结合跨 mesh 维度的复制和分片。

因此智能体应该：
- 尽早创建 DeviceMesh（在 init_process_group 和设置 CUDA 设备之后）。
- 如果与 TP 或其他维度组合，将正确的（子）mesh 传入 `fully_shard`。
