# @orchestra-research/ai-research-skills

为你的编码智能体（Claude Code、OpenCode、Cursor、Gemini CLI 等）安装 AI 研究工程 skill。

```bash
npx @orchestra-research/ai-research-skills
```

## 功能特性

- **83 个 skill**，涵盖 20 个 AI 研究工程类别
- **自动检测**已安装的编码智能体
- **交互式安装器**，提供引导式体验
- **全局或本地安装** — 使用符号链接全局安装，或使用 `--local` 按项目安装，实现版本控制的项目专属 skill 集合
- **支持 8 种智能体**：Claude Code、OpenCode、OpenClaw、Cursor、Codex、Gemini CLI、Qwen Code 和共享的 `.agents/`

## 快速开始

运行交互式安装器：

```bash
npx @orchestra-research/ai-research-skills
```

这将：
1. 检测你已安装的编码智能体
2. 让你选择安装内容（全部、按类别或快速启动包）
3. 从 GitHub 下载 skill
4. 创建指向每个智能体 skill 目录的符号链接

## 命令

```bash
# 交互模式（推荐）
npx @orchestra-research/ai-research-skills

# 安装所有内容（全局）
npx @orchestra-research/ai-research-skills install --all

# 安装特定类别
npx @orchestra-research/ai-research-skills install post-training

# 列出已安装的 skill
npx @orchestra-research/ai-research-skills list

# 更新所有 skill
npx @orchestra-research/ai-research-skills update
```

### 本地安装（按项目）

将 skill 直接安装到你的项目目录中，这样不同的项目可以有不同的 skill 集合：

```bash
# 将所有 skill 本地安装到当前项目
npx @orchestra-research/ai-research-skills install --all --local

# 本地安装特定类别
npx @orchestra-research/ai-research-skills install --category post-training --local

# 列出本地安装的 skill
npx @orchestra-research/ai-research-skills list --local

# 更新本地 skill
npx @orchestra-research/ai-research-skills update --local

# 卸载本地 skill
npx @orchestra-research/ai-research-skills uninstall --local
```

本地安装会将 skill（而非符号链接）复制到项目内的智能体目录中：

```
my-project/
├── .claude/skills/        # Claude Code 会读取这些
│   ├── grpo-rl-training/
│   └── vllm/
├── .cursor/skills/        # Cursor 会读取这些
│   ├── grpo-rl-training/
│   └── vllm/
├── .orchestra-skills.json # 跟踪已安装的 skill
└── ...
```

优势：
- **按项目配置 skill**：每个项目只获取它需要的 skill
- **版本控制**：将 skill 提交到你的仓库，整个团队都可以使用
- **可复现**：锁定文件（`.orchestra-skills.json`）跟踪已安装内容

## 类别

| 类别 | Skill 数量 | 描述 |
|----------|--------|-------------|
| 模型架构 | 6 | LitGPT、Mamba、TorchTitan、Megatron... |
| 后训练 | 8 | GRPO、verl、slime、miles、torchforge... |
| 微调 | 5 | Axolotl、Unsloth、PEFT、Torchtune... |
| 分布式训练 | 6 | DeepSpeed、FSDP、Megatron... |
| 推理服务 | 4 | vLLM、TensorRT-LLM、SGLang... |
| 优化 | 6 | Flash Attention、GPTQ、AWQ... |
| 以及另外 14 个类别... | | |

## 工作原理

### 全局安装（默认）

1. **规范存储**：skill 统一存储在 `~/.orchestra/skills/`
2. **符号链接**：每个智能体获得指向规范副本的符号链接
3. **自动激活**：当你讨论相关主题时，skill 会自动激活

```
~/.orchestra/skills/       # 唯一数据源
├── 06-post-training/
│   ├── verl/
│   └── grpo-rl-training/
└── ...

~/.claude/skills/          # Claude Code 的符号链接
├── verl → ~/.orchestra/skills/.../verl
└── grpo-rl-training → ...

~/.cursor/skills/          # Cursor 的符号链接
└── (相同的链接)
```

### 本地安装（`--local`）

1. **直接复制**：skill 被复制到项目内的智能体目录中
2. **版本控制**：文件可以提交到 git 供团队共享
3. **锁定文件**：`.orchestra-skills.json` 跟踪已安装内容

```
my-project/
├── .claude/skills/verl/           # 为 Claude Code 复制
├── .cursor/skills/verl/           # 为 Cursor 复制
├── .codex/skills/verl/            # 为 Codex 复制
└── .orchestra-skills.json         # 锁定文件
```

## 支持的智能体

| 智能体 | 配置目录 |
|-------|-----------------|
| Claude Code | `~/.claude` |
| OpenCode | `~/.config/opencode` |
| OpenClaw | `~/.openclaw` |
| Cursor | `~/.cursor` |
| Codex (OpenAI) | `~/.codex` |
| Gemini CLI | `~/.gemini` |
| Qwen Code | `~/.qwen` |
| 共享智能体 | `~/.agents` |

## 许可证

MIT - Orchestra Research
