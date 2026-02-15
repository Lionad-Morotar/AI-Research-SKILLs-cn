# NPM 包计划：@orchestra-research/skills

## 概述

创建一个 npm/npx 包，允许用户轻松地将 AI 研究 skill 安装到他们首选的编码智能体（Claude Code、Cursor、Codex、Windsurf 等）。

## 包名选项

- `@orchestra-research/skills`（推荐 - 作用域包，专业）
- `ai-research-skills`（简单，可能冲突）
- `orchestra-skills`（简短，品牌化）

## 架构

### 灵感来源

基于对现有解决方案的研究：
- **vercel-labs/skills**：规范存储 + 符号链接，支持 27 个智能体，锁文件
- **openskills**：通用加载器，AGENTS.md 生成
- **add-skill**：零依赖，自动检测

### 核心组件

```
@orchestra-research/skills/
├── bin/
│   └── cli.js                 # CLI 入口点
├── src/
│   ├── agents/                # 智能体特定的处理器
│   │   ├── claude.js          # .claude/skills/
│   │   ├── cursor.js          # .cursor/skills/
│   │   ├── codex.js           # .codex/skills/
│   │   ├── windsurf.js        # .windsurf/skills/
│   │   ├── copilot.js         # .github/copilot-instructions.md
│   │   └── index.js           # 智能体注册表
│   ├── commands/
│   │   ├── install.js         # 安装 skill
│   │   ├── list.js            # 列出可用/已安装的 skill
│   │   ├── update.js          # 更新 skill
│   │   ├── remove.js          # 移除 skill
│   │   └── detect.js          # 检测已安装的智能体
│   ├── storage/
│   │   ├── canonical.js       # ~/.orchestra-skills/ 管理
│   │   ├── lock.js            # 锁文件管理
│   │   └── symlink.js         # 符号链接工具
│   ├── registry/
│   │   └── skills.json        # Skill 清单（或从 GitHub 获取）
│   └── utils/
│       ├── fetch.js           # 从 GitHub 下载 skill
│       └── format.js          # 为不同智能体格式化
├── package.json
└── README.md
```

## 支持的智能体（7 个已验证）

以下所有智能体都已验证支持相同格式的 SKILL.md 文件。

| 智能体 | 配置位置 | Skills 位置 | 来源 |
|-------|-----------------|-----------------|--------|
| Claude Code | `~/.claude/` | `.claude/skills/` | 本地验证 |
| Cursor | `~/.cursor/` | `.cursor/skills/` | [DeepWiki](https://deepwiki.com/getcursor/cursor) |
| Codex (OpenAI) | `~/.codex/` | `.codex/skills/` | [DeepWiki](https://deepwiki.com/openai/codex) |
| Windsurf | `~/.windsurf/` | `.windsurf/skills/` | [Windsurf 文档](https://docs.windsurf.com/windsurf/cascade/skills) |
| Gemini CLI | `~/.gemini/` | `.gemini/skills/` | [DeepWiki](https://deepwiki.com/google-gemini/gemini-cli) |
| Kilo Code | `~/.kilocode/` | `.kilocode/skills/` | [Kilo 文档](https://kilo.ai/docs/agent-behavior/skills) |
| Qwen Code | `~/.qwen/` | `.qwen/skills/` | [Qwen 文档](https://qwenlm.github.io/qwen-code-docs/)

## CLI 命令

### 安装

```bash
# 全局安装
npm install -g @orchestra-research/skills

# 或使用 npx（推荐）
npx @orchestra-research/skills <command>
```

### 命令

```bash
# 检测已安装的编码智能体
npx @orchestra-research/skills detect

# 列出所有可用的 skill
npx @orchestra-research/skills list

# 按分类列出 skill
npx @orchestra-research/skills list --category post-training

# 列出可用的分类
npx @orchestra-research/skills categories

# 为检测到的智能体安装所有 skill
npx @orchestra-research/skills install --all

# 安装特定分类（用户从列表中选择）
npx @orchestra-research/skills install --category post-training

# 安装多个分类
npx @orchestra-research/skills install --category post-training,fine-tuning,inference

# 安装特定 skill
npx @orchestra-research/skills install verl

# 仅安装到特定智能体
npx @orchestra-research/skills install verl --agent claude

# 安装到项目作用域（当前目录）
npx @orchestra-research/skills install verl --scope project

# 安装到全局作用域（主目录）
npx @orchestra-research/skills install verl --scope global

# 交互模式 - 提示用户选择分类/skill
npx @orchestra-research/skills install --interactive

# 更新所有 skill
npx @orchestra-research/skills update

# 移除 skill
npx @orchestra-research/skills remove verl

# 显示 skill 信息
npx @orchestra-research/skills info verl
```

### 交互式安装流程

当运行 `npx @orchestra-research/skills install --interactive` 时：

```
? 你想安装什么？
  ○ 所有 skill（83 个 skill）
  ○ 按分类选择
  ○ 选择单个 skill

? 选择要安装的分类：（空格选择，回车确认）
  ◉ 01-model-architecture（6 个 skill）
  ◯ 02-tokenization（2 个 skill）
  ◯ 03-fine-tuning（5 个 skill）
  ◉ 06-post-training（8 个 skill）
  ◯ 20-ml-paper-writing（1 个 skill）
  ...

? 确认将 14 个 skill 安装到 Claude Code、Cursor、Gemini CLI？（Y/n）
```

## 存储策略

### 规范存储（推荐）

单一事实来源配合符号链接：

```
~/.orchestra-skills/                    # 规范存储
├── .lock.json                          # 版本控制的锁文件
├── 01-model-architecture/
│   ├── megatron-core/
│   │   └── SKILL.md
│   └── litgpt/
│       └── SKILL.md
├── 06-post-training/
│   ├── verl/
│   │   ├── SKILL.md
│   │   └── references/
│   ├── slime/
│   └── ...
└── ...

~/.claude/skills/                       # 指向规范存储的符号链接
├── verl -> ~/.orchestra-skills/06-post-training/verl
├── slime -> ~/.orchestra-skills/06-post-training/slime
└── ...

~/.cursor/skills/                       # 相同的符号链接
├── verl -> ~/.orchestra-skills/06-post-training/verl
└── ...
```

### 锁文件格式

```json
{
  "version": "1.0.0",
  "lastUpdated": "2025-01-28T00:00:00Z",
  "skills": {
    "verl": {
      "version": "1.0.0",
      "category": "06-post-training",
      "installedAt": "2025-01-28T00:00:00Z",
      "agents": ["claude", "cursor"]
    }
  },
  "agents": {
    "claude": {
      "detected": true,
      "scope": "global",
      "path": "~/.claude/skills"
    }
  }
}
```

## Skill 结构模式

仓库有两种 skill 组织模式：

### 模式 1：嵌套 Skill（大多数分类）
```
XX-category/
├── skill-name-1/
│   ├── SKILL.md
│   └── references/
├── skill-name-2/
│   └── SKILL.md
└── ...
```

示例：`06-post-training/verl/SKILL.md`

### 模式 2：独立 Skill（单个 Skill = 分类）
```
XX-category-name/
├── SKILL.md
├── references/
└── templates/
```

示例：`20-ml-paper-writing/SKILL.md`（分类本身就是 skill）

npm 包在获取 skill 时必须处理这两种模式。

---

## Skill 注册表

### 选项 A：嵌入式（更简单）

将 skill 清单包含在 npm 包中，随发布更新：

```json
// src/registry/skills.json
{
  "version": "1.0.0",
  "categories": {
    "01-model-architecture": {
      "name": "Model Architecture",
      "skills": ["megatron-core", "litgpt", "mamba", "rwkv", "nanogpt"]
    },
    "06-post-training": {
      "name": "Post-Training (RLHF/DPO/GRPO)",
      "skills": ["trl", "grpo", "openrlhf", "simpo", "verl", "slime", "miles", "torchforge"]
    }
  },
  "skills": {
    "verl": {
      "name": "verl",
      "category": "06-post-training",
      "description": "Volcano Engine RL for LLM post-training",
      "tags": ["Reinforcement Learning", "RLHF", "GRPO", "PPO"]
    }
  }
}
```

### 选项 B：远程获取（更灵活）

每次运行时从 GitHub API 获取 skill 清单：

```javascript
const REPO = 'orchestra-research/AI-research-SKILLs';
const MANIFEST_URL = `https://api.github.com/repos/${REPO}/contents/skill-manifest.json`;

async function fetchSkillManifest() {
  const response = await fetch(MANIFEST_URL);
  return JSON.parse(atob(response.content));
}
```

**建议**：从嵌入式开始，将远程获取作为更新机制添加。

## 安装流程

```
┌─────────────────────────────────────────────────────────────┐
│ npx @orchestra-research/skills install verl                 │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 1. 检测已安装的智能体                                        │
│    - 检查 ~/.claude 是否存在 → 检测到 Claude Code            │
│    - 检查 ~/.cursor 是否存在 → 检测到 Cursor                 │
│    - 检查 ~/.codex 是否存在 → 检测到 Codex                   │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. 下载 skill 到规范存储                                     │
│    - 从 GitHub 获取：AI-research-SKILLs/06-post-training/verl │
│    - 保存到：~/.orchestra-skills/06-post-training/verl       │
│    - 更新锁文件                                              │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. 为每个检测到的智能体创建符号链接                           │
│    - ~/.claude/skills/verl → ~/.orchestra-skills/.../verl    │
│    - ~/.cursor/skills/verl → ~/.orchestra-skills/.../verl    │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. 输出成功消息                                              │
│    ✓ 已为 Claude Code、Cursor 安装 verl                      │
│    Skills 位置：~/.orchestra-skills/06-post-training/verl    │
└─────────────────────────────────────────────────────────────┘
```

## 智能体特定处理

### 所有 7 个已验证的智能体

所有智能体使用相同的 SKILL.md 格式和符号链接模式：

```javascript
// src/agents/index.js
export const agents = {
  claude: {
    name: 'Claude Code',
    configDir: '~/.claude',
    skillsDir: '~/.claude/skills',
    projectSkillsDir: '.claude/skills',
  },
  cursor: {
    name: 'Cursor',
    configDir: '~/.cursor',
    skillsDir: '~/.cursor/skills',
    projectSkillsDir: '.cursor/skills',
  },
  codex: {
    name: 'Codex (OpenAI)',
    configDir: '~/.codex',
    skillsDir: '~/.codex/skills',
    projectSkillsDir: '.codex/skills',
  },
  windsurf: {
    name: 'Windsurf',
    configDir: '~/.windsurf',
    skillsDir: '~/.windsurf/skills',
    projectSkillsDir: '.windsurf/skills',
  },
  gemini: {
    name: 'Gemini CLI',
    configDir: '~/.gemini',
    skillsDir: '~/.gemini/skills',
    projectSkillsDir: '.gemini/skills',
  },
  kilo: {
    name: 'Kilo Code',
    configDir: '~/.kilocode',
    skillsDir: '~/.kilocode/skills',
    projectSkillsDir: '.kilocode/skills',
  },
  qwen: {
    name: 'Qwen Code',
    configDir: '~/.qwen',
    skillsDir: '~/.qwen/skills',
    projectSkillsDir: '.qwen/skills',
  },
};

// 所有智能体的通用安装函数
function installSkill(agent, skillName, canonicalPath, scope) {
  const targetDir = scope === 'project'
    ? agent.projectSkillsDir
    : expandHome(agent.skillsDir);

  fs.ensureDirSync(targetDir);
  fs.symlinkSync(canonicalPath, path.join(targetDir, skillName));
}
```

## 用户体验

### 首次运行

```bash
$ npx @orchestra-research/skills detect

🔍 正在检测已安装的编码智能体...

✓ Claude Code     ~/.claude
✓ Cursor          ~/.cursor
✗ Codex           未找到
✗ Windsurf        未找到
✓ GitHub Copilot  可用于项目

发现 2 个全局智能体，1 个仅限项目的智能体。
运行 'npx @orchestra-research/skills install --all' 安装所有 skill。
```

### 安装 Skill

```bash
$ npx @orchestra-research/skills install post-training

📦 正在安装 post-training skill...

从 GitHub 下载 skill...
  ✓ trl (1.2 KB)
  ✓ grpo (15.3 KB)
  ✓ openrlhf (8.7 KB)
  ✓ simpo (4.2 KB)
  ✓ verl (12.1 KB)
  ✓ slime (18.4 KB)
  ✓ miles (9.8 KB)
  ✓ torchforge (11.2 KB)

创建符号链接...
  ✓ Claude Code：已安装 8 个 skill
  ✓ Cursor：已安装 8 个 skill

✨ 完成！已为 2 个智能体安装 8 个 skill。

Skills 存储在：~/.orchestra-skills/06-post-training/
符号链接创建在：~/.claude/skills/、~/.cursor/skills/
```

### 列出 Skill

```bash
$ npx @orchestra-research/skills list

📚 AI 研究 Skill（共 81 个）

模型架构（5）
  ○ megatron-core    用于大规模模型训练的 Megatron-Core
  ○ litgpt           用于高效大语言模型开发的 LitGPT
  ○ mamba            Mamba 状态空间模型
  ○ rwkv             RWKV 线性注意力模型
  ○ nanogpt          用于学习/原型的 NanoGPT

后训练（8）
  ● verl             火山引擎 RL，用于大语言模型后训练
  ● slime            Megatron-SGLang RL 训练框架
  ● miles            企业级 RL，用于大型 MoE 模型
  ● torchforge       PyTorch 原生智能体 RL 库
  ○ trl              Transformer 强化学习
  ○ grpo             组相对策略优化
  ○ openrlhf         OpenRLHF 训练框架
  ○ simpo            简单偏好优化

● = 已安装，○ = 可用
```

## 实现阶段

### 阶段 1：MVP（第 1 周）

- [ ] 使用 commander.js 的基本 CLI 结构
- [ ] 智能体检测（Claude、Cursor、Codex）
- [ ] 从 GitHub 下载 skill
- [ ] 符号链接安装到检测到的智能体
- [ ] 基本的 list 和 install 命令

### 阶段 2：完整功能（第 2 周）

- [ ] 带锁文件的规范存储
- [ ] update 和 remove 命令
- [ ] 分类过滤
- [ ] 项目与全局作用域
- [ ] Copilot 特殊处理

### 阶段 3：完善（第 3 周）

- [ ] 交互模式（inquirer.js 提示）
- [ ] 进度条和更好的用户体验
- [ ] 错误处理和恢复
- [ ] 文档和 README
- [ ] npm 发布和用于发布的 GitHub Actions

## 依赖

```json
{
  "dependencies": {
    "commander": "^12.0.0",      // CLI 框架
    "chalk": "^5.3.0",           // 彩色输出
    "ora": "^8.0.0",             // 加载动画
    "fs-extra": "^11.2.0",       // 文件工具
    "node-fetch": "^3.3.0",      // HTTP 请求
    "inquirer": "^9.2.0"         // 交互式提示（可选）
  }
}
```

## 发布

```bash
# 登录 npm
npm login

# 发布作用域包（公开）
npm publish --access public
```

## 考虑过的替代方案

### 1. Shell 脚本（已拒绝）

PR #6 的方法 - 太受限，没有跨平台支持，用户体验差。

### 2. Python 包（可能的替代方案）

可以通过 `pipx install orchestra-skills` 工作，但 npm/npx 对于开发工具更常见。

### 3. Homebrew Formula（未来）

以后可以为 Mac 用户添加 `brew install orchestra-skills`。

## 后续步骤

1. 为 npm 包创建新仓库或目录
2. 实现阶段 1 MVP
3. 使用 Claude Code 和 Cursor 测试
4. 发布到 npm
5. 更新主 README 添加安装说明
6. 关闭 PR #6 并引用新方法

## 参考

- [vercel-labs/skills](https://github.com/vercel-labs/skills) - 多智能体 skill 安装器
- [openskills](https://github.com/OpenAgentsInc/openskills) - 通用 skill 加载器
- [add-skill](https://github.com/iamnbutler/add-skill) - 零依赖安装器
