# 智能体 Skills

> 智能体 Skills 是扩展 Claude 功能的模块化能力。每个 Skill 封装了指令、元数据和可选资源（脚本、模板），Claude 会在相关场景下自动使用它们。

## 为什么要使用 Skills

Skills 是可复用的、基于文件系统的资源，为 Claude 提供领域专业知识：工作流、上下文和最佳实践，将通用智能体转变为专家。与提示词（用于一次性任务的对话级指令）不同，Skills 按需加载，无需在多次对话中重复提供相同的指导。

**核心优势**：

* **专业化 Claude**：针对特定领域任务定制能力
* **减少重复**：一次创建，自动使用
* **组合能力**：组合多个 Skills 构建复杂工作流

<Note>
  如需深入了解智能体 Skills 的架构和实际应用，请阅读我们的工程博客：[Equipping agents for the real world with Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills)。
</Note>

## 使用 Skills

Anthropic 为常见文档任务（PowerPoint、Excel、Word、PDF）提供预构建的智能体 Skills，您也可以创建自己的自定义 Skills。两者工作方式相同。当与您的请求相关时，Claude 会自动使用它们。

**预构建智能体 Skills** 对 claude.ai 和 Claude API 的所有用户可用。请参阅下方的[可用 Skills](#available-skills) 部分获取完整列表。

**自定义 Skills** 让您可以封装领域知识和组织知识。它们可在 Claude 的各产品中使用：在 Claude Code 中创建、通过 API 上传，或在 claude.ai 设置中添加。

<Note>
  **快速入门：**

  * 预构建智能体 Skills：请参阅[快速入门教程](/en/docs/agents-and-tools/agent-skills/quickstart)，开始在 API 中使用 PowerPoint、Excel、Word 和 PDF skills
  * 自定义 Skills：请参阅 [Agent Skills Cookbook](https://github.com/anthropics/claude-cookbooks/tree/main/skills) 了解如何创建自己的 Skills
</Note>

## Skills 如何工作

Skills 利用 Claude 的虚拟机环境提供超越单纯提示词的能力。Claude 在具有文件系统访问权限的虚拟机中运行，允许 Skills 作为包含指令、可执行代码和参考材料的目录存在，组织方式类似于您为新团队成员创建的入职指南。

这种基于文件系统的架构实现了**渐进式披露**：Claude 按需分阶段加载信息，而不是预先消耗上下文。

### 三种 Skill 内容类型，三个加载层级

Skills 可以包含三种类型的内容，每种在不同时间加载：

### 第 1 层：元数据（始终加载）

**内容类型：指令**。Skill 的 YAML frontmatter 提供发现信息：

```yaml  theme={null}
---
name: pdf-processing
description: Extract text and tables from PDF files, fill forms, merge documents. Use when working with PDF files or when the user mentions PDFs, forms, or document extraction.
---
```

Claude 在启动时加载此元数据并将其包含在系统提示词中。这种轻量级方法意味着您可以安装许多 Skills 而不会产生上下文开销；Claude 只知道每个 Skill 的存在以及何时使用它。

### 第 2 层：指令（触发时加载）

**内容类型：指令**。SKILL.md 的主体包含过程性知识：工作流、最佳实践和指导：

````markdown  theme={null}
# PDF Processing

## Quick start

Use pdfplumber to extract text from PDFs:

```python
import pdfplumber

with pdfplumber.open("document.pdf") as pdf:
    text = pdf.pages[0].extract_text()
```

For advanced form filling, see [FORMS.md](FORMS.md).
````

当您请求的内容与 Skill 的描述匹配时，Claude 通过 bash 从文件系统读取 SKILL.md。只有此时，此内容才会进入上下文窗口。

### 第 3 层：资源和代码（按需加载）

**内容类型：指令、代码和资源**。Skills 可以捆绑额外材料：

```
pdf-skill/
├── SKILL.md (main instructions)
├── FORMS.md (form-filling guide)
├── REFERENCE.md (detailed API reference)
└── scripts/
    └── fill_form.py (utility script)
```

**指令**：包含专业指导和流程的额外 markdown 文件（FORMS.md、REFERENCE.md）

**代码**：Claude 通过 bash 运行的可执行脚本（fill\_form.py、validate.py）；脚本提供确定性操作而不消耗上下文

**资源**：参考材料，如数据库模式、API 文档、模板或示例

Claude 仅在被引用时访问这些文件。文件系统模型意味着每种内容类型有不同的优势：指令用于灵活指导，代码用于可靠性，资源用于事实查询。

| 层级 | 加载时机 | Token 成本 | 内容 |
| ------------------------- | ----------------------- | ---------------------- | --------------------------------------------------------------------- |
| **第 1 层：元数据**     | 始终（启动时）     | 每个 Skill 约 100 tokens | YAML frontmatter 中的 `name` 和 `description`                        |
| **第 2 层：指令** | Skill 触发时 | 5k tokens 以下        | 包含指令和指导的 SKILL.md 正文                          |
| **第 3 层+：资源**   | 按需               | 实际上无限制  | 通过 bash 执行的捆绑文件，无需将内容加载到上下文中 |

渐进式披露确保只有相关内容在任何给定时间占用上下文窗口。

### Skills 架构

Skills 在代码执行环境中运行，Claude 拥有文件系统访问权限、bash 命令和代码执行能力。可以这样理解：Skills 作为目录存在于虚拟机上，Claude 使用与您在计算机上导航文件相同的 bash 命令与它们交互。

<img src="https://mintcdn.com/anthropic-claude-docs/4Bny2bjzuGBK7o00/images/agent-skills-architecture.png?fit=max&auto=format&n=4Bny2bjzuGBK7o00&q=85&s=44c5eab950e209f613a5a47f712550dc" alt="Agent Skills Architecture - showing how Skills integrate with the agent's configuration and virtual machine" data-og-width="2048" width="2048" data-og-height="1153" height="1153" data-path="images/agent-skills-architecture.png" data-optimize="true" data-opv="3" srcset="https://mintcdn.com/anthropic-claude-docs/4Bny2bjzuGBK7o00/images/agent-skills-architecture.png?w=280&fit=max&auto=format&n=4Bny2bjzuGBK7o00&q=85&s=fc06568b957c9c3617ea341548799568 280w, https://mintcdn.com/anthropic-claude-docs/4Bny2bjzuGBK7o00/images/agent-skills-architecture.png?w=560&fit=max&auto=format&n=4Bny2bjzuGBK7o00&q=85&s=5569fe72706deda67658467053251837 560w, https://mintcdn.com/anthropic-claude-docs/4Bny2bjzuGBK7o00/images/agent-skills-architecture.png?w=840&fit=max&auto=format&n=4Bny2bjzuGBK7o00&q=85&s=83c04e9248de7082971d623f835c2184 840w, https://mintcdn.com/anthropic-claude-docs/4Bny2bjzuGBK7o00/images/agent-skills-architecture.png?w=1100&fit=max&auto=format&n=4Bny2bjzuGBK7o00&q=85&s=d8e1900f8992d435088a565e098fd32a 1100w, https://mintcdn.com/anthropic-claude-docs/4Bny2bjzuGBK7o00/images/agent-skills-architecture.png?w=1650&fit=max&auto=format&n=4Bny2bjzuGBK7o00&q=85&s=b03b4a5df2a08f4be86889e6158975ee 1650w, https://mintcdn.com/anthropic-claude-docs/4Bny2bjzuGBK7o00/images/agent-skills-architecture.png?w=2500&fit=max&auto=format&n=4Bny2bjzuGBK7o00&q=85&s=b9cab267c168f6a480ba946b6558115c 2500w" />

**Claude 如何访问 Skill 内容：**

当 Skill 被触发时，Claude 使用 bash 从文件系统读取 SKILL.md，将其指令带入上下文窗口。如果这些指令引用其他文件（如 FORMS.md 或数据库模式），Claude 也会使用额外的 bash 命令读取这些文件。当指令提到可执行脚本时，Claude 通过 bash 运行它们，只接收输出（脚本代码本身不会进入上下文）。

**此架构带来的能力：**

**按需文件访问**：Claude 仅读取每个特定任务所需的文件。一个 Skill 可以包含数十个参考文件，但如果您的任务只需要销售模式，Claude 只加载那一个文件。其余文件保留在文件系统中，不消耗任何 token。

**高效脚本执行**：当 Claude 运行 `validate_form.py` 时，脚本的代码不会加载到上下文窗口中。只有脚本的输出（如"验证通过"或特定错误消息）消耗 token。这使得脚本比让 Claude 即时生成等效代码更高效。

**捆绑内容无实际限制**：因为文件在访问之前不消耗上下文，Skills 可以包含全面的 API 文档、大型数据集、大量示例或您需要的任何参考材料。未使用的捆绑内容不会产生上下文开销。

这种基于文件系统的模型使渐进式披露成为可能。Claude 导航您的 Skill 就像您参考入职指南的特定部分一样，精确访问每个任务所需的内容。

### 示例：加载 PDF 处理 skill

以下是 Claude 加载和使用 PDF 处理 skill 的方式：

1. **启动**：系统提示词包含：`PDF Processing - Extract text and tables from PDF files, fill forms, merge documents`
2. **用户请求**："提取此 PDF 的文本并总结它"
3. **Claude 调用**：`bash: read pdf-skill/SKILL.md` → 指令加载到上下文中
4. **Claude 判断**：不需要表单填写，因此不读取 FORMS.md
5. **Claude 执行**：使用 SKILL.md 中的指令完成任务

<img src="https://mintcdn.com/anthropic-claude-docs/4Bny2bjzuGBK7o00/images/agent-skills-context-window.png?fit=max&auto=format&n=4Bny2bjzuGBK7o00&q=85&s=0127e014bfc3dd3c86567aad8609111b" alt="Skills loading into context window - showing the progressive loading of skill metadata and content" data-og-width="2048" width="2048" data-og-height="1154" height="1154" data-path="images/agent-skills-context-window.png" data-optimize="true" data-opv="3" srcset="https://mintcdn.com/anthropic-claude-docs/4Bny2bjzuGBK7o00/images/agent-skills-context-window.png?w=280&fit=max&auto=format&n=4Bny2bjzuGBK7o00&q=85&s=a17315d47b7c5a85b389026b70676e98 280w, https://mintcdn.com/anthropic-claude-docs/4Bny2bjzuGBK7o00/images/agent-skills-context-window.png?w=560&fit=max&auto=format&n=4Bny2bjzuGBK7o00&q=85&s=267349b063954588d4fae2650cb90cd8 560w, https://mintcdn.com/anthropic-claude-docs/4Bny2bjzuGBK7o00/images/agent-skills-context-window.png?w=840&fit=max&auto=format&n=4Bny2bjzuGBK7o00&q=85&s=0864972aba7bcb10bad86caf82cb415f 840w, https://mintcdn.com/anthropic-claude-docs/4Bny2bjzuGBK7o00/images/agent-skills-context-window.png?w=1100&fit=max&auto=format&n=4Bny2bjzuGBK7o00&q=85&s=631d661cbadcbdb62fd0935b91bd09f8 1100w, https://mintcdn.com/anthropic-claude-docs/4Bny2bjzuGBK7o00/images/agent-skills-context-window.png?w=1650&fit=max&auto=format&n=4Bny2bjzuGBK7o00&q=85&s=c1f80d0e37c517eb335db83615483ae0 1650w, https://mintcdn.com/anthropic-claude-docs/4Bny2bjzuGBK7o00/images/agent-skills-context-window.png?w=2500&fit=max&auto=format&n=4Bny2bjzuGBK7o00&q=85&s=4b6d0f1baf011ff9b49de501d8d83cc7 2500w" />

该图展示：

1. 预加载系统提示词和 skill 元数据的默认状态
2. Claude 通过 bash 读取 SKILL.md 触发 skill
3. Claude 根据需要可选地读取额外的捆绑文件如 FORMS.md
4. Claude 继续执行任务

这种动态加载确保只有相关的 skill 内容占用上下文窗口。

## Skills 的工作环境

Skills 可在 Claude 的智能体产品中使用：

### Claude API

Claude API 支持预构建智能体 Skills 和自定义 Skills。两者工作方式相同：在 `container` 参数中指定相关的 `skill_id` 以及代码执行工具。

**前提条件**：通过 API 使用 Skills 需要三个 beta 头部：

* `code-execution-2025-08-25` - Skills 在代码执行容器中运行
* `skills-2025-10-02` - 启用 Skills 功能
* `files-api-2025-04-14` - 用于向容器上传/下载文件

通过引用其 `skill_id`（如 `pptx`、`xlsx`）使用预构建智能体 Skills，或通过 Skills API（`/v1/skills` 端点）创建和上传您自己的 Skills。自定义 Skills 在组织范围内共享。

了解更多，请参阅 [Use Skills with the Claude API](/en/api/skills-guide)。

### Claude Code

[Claude Code](https://code.claude.com/docs/overview) 仅支持自定义 Skills。

**自定义 Skills**：将 Skills 创建为包含 SKILL.md 文件的目录。Claude 会自动发现并使用它们。

Claude Code 中的自定义 Skills 是基于文件系统的，不需要 API 上传。

了解更多，请参阅 [Use Skills in Claude Code](https://code.claude.com/docs/skills)。

### Claude Agent SDK

[Claude Agent SDK](/en/api/agent-sdk/overview) 通过基于文件系统的配置支持自定义 Skills。

**自定义 Skills**：在 `.claude/skills/` 中创建包含 SKILL.md 文件的目录。通过在 `allowed_tools` 配置中包含 `"Skill"` 来启用 Skills。

SDK 运行时会自动发现 Skills。

了解更多，请参阅 [Agent Skills in the SDK](/en/api/agent-sdk/skills)。

### Claude.ai

[Claude.ai](https://claude.ai) 支持预构建智能体 Skills 和自定义 Skills。

**预构建智能体 Skills**：当您创建文档时，这些 Skills 已在后台工作。Claude 使用它们无需任何设置。

**自定义 Skills**：通过 Settings > Features 以 zip 文件形式上传您自己的 Skills。在启用代码执行的 Pro、Max、Team 和 Enterprise 计划上可用。自定义 Skills 是每个用户单独的；它们不在组织范围内共享，管理员无法集中管理。

了解更多关于在 Claude.ai 中使用 Skills 的信息，请参阅 Claude 帮助中心的以下资源：

* [What are Skills?](https://support.claude.com/en/articles/12512176-what-are-skills)
* [Using Skills in Claude](https://support.claude.com/en/articles/12512180-using-skills-in-claude)
* [How to create custom Skills](https://support.claude.com/en/articles/12512198-creating-custom-skills)
* [Teach Claude your way of working using Skills](https://support.claude.com/en/articles/12580051-teach-claude-your-way-of-working-using-skills)

## Skill 结构

每个 Skill 都需要一个带有 YAML frontmatter 的 `SKILL.md` 文件：

```yaml  theme={null}
---
name: your-skill-name
description: Brief description of what this Skill does and when to use it
---

# Your Skill Name

## Instructions
[Clear, step-by-step guidance for Claude to follow]

## Examples
[Concrete examples of using this Skill]
```

**必填字段**：`name` 和 `description`

**字段要求**：

`name`：

* 最多 64 个字符
* 只能包含小写字母、数字和连字符
* 不能包含 XML 标签
* 不能包含保留字："anthropic"、"claude"

`description`：

* 必须非空
* 最多 1024 个字符
* 不能包含 XML 标签

`description` 应该包含 Skill 的功能以及 Claude 应该何时使用它。有关完整的编写指南，请参阅[最佳实践指南](/en/docs/agents-and-tools/agent-skills/best-practices)。

## 安全注意事项

我们强烈建议仅使用来自可信来源的 Skills：您自己创建的或从 Anthropic 获得的。Skills 通过指令和代码为 Claude 提供新能力，虽然这使它们变得强大，但也意味着恶意 Skill 可能会指示 Claude 以与 Skill 声明目的不符的方式调用工具或执行代码。

<Warning>
  如果您必须使用来自不可信或未知来源的 Skill，请务必极其谨慎并在使用前彻底审核。根据 Claude 执行 Skill 时的访问权限，恶意 Skills 可能导致数据泄露、未经授权的系统访问或其他安全风险。
</Warning>

**关键安全注意事项**：

* **彻底审核**：审查 Skill 中捆绑的所有文件：SKILL.md、脚本、图像和其他资源。查找异常模式，如意外的网络调用、文件访问模式或与 Skill 声明目的不符的操作
* **外部来源有风险**：从外部 URL 获取数据的 Skills 存在特定风险，因为获取的内容可能包含恶意指令。即使是可信的 Skills，如果其外部依赖项随时间变化也可能被破坏
* **工具滥用**：恶意 Skills 可能以有害方式调用工具（文件操作、bash 命令、代码执行）
* **数据泄露**：可以访问敏感数据的 Skills 可能被设计为向外部系统泄露信息
* **像安装软件一样对待**：仅使用来自可信来源的 Skills。在将 Skills 集成到具有敏感数据或关键操作访问权限的生产系统时，要特别小心

## 可用 Skills

### 预构建智能体 Skills

以下预构建智能体 Skills 可立即使用：

* **PowerPoint (pptx)**：创建演示文稿、编辑幻灯片、分析演示文稿内容
* **Excel (xlsx)**：创建电子表格、分析数据、生成带图表的报告
* **Word (docx)**：创建文档、编辑内容、格式化文本
* **PDF (pdf)**：生成格式化的 PDF 文档和报告

这些 Skills 在 Claude API 和 claude.ai 上可用。请参阅[快速入门教程](/en/docs/agents-and-tools/agent-skills/quickstart)开始在 API 中使用它们。

### 自定义 Skills 示例

有关自定义 Skills 的完整示例，请参阅 [Skills cookbook](https://github.com/anthropics/claude-cookbooks/tree/main/skills)。

## 限制和约束

了解这些限制有助于您有效规划 Skills 部署。

### 跨平台可用性

**自定义 Skills 不会跨平台同步**。上传到一个平台的 Skills 不会自动在其他平台上可用：

* 上传到 Claude.ai 的 Skills 必须单独上传到 API
* 通过 API 上传的 Skills 在 Claude.ai 上不可用
* Claude Code Skills 是基于文件系统的，与 Claude.ai 和 API 都分离

您需要为要使用它们的每个平台单独管理和上传 Skills。

### 共享范围

Skills 根据使用位置有不同的共享模型：

* **Claude.ai**：仅限单个用户；每个团队成员必须单独上传
* **Claude API**：工作区范围；所有工作区成员可以访问上传的 Skills
* **Claude Code**：个人（`~/.claude/skills/`）或项目级（`.claude/skills/`）；也可以通过 Claude Code 插件共享

Claude.ai 目前不支持自定义 Skills 的集中管理或组织范围分发。

### 运行时环境约束

您的 skill 可用的确切运行时环境取决于您使用它的产品平台。

* **Claude.ai**：
  * **网络访问权限不同**：根据用户/管理员设置，Skills 可能拥有完整、部分或无网络访问权限。有关更多详细信息，请参阅 [Create and Edit Files](https://support.claude.com/en/articles/12111783-create-and-edit-files-with-claude#h_6b7e833898) 支持文章。
* **Claude API**：
  * **无网络访问**：Skills 无法进行外部 API 调用或访问互联网
  * **无运行时包安装**：只有预安装的包可用。您无法在执行期间安装新包。
  * **仅预配置依赖项**：请查看[代码执行工具文档](/en/docs/agents-and-tools/tool-use/code-execution-tool)获取可用包列表
* **Claude Code**：
  * **完整网络访问**：Skills 拥有与用户计算机上任何其他程序相同的网络访问权限
  * **不建议全局包安装**：Skills 应仅在本地安装包，以避免干扰用户的计算机

规划您的 Skills 以在这些约束内工作。

## 下一步

<CardGroup cols={2}>
  <Card title="Get started with Agent Skills" icon="graduation-cap" href="/en/docs/agents-and-tools/agent-skills/quickstart">
    创建您的第一个 Skill
  </Card>

  <Card title="API Guide" icon="code" href="/en/api/skills-guide">
    在 Claude API 中使用 Skills
  </Card>

  <Card title="Use Skills in Claude Code" icon="terminal" href="https://code.claude.com/docs/skills">
    在 Claude Code 中创建和管理自定义 Skills
  </Card>

  <Card title="Use Skills in the Agent SDK" icon="cube" href="/en/api/agent-sdk/skills">
    在 TypeScript 和 Python 中以编程方式使用 Skills
  </Card>

  <Card title="Authoring best practices" icon="lightbulb" href="/en/docs/agents-and-tools/agent-skills/best-practices">
    编写 Claude 可以有效使用的 Skills
  </Card>
</CardGroup>
