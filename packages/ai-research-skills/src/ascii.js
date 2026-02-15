import chalk from 'chalk';

// 简洁的 ORCHESTRA 标题
const logo = `

      ██████╗ ██████╗  ██████╗ ██╗  ██╗ ███████╗ ███████╗ ████████╗ ██████╗   █████╗
     ██╔═══██╗██╔══██╗██╔════╝ ██║  ██║ ██╔════╝ ██╔════╝ ╚══██╔══╝ ██╔══██╗ ██╔══██╗
     ██║   ██║██████╔╝██║      ███████║ █████╗   ███████╗    ██║    ██████╔╝ ███████║
     ██║   ██║██╔══██╗██║      ██╔══██║ ██╔══╝   ╚════██║    ██║    ██╔══██╗ ██╔══██║
     ╚██████╔╝██║  ██║╚██████╗ ██║  ██║ ███████╗ ███████║    ██║    ██║  ██║ ██║  ██║
      ╚═════╝ ╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═╝ ╚══════╝ ╚══════╝    ╚═╝    ╚═╝  ╚═╝ ╚═╝  ╚═╝

`;

/**
 * 欢迎界面
 */
export function showWelcome(skillCount = 82, categoryCount = 20, agentCount = 6) {
  console.clear();
  console.log(chalk.white(logo));
  console.log();
  console.log(chalk.bold.white('                          AI Research Skills'));
  console.log();
  console.log();
  console.log(chalk.dim('              AI 研究工程专家级知识'));
  console.log();
  console.log();
  console.log(`              ${skillCount} 个 skill   ·   ${categoryCount} 个分类   ·   ${agentCount} 个智能体`);
  console.log();
  console.log();
}

/**
 * 检测到智能体界面
 */
export function showAgentsDetected(agents) {
  console.clear();
  console.log(chalk.white(logo));
  console.log();
  console.log(chalk.bold.white('                          AI Research Skills'));
  console.log();
  console.log();
  console.log(chalk.green(`              ✓  发现 ${agents.length} 个编程智能体`));
  console.log();

  for (const agent of agents) {
    console.log(`                  ${chalk.green('●')}  ${chalk.white(agent.name.padEnd(14))} ${chalk.dim(agent.path)}`);
  }

  console.log();
  console.log();
}

/**
 * 内部界面菜单头部
 */
export function showMenuHeader() {
  console.clear();
  console.log();
  console.log(chalk.dim('    ────────────────────────────────────────────────────────────'));
  console.log(chalk.white('                      ORCHESTRA  ·  AI Research Skills'));
  console.log(chalk.dim('    ────────────────────────────────────────────────────────────'));
  console.log();
}

/**
 * 成功界面
 */
export function showSuccess(skillCount, agents) {
  console.clear();
  console.log();
  console.log();
  console.log(chalk.green.bold('                          ✓  安装完成'));
  console.log();
  console.log();
  console.log(`              已将 ${chalk.white(skillCount)} 个 skill 安装到 ${chalk.white(agents.length)} 个智能体`);
  console.log();
  console.log(chalk.dim('              您的 skill 现已激活，将在相关时自动出现。'));
  console.log();
  console.log();
  console.log(chalk.dim('    ────────────────────────────────────────────────────────────'));
  console.log();
  console.log(chalk.white('              示例:'));
  console.log();
  console.log(chalk.dim('                  →  "帮我用 verl 设置 GRPO 训练"'));
  console.log(chalk.dim('                  →  "如何用 vLLM 部署模型？"'));
  console.log(chalk.dim('                  →  "写一段 NeurIPS 论文介绍"'));
  console.log();
  console.log(chalk.dim('    ────────────────────────────────────────────────────────────'));
  console.log();
  console.log(chalk.white('              命令:'));
  console.log();
  console.log(`              ${chalk.dim('$')} ${chalk.cyan('npx @orchestra-research/ai-research-skills')}`);
  console.log(`              ${chalk.dim('$')} ${chalk.cyan('npx @orchestra-research/ai-research-skills list')}`);
  console.log(`              ${chalk.dim('$')} ${chalk.cyan('npx @orchestra-research/ai-research-skills update')}`);
  console.log();
  console.log(chalk.dim('    ────────────────────────────────────────────────────────────'));
  console.log();
  console.log(chalk.dim('              github.com/orchestra-research/ai-research-skills'));
  console.log();
}

/**
 * 本地安装成功界面
 */
export function showLocalSuccess(skillCount, agents, projectDir) {
  console.clear();
  console.log();
  console.log();
  console.log(chalk.green.bold('                          ✓  本地安装完成'));
  console.log();
  console.log();
  console.log(`              已将 ${chalk.white(skillCount)} 个 skill 安装到 ${chalk.white(agents.length)} 个智能体`);
  console.log(`              项目: ${chalk.white(projectDir)}`);
  console.log();

  console.log(chalk.dim('              Skill 复制到:'));
  for (const agent of agents) {
    console.log(chalk.dim(`                → ${agent.skillsPath.replace(projectDir, '.')}`));
  }
  console.log();
  console.log(chalk.dim('              Skill 已复制（非符号链接），可以'));
  console.log(chalk.dim('              提交到版本控制以供团队共享。'));
  console.log();
  console.log(chalk.dim('    ────────────────────────────────────────────────────────────'));
  console.log();
  console.log(chalk.white('              命令:'));
  console.log();
  console.log(`              ${chalk.dim('$')} ${chalk.cyan('npx @orchestra-research/ai-research-skills list --local')}`);
  console.log(`              ${chalk.dim('$')} ${chalk.cyan('npx @orchestra-research/ai-research-skills update --local')}`);
  console.log(`              ${chalk.dim('$')} ${chalk.cyan('npx @orchestra-research/ai-research-skills uninstall --local')}`);
  console.log();
  console.log(chalk.dim('    ────────────────────────────────────────────────────────────'));
  console.log();
  console.log(chalk.dim('              提示: 将 .orchestra-skills.json 添加到仓库'));
  console.log(chalk.dim('              以便团队成员运行 `update --local` 进行同步。'));
  console.log();
}

/**
 * 未检测到智能体界面
 */
export function showNoAgents() {
  console.clear();
  console.log(chalk.white(logo));
  console.log();
  console.log(chalk.bold.white('                          AI Research Skills'));
  console.log();
  console.log();
  console.log(chalk.yellow('              ⚠  未检测到编程智能体'));
  console.log();
  console.log(chalk.dim('              请安装以下支持的智能体之一:'));
  console.log();
  console.log('                  ○  Claude Code');
  console.log('                  ○  OpenCode');
  console.log('                  ○  OpenClaw');
  console.log('                  ○  Cursor');
  console.log('                  ○  Codex (OpenAI)');
  console.log('                  ○  Gemini CLI');
  console.log('                  ○  Qwen Code');
  console.log('                  ○  .agents (共享)');
  console.log();
  console.log();
}
