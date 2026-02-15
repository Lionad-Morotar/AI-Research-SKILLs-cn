import inquirer from 'inquirer';
import chalk from 'chalk';

/**
 * skill 分类及其 skill 数量和示例 skills
 */
export const CATEGORIES = [
  { id: '01-model-architecture', name: '模型架构', skills: 6, examples: 'LitGPT, Mamba, TorchTitan, Megatron' },
  { id: '02-tokenization', name: '分词器', skills: 2, examples: 'HuggingFace Tokenizers, SentencePiece' },
  { id: '03-fine-tuning', name: '微调', skills: 5, examples: 'Axolotl, Unsloth, Torchtune, PEFT' },
  { id: '04-mechanistic-interpretability', name: '机制可解释性', skills: 4, examples: 'TransformerLens, SAELens, NNsight' },
  { id: '05-data-processing', name: '数据处理', skills: 2, examples: 'NeMo Curator, Ray Data' },
  { id: '06-post-training', name: '后训练', skills: 8, examples: 'GRPO, verl, slime, miles, torchforge' },
  { id: '07-safety-alignment', name: '安全与对齐', skills: 4, examples: 'Constitutional AI, LlamaGuard, Prompt Guard' },
  { id: '08-distributed-training', name: '分布式训练', skills: 6, examples: 'DeepSpeed, FSDP, Megatron, Accelerate' },
  { id: '09-infrastructure', name: '基础设施', skills: 3, examples: 'Modal, SkyPilot, Lambda Labs' },
  { id: '10-optimization', name: '优化', skills: 6, examples: 'Flash Attention, GPTQ, AWQ, bitsandbytes' },
  { id: '11-evaluation', name: '评估', skills: 3, examples: 'lm-eval-harness, Inspect AI' },
  { id: '12-inference-serving', name: '推理服务', skills: 4, examples: 'vLLM, TensorRT-LLM, SGLang, llama.cpp' },
  { id: '13-mlops', name: 'MLOps', skills: 3, examples: 'Weights & Biases, MLflow, TensorBoard' },
  { id: '14-agents', name: '智能体', skills: 4, examples: 'LangChain, LlamaIndex, Smolagents' },
  { id: '15-rag', name: 'RAG', skills: 5, examples: 'Chroma, FAISS, Pinecone, Milvus' },
  { id: '16-prompt-engineering', name: '提示词工程', skills: 4, examples: 'DSPy, Instructor, Outlines, Guidance' },
  { id: '17-observability', name: '可观测性', skills: 2, examples: 'LangSmith, Phoenix' },
  { id: '18-multimodal', name: '多模态', skills: 7, examples: 'CLIP, Whisper, LLaVA, Qwen2-VL' },
  { id: '19-emerging-techniques', name: '新兴技术', skills: 6, examples: 'MoE, Model Merging, Speculative Decoding' },
  { id: '20-ml-paper-writing', name: '机器学习论文写作', skills: 1, examples: 'NeurIPS/ICML 论文写作' },
];

/**
 * 用于选择的单个 skills
 */
export const INDIVIDUAL_SKILLS = [
  // 后训练
  { id: '06-post-training/grpo-rl-training', name: 'GRPO Training', category: '后训练' },
  { id: '06-post-training/verl', name: 'verl', category: '后训练' },
  { id: '06-post-training/slime', name: 'slime', category: '后训练' },
  { id: '06-post-training/miles', name: 'miles', category: '后训练' },
  { id: '06-post-training/torchforge', name: 'torchforge', category: '后训练' },
  { id: '06-post-training/trl-fine-tuning', name: 'TRL', category: '后训练' },
  { id: '06-post-training/openrlhf', name: 'OpenRLHF', category: '后训练' },
  { id: '06-post-training/simpo', name: 'SimPO', category: '后训练' },
  // 微调
  { id: '03-fine-tuning/axolotl', name: 'Axolotl', category: '微调' },
  { id: '03-fine-tuning/unsloth', name: 'Unsloth', category: '微调' },
  { id: '03-fine-tuning/torchtune', name: 'Torchtune', category: '微调' },
  // 推理
  { id: '12-inference-serving/vllm', name: 'vLLM', category: '推理' },
  { id: '12-inference-serving/sglang', name: 'SGLang', category: '推理' },
  { id: '12-inference-serving/tensorrt-llm', name: 'TensorRT-LLM', category: '推理' },
  // 训练
  { id: '08-distributed-training/deepspeed', name: 'DeepSpeed', category: '训练' },
  { id: '08-distributed-training/fsdp', name: 'FSDP', category: '训练' },
  { id: '01-model-architecture/torchtitan', name: 'TorchTitan', category: '架构' },
  // 优化
  { id: '10-optimization/flash-attention', name: 'Flash Attention', category: '优化' },
  { id: '10-optimization/gptq', name: 'GPTQ', category: '优化' },
  // 工具
  { id: '13-mlops/wandb', name: 'Weights & Biases', category: 'MLOps' },
  { id: '11-evaluation/lm-eval-harness', name: 'lm-eval-harness', category: '评估' },
  { id: '16-prompt-engineering/dspy', name: 'DSPy', category: '提示词' },
  { id: '15-rag/chroma', name: 'Chroma', category: 'RAG' },
  // 论文写作
  { id: '20-ml-paper-writing', name: '机器学习论文写作', category: '写作' },
];

/**
 * 快速开始套件 - 包含论文写作在内的核心 skills
 */
export const QUICK_START_SKILLS = [
  '06-post-training/grpo-rl-training',
  '06-post-training/verl',
  '06-post-training/trl-fine-tuning',
  '03-fine-tuning/axolotl',
  '03-fine-tuning/unsloth',
  '12-inference-serving/vllm',
  '12-inference-serving/sglang',
  '08-distributed-training/deepspeed',
  '10-optimization/flash-attention',
  '13-mlops/wandb',
  '11-evaluation/lm-eval-harness',
  '16-prompt-engineering/dspy',
  '15-rag/chroma',
  '20-ml-paper-writing',
];

/**
 * 获取 skill 总数
 */
export function getTotalSkillCount() {
  return CATEGORIES.reduce((sum, cat) => sum + cat.skills, 0);
}

/**
 * 检测到智能体后询问主菜单操作
 */
export async function askMainMenuAction(projectDir) {
  console.log();
  const cwd = projectDir || process.cwd();
  const shortCwd = cwd.split('/').slice(-2).join('/');
  const { action } = await inquirer.prompt([
    {
      type: 'list',
      name: 'action',
      message: ' ',
      choices: [
        { name: '安装新 skills', value: 'install' },
        { name: `安装到项目（本地） ${chalk.dim('→ ./' + shortCwd)}`, value: 'install-local' },
        { name: '查看已安装的 skills', value: 'view' },
        { name: '更新已安装的 skills', value: 'update' },
        { name: '卸载 skills', value: 'uninstall' },
        new inquirer.Separator(' '),
        { name: chalk.dim('退出'), value: 'exit' },
      ],
      prefix: '   ',
    },
  ]);
  return action;
}

/**
 * 询问要安装到哪些本地智能体
 */
export async function askSelectLocalAgents(agents) {
  console.log();
  console.log(chalk.dim('    安装到此项目的哪些智能体？'));
  console.log();

  const { selection } = await inquirer.prompt([
    {
      type: 'list',
      name: 'selection',
      message: ' ',
      choices: [
        { name: `所有检测到的智能体 (${agents.length})`, value: 'all' },
        { name: '选择特定智能体', value: 'select' },
        new inquirer.Separator(' '),
        { name: chalk.dim('← 返回'), value: 'back' },
      ],
      prefix: '   ',
    },
  ]);

  if (selection === 'back') {
    return { agents: [], action: 'back' };
  }

  if (selection === 'all') {
    return { agents, action: 'confirm' };
  }

  // 选择特定智能体
  console.log();
  const { selectedAgents } = await inquirer.prompt([
    {
      type: 'checkbox',
      name: 'selectedAgents',
      message: ' ',
      choices: agents.map(agent => ({
        name: `${agent.name.padEnd(14)} ${chalk.dim(agent.path)}`,
        value: agent,
        checked: false,
      })),
      prefix: '   ',
    },
  ]);

  if (selectedAgents.length === 0) {
    console.log();
    const { action } = await inquirer.prompt([
      {
        type: 'list',
        name: 'action',
        message: chalk.yellow('未选择任何智能体'),
        choices: [
          { name: '重试', value: 'retry' },
          { name: chalk.dim('← 返回'), value: 'back' },
        ],
        prefix: '   ',
      },
    ]);
    return { agents: [], action };
  }

  return { agents: selectedAgents, action: 'confirm' };
}

/**
 * 询问本地安装确认
 */
export async function askLocalConfirmation(skillCount, agents, projectDir, categories, selectedSkills, installType) {
  console.log();
  console.log(chalk.white('    本地安装摘要'));
  console.log(chalk.dim('    ─────────────────────────────────────────────────────'));
  console.log();

  console.log(`    ${chalk.white('Skills:')}     ${skillCount} 个 skills`);
  console.log(`    ${chalk.white('项目:')}       ${projectDir}`);
  console.log(`    ${chalk.white('智能体:')}     ${agents.map(a => a.name).join(', ')}`);
  console.log();

  // 目标位置
  console.log(chalk.dim('    目标位置:'));
  for (const agent of agents) {
    console.log(chalk.dim(`    • ${agent.skillsPath.replace(projectDir, '.')}`));
  }
  console.log();

  // 根据安装类型显示描述
  if (installType === 'everything') {
    console.log(chalk.dim('    全部 20 个分类'));
  } else if (installType === 'quickstart') {
    console.log(chalk.dim('    AI 研究核心 skills'));
  } else if (categories && categories.length > 0) {
    const catNames = CATEGORIES
      .filter(c => categories.includes(c.id))
      .map(c => c.name);
    console.log(chalk.dim('    已选分类:'));
    catNames.forEach(name => console.log(chalk.dim(`    • ${name}`)));
  } else if (selectedSkills && selectedSkills.length > 0) {
    console.log(chalk.dim('    已选 skills:'));
    const skillNames = INDIVIDUAL_SKILLS
      .filter(s => selectedSkills.includes(s.id))
      .map(s => s.name)
      .slice(0, 8);
    skillNames.forEach(name => console.log(chalk.dim(`    • ${name}`)));
    if (selectedSkills.length > 8) {
      console.log(chalk.dim(`    • ...及其他 ${selectedSkills.length - 8} 个`));
    }
  }

  console.log();
  console.log(chalk.dim('    ─────────────────────────────────────────────────────'));
  console.log();
  console.log(chalk.dim('    Skills 将被复制（非符号链接），以便您可以'));
  console.log(chalk.dim('    将它们提交到版本控制。'));
  console.log();

  const { action } = await inquirer.prompt([
    {
      type: 'list',
      name: 'action',
      message: ' ',
      choices: [
        { name: chalk.green('本地安装'), value: 'confirm' },
        { name: chalk.dim('← 返回'), value: 'back' },
        { name: chalk.dim('退出'), value: 'exit' },
      ],
      prefix: '   ',
    },
  ]);

  return action;
}

/**
 * 询问要卸载什么
 */
export async function askUninstallChoice() {
  console.log();
  console.log(chalk.dim('    您想卸载什么？'));
  console.log();

  const { choice } = await inquirer.prompt([
    {
      type: 'list',
      name: 'choice',
      message: ' ',
      choices: [
        { name: '选择特定 skills', value: 'select' },
        { name: chalk.red('卸载全部'), value: 'all' },
        new inquirer.Separator(' '),
        { name: chalk.dim('← 返回'), value: 'back' },
      ],
      prefix: '   ',
    },
  ]);
  return choice;
}

/**
 * 询问要卸载哪些已安装的 skills
 */
export async function askSelectSkillsToUninstall(installedSkills) {
  console.log();
  console.log(chalk.dim('    选择要卸载的 skills:'));
  console.log(chalk.dim('    （空格选择，回车确认）'));
  console.log();

  const { skills } = await inquirer.prompt([
    {
      type: 'checkbox',
      name: 'skills',
      message: ' ',
      choices: installedSkills.map(skill => ({
        name: `${skill.name.padEnd(25)} ${chalk.dim(skill.category)}`,
        value: skill.path,
        short: skill.name,
      })),
      prefix: '   ',
      pageSize: 15,
    },
  ]);

  if (skills.length === 0) {
    console.log();
    const { action } = await inquirer.prompt([
      {
        type: 'list',
        name: 'action',
        message: chalk.yellow('未选择任何 skills'),
        choices: [
          { name: '重试', value: 'retry' },
          { name: chalk.dim('← 返回'), value: 'back' },
        ],
        prefix: '   ',
      },
    ]);
    return { skills: [], action };
  }

  return { skills, action: 'confirm' };
}

/**
 * 询问确认卸载
 */
export async function askConfirmUninstall(count) {
  console.log();
  console.log(chalk.yellow(`    这将移除 ${count} 个 skill${count !== 1 ? 's' : ''} 及其符号链接。`));
  console.log();

  const { action } = await inquirer.prompt([
    {
      type: 'list',
      name: 'action',
      message: ' ',
      choices: [
        { name: chalk.red('是的，卸载'), value: 'confirm' },
        { name: chalk.dim('← 返回'), value: 'back' },
      ],
      prefix: '   ',
    },
  ]);
  return action;
}

/**
 * 询问要安装什么
 */
export async function askInstallChoice() {
  const totalSkills = getTotalSkillCount();

  console.log();
  console.log(chalk.dim('    您想安装什么？'));
  console.log();

  const { choice } = await inquirer.prompt([
    {
      type: 'list',
      name: 'choice',
      message: ' ',
      choices: [
        {
          name: `全部                       ${chalk.dim(totalSkills + ' 个 skills')}`,
          value: 'everything',
        },
        {
          name: `快速开始                   ${chalk.dim(QUICK_START_SKILLS.length + ' 个核心 skills')}`,
          value: 'quickstart',
        },
        {
          name: `选择分类                   ${chalk.dim('按分类选择')}`,
          value: 'categories',
        },
        {
          name: `选择单个 skills            ${chalk.dim('挑选特定 skills')}`,
          value: 'individual',
        },
        new inquirer.Separator(' '),
        {
          name: chalk.dim('← 返回'),
          value: 'back',
        },
      ],
      prefix: '   ',
    },
  ]);

  return choice;
}

/**
 * 询问要安装哪些分类
 */
export async function askCategories() {
  console.log();
  console.log(chalk.dim('    选择分类:'));
  console.log(chalk.dim('    （空格选择，回车确认）'));
  console.log();

  const { categories } = await inquirer.prompt([
    {
      type: 'checkbox',
      name: 'categories',
      message: ' ',
      choices: CATEGORIES.map(cat => ({
        name: `${cat.name.padEnd(22)} ${chalk.dim((cat.skills + '').padStart(2) + ' 个 skills')}`,
        value: cat.id,
        short: cat.name,
      })),
      prefix: '   ',
      pageSize: 12,
    },
  ]);

  if (categories.length === 0) {
    console.log();
    const { action } = await inquirer.prompt([
      {
        type: 'list',
        name: 'action',
        message: chalk.yellow('未选择任何分类'),
        choices: [
          { name: '重试', value: 'retry' },
          { name: chalk.dim('← 返回'), value: 'back' },
        ],
        prefix: '   ',
      },
    ]);
    return { categories: [], action };
  }

  return { categories, action: 'confirm' };
}

/**
 * 询问要安装哪些单个 skills
 */
export async function askIndividualSkills() {
  console.log();
  console.log(chalk.dim('    选择 skills:'));
  console.log(chalk.dim('    （空格选择，回车确认）'));
  console.log();

  const { skills } = await inquirer.prompt([
    {
      type: 'checkbox',
      name: 'skills',
      message: ' ',
      choices: INDIVIDUAL_SKILLS.map(skill => ({
        name: `${skill.name.padEnd(20)} ${chalk.dim(skill.category)}`,
        value: skill.id,
        short: skill.name,
      })),
      prefix: '   ',
      pageSize: 15,
    },
  ]);

  if (skills.length === 0) {
    console.log();
    const { action } = await inquirer.prompt([
      {
        type: 'list',
        name: 'action',
        message: chalk.yellow('未选择任何 skills'),
        choices: [
          { name: '重试', value: 'retry' },
          { name: chalk.dim('← 返回'), value: 'back' },
        ],
        prefix: '   ',
      },
    ]);
    return { skills: [], action };
  }

  return { skills, action: 'confirm' };
}

/**
 * 带描述的确认询问
 */
export async function askConfirmation(skillCount, agents, selectedCategories, selectedSkills, installType) {
  console.log();
  console.log(chalk.white('    安装摘要'));
  console.log(chalk.dim('    ─────────────────────────────────────────────────────'));
  console.log();

  // 安装内容
  console.log(`    ${chalk.white('Skills:')}     ${skillCount} 个 skills`);
  console.log(`    ${chalk.white('智能体:')}     ${agents.map(a => a.name).join(', ')}`);
  console.log();

  // 根据安装类型显示描述
  if (installType === 'everything') {
    console.log(chalk.dim('    全部 20 个分类，包括:'));
    console.log(chalk.dim('    后训练、微调、推理、分布式训练、'));
    console.log(chalk.dim('    优化、评估、MLOps、RAG、智能体、论文写作...'));
  } else if (installType === 'quickstart') {
    console.log(chalk.dim('    AI 研究核心 skills:'));
    console.log(chalk.dim('    • GRPO、verl、TRL 用于后训练'));
    console.log(chalk.dim('    • Axolotl、Unsloth 用于微调'));
    console.log(chalk.dim('    • vLLM、SGLang 用于推理'));
    console.log(chalk.dim('    • DeepSpeed、Flash Attention 用于训练'));
    console.log(chalk.dim('    • W&B、lm-eval、DSPy、Chroma'));
    console.log(chalk.dim('    • 机器学习论文写作用于 NeurIPS/ICML'));
  } else if (selectedCategories && selectedCategories.length > 0) {
    const catNames = CATEGORIES
      .filter(c => selectedCategories.includes(c.id))
      .map(c => c.name);
    console.log(chalk.dim('    已选分类:'));
    catNames.forEach(name => console.log(chalk.dim(`    • ${name}`)));
  } else if (selectedSkills && selectedSkills.length > 0) {
    console.log(chalk.dim('    已选 skills:'));
    const skillNames = INDIVIDUAL_SKILLS
      .filter(s => selectedSkills.includes(s.id))
      .map(s => s.name)
      .slice(0, 8);
    skillNames.forEach(name => console.log(chalk.dim(`    • ${name}`)));
    if (selectedSkills.length > 8) {
      console.log(chalk.dim(`    • ...及其他 ${selectedSkills.length - 8} 个`));
    }
  }

  console.log();
  console.log(chalk.dim('    ─────────────────────────────────────────────────────'));
  console.log();

  const { action } = await inquirer.prompt([
    {
      type: 'list',
      name: 'action',
      message: ' ',
      choices: [
        { name: chalk.green('安装'), value: 'confirm' },
        { name: chalk.dim('← 返回'), value: 'back' },
        { name: chalk.dim('退出'), value: 'exit' },
      ],
      prefix: '   ',
    },
  ]);

  return action;
}

/**
 * 询问要安装到哪些智能体
 */
export async function askSelectAgents(agents) {
  console.log();
  console.log(chalk.dim('    安装到哪些智能体？'));
  console.log();

  const { selection } = await inquirer.prompt([
    {
      type: 'list',
      name: 'selection',
      message: ' ',
      choices: [
        { name: `所有检测到的智能体 (${agents.length})`, value: 'all' },
        { name: '选择特定智能体', value: 'select' },
        new inquirer.Separator(' '),
        { name: chalk.dim('← 返回'), value: 'back' },
      ],
      prefix: '   ',
    },
  ]);

  if (selection === 'back') {
    return { agents: [], action: 'back' };
  }

  if (selection === 'all') {
    return { agents, action: 'confirm' };
  }

  // 选择特定智能体
  console.log();
  const { selectedAgents } = await inquirer.prompt([
    {
      type: 'checkbox',
      name: 'selectedAgents',
      message: ' ',
      choices: agents.map(agent => ({
        name: `${agent.name.padEnd(14)} ${chalk.dim(agent.path)}`,
        value: agent,
        checked: false,
      })),
      prefix: '   ',
    },
  ]);

  if (selectedAgents.length === 0) {
    console.log();
    const { action } = await inquirer.prompt([
      {
        type: 'list',
        name: 'action',
        message: chalk.yellow('未选择任何智能体'),
        choices: [
          { name: '重试', value: 'retry' },
          { name: chalk.dim('← 返回'), value: 'back' },
        ],
        prefix: '   ',
      },
    ]);
    return { agents: [], action };
  }

  return { agents: selectedAgents, action: 'confirm' };
}

/**
 * 查看/更新后询问下一步操作
 */
export async function askAfterAction() {
  console.log();
  const { action } = await inquirer.prompt([
    {
      type: 'list',
      name: 'action',
      message: ' ',
      choices: [
        { name: '← 返回主菜单', value: 'back' },
        { name: chalk.dim('退出'), value: 'exit' },
      ],
      prefix: '   ',
    },
  ]);
  return action;
}

/**
 * 解析命令行参数
 */
export function parseArgs(args) {
  const options = {
    command: null,
    all: false,
    local: false,
    category: null,
    skill: null,
    agent: null,
  };

  for (let i = 0; i < args.length; i++) {
    const arg = args[i];

    if (arg === 'install') {
      options.command = 'install';
    } else if (arg === 'list') {
      options.command = 'list';
    } else if (arg === 'update') {
      options.command = 'update';
    } else if (arg === 'uninstall') {
      options.command = 'uninstall';
    } else if (arg === '--all' || arg === '-a') {
      options.all = true;
    } else if (arg === '--local' || arg === '-l') {
      options.local = true;
    } else if (arg === '--agent' && args[i + 1]) {
      options.agent = args[++i];
    } else if (arg === '--category' && args[i + 1]) {
      options.category = args[++i];
    } else if (!arg.startsWith('-') && !options.command) {
      options.skill = arg;
    }
  }

  return options;
}
