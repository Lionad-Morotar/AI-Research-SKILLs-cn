import { existsSync, mkdirSync, symlinkSync, readdirSync, readFileSync, writeFileSync, rmSync, lstatSync, cpSync } from 'fs';
import { homedir } from 'os';
import { join, basename, dirname } from 'path';
import { execSync } from 'child_process';
import chalk from 'chalk';
import ora from 'ora';

const REPO_URL = 'https://github.com/Orchestra-Research/AI-research-SKILLs';
const CANONICAL_DIR = join(homedir(), '.orchestra', 'skills');
const LOCK_FILE = join(homedir(), '.orchestra', '.lock.json');
const LOCAL_LOCK_FILENAME = '.orchestra-skills.json';

/**
 * 复制目录内容（`cp -r source/* dest/` 的跨平台替代方案）
 */
function copyDirectoryContents(source, dest) {
  const entries = readdirSync(source, { withFileTypes: true });
  for (const entry of entries) {
    const srcPath = join(source, entry.name);
    const destPath = join(dest, entry.name);
    cpSync(srcPath, destPath, { recursive: true });
  }
}

/**
 * 确保规范 skill 目录存在
 */
function ensureCanonicalDir() {
  const orchestraDir = join(homedir(), '.orchestra');
  if (!existsSync(orchestraDir)) {
    mkdirSync(orchestraDir, { recursive: true });
  }
  if (!existsSync(CANONICAL_DIR)) {
    mkdirSync(CANONICAL_DIR, { recursive: true });
  }
}

/**
 * 读取锁文件
 */
function readLock() {
  if (existsSync(LOCK_FILE)) {
    try {
      return JSON.parse(readFileSync(LOCK_FILE, 'utf8'));
    } catch {
      return { version: null, installedAt: null, skills: [] };
    }
  }
  return { version: null, installedAt: null, skills: [] };
}

/**
 * 写入锁文件
 */
function writeLock(data) {
  writeFileSync(LOCK_FILE, JSON.stringify(data, null, 2));
}

/**
 * 从 GitHub 下载 skill
 */
async function downloadSkills(categories, spinner) {
  ensureCanonicalDir();

  // 克隆或更新仓库到临时位置
  const tempDir = join(homedir(), '.orchestra', '.temp-clone');

  try {
    if (existsSync(tempDir)) {
      rmSync(tempDir, { recursive: true, force: true });
    }

    spinner.text = '正在克隆仓库...';
    execSync(`git clone --depth 1 ${REPO_URL}.git ${tempDir}`, {
      stdio: 'pipe',
    });

    const skills = [];

    // 复制选定的分类
    for (const categoryId of categories) {
      const categoryPath = join(tempDir, categoryId);
      if (!existsSync(categoryPath)) continue;

      const targetCategoryPath = join(CANONICAL_DIR, categoryId);
      if (!existsSync(targetCategoryPath)) {
        mkdirSync(targetCategoryPath, { recursive: true });
      }

      // 检查是否为独立 skill（SKILL.md 直接位于分类目录中）
      const standaloneSkillPath = join(categoryPath, 'SKILL.md');
      if (existsSync(standaloneSkillPath)) {
        // 将整个分类作为独立 skill 复制
        spinner.text = `正在下载 ${categoryId}...`;
        copyDirectoryContents(categoryPath, targetCategoryPath);
        skills.push({ category: categoryId, skill: categoryId, standalone: true });
      } else {
        // 这是一个包含多个 skill 的嵌套分类
        const entries = readdirSync(categoryPath, { withFileTypes: true });
        for (const entry of entries) {
          if (entry.isDirectory()) {
            const skillPath = join(categoryPath, entry.name, 'SKILL.md');
            if (existsSync(skillPath)) {
              spinner.text = `正在下载 ${entry.name}...`;
              const targetSkillPath = join(targetCategoryPath, entry.name);
              if (!existsSync(targetSkillPath)) {
                mkdirSync(targetSkillPath, { recursive: true });
              }
              copyDirectoryContents(join(categoryPath, entry.name), targetSkillPath);
              skills.push({ category: categoryId, skill: entry.name, standalone: false });
            }
          }
        }
      }
    }

    // 清理
    rmSync(tempDir, { recursive: true, force: true });

    return skills;
  } catch (error) {
    if (existsSync(tempDir)) {
      rmSync(tempDir, { recursive: true, force: true });
    }
    throw error;
  }
}

/**
 * 为智能体创建符号链接
 */
function createSymlinks(agent, skills, spinner) {
  const agentSkillsPath = agent.skillsPath;

  // 确保智能体 skill 目录存在
  if (!existsSync(agentSkillsPath)) {
    mkdirSync(agentSkillsPath, { recursive: true });
  }

  let linkedCount = 0;

  for (const skill of skills) {
    const sourcePath = skill.standalone
      ? join(CANONICAL_DIR, skill.category)
      : join(CANONICAL_DIR, skill.category, skill.skill);

    const linkName = skill.standalone ? skill.category : skill.skill;
    const linkPath = join(agentSkillsPath, linkName);

    // 如果存在则移除现有符号链接
    if (existsSync(linkPath)) {
      rmSync(linkPath, { recursive: true, force: true });
    }

    try {
      symlinkSync(sourcePath, linkPath);
      linkedCount++;
    } catch (error) {
      // 忽略符号链接错误（例如已存在）
    }
  }

  return linkedCount;
}

/**
 * 从 GitHub 下载特定 skill
 */
async function downloadSpecificSkills(skillPaths, spinner) {
  ensureCanonicalDir();

  // 克隆或更新仓库到临时位置
  const tempDir = join(homedir(), '.orchestra', '.temp-clone');

  try {
    if (existsSync(tempDir)) {
      rmSync(tempDir, { recursive: true, force: true });
    }

    spinner.text = '正在克隆仓库...';
    execSync(`git clone --depth 1 ${REPO_URL}.git ${tempDir}`, {
      stdio: 'pipe',
    });

    const skills = [];

    // 复制选定的 skill
    for (const skillPath of skillPaths) {
      // skillPath 格式如 '06-post-training/verl' 或 '20-ml-paper-writing'（独立）
      const parts = skillPath.split('/');
      const categoryId = parts[0];
      const skillName = parts[1] || null;

      const targetCategoryPath = join(CANONICAL_DIR, categoryId);
      if (!existsSync(targetCategoryPath)) {
        mkdirSync(targetCategoryPath, { recursive: true });
      }

      if (skillName) {
        // 嵌套 skill，如 '06-post-training/verl'
        const sourcePath = join(tempDir, categoryId, skillName);
        if (existsSync(sourcePath)) {
          spinner.text = `正在下载 ${skillName}...`;
          const targetSkillPath = join(targetCategoryPath, skillName);
          if (!existsSync(targetSkillPath)) {
            mkdirSync(targetSkillPath, { recursive: true });
          }
          copyDirectoryContents(sourcePath, targetSkillPath);
          skills.push({ category: categoryId, skill: skillName, standalone: false });
        }
      } else {
        // 独立 skill，如 '20-ml-paper-writing'
        const sourcePath = join(tempDir, categoryId);
        if (existsSync(sourcePath)) {
          spinner.text = `正在下载 ${categoryId}...`;
          copyDirectoryContents(sourcePath, targetCategoryPath);
          skills.push({ category: categoryId, skill: categoryId, standalone: true });
        }
      }
    }

    // 清理
    rmSync(tempDir, { recursive: true, force: true });

    return skills;
  } catch (error) {
    if (existsSync(tempDir)) {
      rmSync(tempDir, { recursive: true, force: true });
    }
    throw error;
  }
}

/**
 * 为智能体安装特定 skill
 */
export async function installSpecificSkills(skillPaths, agents) {
  const spinner = ora('正在从 GitHub 下载...').start();

  try {
    // 下载 skill
    const skills = await downloadSpecificSkills(skillPaths, spinner);
    spinner.succeed(`已下载 ${skills.length} 个 skill`);

    // 为每个智能体创建符号链接
    spinner.start('正在创建符号链接...');

    for (const agent of agents) {
      const count = createSymlinks(agent, skills, spinner);
      console.log(`    ${chalk.green('✓')} ${agent.name.padEnd(14)} ${chalk.dim('→')} ${agent.skillsPath.replace(homedir(), '~').padEnd(25)} ${chalk.green(count + ' 个 skill')}`);
    }

    spinner.stop();

    // 更新锁文件
    const lock = readLock();
    lock.version = '1.0.0';
    lock.installedAt = new Date().toISOString();
    lock.skills = [...(lock.skills || []), ...skills];
    lock.agents = agents.map(a => a.id);
    writeLock(lock);

    return skills.length;
  } catch (error) {
    spinner.fail('安装失败');
    throw error;
  }
}

/**
 * 为智能体安装 skill
 */
export async function installSkills(categories, agents) {
  const spinner = ora('正在从 GitHub 下载...').start();

  try {
    // 下载 skill
    const skills = await downloadSkills(categories, spinner);
    spinner.succeed(`已下载 ${skills.length} 个 skill`);

    // 为每个智能体创建符号链接
    spinner.start('正在创建符号链接...');
    const results = [];

    for (const agent of agents) {
      const count = createSymlinks(agent, skills, spinner);
      results.push({ agent, count });
      console.log(`    ${chalk.green('✓')} ${agent.name.padEnd(14)} ${chalk.dim('→')} ${agent.skillsPath.replace(homedir(), '~').padEnd(25)} ${chalk.green(count + ' 个 skill')}`);
    }

    spinner.stop();

    // 更新锁文件
    const lock = readLock();
    lock.version = '1.0.0';
    lock.installedAt = new Date().toISOString();
    lock.skills = skills;
    lock.agents = agents.map(a => a.id);
    writeLock(lock);

    return skills.length;
  } catch (error) {
    spinner.fail('安装失败');
    throw error;
  }
}

/**
 * 通过扫描实际文件夹列出已安装的 skill
 */
export function listInstalledSkills() {
  // 检查规范 skill 目录是否存在
  if (!existsSync(CANONICAL_DIR)) {
    console.log(chalk.yellow('    尚未安装任何 skill。'));
    console.log();
    console.log(`    运行 ${chalk.cyan('npx @orchestra-research/ai-research-skills')} 来安装 skill。`);
    return;
  }

  // 扫描实际的 skill 目录
  const categories = readdirSync(CANONICAL_DIR, { withFileTypes: true })
    .filter(d => d.isDirectory())
    .map(d => d.name)
    .sort();

  if (categories.length === 0) {
    console.log(chalk.yellow('    尚未安装任何 skill。'));
    console.log();
    console.log(`    运行 ${chalk.cyan('npx @orchestra-research/ai-research-skills')} 来安装 skill。`);
    return;
  }

  const byCategory = {};
  let totalSkills = 0;

  for (const category of categories) {
    const categoryPath = join(CANONICAL_DIR, category);

    // 检查是否为独立 skill（直接包含 SKILL.md）
    const standaloneSkill = join(categoryPath, 'SKILL.md');
    if (existsSync(standaloneSkill)) {
      byCategory[category] = [category];
      totalSkills++;
    } else {
      // 这是一个包含嵌套 skill 的分类
      const skills = readdirSync(categoryPath, { withFileTypes: true })
        .filter(d => d.isDirectory() && existsSync(join(categoryPath, d.name, 'SKILL.md')))
        .map(d => d.name)
        .sort();

      if (skills.length > 0) {
        byCategory[category] = skills;
        totalSkills += skills.length;
      }
    }
  }

  console.log(chalk.white.bold(`    已安装的 Skill (${totalSkills})`));
  console.log();

  for (const [category, skills] of Object.entries(byCategory)) {
    console.log(chalk.cyan(`    ${category}`));
    for (const skill of skills) {
      if (skill === category) {
        // 独立 skill
        console.log(`      ${chalk.dim('●')} ${chalk.white('(独立)')}`);
      } else {
        console.log(`      ${chalk.dim('●')} ${skill}`);
      }
    }
    console.log();
  }

  // 显示存储位置
  console.log(chalk.dim(`    位置: ${CANONICAL_DIR.replace(homedir(), '~')}`));
}

/**
 * 获取所有分类 ID
 */
export function getAllCategoryIds() {
  return [
    '01-model-architecture',
    '02-tokenization',
    '03-fine-tuning',
    '04-mechanistic-interpretability',
    '05-data-processing',
    '06-post-training',
    '07-safety-alignment',
    '08-distributed-training',
    '09-infrastructure',
    '10-optimization',
    '11-evaluation',
    '12-inference-serving',
    '13-mlops',
    '14-agents',
    '15-rag',
    '16-prompt-engineering',
    '17-observability',
    '18-multimodal',
    '19-emerging-techniques',
    '20-ml-paper-writing',
  ];
}

/**
 * 获取已安装的 skill 路径以进行更新
 * 返回数组格式如 ['06-post-training/verl', '20-ml-paper-writing']
 */
export function getInstalledSkillPaths() {
  if (!existsSync(CANONICAL_DIR)) {
    return [];
  }

  const skillPaths = [];
  const categories = readdirSync(CANONICAL_DIR, { withFileTypes: true })
    .filter(d => d.isDirectory())
    .map(d => d.name);

  for (const category of categories) {
    const categoryPath = join(CANONICAL_DIR, category);

    // 检查是否为独立 skill（直接包含 SKILL.md）
    const standaloneSkill = join(categoryPath, 'SKILL.md');
    if (existsSync(standaloneSkill)) {
      skillPaths.push(category);
    } else {
      // 这是一个包含嵌套 skill 的分类
      const skills = readdirSync(categoryPath, { withFileTypes: true })
        .filter(d => d.isDirectory() && existsSync(join(categoryPath, d.name, 'SKILL.md')))
        .map(d => d.name);

      for (const skill of skills) {
        skillPaths.push(`${category}/${skill}`);
      }
    }
  }

  return skillPaths;
}

/**
 * 仅更新已安装的 skill（从 GitHub 重新下载）
 */
export async function updateInstalledSkills(agents) {
  const installedPaths = getInstalledSkillPaths();

  if (installedPaths.length === 0) {
    console.log(chalk.yellow('    没有已安装的 skill 需要更新。'));
    return 0;
  }

  const spinner = ora('正在从 GitHub 更新...').start();

  try {
    // 仅下载已安装的 skill
    const skills = await downloadSpecificSkills(installedPaths, spinner);
    spinner.succeed(`已更新 ${skills.length} 个 skill`);

    // 为每个智能体重新创建符号链接
    spinner.start('正在刷新符号链接...');

    for (const agent of agents) {
      const count = createSymlinks(agent, skills, spinner);
      console.log(`    ${chalk.green('✓')} ${agent.name.padEnd(14)} ${chalk.dim('→')} ${agent.skillsPath.replace(homedir(), '~').padEnd(25)} ${chalk.green(count + ' 个 skill')}`);
    }

    spinner.stop();

    // 更新锁文件
    const lock = readLock();
    lock.version = '1.0.0';
    lock.installedAt = new Date().toISOString();
    lock.skills = skills;
    lock.agents = agents.map(a => a.id);
    writeLock(lock);

    return skills.length;
  } catch (error) {
    spinner.fail('更新失败');
    throw error;
  }
}

/**
 * 卸载所有 skill
 */
export async function uninstallAllSkills(agents) {
  const spinner = ora('正在移除 skill...').start();

  try {
    // 从每个智能体移除符号链接
    for (const agent of agents) {
      if (existsSync(agent.skillsPath)) {
        const entries = readdirSync(agent.skillsPath, { withFileTypes: true });
        for (const entry of entries) {
          const linkPath = join(agent.skillsPath, entry.name);
          // 仅移除指向规范目录的符号链接
          try {
            const stats = lstatSync(linkPath);
            if (stats.isSymbolicLink()) {
              rmSync(linkPath, { force: true });
            }
          } catch {
            // 忽略错误
          }
        }
      }
      console.log(`    ${chalk.green('✓')} 已从 ${agent.name} 移除符号链接`);
    }

    // 移除规范 skill 目录
    if (existsSync(CANONICAL_DIR)) {
      rmSync(CANONICAL_DIR, { recursive: true, force: true });
      console.log(`    ${chalk.green('✓')} 已移除 ${CANONICAL_DIR.replace(homedir(), '~')}`);
    }

    // 移除锁文件
    if (existsSync(LOCK_FILE)) {
      rmSync(LOCK_FILE, { force: true });
    }

    spinner.stop();
    return true;
  } catch (error) {
    spinner.fail('卸载失败');
    throw error;
  }
}

/**
 * 卸载特定 skill
 * @param {Array<string>} skillPaths - 路径格式如 ['06-post-training/verl', '20-ml-paper-writing']
 * @param {Array} agents - 要移除符号链接的智能体列表
 */
export async function uninstallSpecificSkills(skillPaths, agents) {
  const spinner = ora('正在移除选定的 skill...').start();

  try {
    for (const skillPath of skillPaths) {
      const parts = skillPath.split('/');
      const categoryId = parts[0];
      const skillName = parts[1] || null;

      // 确定链接名称（在智能体 skill 文件夹中显示的名称）
      const linkName = skillName || categoryId;

      // 从每个智能体移除符号链接
      for (const agent of agents) {
        const linkPath = join(agent.skillsPath, linkName);
        try {
          if (existsSync(linkPath)) {
            const stats = lstatSync(linkPath);
            if (stats.isSymbolicLink()) {
              rmSync(linkPath, { force: true });
            }
          }
        } catch {
          // 忽略错误
        }
      }

      // 从规范目录中移除
      if (skillName) {
        // 嵌套 skill，如 '06-post-training/verl'
        const skillDir = join(CANONICAL_DIR, categoryId, skillName);
        if (existsSync(skillDir)) {
          rmSync(skillDir, { recursive: true, force: true });
        }
        // 清理空的分类文件夹
        const categoryDir = join(CANONICAL_DIR, categoryId);
        if (existsSync(categoryDir)) {
          const remaining = readdirSync(categoryDir);
          if (remaining.length === 0) {
            rmSync(categoryDir, { recursive: true, force: true });
          }
        }
      } else {
        // 独立 skill，如 '20-ml-paper-writing'
        const skillDir = join(CANONICAL_DIR, categoryId);
        if (existsSync(skillDir)) {
          rmSync(skillDir, { recursive: true, force: true });
        }
      }

      spinner.text = `已移除 ${linkName}`;
    }

    spinner.succeed(`已移除 ${skillPaths.length} 个 skill`);

    // 更新锁文件
    const lock = readLock();
    if (lock.skills) {
      lock.skills = lock.skills.filter(s => {
        const path = s.standalone ? s.category : `${s.category}/${s.skill}`;
        return !skillPaths.includes(path);
      });
      writeLock(lock);
    }

    return skillPaths.length;
  } catch (error) {
    spinner.fail('卸载失败');
    throw error;
  }
}

/**
 * 获取已安装的 skill 及其显示信息以供选择
 * 返回 { path, name, category } 数组用于界面
 */
export function getInstalledSkillsForSelection() {
  const paths = getInstalledSkillPaths();
  return paths.map(path => {
    const parts = path.split('/');
    if (parts.length === 1) {
      // 独立 skill
      return { path, name: parts[0], category: 'Standalone', standalone: true };
    } else {
      // 嵌套 skill
      return { path, name: parts[1], category: parts[0], standalone: false };
    }
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// 本地（项目级别）安装
// ─────────────────────────────────────────────────────────────────────────────

/**
 * 获取项目的本地锁文件路径
 */
function getLocalLockPath(projectDir) {
  return join(projectDir, LOCAL_LOCK_FILENAME);
}

/**
 * 读取本地锁文件
 */
function readLocalLock(projectDir) {
  const lockPath = getLocalLockPath(projectDir);
  if (existsSync(lockPath)) {
    try {
      return JSON.parse(readFileSync(lockPath, 'utf8'));
    } catch {
      return { version: null, installedAt: null, skills: [], agents: [] };
    }
  }
  return { version: null, installedAt: null, skills: [], agents: [] };
}

/**
 * 写入本地锁文件
 */
function writeLocalLock(projectDir, data) {
  writeFileSync(getLocalLockPath(projectDir), JSON.stringify(data, null, 2));
}

/**
 * 将 skill 直接复制到智能体本地目录（不使用符号链接）
 * @param {Object} agent - skillsPath 设置为本地项目路径的智能体
 * @param {Array} skills - 下载的 skill 列表
 * @param {string} tempDir - 临时克隆目录
 */
function copySkillsToLocal(agent, skills, tempDir) {
  const agentSkillsPath = agent.skillsPath;

  if (!existsSync(agentSkillsPath)) {
    mkdirSync(agentSkillsPath, { recursive: true });
  }

  let copiedCount = 0;

  for (const skill of skills) {
    const sourcePath = skill.standalone
      ? join(tempDir, skill.category)
      : join(tempDir, skill.category, skill.skill);

    if (!existsSync(sourcePath)) continue;

    const destName = skill.standalone ? skill.category : skill.skill;
    const destPath = join(agentSkillsPath, destName);

    // 如果存在则移除
    if (existsSync(destPath)) {
      rmSync(destPath, { recursive: true, force: true });
    }

    mkdirSync(destPath, { recursive: true });
    copyDirectoryContents(sourcePath, destPath);
    copiedCount++;
  }

  return copiedCount;
}

/**
 * 下载并安装 skill 到智能体项目目录
 */
export async function installSkillsLocal(categories, agents, projectDir) {
  const spinner = ora('正在从 GitHub 下载...').start();

  const tempDir = join(homedir(), '.orchestra', '.temp-clone');

  try {
    if (existsSync(tempDir)) {
      rmSync(tempDir, { recursive: true, force: true });
    }

    spinner.text = '正在克隆仓库...';
    execSync(`git clone --depth 1 ${REPO_URL}.git ${tempDir}`, {
      stdio: 'pipe',
    });

    // 从分类构建 skill 列表
    const skills = [];
    for (const categoryId of categories) {
      const categoryPath = join(tempDir, categoryId);
      if (!existsSync(categoryPath)) continue;

      const standaloneSkillPath = join(categoryPath, 'SKILL.md');
      if (existsSync(standaloneSkillPath)) {
        skills.push({ category: categoryId, skill: categoryId, standalone: true });
      } else {
        const entries = readdirSync(categoryPath, { withFileTypes: true });
        for (const entry of entries) {
          if (entry.isDirectory()) {
            const skillPath = join(categoryPath, entry.name, 'SKILL.md');
            if (existsSync(skillPath)) {
              skills.push({ category: categoryId, skill: entry.name, standalone: false });
            }
          }
        }
      }
    }

    spinner.succeed(`找到 ${skills.length} 个 skill`);

    // 复制到每个智能体的本地目录
    spinner.start('正在安装到项目...');

    for (const agent of agents) {
      const count = copySkillsToLocal(agent, skills, tempDir);
      console.log(`    ${chalk.green('✓')} ${agent.name.padEnd(14)} ${chalk.dim('→')} ${agent.skillsPath.replace(projectDir, '.').padEnd(30)} ${chalk.green(count + ' 个 skill')}`);
    }

    spinner.stop();

    // 清理
    rmSync(tempDir, { recursive: true, force: true });

    // 更新本地锁文件
    const lock = readLocalLock(projectDir);
    lock.version = '1.0.0';
    lock.installedAt = new Date().toISOString();
    lock.skills = [...(lock.skills || []).filter(s => {
      const existing = `${s.category}/${s.skill}`;
      return !skills.some(ns => `${ns.category}/${ns.skill}` === existing);
    }), ...skills];
    lock.agents = agents.map(a => a.id);
    writeLocalLock(projectDir, lock);

    return skills.length;
  } catch (error) {
    if (existsSync(tempDir)) {
      rmSync(tempDir, { recursive: true, force: true });
    }
    spinner.fail('安装失败');
    throw error;
  }
}

/**
 * 下载并安装特定 skill 到本地
 */
export async function installSpecificSkillsLocal(skillPaths, agents, projectDir) {
  const spinner = ora('正在从 GitHub 下载...').start();

  const tempDir = join(homedir(), '.orchestra', '.temp-clone');

  try {
    if (existsSync(tempDir)) {
      rmSync(tempDir, { recursive: true, force: true });
    }

    spinner.text = '正在克隆仓库...';
    execSync(`git clone --depth 1 ${REPO_URL}.git ${tempDir}`, {
      stdio: 'pipe',
    });

    const skills = [];
    for (const skillPath of skillPaths) {
      const parts = skillPath.split('/');
      const categoryId = parts[0];
      const skillName = parts[1] || null;

      if (skillName) {
        const sourcePath = join(tempDir, categoryId, skillName);
        if (existsSync(sourcePath)) {
          skills.push({ category: categoryId, skill: skillName, standalone: false });
        }
      } else {
        const sourcePath = join(tempDir, categoryId);
        if (existsSync(sourcePath)) {
          skills.push({ category: categoryId, skill: categoryId, standalone: true });
        }
      }
    }

    spinner.succeed(`找到 ${skills.length} 个 skill`);

    // 复制到每个智能体的本地目录
    spinner.start('正在安装到项目...');

    for (const agent of agents) {
      const count = copySkillsToLocal(agent, skills, tempDir);
      console.log(`    ${chalk.green('✓')} ${agent.name.padEnd(14)} ${chalk.dim('→')} ${agent.skillsPath.replace(projectDir, '.').padEnd(30)} ${chalk.green(count + ' 个 skill')}`);
    }

    spinner.stop();

    // 清理
    rmSync(tempDir, { recursive: true, force: true });

    // 更新本地锁文件
    const lock = readLocalLock(projectDir);
    lock.version = '1.0.0';
    lock.installedAt = new Date().toISOString();
    lock.skills = [...(lock.skills || []).filter(s => {
      const existing = `${s.category}/${s.skill}`;
      return !skills.some(ns => `${ns.category}/${ns.skill}` === existing);
    }), ...skills];
    lock.agents = agents.map(a => a.id);
    writeLocalLock(projectDir, lock);

    return skills.length;
  } catch (error) {
    if (existsSync(tempDir)) {
      rmSync(tempDir, { recursive: true, force: true });
    }
    spinner.fail('安装失败');
    throw error;
  }
}

/**
 * 列出项目本地安装的 skill
 */
export function listLocalSkills(projectDir) {
  const lock = readLocalLock(projectDir);

  if (!lock.skills || lock.skills.length === 0) {
    console.log(chalk.yellow('    此项目尚未在本地安装任何 skill。'));
    console.log();
    console.log(`    运行 ${chalk.cyan('npx @orchestra-research/ai-research-skills install --local')} 来安装 skill。`);
    return;
  }

  const byCategory = {};
  let totalSkills = 0;

  for (const skill of lock.skills) {
    const category = skill.category;
    if (!byCategory[category]) {
      byCategory[category] = [];
    }
    if (skill.standalone) {
      byCategory[category].push(category);
    } else {
      byCategory[category].push(skill.skill);
    }
    totalSkills++;
  }

  console.log(chalk.white.bold(`    本地 Skill (${totalSkills})`));
  console.log(chalk.dim(`    项目: ${projectDir}`));
  console.log();

  for (const [category, skills] of Object.entries(byCategory)) {
    console.log(chalk.cyan(`    ${category}`));
    for (const skill of skills) {
      if (skill === category) {
        console.log(`      ${chalk.dim('●')} ${chalk.white('(独立)')}`);
      } else {
        console.log(`      ${chalk.dim('●')} ${skill}`);
      }
    }
    console.log();
  }

  // 显示智能体目录
  if (lock.agents && lock.agents.length > 0) {
    console.log(chalk.dim(`    智能体: ${lock.agents.join(', ')}`));
  }
}

/**
 * 获取项目本地已安装的 skill 路径
 */
export function getLocalSkillPaths(projectDir) {
  const lock = readLocalLock(projectDir);
  if (!lock.skills || lock.skills.length === 0) {
    return [];
  }

  return lock.skills.map(s => {
    return s.standalone ? s.category : `${s.category}/${s.skill}`;
  });
}

/**
 * 获取本地已安装的 skill 及其显示信息以供选择
 */
export function getLocalSkillsForSelection(projectDir) {
  const lock = readLocalLock(projectDir);
  if (!lock.skills || lock.skills.length === 0) {
    return [];
  }

  return lock.skills.map(s => {
    if (s.standalone) {
      return { path: s.category, name: s.category, category: 'Standalone', standalone: true };
    } else {
      return { path: `${s.category}/${s.skill}`, name: s.skill, category: s.category, standalone: false };
    }
  });
}

/**
 * 更新本地已安装的 skill
 */
export async function updateLocalSkills(agents, projectDir) {
  const installedPaths = getLocalSkillPaths(projectDir);

  if (installedPaths.length === 0) {
    console.log(chalk.yellow('    没有本地 skill 需要更新。'));
    return 0;
  }

  // 重新安装相同的 skill
  return await installSpecificSkillsLocal(installedPaths, agents, projectDir);
}

/**
 * 卸载特定的本地 skill
 */
export async function uninstallLocalSkills(skillPaths, agents, projectDir) {
  const spinner = ora('正在移除本地 skill...').start();

  try {
    for (const skillPath of skillPaths) {
      const parts = skillPath.split('/');
      const categoryId = parts[0];
      const skillName = parts[1] || null;
      const linkName = skillName || categoryId;

      // 从每个智能体的本地目录移除
      for (const agent of agents) {
        const skillDir = join(agent.skillsPath, linkName);
        if (existsSync(skillDir)) {
          rmSync(skillDir, { recursive: true, force: true });
        }
      }

      spinner.text = `已移除 ${linkName}`;
    }

    spinner.succeed(`已移除 ${skillPaths.length} 个 skill`);

    // 更新本地锁文件
    const lock = readLocalLock(projectDir);
    if (lock.skills) {
      lock.skills = lock.skills.filter(s => {
        const path = s.standalone ? s.category : `${s.category}/${s.skill}`;
        return !skillPaths.includes(path);
      });
      writeLocalLock(projectDir, lock);
    }

    return skillPaths.length;
  } catch (error) {
    spinner.fail('卸载失败');
    throw error;
  }
}

/**
 * 卸载所有本地 skill
 */
export async function uninstallAllLocalSkills(agents, projectDir) {
  const lock = readLocalLock(projectDir);
  const trackedSkills = lock.skills || [];

  if (trackedSkills.length === 0) {
    console.log(chalk.yellow('    没有被追踪的本地 skill 需要移除。'));
    return false;
  }

  const spinner = ora('正在移除所有本地 skill...').start();

  try {
    // 构建要移除的目录名称集合（仅被追踪的 skill）
    const skillNames = trackedSkills.map(s => s.standalone ? s.category : s.skill);

    for (const agent of agents) {
      if (existsSync(agent.skillsPath)) {
        for (const name of skillNames) {
          const skillDir = join(agent.skillsPath, name);
          if (existsSync(skillDir)) {
            rmSync(skillDir, { recursive: true, force: true });
          }
        }
      }
      console.log(`    ${chalk.green('✓')} 已从 ${agent.name} 移除 skill (${agent.skillsPath.replace(projectDir, '.')})`);
    }

    // 移除本地锁文件
    const lockPath = getLocalLockPath(projectDir);
    if (existsSync(lockPath)) {
      rmSync(lockPath, { force: true });
      console.log(`    ${chalk.green('✓')} 已移除 ${LOCAL_LOCK_FILENAME}`);
    }

    spinner.stop();
    return true;
  } catch (error) {
    spinner.fail('卸载失败');
    throw error;
  }
}
