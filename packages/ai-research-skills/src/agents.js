import { existsSync } from 'fs';
import { homedir } from 'os';
import { join } from 'path';

/**
 * 支持的编程智能体及其全局和本地配置目录
 *
 * 全局: ~/.{agent}/skills/ (主目录)
 * 本地:  .{agent}/skills/  (项目目录)
 *
 * localConfigDir/localSkillsDir 定义了项目级别的 skill 存放位置。
 * 这些可能与全局路径不同（例如，OpenClaw 使用 <project>/skills/）。
 */
export const SUPPORTED_AGENTS = [
  {
    id: 'claude',
    name: 'Claude Code',
    configDir: '.claude',
    skillsDir: 'skills',
    localConfigDir: '.claude',
    localSkillsDir: 'skills',
  },
  {
    id: 'cursor',
    name: 'Cursor',
    configDir: '.cursor',
    skillsDir: 'skills',
    localConfigDir: '.cursor',
    localSkillsDir: 'skills',
  },
  {
    id: 'codex',
    name: 'Codex',
    configDir: '.codex',
    skillsDir: 'skills',
    localConfigDir: '.codex',
    localSkillsDir: 'skills',
  },
  {
    id: 'gemini',
    name: 'Gemini CLI',
    configDir: '.gemini',
    skillsDir: 'skills',
    localConfigDir: '.gemini',
    localSkillsDir: 'skills',
  },
  {
    id: 'qwen',
    name: 'Qwen Code',
    configDir: '.qwen',
    skillsDir: 'skills',
    localConfigDir: '.qwen',
    localSkillsDir: 'skills',
  },
  {
    id: 'opencode',
    name: 'OpenCode',
    configDir: '.config/opencode',
    skillsDir: 'skills',
    localConfigDir: '.opencode',
    localSkillsDir: 'skills',
  },
  {
    id: 'openclaw',
    name: 'OpenClaw',
    configDir: '.openclaw',
    skillsDir: 'skills',
    localConfigDir: '.',
    localSkillsDir: 'skills',
  },
  {
    id: 'agents',
    name: 'Shared Agents',
    configDir: '.agents',
    skillsDir: 'skills',
    localConfigDir: '.agents',
    localSkillsDir: 'skills',
  },
];

/**
 * 检测系统中安装了哪些编程智能体（全局）
 * @returns {Array} 检测到的智能体及其路径列表
 */
export function detectAgents() {
  const home = homedir();
  const detected = [];

  for (const agent of SUPPORTED_AGENTS) {
    const configPath = join(home, agent.configDir);

    if (existsSync(configPath)) {
      detected.push({
        ...agent,
        path: `~/${agent.configDir}`,
        fullPath: configPath,
        skillsPath: join(configPath, agent.skillsDir),
      });
    }
  }

  return detected;
}

/**
 * 为指定项目目录构建本地智能体目标
 * @param {Array} agents - 智能体配置列表（来自 SUPPORTED_AGENTS 或 detectAgents）
 * @param {string} projectDir - 项目根目录的绝对路径
 * @returns {Array} 设置了本地路径的智能体列表
 */
export function buildLocalAgentTargets(agents, projectDir) {
  return agents.map(agent => ({
    ...agent,
    path: `./${agent.localConfigDir || agent.configDir}`,
    fullPath: join(projectDir, agent.localConfigDir || agent.configDir),
    skillsPath: join(projectDir, agent.localConfigDir || agent.configDir, agent.localSkillsDir || agent.skillsDir),
    local: true,
  }));
}

/**
 * 检测项目目录中哪些编程智能体拥有本地 skill
 * @param {string} projectDir - 项目根目录的绝对路径
 * @returns {Array} 拥有本地 skill 目录的智能体列表
 */
export function detectLocalAgents(projectDir) {
  const detected = [];

  for (const agent of SUPPORTED_AGENTS) {
    const localConfigDir = agent.localConfigDir || agent.configDir;
    const localSkillsDir = agent.localSkillsDir || agent.skillsDir;
    const skillsPath = join(projectDir, localConfigDir, localSkillsDir);

    if (existsSync(skillsPath)) {
      detected.push({
        ...agent,
        path: `./${localConfigDir}`,
        fullPath: join(projectDir, localConfigDir),
        skillsPath,
        local: true,
      });
    }
  }

  return detected;
}

/**
 * 根据 ID 获取智能体
 * @param {string} id 智能体 ID
 * @returns {Object|null} 智能体配置或 null
 */
export function getAgentById(id) {
  return SUPPORTED_AGENTS.find(agent => agent.id === id) || null;
}

/**
 * 获取所有支持的智能体 ID
 * @returns {Array<string>} 智能体 ID 列表
 */
export function getSupportedAgentIds() {
  return SUPPORTED_AGENTS.map(agent => agent.id);
}
