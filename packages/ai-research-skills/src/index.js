import ora from 'ora';
import chalk from 'chalk';

import { detectAgents, buildLocalAgentTargets, detectLocalAgents, SUPPORTED_AGENTS } from './agents.js';
import { showWelcome, showAgentsDetected, showSuccess, showLocalSuccess, showNoAgents, showMenuHeader } from './ascii.js';
import {
  askInstallChoice,
  askCategories,
  askIndividualSkills,
  askConfirmation,
  askLocalConfirmation,
  askMainMenuAction,
  askSelectAgents,
  askSelectLocalAgents,
  askAfterAction,
  askUninstallChoice,
  askSelectSkillsToUninstall,
  askConfirmUninstall,
  parseArgs,
  CATEGORIES,
  INDIVIDUAL_SKILLS,
  QUICK_START_SKILLS,
  getTotalSkillCount,
} from './prompts.js';
import {
  installSkills,
  installSpecificSkills,
  installSkillsLocal,
  installSpecificSkillsLocal,
  listInstalledSkills,
  listLocalSkills,
  getAllCategoryIds,
  updateInstalledSkills,
  updateLocalSkills,
  uninstallAllSkills,
  uninstallSpecificSkills,
  uninstallLocalSkills,
  uninstallAllLocalSkills,
  getInstalledSkillPaths,
  getInstalledSkillsForSelection,
  getLocalSkillPaths,
  getLocalSkillsForSelection,
} from './installer.js';

/**
 * 睡眠工具函数
 */
function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

/**
 * 交互式流程 - 带导航的主要引导体验
 */
async function interactiveFlow() {
  let agents = [];

  // 步骤 1: 欢迎 + 智能体检测
  showWelcome();
  const spinner = ora({
    text: chalk.cyan('正在检测编程智能体...'),
    spinner: 'dots',
    prefixText: '              ',
  }).start();

  await sleep(1200);
  agents = detectAgents();
  spinner.stop();

  if (agents.length === 0) {
    showNoAgents();
    console.log(chalk.yellow('              请先安装一个支持的编程智能体。'));
    console.log();
    return;
  }

  // 步骤 2: 显示检测到的智能体 + 主菜单
  step2_menu:
  while (true) {
    showAgentsDetected(agents);
    const menuAction = await askMainMenuAction();

    if (menuAction === 'exit') {
      console.log(chalk.dim('              再见！'));
      console.log();
      return;
    }

    if (menuAction === 'view') {
      // 查看已安装的 skill
      showMenuHeader();
      listInstalledSkills();
      const afterView = await askAfterAction();
      if (afterView === 'exit') {
        console.log(chalk.dim('              再见！'));
        console.log();
        return;
      }
      continue step2_menu;
    }

    if (menuAction === 'update') {
      // 仅更新已安装的 skill
      showMenuHeader();
      const installedPaths = getInstalledSkillPaths();
      if (installedPaths.length === 0) {
        console.log(chalk.yellow('    没有已安装的 skill 需要更新。'));
        console.log();
        console.log(chalk.dim('    请先安装一些 skill。'));
      } else {
        console.log(chalk.cyan(`    正在更新 ${installedPaths.length} 个已安装的 skill...`));
        console.log();
        await updateInstalledSkills(agents);
        console.log();
        console.log(chalk.green('    ✓ 所有已安装的 skill 已更新！'));
      }
      const afterUpdate = await askAfterAction();
      if (afterUpdate === 'exit') {
        console.log(chalk.dim('              再见！'));
        console.log();
        return;
      }
      continue step2_menu;
    }

    if (menuAction === 'uninstall') {
      // 卸载 skill
      step_uninstall:
      while (true) {
        showMenuHeader();
        const installedSkills = getInstalledSkillsForSelection();

        if (installedSkills.length === 0) {
          console.log(chalk.yellow('    没有已安装的 skill 需要卸载。'));
          break;
        }

        const uninstallChoice = await askUninstallChoice();

        if (uninstallChoice === 'back') {
          break;
        }

        if (uninstallChoice === 'all') {
          // 卸载所有内容
          const confirmAction = await askConfirmUninstall(installedSkills.length);
          if (confirmAction === 'confirm') {
            console.log();
            await uninstallAllSkills(agents);
            console.log();
            console.log(chalk.green('    ✓ 所有 skill 已卸载！'));
          }
          break;
        }

        if (uninstallChoice === 'select') {
          // 选择要卸载的特定 skill
          showMenuHeader();
          const result = await askSelectSkillsToUninstall(installedSkills);

          if (result.action === 'back') {
            continue step_uninstall;
          }
          if (result.action === 'retry') {
            continue step_uninstall;
          }

          // 确认卸载
          const confirmAction = await askConfirmUninstall(result.skills.length);
          if (confirmAction === 'confirm') {
            console.log();
            await uninstallSpecificSkills(result.skills, agents);
            console.log();
            console.log(chalk.green(`    ✓ ${result.skills.length} 个 skill 已卸载！`));
          }
          break;
        }
      }

      const afterUninstall = await askAfterAction();
      if (afterUninstall === 'exit') {
        console.log(chalk.dim('              再见！'));
        console.log();
        return;
      }
      continue step2_menu;
    }

    if (menuAction === 'install-local') {
      // 本地安装流程
      const projectDir = process.cwd();
      const localAgents = buildLocalAgentTargets(
        agents.length > 0 ? agents : SUPPORTED_AGENTS.slice(0, 1).map(a => ({ ...a })),
        projectDir
      );

      // 选择要本地安装的内容
      step_local_choice:
      while (true) {
        showMenuHeader();
        console.log(chalk.cyan(`    本地安装到: ${projectDir}`));
        console.log();
        const choice = await askInstallChoice();

        if (choice === 'back') {
          continue step2_menu;
        }

        let categories = [];
        let selectedSkills = [];
        let skillCount = 0;
        let installType = choice;

        if (choice === 'everything') {
          categories = getAllCategoryIds();
          skillCount = getTotalSkillCount();
        } else if (choice === 'quickstart') {
          categories = [...new Set(QUICK_START_SKILLS.map(s => s.split('/')[0]))];
          skillCount = QUICK_START_SKILLS.length;
        } else if (choice === 'categories') {
          step_local_categories:
          while (true) {
            showMenuHeader();
            const result = await askCategories();
            if (result.action === 'back') continue step_local_choice;
            if (result.action === 'retry') continue step_local_categories;
            categories = result.categories;
            skillCount = CATEGORIES
              .filter(c => categories.includes(c.id))
              .reduce((sum, c) => sum + c.skills, 0);
            break;
          }
        } else if (choice === 'individual') {
          step_local_individual:
          while (true) {
            showMenuHeader();
            const result = await askIndividualSkills();
            if (result.action === 'back') continue step_local_choice;
            if (result.action === 'retry') continue step_local_individual;
            selectedSkills = result.skills;
            skillCount = selectedSkills.length;
            break;
          }
        }

        // 选择本地智能体
        let targetAgents = localAgents;
        step_local_agents:
        while (true) {
          showMenuHeader();
          const agentResult = await askSelectLocalAgents(localAgents);
          if (agentResult.action === 'back') continue step_local_choice;
          if (agentResult.action === 'retry') continue step_local_agents;
          targetAgents = agentResult.agents;

          // 确认
          showMenuHeader();
          const confirmAction = await askLocalConfirmation(skillCount, targetAgents, projectDir, categories, selectedSkills, installType);
          if (confirmAction === 'exit') {
            console.log(chalk.dim('              再见！'));
            console.log();
            return;
          }
          if (confirmAction === 'back') continue step_local_agents;
          break;
        }

        // 本地安装
        console.log();
        console.log(chalk.cyan('    正在本地安装...'));
        console.log();

        let installedCount;
        if (selectedSkills.length > 0) {
          installedCount = await installSpecificSkillsLocal(selectedSkills, targetAgents, projectDir);
        } else {
          installedCount = await installSkillsLocal(categories, targetAgents, projectDir);
        }

        await sleep(500);
        showLocalSuccess(installedCount, targetAgents, projectDir);
        return;
      }
    }

    // 步骤 3: 选择要安装的内容 (menuAction === 'install')
    step3_choice:
    while (true) {
      showMenuHeader();
      const choice = await askInstallChoice();

      if (choice === 'back') {
        continue step2_menu;
      }

      let categories = [];
      let selectedSkills = [];
      let skillCount = 0;
      let installType = choice;

      // 处理不同的选择
      if (choice === 'everything') {
        categories = getAllCategoryIds();
        skillCount = getTotalSkillCount();
      } else if (choice === 'quickstart') {
        categories = [...new Set(QUICK_START_SKILLS.map(s => s.split('/')[0]))];
        skillCount = QUICK_START_SKILLS.length;
      } else if (choice === 'categories') {
        // 分类选择
        step4_categories:
        while (true) {
          showMenuHeader();
          const result = await askCategories();

          if (result.action === 'back') {
            continue step3_choice;
          }
          if (result.action === 'retry') {
            continue step4_categories;
          }

          categories = result.categories;
          skillCount = CATEGORIES
            .filter(c => categories.includes(c.id))
            .reduce((sum, c) => sum + c.skills, 0);
          break;
        }
      } else if (choice === 'individual') {
        // 单个 skill 选择
        step4_individual:
        while (true) {
          showMenuHeader();
          const result = await askIndividualSkills();

          if (result.action === 'back') {
            continue step3_choice;
          }
          if (result.action === 'retry') {
            continue step4_individual;
          }

          selectedSkills = result.skills;
          skillCount = selectedSkills.length;
          break;
        }
      }

      // 步骤 5: 选择智能体 + 确认
      let targetAgents = agents;
      step5_agents:
      while (true) {
        showMenuHeader();
        const agentResult = await askSelectAgents(agents);

        if (agentResult.action === 'back') {
          continue step3_choice;
        }
        if (agentResult.action === 'retry') {
          continue step5_agents;
        }

        targetAgents = agentResult.agents;

        // 步骤 6: 确认
        showMenuHeader();
        const confirmAction = await askConfirmation(skillCount, targetAgents, categories, selectedSkills, installType);

        if (confirmAction === 'exit') {
          console.log(chalk.dim('              再见！'));
          console.log();
          return;
        }
        if (confirmAction === 'back') {
          continue step5_agents;
        }

        break;
      }

      // 步骤 7: 安装
      console.log();
      console.log(chalk.cyan('    正在安装...'));
      console.log();

      let installedCount;
      if (selectedSkills.length > 0) {
        // 安装特定 skill
        installedCount = await installSpecificSkills(selectedSkills, targetAgents);
      } else {
        // 按分类安装
        installedCount = await installSkills(categories, targetAgents);
      }

      // 步骤 8: 成功！
      await sleep(500);
      showSuccess(installedCount, targetAgents);
      return;
    }
  }
}

/**
 * 直接命令模式（适用于高级用户）
 */
async function commandMode(options) {
  const projectDir = process.cwd();
  const isLocal = options.local;

  if (options.command === 'list') {
    if (isLocal) {
      listLocalSkills(projectDir);
    } else {
      listInstalledSkills();
    }
    return;
  }

  if (options.command === 'update') {
    if (isLocal) {
      const agents = detectAgents();
      const localAgents = buildLocalAgentTargets(
        agents.length > 0 ? agents : [SUPPORTED_AGENTS[0]],
        projectDir
      );
      const localPaths = getLocalSkillPaths(projectDir);
      if (localPaths.length === 0) {
        console.log(chalk.yellow('没有已安装的本地 skill 需要更新。'));
        return;
      }
      console.log(chalk.cyan(`正在更新 ${localPaths.length} 个本地 skill...`));
      await updateLocalSkills(localAgents, projectDir);
      console.log(chalk.green('✓ 本地 skill 已更新！'));
    } else {
      const agents = detectAgents();
      if (agents.length === 0) {
        console.log(chalk.yellow('未检测到智能体。'));
        return;
      }
      const installedPaths = getInstalledSkillPaths();
      if (installedPaths.length === 0) {
        console.log(chalk.yellow('没有已安装的 skill 需要更新。'));
        return;
      }
      console.log(chalk.cyan(`正在更新 ${installedPaths.length} 个已安装的 skill...`));
      await updateInstalledSkills(agents);
      console.log(chalk.green('✓ skill 已更新！'));
    }
    return;
  }

  if (options.command === 'uninstall') {
    if (isLocal) {
      const agents = detectAgents();
      const localAgents = buildLocalAgentTargets(
        agents.length > 0 ? agents : [SUPPORTED_AGENTS[0]],
        projectDir
      );
      const detectedLocal = detectLocalAgents(projectDir);
      const targets = detectedLocal.length > 0 ? detectedLocal : localAgents;
      console.log(chalk.cyan('正在卸载本地 skill...'));
      await uninstallAllLocalSkills(targets, projectDir);
      console.log(chalk.green('✓ 本地 skill 已移除！'));
    } else {
      const agents = detectAgents();
      if (agents.length === 0) {
        console.log(chalk.yellow('未检测到智能体。'));
        return;
      }
      console.log(chalk.cyan('正在卸载所有 skill...'));
      await uninstallAllSkills(agents);
      console.log(chalk.green('✓ skill 已移除！'));
    }
    return;
  }

  if (options.command === 'install' || options.all || options.category || options.skill) {
    let categories;
    if (options.all) {
      categories = getAllCategoryIds();
    } else if (options.category) {
      categories = [options.category];
    } else if (options.skill) {
      const matchingCategory = CATEGORIES.find(c =>
        c.id.includes(options.skill) || c.name.toLowerCase().includes(options.skill.toLowerCase())
      );
      if (matchingCategory) {
        categories = [matchingCategory.id];
      } else {
        console.log(chalk.yellow(`未找到分类或 skill "${options.skill}"。`));
        return;
      }
    } else {
      categories = getAllCategoryIds();
    }

    if (isLocal) {
      const agents = detectAgents();
      const localAgents = buildLocalAgentTargets(
        agents.length > 0 ? agents : [SUPPORTED_AGENTS[0]],
        projectDir
      );
      console.log(chalk.cyan(`正在将 skill 本地安装到 ${projectDir}...`));
      await installSkillsLocal(categories, localAgents, projectDir);
      console.log(chalk.green('✓ 完成！skill 已安装到项目目录。'));
    } else {
      const agents = detectAgents();
      if (agents.length === 0) {
        console.log(chalk.yellow('未检测到智能体。'));
        return;
      }
      console.log(chalk.cyan('正在安装 skill...'));
      await installSkills(categories, agents);
      console.log(chalk.green('✓ 完成！'));
    }
    return;
  }
}

/**
 * 主入口点
 */
export async function main() {
  const args = process.argv.slice(2);
  const options = parseArgs(args);

  // 如果提供了任何命令行选项，使用命令模式
  if (options.command || options.all || options.category || options.skill) {
    await commandMode(options);
  } else {
    // 否则，使用交互式流程
    await interactiveFlow();
  }
}
