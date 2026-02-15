import React from "react";
import {
  AbsoluteFill,
  Sequence,
  useCurrentFrame,
  useVideoConfig,
  interpolate,
  spring,
  Audio,
  staticFile,
} from "remotion";
import { loadFont } from "@remotion/google-fonts/JetBrainsMono";
import { loadFont as loadInterFont } from "@remotion/google-fonts/Inter";
import { Terminal, CommandLine, Cursor, COLORS } from "./components/Terminal";
import { OrchestraLogo } from "./components/OrchestraLogo";
import { StatsDisplay } from "./components/StatsDisplay";
import { AgentDetection } from "./components/AgentDetection";
import { CategorySelection } from "./components/CategorySelection";
import { InstallProgress } from "./components/InstallProgress";
import { SuccessScreen } from "./components/SuccessScreen";
import { CallToAction } from "./components/CallToAction";

const { fontFamily: monoFont } = loadFont();
const { fontFamily: interFont } = loadInterFont();

// 场景时间（秒）- 2倍速（时长减半），安装过程4倍速
const SCENE_TIMING = {
  intro: { start: 0, duration: 2 },
  stats: { start: 2, duration: 1 },
  terminalTyping: { start: 3, duration: 2 },     // 较长
  agentDetection: { start: 5, duration: 2 },
  categorySelection: { start: 7, duration: 2 },
  installation: { start: 9, duration: 1.25 },
  success: { start: 10.25, duration: 3 },        // 较长
  callToAction: { start: 13.25, duration: 2.25 },
};

// 背景渐变组件
const Background: React.FC = () => {
  const frame = useCurrentFrame();

  // 微妙的动画渐变
  const gradientShift = interpolate(frame, [0, 900], [0, 360]);

  return (
    <AbsoluteFill
      style={{
        background: `
          radial-gradient(
            ellipse at 50% 0%,
            rgba(88, 166, 255, 0.1) 0%,
            transparent 50%
          ),
          radial-gradient(
            ellipse at 80% 80%,
            rgba(63, 185, 80, 0.05) 0%,
            transparent 40%
          ),
          linear-gradient(
            180deg,
            #0d1117 0%,
            #161b22 50%,
            #0d1117 100%
          )
        `,
      }}
    />
  );
};

// 场景1: Orchestra Logo 开场
const IntroScene: React.FC = () => {
  return (
    <AbsoluteFill
      style={{
        justifyContent: "center",
        alignItems: "center",
      }}
    >
      <OrchestraLogo showSubtitle={true} />
    </AbsoluteFill>
  );
};

// 场景2: 统计数据展示
const StatsScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const opacity = interpolate(frame, [0, 0.15 * fps], [0, 1], {
    extrapolateRight: "clamp",
  });

  return (
    <AbsoluteFill
      style={{
        justifyContent: "center",
        alignItems: "center",
        opacity,
      }}
    >
      <StatsDisplay startDelay={0} />
    </AbsoluteFill>
  );
};

// 场景3: 终端中输入 npx 命令
const TerminalTypingScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  // 命令的打字机效果 - 更快的打字速度（2倍速）
  const command = "npx @orchestra-research/ai-research-skills";
  const charsPerFrame = 1.6; // 2倍速
  const typedChars = Math.min(
    command.length,
    Math.floor(frame * charsPerFrame)
  );
  const displayedCommand = command.slice(0, typedChars);
  const isTypingComplete = typedChars >= command.length;

  return (
    <AbsoluteFill
      style={{
        justifyContent: "center",
        alignItems: "center",
      }}
    >
      <Terminal title="终端 — zsh">
        <div style={{ display: "flex", alignItems: "center" }}>
          <span style={{ color: COLORS.green }}>$ </span>
          <span style={{ color: COLORS.text }}>{displayedCommand}</span>
          {!isTypingComplete && <Cursor />}
        </div>
        {isTypingComplete && (
          <div
            style={{
              marginTop: 24,
              color: COLORS.dim,
              opacity: interpolate(
                frame - command.length / charsPerFrame,
                [0, 8],
                [0, 1],
                { extrapolateRight: "clamp" }
              ),
            }}
          >
            正在运行安装...
          </div>
        )}
      </Terminal>
    </AbsoluteFill>
  );
};

// 场景4: 智能体检测
const AgentDetectionScene: React.FC = () => {
  return (
    <AbsoluteFill
      style={{
        justifyContent: "center",
        alignItems: "center",
      }}
    >
      <Terminal title="AI 研究 Skills — 智能体检测">
        <AgentDetection startDelay={0} />
      </Terminal>
    </AbsoluteFill>
  );
};

// 场景5: 类别选择
const CategorySelectionScene: React.FC = () => {
  return (
    <AbsoluteFill
      style={{
        justifyContent: "center",
        alignItems: "center",
      }}
    >
      <Terminal title="AI 研究 Skills — 选择 Skills">
        <CategorySelection startDelay={0} />
      </Terminal>
    </AbsoluteFill>
  );
};

// 场景6: 安装进度
const InstallationScene: React.FC = () => {
  return (
    <AbsoluteFill
      style={{
        justifyContent: "center",
        alignItems: "center",
      }}
    >
      <Terminal title="AI 研究 Skills — 正在安装">
        <InstallProgress startDelay={0} />
      </Terminal>
    </AbsoluteFill>
  );
};

// 场景7: 成功
const SuccessScene: React.FC = () => {
  return (
    <AbsoluteFill
      style={{
        justifyContent: "center",
        alignItems: "center",
      }}
    >
      <SuccessScreen startDelay={0} />
    </AbsoluteFill>
  );
};

// 场景8: 行动号召
const CallToActionScene: React.FC = () => {
  return (
    <AbsoluteFill
      style={{
        justifyContent: "center",
        alignItems: "center",
      }}
    >
      <CallToAction startDelay={0} />
    </AbsoluteFill>
  );
};

// 主合成
export const AIResearchSkillsPromo: React.FC = () => {
  const { fps } = useVideoConfig();

  // 将秒转换为帧
  const toFrames = (seconds: number) => Math.round(seconds * fps);

  return (
    <AbsoluteFill>
      {/* 背景音乐，结尾淡出 */}
      <Audio
        src={staticFile("music.wav")}
        volume={(f) =>
          interpolate(f, [0, 30, 435, 465], [0, 0.6, 0.6, 0], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
          })
        }
      />

      <Background />

      {/* 场景1: Logo 开场 */}
      <Sequence
        from={toFrames(SCENE_TIMING.intro.start)}
        durationInFrames={toFrames(SCENE_TIMING.intro.duration)}
        premountFor={fps}
      >
        <IntroScene />
      </Sequence>

      {/* 场景2: 统计数据 */}
      <Sequence
        from={toFrames(SCENE_TIMING.stats.start)}
        durationInFrames={toFrames(SCENE_TIMING.stats.duration)}
        premountFor={fps}
      >
        <StatsScene />
      </Sequence>

      {/* 场景3: 终端打字 */}
      <Sequence
        from={toFrames(SCENE_TIMING.terminalTyping.start)}
        durationInFrames={toFrames(SCENE_TIMING.terminalTyping.duration)}
        premountFor={fps}
      >
        <TerminalTypingScene />
      </Sequence>

      {/* 场景4: 智能体检测 */}
      <Sequence
        from={toFrames(SCENE_TIMING.agentDetection.start)}
        durationInFrames={toFrames(SCENE_TIMING.agentDetection.duration)}
        premountFor={fps}
      >
        <AgentDetectionScene />
      </Sequence>

      {/* 场景5: 类别选择 */}
      <Sequence
        from={toFrames(SCENE_TIMING.categorySelection.start)}
        durationInFrames={toFrames(SCENE_TIMING.categorySelection.duration)}
        premountFor={fps}
      >
        <CategorySelectionScene />
      </Sequence>

      {/* 场景6: 安装 */}
      <Sequence
        from={toFrames(SCENE_TIMING.installation.start)}
        durationInFrames={toFrames(SCENE_TIMING.installation.duration)}
        premountFor={fps}
      >
        <InstallationScene />
      </Sequence>

      {/* 场景7: 成功 */}
      <Sequence
        from={toFrames(SCENE_TIMING.success.start)}
        durationInFrames={toFrames(SCENE_TIMING.success.duration)}
        premountFor={fps}
      >
        <SuccessScene />
      </Sequence>

      {/* 场景8: 行动号召 */}
      <Sequence
        from={toFrames(SCENE_TIMING.callToAction.start)}
        durationInFrames={toFrames(SCENE_TIMING.callToAction.duration)}
        premountFor={fps}
      >
        <CallToActionScene />
      </Sequence>
    </AbsoluteFill>
  );
};
