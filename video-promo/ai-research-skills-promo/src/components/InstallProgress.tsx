import React from "react";
import {
  interpolate,
  useCurrentFrame,
  useVideoConfig,
  spring,
  Easing,
} from "remotion";
import { loadFont } from "@remotion/google-fonts/JetBrainsMono";

const { fontFamily: monoFont } = loadFont();

const COLORS = {
  green: "#3fb950",
  cyan: "#58a6ff",
  yellow: "#d29922",
  dim: "#8b949e",
  text: "#e6edf3",
  bg: "#161b22",
};

const SKILL_NAMES = [
  "grpo-rl-training",
  "verl",
  "slime",
  "vllm",
  "sglang",
  "deepspeed",
  "flash-attention",
  "axolotl",
  "unsloth",
  "wandb",
  "lm-eval-harness",
  "dspy",
  "ml-paper-writing",
];

type InstallProgressProps = {
  startDelay?: number;
};

export const InstallProgress: React.FC<InstallProgressProps> = ({
  startDelay = 0,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const adjustedFrame = Math.max(0, frame - startDelay);

  // 进度条动画 - 完整进度需要1秒（场景在4倍速下总共1.25秒）
  const progressDuration = 1 * fps;
  const progress = interpolate(adjustedFrame, [0, progressDuration], [0, 100], {
    extrapolateRight: "clamp",
    easing: Easing.out(Easing.quad),
  });

  // 旋转指示器
  const spinnerChars = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
  const spinnerIndex = Math.floor(adjustedFrame / 3) % spinnerChars.length;
  const spinner = progress < 100 ? spinnerChars[spinnerIndex] : "✓";

  // 当前正在安装的 skill
  const skillIndex = Math.min(
    SKILL_NAMES.length - 1,
    Math.floor((progress / 100) * SKILL_NAMES.length)
  );
  const currentSkill = SKILL_NAMES[skillIndex];

  // 已安装数量
  const installedCount = Math.floor((progress / 100) * 82);

  // 淡入效果
  const fadeIn = spring({
    frame: adjustedFrame,
    fps,
    config: { damping: 200 },
  });

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 24,
        opacity: fadeIn,
        fontFamily: monoFont,
      }}
    >
      {/* 安装标题 */}
      <div
        style={{
          fontSize: 18,
          color: COLORS.cyan,
          display: "flex",
          alignItems: "center",
          gap: 12,
        }}
      >
        <span style={{ color: progress < 100 ? COLORS.yellow : COLORS.green }}>
          {spinner}
        </span>
        <span>
          {progress < 100
            ? `正在为 5 个智能体安装 skills...`
            : `安装完成！`}
        </span>
      </div>

      {/* 进度条 */}
      <div
        style={{
          width: "100%",
          height: 8,
          backgroundColor: COLORS.bg,
          borderRadius: 4,
          overflow: "hidden",
        }}
      >
        <div
          style={{
            width: `${progress}%`,
            height: "100%",
            backgroundColor: progress < 100 ? COLORS.cyan : COLORS.green,
            borderRadius: 4,
          }}
        />
      </div>

      {/* 当前 skill */}
      <div
        style={{
          fontSize: 16,
          color: COLORS.dim,
          display: "flex",
          justifyContent: "space-between",
        }}
      >
        <span>
          {progress < 100 ? (
            <>
              正在安装：{" "}
              <span style={{ color: COLORS.text }}>{currentSkill}</span>
            </>
          ) : (
            <span style={{ color: COLORS.green }}>
              所有 skills 安装成功
            </span>
          )}
        </span>
        <span>
          {installedCount}/82 skills ({Math.round(progress)}%)
        </span>
      </div>

      {/* skill 列表滚动 */}
      {progress < 100 && (
        <div
          style={{
            fontSize: 14,
            color: COLORS.dim,
            display: "flex",
            flexDirection: "column",
            gap: 4,
            marginLeft: 24,
            maxHeight: 100,
            overflow: "hidden",
          }}
        >
          {SKILL_NAMES.slice(
            Math.max(0, skillIndex - 2),
            skillIndex + 1
          ).map((skill, idx) => {
            const isActive = idx === Math.min(2, skillIndex);
            return (
              <div
                key={skill}
                style={{
                  color: isActive ? COLORS.text : COLORS.dim,
                  opacity: isActive ? 1 : 0.5,
                }}
              >
                {isActive ? "→" : " "} {skill}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
