---
name: llama-factory
description: 使用 LLaMA-Factory 微调大语言模型的专家指导 - WebUI 无代码，支持 100+ 模型，2/3/4/5/6/8-bit QLoRA，多模态支持
version: 1.0.0
author: Orchestra Research
license: MIT
tags: [Fine-Tuning, LLaMA Factory, LLM, WebUI, No-Code, QLoRA, LoRA, Multimodal, HuggingFace, Llama, Qwen, Gemma]
dependencies: [llmtuner, torch, transformers, datasets, peft, accelerate, gradio]
---

# Llama-Factory Skill

基于官方文档生成的 llama-factory 开发全面辅助指南。

## 何时使用此 Skill

此 skill 应在以下情况下触发：
- 使用 llama-factory 进行开发
- 询问 llama-factory 功能或 API
- 实现 llama-factory 解决方案
- 调试 llama-factory 代码
- 学习 llama-factory 最佳实践

## 快速参考

### 常用模式

*常用模式将在您使用此 skill 时添加。*

## 参考文件

此 skill 在 `references/` 目录中包含全面的文档：

- **_images.md** - 图片文档
- **advanced.md** - 高级文档
- **getting_started.md** - 入门文档
- **other.md** - 其他文档

当需要详细信息时，使用 `view` 命令读取特定的参考文件。

## 使用此 Skill

### 对于初学者
从 getting_started 或 tutorials 参考文件开始，了解基础概念。

### 对于特定功能
使用相应类别的参考文件（api、guides 等）获取详细信息。

### 对于代码示例
上面的快速参考部分包含从官方文档中提取的常用模式。

## 资源

### references/
从官方来源提取的组织化文档。这些文件包含：
- 详细解释
- 带语言注释的代码示例
- 原始文档链接
- 用于快速导航的目录

### scripts/
在此处添加常见自动化任务的辅助脚本。

### assets/
在此处添加模板、样板代码或示例项目。

## 注意事项

- 此 skill 从官方文档自动生成
- 参考文件保留了源文档的结构和示例
- 代码示例包含语言检测以实现更好的语法高亮
- 快速参考模式从文档中的常见用法示例中提取

## 更新

要使用更新的文档刷新此 skill：
1. 使用相同配置重新运行爬虫
2. skill 将使用最新信息重新构建


