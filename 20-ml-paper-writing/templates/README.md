# 机器学习/AI 会议 LaTeX 模板

本目录包含主要机器学习和 AI 会议的官方 LaTeX 模板。

---

## 将 LaTeX 编译为 PDF

### 方式一：VS Code 配合 LaTeX Workshop（推荐）

**安装设置：**
1. 安装 [TeX Live](https://www.tug.org/texlive/)（建议安装完整版）
   - macOS: `brew install --cask mactex`
   - Ubuntu: `sudo apt install texlive-full`
   - Windows: 从 [tug.org/texlive](https://www.tug.org/texlive/) 下载

2. 安装 VS Code 扩展：**LaTeX Workshop**（作者 James Yu）
   - 打开 VS Code → 扩展（Cmd/Ctrl+Shift+X）→ 搜索 "LaTeX Workshop" → 安装

**使用方法：**
- 在 VS Code 中打开任意 `.tex` 文件
- 保存文件（Cmd/Ctrl+S）→ 自动编译为 PDF
- 点击绿色播放按钮或使用 `Cmd/Ctrl+Alt+B` 进行构建
- 查看 PDF：点击 "View LaTeX PDF" 图标或 `Cmd/Ctrl+Alt+V`
- 并排查看：`Cmd/Ctrl+Alt+V` 然后拖动标签页

**设置**（添加到 VS Code `settings.json`）：
```json
{
  "latex-workshop.latex.autoBuild.run": "onSave",
  "latex-workshop.view.pdf.viewer": "tab",
  "latex-workshop.latex.recipes": [
    {
      "name": "pdflatex → bibtex → pdflatex × 2",
      "tools": ["pdflatex", "bibtex", "pdflatex", "pdflatex"]
    }
  ]
}
```

### 方式二：命令行

```bash
# 基础编译
pdflatex main.tex

# 包含参考文献（完整工作流）
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex

# 使用 latexmk（自动处理依赖关系）
latexmk -pdf main.tex

# 持续编译（监视文件变化）
latexmk -pdf -pvc main.tex
```

### 方式三：Overleaf（在线）

1. 访问 [overleaf.com](https://www.overleaf.com)
2. 新建项目 → 上传项目 → 将模板文件夹以 ZIP 格式上传
3. 在线编辑，实时预览 PDF
4. 无需本地安装

### 方式四：其他 IDE

| IDE | 扩展/插件 | 说明 |
|-----|------------------|-------|
| **Cursor** | LaTeX Workshop | 与 VS Code 相同 |
| **Sublime Text** | LaTeXTools | 流行且维护良好 |
| **Vim/Neovim** | VimTeX | 强大，键盘操作为主 |
| **Emacs** | AUCTeX | 全面的 LaTeX 环境 |
| **TeXstudio** | 内置 | 专业 LaTeX IDE |
| **Texmaker** | 内置 | 跨平台 LaTeX 编辑器 |

### 编译问题排查

**"File not found" 错误：**
```bash
# 确保你在模板目录中
cd templates/icml2026
pdflatex example_paper.tex
```

**参考文献未显示：**
```bash
# 第一次 pdflatex 后运行 bibtex
pdflatex main.tex
bibtex main        # 使用 main.aux 查找引用
pdflatex main.tex  # 整合参考文献
pdflatex main.tex  # 解析交叉引用
```

**缺少宏包：**
```bash
# TeX Live 宏包管理器
tlmgr install <package-name>

# 或者安装完整发行版以避免此问题
```

---

## 可用模板

| 会议 | 目录 | 年份 | 来源 |
|------------|-----------|------|--------|
| ICML | `icml2026/` | 2026 | [官方 ICML](https://icml.cc/Conferences/2026/AuthorInstructions) |
| ICLR | `iclr2026/` | 2026 | [官方 GitHub](https://github.com/ICLR/Master-Template) |
| NeurIPS | `neurips2025/` | 2025 | 社区模板 |
| ACL | `acl/` | 2025+ | [官方 ACL](https://github.com/acl-org/acl-style-files) |
| AAAI | `aaai2026/` | 2026 | [AAAI 作者工具包](https://aaai.org/authorkit26/) |
| COLM | `colm2025/` | 2025 | [官方 COLM](https://github.com/COLM-org/Template) |

## 使用方法

### ICML 2026

```latex
\documentclass{article}
\usepackage{icml2026}  % 用于投稿
% \usepackage[accepted]{icml2026}  % 用于终稿

\begin{document}
% 你的论文内容
\end{document}
```

主要文件：
- `icml2026.sty` - 样式文件
- `icml2026.bst` - 参考文献样式
- `example_paper.tex` - 示例文档

### ICLR 2026

```latex
\documentclass{article}
\usepackage[submission]{iclr2026_conference}  % 用于投稿
% \usepackage[final]{iclr2026_conference}  % 用于终稿

\begin{document}
% 你的论文内容
\end{document}
```

主要文件：
- `iclr2026_conference.sty` - 样式文件
- `iclr2026_conference.bst` - 参考文献样式
- `iclr2026_conference.tex` - 示例文档

### ACL 系列会议（ACL、EMNLP、NAACL）

```latex
\documentclass[11pt]{article}
\usepackage[review]{acl}  % 用于审稿
% \usepackage{acl}  % 用于终稿

\begin{document}
% 你的论文内容
\end{document}
```

主要文件：
- `acl.sty` - 样式文件
- `acl_natbib.bst` - 参考文献样式
- `acl_latex.tex` - 示例文档

### AAAI 2026

```latex
\documentclass[letterpaper]{article}
\usepackage[submission]{aaai2026}  % 用于投稿
% \usepackage{aaai2026}  % 用于终稿

\begin{document}
% 你的论文内容
\end{document}
```

主要文件：
- `aaai2026.sty` - 样式文件
- `aaai2026.bst` - 参考文献样式

### COLM 2025

```latex
\documentclass{article}
\usepackage[submission]{colm2025_conference}  % 用于投稿
% \usepackage[final]{colm2025_conference}  % 用于终稿

\begin{document}
% 你的论文内容
\end{document}
```

主要文件：
- `colm2025_conference.sty` - 样式文件
- `colm2025_conference.bst` - 参考文献样式

## 页数限制摘要

| 会议 | 投稿 | 终稿 | 说明 |
|------------|-----------|--------------|-------|
| ICML 2026 | 8 页 | 9 页 | +不限参考文献/附录 |
| ICLR 2026 | 9 页 | 10 页 | +不限参考文献/附录 |
| NeurIPS 2025 | 9 页 | 9 页 | +检查清单不计入限制 |
| ACL 2025 | 8 页（长文） | 不定 | +不限参考文献/附录 |
| AAAI 2026 | 7 页 | 8 页 | +不限参考文献/附录 |
| COLM 2025 | 9 页 | 10 页 | +不限参考文献/附录 |

## 常见问题

### 编译错误

1. **缺少宏包**：安装完整的 TeX 发行版（TeX Live Full 或 MikTeX）
2. **参考文献错误**：使用提供的 `.bst` 文件配合 `\bibliographystyle{}`
3. **字体警告**：安装 `cm-super` 或使用 `\usepackage{lmodern}`

### 匿名处理

投稿时需确保：
- `\author{}` 中不出现作者姓名
- 无致谢部分
- 无资助编号
- 使用匿名仓库
- 以第三人称引用自己的工作

### 常用 LaTeX 宏包

```latex
% 推荐宏包（请检查与会议样式的兼容性）
\usepackage{amsmath,amsthm,amssymb}  % 数学
\usepackage{graphicx}                 % 图片
\usepackage{booktabs}                 % 表格
\usepackage{hyperref}                 % 链接
\usepackage{algorithm,algorithmic}    % 算法
\usepackage{natbib}                   % 引用
```

## 更新模板

模板每年更新。每次投稿前请查看官方来源：

- ICML: https://icml.cc/
- ICLR: https://iclr.cc/
- NeurIPS: https://neurips.cc/
- ACL: https://github.com/acl-org/acl-style-files
- AAAI: https://aaai.org/
- COLM: https://colmweb.org/
