# 引用管理与幻觉预防

本文档提供了以程序化方式管理引用、预防 AI 生成的引用幻觉以及维护清晰参考文献的完整工作流。

---

## 目录

- [引用验证的重要性](#引用验证的重要性)
- [引用 API 概述](#引用-api-概述)
- [验证引用工作流](#验证引用工作流)
- [Python 实现](#python-实现)
- [BibTeX 管理](#bibtex-管理)
- [常见引用格式](#常见引用格式)
- [故障排除](#故障排除)

---

## 引用验证的重要性

### 幻觉问题

研究已记录了 AI 生成引用的重大问题：
- AI 生成的引用约有 **40% 的错误率**（Enago Academy 研究）
- NeurIPS 2025 发现 **100 多条幻觉引用**通过了评审
- 常见错误包括：
  - 真实作者名配虚构论文标题
  - 错误的发表场所或年份
  - 不存在但元数据看似合理的论文
  - 错误的 DOI 或 arXiv ID

### 后果

- 某些会议会直接拒稿
- 失去审稿人的信任
- 如已发表可能面临撤稿
- 浪费时间追踪不存在的来源

### 解决方案

**永远不要凭记忆生成引用——始终通过程序验证。**

---

## 引用 API 概述

### 主要 API

| API | 覆盖范围 | 速率限制 | 最适用场景 |
|-----|---------|---------|-----------|
| **Semantic Scholar** | 2.14 亿篇论文 | 1 RPS（免费密钥） | ML/AI 论文、引用图谱 |
| **CrossRef** | 1.4 亿+ DOI | 带邮箱的礼貌池 | DOI 查询、BibTeX 检索 |
| **arXiv** | 预印本 | 3 秒延迟 | ML 预印本、PDF 访问 |
| **OpenAlex** | 2.4 亿+ 作品 | 10 万/天，10 RPS | MAG 的开放替代方案 |

### API 选择指南

```
需要搜索 ML 论文？ → Semantic Scholar
有 DOI，需要 BibTeX？ → CrossRef 内容协商
查找预印本？ → arXiv API
需要开放数据、批量访问？ → OpenAlex
```

### 无官方 Google Scholar API

Google Scholar 没有官方 API。爬取违反服务条款。仅当 Semantic Scholar 覆盖不足时使用 SerpApi（$75-275/月）。

---

## 验证引用工作流

### 5 步流程

```
1. 搜索 → 使用特定关键词查询 Semantic Scholar
     ↓
2. 验证 → 在 2 个以上来源中确认论文存在
     ↓
3. 检索 → 通过 DOI 内容协商获取 BibTeX
     ↓
4. 确认 → 确认来源中包含该声明
     ↓
5. 添加 → 将验证后的条目添加到 .bib 文件
```

### 步骤 1：搜索

使用 Semantic Scholar 搜索 ML/AI 论文：

```python
from semanticscholar import SemanticScholar

sch = SemanticScholar()
results = sch.search_paper("transformer attention mechanism", limit=10)

for paper in results:
    print(f"Title: {paper.title}")
    print(f"Year: {paper.year}")
    print(f"DOI: {paper.externalIds.get('DOI', 'N/A')}")
    print(f"arXiv: {paper.externalIds.get('ArXiv', 'N/A')}")
    print(f"Citation count: {paper.citationCount}")
    print("---")
```

### 步骤 2：验证存在

确认论文在至少两个来源中存在：

```python
import requests

def verify_paper(doi=None, arxiv_id=None, title=None):
    """在多个来源中验证论文存在。"""
    sources_found = []

    # 检查 Semantic Scholar
    sch = SemanticScholar()
    if doi:
        paper = sch.get_paper(f"DOI:{doi}")
        if paper:
            sources_found.append("Semantic Scholar")

    # 检查 CrossRef（通过 DOI）
    if doi:
        resp = requests.get(f"https://api.crossref.org/works/{doi}")
        if resp.status_code == 200:
            sources_found.append("CrossRef")

    # 检查 arXiv
    if arxiv_id:
        resp = requests.get(
            f"http://export.arxiv.org/api/query?id_list={arxiv_id}"
        )
        if "<entry>" in resp.text:
            sources_found.append("arXiv")

    return len(sources_found) >= 2, sources_found
```

### 步骤 3：检索 BibTeX

使用 DOI 内容协商确保准确性：

```python
import requests

def doi_to_bibtex(doi: str) -> str:
    """通过 CrossRef 内容协商从 DOI 获取验证后的 BibTeX。"""
    response = requests.get(
        f"https://doi.org/{doi}",
        headers={"Accept": "application/x-bibtex"},
        allow_redirects=True
    )
    response.raise_for_status()
    return response.text

# 示例："Attention Is All You Need"
bibtex = doi_to_bibtex("10.48550/arXiv.1706.03762")
print(bibtex)
```

### 步骤 4：验证声明

在为特定声明引用论文之前，验证该声明是否存在：

```python
def get_paper_abstract(doi):
    """获取摘要以验证声明。"""
    sch = SemanticScholar()
    paper = sch.get_paper(f"DOI:{doi}")
    return paper.abstract if paper else None

# 验证声明出现在摘要中
abstract = get_paper_abstract("10.48550/arXiv.1706.03762")
claim = "attention mechanism"
if claim.lower() in abstract.lower():
    print("Claim appears in paper")
```

### 步骤 5：添加到参考文献

将验证后的条目添加到 .bib 文件，使用一致的键格式：

```python
def generate_citation_key(bibtex: str) -> str:
    """生成一致的引用键：author_year_firstword。"""
    import re

    # 提取作者
    author_match = re.search(r'author\s*=\s*\{([^}]+)\}', bibtex, re.I)
    if author_match:
        first_author = author_match.group(1).split(',')[0].split()[-1]
    else:
        first_author = "unknown"

    # 提取年份
    year_match = re.search(r'year\s*=\s*\{?(\d{4})\}?', bibtex, re.I)
    year = year_match.group(1) if year_match else "0000"

    # 提取标题第一个词
    title_match = re.search(r'title\s*=\s*\{([^}]+)\}', bibtex, re.I)
    if title_match:
        first_word = title_match.group(1).split()[0].lower()
        first_word = re.sub(r'[^a-z]', '', first_word)
    else:
        first_word = "paper"

    return f"{first_author.lower()}_{year}_{first_word}"
```

---

## Python 实现

### 完整引用管理器类

```python
"""
引用管理器 - ML 论文的验证引用工作流。
"""

import requests
import time
from typing import Optional, List, Dict, Tuple
from dataclasses import dataclass

try:
    from semanticscholar import SemanticScholar
except ImportError:
    print("安装: pip install semanticscholar")
    SemanticScholar = None

@dataclass
class Paper:
    title: str
    authors: List[str]
    year: int
    doi: Optional[str]
    arxiv_id: Optional[str]
    venue: Optional[str]
    citation_count: int
    abstract: Optional[str]

class CitationManager:
    """带验证功能的引用管理器。"""

    def __init__(self, api_key: Optional[str] = None):
        self.sch = SemanticScholar(api_key=api_key) if SemanticScholar else None
        self.verified_papers: Dict[str, Paper] = {}

    def search(self, query: str, limit: int = 10) -> List[Paper]:
        """使用 Semantic Scholar 搜索论文。"""
        if not self.sch:
            raise RuntimeError("Semantic Scholar 不可用")

        results = self.sch.search_paper(query, limit=limit)
        papers = []

        for r in results:
            paper = Paper(
                title=r.title,
                authors=[a.name for a in (r.authors or [])],
                year=r.year or 0,
                doi=r.externalIds.get('DOI') if r.externalIds else None,
                arxiv_id=r.externalIds.get('ArXiv') if r.externalIds else None,
                venue=r.venue,
                citation_count=r.citationCount or 0,
                abstract=r.abstract
            )
            papers.append(paper)

        return papers

    def verify(self, paper: Paper) -> Tuple[bool, List[str]]:
        """在多个来源中验证论文存在。"""
        sources = []

        # 已通过搜索在 Semantic Scholar 中找到
        sources.append("Semantic Scholar")

        # 如果有 DOI，检查 CrossRef
        if paper.doi:
            try:
                resp = requests.get(
                    f"https://api.crossref.org/works/{paper.doi}",
                    timeout=10
                )
                if resp.status_code == 200:
                    sources.append("CrossRef")
            except:
                pass

        # 如果有 arXiv ID，检查 arXiv
        if paper.arxiv_id:
            try:
                resp = requests.get(
                    f"http://export.arxiv.org/api/query?id_list={paper.arxiv_id}",
                    timeout=10
                )
                if "<entry>" in resp.text and "<title>" in resp.text:
                    sources.append("arXiv")
            except:
                pass

        return len(sources) >= 2, sources

    def get_bibtex(self, paper: Paper) -> Optional[str]:
        """获取已验证论文的 BibTeX。"""
        if paper.doi:
            try:
                resp = requests.get(
                    f"https://doi.org/{paper.doi}",
                    headers={"Accept": "application/x-bibtex"},
                    timeout=10,
                    allow_redirects=True
                )
                if resp.status_code == 200:
                    return resp.text
            except:
                pass

        # 备选：从论文数据生成
        return self._generate_bibtex(paper)

    def _generate_bibtex(self, paper: Paper) -> str:
        """从论文元数据生成 BibTeX。"""
        # 生成引用键
        first_author = paper.authors[0].split()[-1] if paper.authors else "unknown"
        first_word = paper.title.split()[0].lower().replace(',', '').replace(':', '')
        key = f"{first_author.lower()}_{paper.year}_{first_word}"

        # 格式化作者
        authors = " and ".join(paper.authors) if paper.authors else "Unknown"

        bibtex = f"""@article{{{key},
  title = {{{paper.title}}},
  author = {{{authors}}},
  year = {{{paper.year}}},
  {'doi = {' + paper.doi + '},' if paper.doi else ''}
  {'eprint = {' + paper.arxiv_id + '},' if paper.arxiv_id else ''}
  {'journal = {' + paper.venue + '},' if paper.venue else ''}
}}"""
        return bibtex

    def cite(self, query: str) -> Optional[str]:
        """完整工作流：搜索、验证、返回 BibTeX。"""
        # 搜索
        papers = self.search(query, limit=5)
        if not papers:
            return None

        # 取第一个结果
        paper = papers[0]

        # 验证
        verified, sources = self.verify(paper)
        if not verified:
            print(f"警告：只能在 {sources} 中验证")

        # 获取 BibTeX
        bibtex = self.get_bibtex(paper)

        # 缓存
        if bibtex:
            self.verified_papers[paper.title] = paper

        return bibtex


# 使用示例
if __name__ == "__main__":
    cm = CitationManager()

    # 搜索并引用
    bibtex = cm.cite("attention is all you need transformer")
    if bibtex:
        print(bibtex)
```

### 快速函数

```python
def quick_cite(query: str) -> str:
    """单行引用。"""
    cm = CitationManager()
    return cm.cite(query)

def batch_cite(queries: List[str], output_file: str = "references.bib"):
    """批量引用多篇论文并保存到文件。"""
    cm = CitationManager()
    bibtex_entries = []

    for query in queries:
        print(f"处理中: {query}")
        bibtex = cm.cite(query)
        if bibtex:
            bibtex_entries.append(bibtex)
        time.sleep(1)  # 速率限制

    with open(output_file, 'w') as f:
        f.write("\n\n".join(bibtex_entries))

    print(f"已保存 {len(bibtex_entries)} 条引用到 {output_file}")
```

---

## BibTeX 管理

### BibTeX vs BibLaTeX

| 功能 | BibTeX | BibLaTeX |
|------|--------|----------|
| Unicode 支持 | 有限 | 完整 |
| 条目类型 | 标准 | 扩展（@online、@dataset） |
| 自定义 | 有限 | 高度灵活 |
| 后端 | bibtex | Biber（推荐） |

**推荐**：新论文使用 BibLaTeX 配合 Biber。

### LaTeX 设置

```latex
% 在导言区
\usepackage[
    backend=biber,
    style=numeric,
    sorting=none
]{biblatex}
\addbibresource{references.bib}

% 在正文中
\cite{vaswani_2017_attention}

% 在末尾
\printbibliography
```

### 引用命令

```latex
\cite{key}      % 数字式：[1]
\citep{key}     % 括号式：(Author, 2020)
\citet{key}     % 文本式：Author (2020)
\citeauthor{key} % 仅作者名
\citeyear{key}  % 仅年份
```

### 一致的引用键

使用格式：`author_year_firstword`

```
vaswani_2017_attention
devlin_2019_bert
brown_2020_language
```

---

## 常见引用格式

### 会议论文

```bibtex
@inproceedings{vaswani_2017_attention,
  title = {Attention Is All You Need},
  author = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and
            Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N and
            Kaiser, Lukasz and Polosukhin, Illia},
  booktitle = {Advances in Neural Information Processing Systems},
  volume = {30},
  year = {2017},
  publisher = {Curran Associates, Inc.}
}
```

### 期刊文章

```bibtex
@article{hochreiter_1997_long,
  title = {Long Short-Term Memory},
  author = {Hochreiter, Sepp and Schmidhuber, J{\"u}rgen},
  journal = {Neural Computation},
  volume = {9},
  number = {8},
  pages = {1735--1780},
  year = {1997},
  publisher = {MIT Press}
}
```

### arXiv 预印本

```bibtex
@misc{brown_2020_language,
  title = {Language Models are Few-Shot Learners},
  author = {Brown, Tom and Mann, Benjamin and Ryder, Nick and others},
  year = {2020},
  eprint = {2005.14165},
  archiveprefix = {arXiv},
  primaryclass = {cs.CL}
}
```

---

## 故障排除

### 常见问题

**问题：Semantic Scholar 返回无结果**
- 尝试更具体的关键词
- 检查作者名拼写
- 对精确短语使用引号

**问题：DOI 无法解析为 BibTeX**
- DOI 可能已注册但未链接到 CrossRef
- 如有 arXiv ID，尝试使用它代替
- 手动从元数据生成 BibTeX

**问题：速率限制错误**
- 在请求之间添加延迟（1-3 秒）
- 如可用，使用 API 密钥
- 缓存结果以避免重复查询

**问题：BibTeX 编码问题**
- 使用正确的 LaTeX 转义：`{\"u}` 表示 ü
- 确保文件为 UTF-8 编码
- 使用 BibLaTeX 配合 Biber 以获得更好的 Unicode 支持

### 验证清单

添加引用前：

- [ ] 论文在至少 2 个来源中找到
- [ ] DOI 或 arXiv ID 已验证
- [ ] BibTeX 已检索（非凭记忆生成）
- [ ] 条目类型正确（@inproceedings vs @article）
- [ ] 作者名完整且格式正确
- [ ] 年份和发表场所已验证
- [ ] 引用键遵循一致格式

---

## 其他资源

**API：**
- Semantic Scholar: https://api.semanticscholar.org/api-docs/
- CrossRef: https://www.crossref.org/documentation/retrieve-metadata/rest-api/
- arXiv: https://info.arxiv.org/help/api/basics.html
- OpenAlex: https://docs.openalex.org/

**Python 库：**
- `semanticscholar`: https://pypi.org/project/semanticscholar/
- `arxiv`: https://pypi.org/project/arxiv/
- `habanero`（CrossRef）: https://github.com/sckott/habanero

**验证工具：**
- Citely: https://citely.ai/citation-checker
- ReciteWorks: https://reciteworks.com/
