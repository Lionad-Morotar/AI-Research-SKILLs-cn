# 质量过滤指南

NeMo Curator 30 多种质量过滤器的完整指南。

## 基于文本的过滤器

### 词数统计

```python
from nemo_curator.filters import WordCountFilter

# 按词数过滤
dataset = dataset.filter(WordCountFilter(min_words=50, max_words=100000))
```

### 重复内容

```python
from nemo_curator.filters import RepeatedLinesFilter

# 移除重复行超过 30% 的文档
dataset = dataset.filter(RepeatedLinesFilter(max_repeated_line_fraction=0.3))
```

### 符号比率

```python
from nemo_curator.filters import SymbolToWordRatioFilter

# 移除符号过多的文档
dataset = dataset.filter(SymbolToWordRatioFilter(max_symbol_to_word_ratio=0.3))
```

### URL 比率

```python
from nemo_curator.filters import UrlRatioFilter

# 移除 URL 过多的文档
dataset = dataset.filter(UrlRatioFilter(max_url_ratio=0.2))
```

## 语言过滤

```python
from nemo_curator.filters import LanguageIdentificationFilter

# 仅保留英文文档
dataset = dataset.filter(LanguageIdentificationFilter(target_languages=["en"]))

# 多语言支持
dataset = dataset.filter(LanguageIdentificationFilter(target_languages=["en", "es", "fr"]))
```

## 基于分类器的过滤

### 质量分类器

```python
from nemo_curator.classifiers import QualityClassifier

quality_clf = QualityClassifier(
    model_path="nvidia/quality-classifier-deberta",
    batch_size=256,
    device="cuda"
)

# 过滤低质量内容（阈值 > 0.5 = 高质量）
dataset = dataset.filter(lambda doc: quality_clf(doc["text"]) > 0.5)
```

### NSFW 分类器

```python
from nemo_curator.classifiers import NSFWClassifier

nsfw_clf = NSFWClassifier(threshold=0.9, device="cuda")

# 移除 NSFW 内容
dataset = dataset.filter(lambda doc: nsfw_clf(doc["text"]) < 0.9)
```

## 启发式过滤器

30 多种过滤器的完整列表：
- WordCountFilter
- RepeatedLinesFilter
- UrlRatioFilter
- SymbolToWordRatioFilter
- NonAlphaNumericFilter
- BulletsFilter
- WhiteSpaceFilter
- ParenthesesFilter
- LongWordFilter
- 以及另外 20 多种...

## 最佳实践

1. **先应用低成本过滤器** - 在使用 GPU 分类器之前先进行词数统计
2. **在样本上调整阈值** - 在全量运行前先在 1 万篇文档上测试
3. **谨慎使用 GPU 分类器** - 成本高但效果好
4. **高效链接过滤器** - 按成本排序（低成本 → 高成本）
