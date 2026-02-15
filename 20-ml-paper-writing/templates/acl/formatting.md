# *ACL 会议论文格式说明

以下说明适用于向 ACL 系列会议提交评审的论文（以下简称"评审版"）或已被会议论文集收录的论文（以下简称"终稿版"）的作者。所有作者必须遵守这些规范。

## 样式文件

*ACL 提供符合这些要求的 LaTeX 和 Microsoft Word 样式文件，可在以下地址找到：

> https://acl-org.github.io/ACLPUB/

我们强烈建议使用这些样式文件，它们已针对 *ACL 会议论文进行了适当调整。

## 论文篇幅

会议接受长文和短文投稿。
长文的评审版最多可包含八（8）页正文内容，加上不限页数的参考文献。
一旦被录用，长文的终稿版将获得额外一页——最多九（9）页正文内容，加上不限页数的致谢和参考文献——以便作者根据审稿人的意见进行修改。
短文的评审版最多可包含四（4）页正文内容，加上不限页数的参考文献。
短文的终稿版最多可包含五（5）页，加上不限页数的致谢和参考文献。
对于长文和短文，所有作为正文部分的图表都必须符合这些页数限制。

会议鼓励提交附录和补充材料，这些内容不需要符合上述页数限制。但是，论文的评审版必须是自洽的：审稿人可以选择是否查看附录或补充材料。详情请参阅[附录](#Appendices)和[补充材料](#Supplementary Material)。

评审版不应引用审稿人无法获取的文档、代码或数据资源来补充细节。

不符合这些要求的论文可能会被直接拒绝，不予评审。

研讨会主席可能对允许的篇幅以及是否欢迎附录或补充材料有不同的规定。请以相应的征稿通知为准。

## 匿名性

由于评审采用双盲形式，评审版不得包含任何可识别作者身份的信息（如姓名、所属机构或 URL）。
应避免透露作者身份的自我引用，例如：

> We previously showed (Gusfield, 1997)...

也应避免匿名引用，例如：

> We previously showed (Anonymous, 1997)...

相反，应使用如下引用方式：

> Gusfield (1997) previously showed...

评审版不得包含致谢。

**不符合这些要求的论文可能会被直接拒绝，不予评审。**

任何提交论文的初步非存档版本应在投稿表单中列出，但不应出现在论文的评审版中。
审稿人通常知道作者可能在其他场合展示过其工作的初步版本，但不会收到投稿表单中提供的既往展示列表。

一旦论文被会议录用，终稿版应包含作者姓名和所属机构，并允许使用自我引用。

## 一稿多投

已经或将要投稿到其他会议或出版物的论文必须在投稿时在 START 投稿表单中说明，如果被 *ACL 录用，必须从其他机构撤回。
被 *ACL 录用的论文作者必须在终稿截止日期（"定稿截止日期"）前通知程序主席是否将展示该论文。
我们将不接受在内容或结果上与其他已发表（或即将发表）的论文有重大重叠的论文进行发表或展示。

向 *ACL 投稿多篇论文的作者必须确保投稿之间在内容或结果上没有显著重叠（>25%）。

## 格式说明

### 文件格式

论文必须采用 Adobe 便携式文档格式（PDF）。
请确保您的 PDF 文件嵌入了所有必要的字体（尤其是树状图、符号和亚洲语言）。
在打印或创建 PDF 文件时，打印机设置中通常有一个选项可以选择不包含、包含所有或仅包含非标准字体。
请确保选择包含*所有*字体的选项。
**在发送之前，请通过与创建文件的计算机不同的计算机打印测试您的 PDF。**

某些文字处理软件可能会生成非常大的 PDF 文件，其中每一页都被渲染为图像。
此类图像可能显示效果不佳。
在这种情况下，请尝试其他方式获取 PDF。

所有论文必须使用 **A4 纸张格式**（21 cm x 29.7 cm）。
论文不得使用其他纸张尺寸提交。

如果您无法满足上述要求，请尽快联系出版主席。

### 版面布局

除页码外的所有文本必须在页边距内。

评审版应有页码，位于底部边距中央，但**终稿版不应有页码。**

稿件必须设置为双栏格式。
双栏格式的例外包括标题、作者姓名和完整地址，这些必须居中于第一页顶部，以及任何全宽图表。

A4 纸张上页面的确切尺寸为：

* 左边距：2.5 cm
* 右边距：2.5 cm
* 上边距：2.5 cm
* 下边距：2.5 cm
* 栏宽：7.7 cm
* 栏高：24.7 cm
* 栏间距：0.6 cm

在评审版中，应打印标尺（文章左右边距中的行号），以便审稿人可以评论论文中的特定行。
标尺不应改变页面上任何其他内容的外观。
终稿版不应包含标尺。

### 字体

所有文本（非拉丁文字和数学公式除外）应设置为 **Times Roman**。
如果 Times Roman 不可用，可以使用 **Times New Roman** 或 **Computer Modern Roman**。

下表规定了稿件中每种类型文本必须使用的字体大小和样式。

| 文本类型          | 字体大小 | 样式   |
| ----------------- | -------- | ------ |
| 论文标题          | 15 pt    | 粗体   |
| 作者姓名          | 12 pt    | 粗体   |
| 作者所属机构      | 12 pt    |        |
| "Abstract" 一词   | 12 pt    | 粗体   |
| 节标题            | 12 pt    | 粗体   |
| 小节标题          | 11 pt    | 粗体   |
| 正文文本          | 11 pt    |        |
| 图表说明          | 10 pt    |        |
| 摘要文本          | 10 pt    |        |
| 参考文献          | 10 pt    |        |
| 脚注              | 9 pt     |        |

### 标题和作者

将标题、作者姓名和所属机构跨双栏居中。

标题居中放置在第一页顶部，使用 15 点粗体。
长标题应分两行输入，中间不加空行。
标题距离页面顶部 2.5 cm。
使用[标题大小写](https://apastyle.apa.org/style-grammar-guidelines/capitalization/title-case)书写标题；不要全部使用大写字母，除非是首字母缩略词（如 "BLEU"）或通常大写或首字母大写的专有名词（如 "English"）。

将作者姓名和所属机构放在标题下方。
写作者的全名；不要将名字缩写为首字母，除非通常以首字母形式书写（如 "Margaret Mitchell"，而非 "M. Mitchell"）。
不要将姓氏全部大写（如 "Mitchell"，而非 "MITCHELL"）。

不要使用脚注标注所属机构。
所属机构应包含作者的完整地址，如果可能，还应包含电子邮件地址。

标题、作者姓名和地址应与论文投稿网站上输入的信息完全一致，以保持会议所有出版物中作者信息的一致性。
如果不同，出版主席可能会在不咨询您的情况下解决差异；因此，为了您的利益，请仔细检查信息是否一致。

从页面顶部 7.5 cm 处开始第一页正文。
**即使在论文的评审版中，也应为姓名和地址保留空间，以便它们在终稿版中能够容纳。**

### 摘要

在第一栏开头输入摘要。
在摘要正文上方居中 12 点粗体的 **Abstract** 一词。
摘要的宽度应比正常栏宽每侧各窄 0.6 cm。
摘要文本应使用 10 点罗马字体，单倍行距。

摘要应是对论文总体论点和结论的简洁总结。
长度不应超过 200 词。

### 正文

紧接摘要后开始输入正文主体，继续使用双栏格式。
正文应使用 11 点罗马字体，单倍行距。

开始新段落时缩进 0.4 cm，但每节的第一段除外。

### 章节

使用编号章节（阿拉伯数字）以便于交叉引用。
小节编号使用章节号和小节号，用点分隔，阿拉伯数字，例如：

> 1 Introduction

或

> 6.1 File Format

### 脚注
将脚注放在页面底部，使用 9 点字体。
可以使用数字或星号或其他符号进行编号或引用。
脚注应与正文用一条线分隔。

### 图表

将图表放置在论文中首次讨论的位置附近，如果可能，不要放在末尾。
宽图表可以跨双栏显示。

为了照顾色盲人士（以及使用黑白打印机打印的人），强烈建议确保灰度可读性。
不禁止使用颜色，但作者应确保图表不仅仅依赖颜色来传达关键区分。

**标题说明：**
为每个图表提供标题说明；按以下形式顺序编号：

> Figure 1: Caption of the Figure.

和

> Table 1: Caption of the Table.

标题说明应放在图表下方，使用 10 点罗马字体。
单行标题说明居中。
超过一行的标题说明左对齐。

### 超链接

文档内和外部超链接应为深蓝色（十六进制 #000099），不加下划线或边框。

### 非英文文本

非英文文本应附带英文翻译，非拉丁文字的文本还应附带拉丁字母转写，因为并非所有读者都能轻松识别非拉丁字符。

例如，παράδειγμα *paradeigma* 'example' 是一个希腊语单词，这是一个希腊语句子：

> Αυτό είναι ένα παράδειγμα.
> auto einai ena paradeigma.
> 'This is an example.'

### 引用

正文中的引用出现在括号中 (Gusfield, 1997)，或者，如果作者姓名出现在正文中：Gusfield (1997)。
在出现歧义的情况下，在年份后附加小写字母。
引用两位作者的论文时使用两位作者的姓名 (Aho and Ullman, 1972)，但引用两位以上作者的论文时使用第一作者姓名加 "et al." (Chandra et al., 1981)。
将多个引用合并到一对括号中 (Gusfield, 1997; Aho and Ullman, 1972)。

避免将完整引用作为句子成分。
代替

> (Gusfield, 1997) showed that ...
> In (Gusfield, 1997), ...

应写为

> Gusfield (1997) showed that ...
> In Gusfield (1997), ...

投稿应准确引用先前和相关工作，包括代码和数据。
如果一项先前工作出现在多个场合，应引用发表在经过同行评审的存档场合的版本。
如果一项先前工作存在多个版本，应引用作者使用的版本。

### 致谢

致谢应放在参考文献之前。
不要对致谢部分进行编号。
在评审版中不要包含此部分。

### 参考文献

在无编号的章节标题 **References** 下收集完整的参考文献集合。
将参考文献部分放在任何附录之前。
按第一作者的字母顺序排列参考文献，而不是按正文中出现的顺序。

使用一致的格式提供尽可能完整的引用，例如 [Computational Linguistics 的格式](http://cljournal.org/style_guide_refs.html) 或 [美国心理学会出版手册](https://apastyle.apa.org/products/publication-manual-7th-edition) 中的格式。
使用作者全名，而不仅仅是首字母。
作者不应依赖自动引用索引为先关和相关工作提供准确的参考文献。

作为使 ACL 材料在学科之外得到更广泛使用和引用的工作的一部分，ACL 已注册为 CrossRef 成员，作为数字对象标识符（DOI）的注册者，这是注册学术材料永久 URN 的标准。

所有参考文献在被引用作品的 DOI 可用时必须包含 DOI，或者作为第二选择，包含 ACL 文集页面的链接。
大多数材料应能在当前的 [ACL 文集](https://aclweb.org/anthology/) 中找到相应记录。

期刊文章示例：

> Rie Kubota Ando and Tong Zhang. 2005. [A framework for learning predictive structures from multiple tasks and unlabeled data](https://www.jmlr.org/papers/v6/ando05a.html). *Journal of Machine Learning Research*, 6:1817–1853.

非 ACL 会议论文示例，带 DOI：

> Galen Andrew and Jianfeng Gao. 2007. [Scalable training of L1-regularized log-linear models](https://doi.org/10.1145/1273496.1273501). In *Proceedings of the 24th International Conference on Machine Learning*, pages 33–40.

带 DOI 的 ACL 文集论文示例：

> James Goodman, Andreas Vlachos, and Jason Naradowsky. 2016. [Noise reduction and targeted exploration in imitation learning for Abstract Meaning Representation parsing](http://dx.doi.org/10.18653/v1/P16-1001). In *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 1–45711, Berlin, Germany. Association for Computational Linguistics.

不带 DOI 的 ACL 文集论文示例：

> Benjamin Börschinger and Mark Johnson. 2011. [A particle filter algorithm for Bayesian word segmentation](https://www.aclweb.org/anthology/U11-1004/). In *Proceedings of the Australasian Language Technology Association Workshop 2011*, pages 10–44718, Canberra, Australia.

arXiv 论文示例：

> Mohammad Sadegh Rasooli and Joel R. Tetreault. 2015. [Yara parser: A fast and accurate dependency parser](http://arxiv.org/abs/1503.06733). *Computing Research Repository*, arXiv:1503.06733. Version 2.

## 附录

附录是可以阅读的材料，包括对论文阅读和理解非关键的引理、公式、证明和表格。
按顺序用字母标记并提供信息性标题：

> Appendix A. Title of Appendix

附录放在参考文献之后。

评审版的附录必须遵循与正文相同的匿名性准则。

## 补充材料

投稿可以包含工作中使用的、在论文中描述的不可读补充材料。
任何附带的软件和/或数据应包含许可证和研究审查文档（如适用）。
补充材料可以报告预处理决策、模型参数以及复制论文中报告的实验所需的其他细节。
看似微小的预处理决策有时会对性能产生很大影响，因此记录此类决策对于精确描述最先进的方法至关重要。

尽管如此，补充材料应该是论文的补充（而非核心）。
**滥用补充材料的投稿可能会被直接拒绝，不予评审。**
补充材料可以包括无法放入论文的证明或推导的解释或细节、特征或特征模板列表、系统的示例输入和输出、伪代码或源代码以及数据。
（源代码和数据应单独上传，而不是作为论文的一部分）。

论文不应依赖补充材料：虽然论文可以引用和参考补充材料，审稿人可以获取补充材料，但不会要求他们评审补充材料。

评审版的补充材料必须遵循与正文相同的匿名性准则。

## 致谢名单

本文档改编自早期 ACL 和 NAACL 会议论文的说明，包括
ACL 2020 由 Steven Bethard、Ryan Cotterell 和 Rui Yan 编写，
ACL 2019 由 Douwe Kiela 和 Ivan Ivan Vulić 编写，
NAACL 2019 由 Stephanie Lukin 和 Alla Roskovskaya 编写，
ACL 2018 由 Shay Cohen、Kevin Gimpel 和 Wei Lu 编写，
NAACL 2018 由 Margaret Mitchell 和 Stephanie Lukin 编写，
(NA)ACL 2017/2018 的 BibTeX 建议来自 Jason Eisner，
ACL 2017 由 Dan Gildea 和 Min-Yen Kan 编写，
NAACL 2017 由 Margaret Mitchell 编写，
ACL 2012 由 Maggie Li 和 Michael White 编写，
ACL 2010 由 Jing-Shin Chang 和 Philipp Koehn 编写，
ACL 2008 由 Johanna D. Moore、Simone Teufel、James Allan 和 Sadaoki Furui 编写，
ACL 2005 由 Hwee Tou Ng 和 Kemal Oflazer 编写，
ACL 2002 由 Eugene Charniak 和 Dekang Lin 编写，
以及早期 ACL 和 EACL 格式由多人编写，包括
John Chen、Henry S. Thompson 和 Donald Walker。
额外元素来自*国际人工智能联合会议*和*计算机视觉与模式识别会议*的格式说明。
