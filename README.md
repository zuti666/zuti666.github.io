# Liying Wang · Continual learning

**What should a model keep as it learns?** I study how a model can retain earlier skills and how a new retrieval model can use the document index its predecessor built.

[Homepage](https://zuti666.github.io/) · [Atlas](https://zuti666.github.io/atlas/) · [Notes](https://zuti666.github.io/blog/) · [Projects](https://zuti666.github.io/project/) · [CV](https://zuti666.github.io/assets/files/resume_wangliying_reviewed.pdf)

## Continual Learning through Mathematics

| Entrance | Reading experience |
| --- | --- |
| [Atlas · Overview](https://zuti666.github.io/atlas/) | Follow the [mathematics path](https://zuti666.github.io/atlas/#math) or the [continual learning path](https://zuti666.github.io/atlas/#research). The [research overview](https://zuti666.github.io/atlas/#overview) connects the questions to calculations, notes and counterexamples. |
| [Notes · Details](https://zuti666.github.io/blog/) | Read the dated archive, search by title and keyword, or filter by concept and date. See [revisions in their original context](https://zuti666.github.io/blog/?type=revision) and [try the examples](https://zuti666.github.io/blog/?type=demo). |

## Selected research

| Question | Work | Resources |
| --- | --- | --- |
| Can a model keep earlier skills without replaying old training data? | **FS-EWC** uses Fisher information to shape the solution that later updates will protect. | [Preprint, 2026](https://arxiv.org/abs/2610.37145) |
| Can an updated query encoder still search a document index built by its predecessor? | **Query Drift Compensation** addresses compatibility between updated queries and stored document embeddings. | [CoLLAs 2025, PMLR 330](https://proceedings.mlr.press/v330/goswami26a.html) · [Code](https://github.com/dipamgoswami/QDC) |

## Try a worked example

An old image scores 2.0 for the correct class and 1.6 for its nearest rival. Add a class that scores 2.1 and the answer changes, even with identical features. [Move the new score](https://zuti666.github.io/blog/#demo-forgetting) to see where the prediction flips.

- **Optimization** · [LoRA geometry](https://zuti666.github.io/blog/#note-lora) · [Gradient and curvature](https://zuti666.github.io/blog/#note-curvature)
- **Continual learning** · [Where does forgetting happen?](https://zuti666.github.io/blog/#note-forgetting) · [Further reading](https://zuti666.github.io/blog/#reading)
- **Agent memory, in three thought experiments** · [Relevant hints](https://zuti666.github.io/blog/#note-memory) · [Weight updates](https://zuti666.github.io/blog/#note-weights) · [Reuse costs](https://zuti666.github.io/blog/#note-cost)

## Projects and writing

- [Ziyu · 字遇](https://zuti666.github.io/project/chinese-character-match/) combines Chinese character matching, pinyin and stories. [Try it in a browser](https://zuti666.github.io/ChineseCharacterMatch-web/?lang=en).
- [Terrain Impact Lab](https://zuti666.github.io/project/#terrain-impact-lab) visualizes deformation and recovery under simulated impacts.
- [笔记](https://zuti666.github.io/blog/)收录数学推导、持续学习和图像检索笔记。

## [持续学习与数学](https://zuti666.github.io/atlas/)

从[曲率](https://zuti666.github.io/blog/#read-03)、[Fisher](https://zuti666.github.io/blog/#read-07) 和 [LoRA](https://zuti666.github.io/blog/#read-09) 进入[数学与持续学习的关系图](https://zuti666.github.io/atlas/#matrix)。[完整笔记](_atlas/reader.md)附带六个公开仓库的来源索引。

### 从图谱到笔记，再回到图谱

- 在 Atlas 选一个节点，直接打开原文或点击“查看全部并搜索”。[研究总览](https://zuti666.github.io/atlas/#overview)按问题组织手记、算例和修订。
- 在 Notes 输入标题或关键词，按日期范围、概念或标签筛选。点“在图谱中看这组笔记”会在 Atlas 点亮结果对应的节点。原文上的日期、标签和概念也可以回到对应范围。
- [研究手记](_notebook/)和[专题推导](_atlas/chapters.md)沿用首次公开收录日期。手记的中文标题、日期和概念由[手记目录](_data/handnotes.yml)提供。算例附在手记上，修订附在原文上，均不重复计数。旧的 Notebook、Journal、时间线、专题和分页链接保留跳转。
- 普通博文发布时，Jekyll 自动更新 [博文目录](atlas/posts.json) 和 [阅读资料](atlas/library.json)。[两端共用的搜索逻辑](assets/js/note-search.js)负责保持筛选结果一致。

### 写新博文

照常在 `_posts/` 写 Markdown，保留原来的布局、标题和分类即可。发布后，GitHub Pages 在构建时从标题、标签、关键词和正文生成主题，更新[笔记时间线](https://zuti666.github.io/blog/)、节点卡片和博文回链。无需记编号、维护索引、运行脚本或授权模型。

想突出某些内容时，可以在原有 YAML 中加上这一行，已有 `keywords` 就直接补充。

```yaml
keywords: [费舍尔信息矩阵, 弹性权重巩固, Taylor 展开]
```

- 也支持字符串、自然语言短语和普通 `tags`。用 `tags: [paper, LoRA, 灾难性遗忘]` 可以同时标记[论文阅读](https://zuti666.github.io/blog/?type=paper)。
- 关键词和标题中的明确术语直接关联。正文优先采用多处出现、别名共现、开头明确介绍或有上下文支持的概念。长综述需要更多证据。只有零星提及的文章仍能从时间线找到。
- 少数需要人工修正的文章可用 `atlas: [交叉熵, 链式法则]` 指定主题，覆盖自动推断。原有的节点编号仍然有效。`atlas: false` 关闭本篇图谱关联，文章仍然公开。可选的 `atlas_label` 设置卡片短标题。
- 使用 `search: false` 仅从全文索引排除正文。带有提取码、邀请码或访问密码提示的正文也会跳过。请勿在公开仓库存放私密内容。
- 试试搜索[费舍尔信息](https://zuti666.github.io/blog/?q=费舍尔信息)或[旧索引兼容](https://zuti666.github.io/blog/?q=旧索引兼容)。点搜索框下方的相关概念可回到图中。勾选“同时搜索正文”后才下载全文索引。

### 匹配规则与维护

[文章和图谱共用的构建逻辑](_includes/atlas-topics.html)只读取 Jekyll 已发布的文章。词库分为[数学](_data/atlas_math.json)与[持续学习](_data/atlas_cl.json)，支持中英文别名、缩写和大小写、空格、连字符变体。对较长的手写关键词容忍少量拼写偏差。匹配范围是现有概念，未识别的术语不会自动创建节点。[旧文校订](_data/atlas_review.json)保留人工确认的关系，排除旧模板残留或只用于比较的词。专题引用与正文主题分开维护。

[公开索引](https://zuti666.github.io/atlas/posts.json)的 `concepts`、`matches` 和 `evidence` 分别给出统一概念名、匹配词和判断依据。用以下命令在本地查看。第一行只在调整词库后需要执行，修改词库后也需要重新生成图谱的搜索词表。

```sh
python -B -X utf8 _atlas/keywords.py --compile
bundle exec jekyll build
python -B -X utf8 _atlas/keywords.py --site _site --find Fisher
python -B -X utf8 -m unittest discover -s _tests -p test_keywords.py
```

### 修改图谱结构

Edit [chapters](_atlas/chapters.md), [topics and sources](_atlas/catalog.json), [reading paths](_atlas/routes.json), [network](_atlas/network.js), [styles](_atlas/network.css), [topic links](_atlas/timeline.js), [Notes](assets/js/notes.js) or [the template](_atlas/template.html). Run `python -B -X utf8 _atlas/build.py` with Python 3.10+ and Pandoc 3. Set `PANDOC` to the executable if needed. Commit regenerated files in `atlas/index.html`, `atlas/chapters.json`, `_atlas/reader.md`, `_data/atlas_posts.json` and `_data/atlas_topics.json`. To test every published link and catch invalid atlas IDs, point `SITE_BUILD` at a clean Jekyll build before running the tests below.

The homepage uses [profile](_data/profile.yml), [publications](_data/research.yml) and [projects](_data/projects.yml). To update the CV, replace the [PDF](assets/files/resume_wangliying_reviewed.pdf) at the same path. All CV links open it directly. [Journal entries](_data/journal.yml) reference an original article, the current argument and its limits.

## Build locally

The site uses Jekyll and GitHub Pages. With Ruby, Bundler and Node.js installed, run

```sh
bundle install
node --test _tests/test_calculations.cjs _tests/test_atlas.cjs
bundle exec jekyll serve
```

Open the [homepage](http://127.0.0.1:4000/), [Atlas](http://127.0.0.1:4000/atlas/) or [Notes](http://127.0.0.1:4000/blog/). The [notebook reader](_includes/notebook-reader.html) and [interactive calculations](lab/calculations.js) are part of Notes.
