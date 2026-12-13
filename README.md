# Liying Wang · Continual learning

**What should a model keep as it learns?** I study how a model can retain earlier skills and how a new retrieval model can use the document index its predecessor built.

[Homepage](https://zuti666.github.io/) · [Research notebook](https://zuti666.github.io/lab/) · [Chinese blog](https://zuti666.github.io/blog/) · [Projects](https://zuti666.github.io/project/) · [CV](https://zuti666.github.io/cv/)

## Continual Learning through Mathematics

| Start here | Follow the evidence |
| --- | --- |
| [Learn Mathematics](https://zuti666.github.io/atlas/#math) | Follow the prerequisites from probability through derivatives, curvature and Fisher information. |
| [Explore Continual Learning](https://zuti666.github.io/atlas/#research) | Start with acquisition and forgetting, then look for the mechanism behind a changed prediction. |
| [Knowledge Graph](https://zuti666.github.io/atlas/#M01) | Open a topic, its neighbours, the original source and the revised derivation. |
| [Research Journal](https://zuti666.github.io/journal/) | Compare the first version with a correction or a counterexample and check it by hand. |

## Selected research

| Question | Work | Resources |
| --- | --- | --- |
| Can a model keep earlier skills without replaying old training data? | **FS-EWC** uses Fisher information to shape the solution that later updates will protect. | [Preprint, 2026](https://arxiv.org/abs/2610.37145) |
| Can an updated query encoder still search a document index built by its predecessor? | **Query Drift Compensation** addresses compatibility between updated queries and stored document embeddings. | [CoLLAs 2025, PMLR 330](https://proceedings.mlr.press/v330/goswami26a.html) · [Code](https://github.com/dipamgoswami/QDC) |

## Try a worked example

An old image scores 2.0 for the correct class and 1.6 for its nearest rival. Add a class that scores 2.1 and the answer changes, even with identical features. [Move the new score](https://zuti666.github.io/lab/#demo-forgetting) to see where the prediction flips.

- **Optimization** · [LoRA geometry](https://zuti666.github.io/lab/#lora) · [Gradient and curvature](https://zuti666.github.io/lab/#curvature)
- **Continual learning** · [Where does forgetting happen?](https://zuti666.github.io/lab/#forgetting) · [Further reading](https://zuti666.github.io/lab/#reading)
- **Agent memory, in three thought experiments** · [Relevant hints](https://zuti666.github.io/lab/#memory) · [Weight updates](https://zuti666.github.io/lab/#weights) · [Reuse costs](https://zuti666.github.io/lab/#cost)

## Projects and writing

- [Ziyu · 字遇](https://zuti666.github.io/project/chinese-character-match/) combines Chinese character matching, pinyin and stories. [Try it in a browser](https://zuti666.github.io/ChineseCharacterMatch-web/?lang=en).
- [Terrain Impact Lab](https://zuti666.github.io/project/#terrain-impact-lab) visualizes deformation and recovery under simulated impacts.
- [中文博客](https://zuti666.github.io/blog/)收录数学推导、持续学习和图像检索笔记。

## [持续学习与数学](https://zuti666.github.io/atlas/)

从[曲率](https://zuti666.github.io/atlas/#read-03)、[Fisher](https://zuti666.github.io/atlas/#read-07) 和 [LoRA](https://zuti666.github.io/atlas/#read-09) 进入[数学与持续学习的关系图](https://zuti666.github.io/atlas/#matrix)。[完整笔记](_atlas/reader.md)附带六个公开仓库的来源索引。

### 写新博文

照常在 `_posts/` 写 Markdown。在原有的 YAML 头部添加一行即可。下面这篇假设讨论 Taylor 展开、Fisher 和 EWC。

```yaml
atlas: [M06, M07, C05]
```

- 查[编号表](_data/atlas_topics.json)或图中的节点卡片。M 代表数学知识，C 代表持续学习问题。只选正文实际讨论的概念，有一项也可以。
- 习惯用 `tags` 时，也可以把编号并入原来的列表，例如 `tags: [paper, M07, C05]`。保留原标签，避免重复声明 `tags`。加 `paper` 或 `论文阅读` 可进入[论文筛选](https://zuti666.github.io/atlas/?type=paper#timeline)。
- 文章标题太长时，可选填 `atlas_label: Fisher 与历史保护` 作为卡片里的短标题。时间线保留文章原题和日期。
- GitHub Pages 构建后，检查[节点卡片](https://zuti666.github.io/atlas/#M07)、文章开头的回链和[时间线](https://zuti666.github.io/atlas/#timeline)。未标注的文章也会进入时间线。正文检索由读者主动开启。

Jekyll 从已发布的 `site.posts` 更新索引，新博文无需修改图谱代码或运行 Python。修订旧文时，显式 `atlas` 替代历史推断，普通标签中的有效编号仍会合入。旧文映射见[论文与研究笔记](_data/atlas_papers.json)和[数学与其他旧文](_data/atlas_legacy.json)。历史 55 篇的[固定链接](_atlas/permalinks.json)用于专题引文和离线索引。

### 修改图谱结构

Edit [chapters](_atlas/chapters.md), [topics and sources](_atlas/catalog.json), [reading paths](_atlas/routes.json), [network](_atlas/network.js), [styles](_atlas/network.css), [timeline](_atlas/timeline.js) or [the template](_atlas/template.html). Run `python -B -X utf8 _atlas/build.py` with Python 3.10+ and Pandoc 3. Set `PANDOC` to the executable if needed. Commit regenerated files in `atlas/index.html`, `_atlas/reader.md`, `_data/atlas_posts.json` and `_data/atlas_topics.json`. To test every published link and catch invalid atlas IDs, point `SITE_BUILD` at a clean Jekyll build before running the tests below.

The homepage and CV share [profile](_data/profile.yml), [publications](_data/research.yml) and [projects](_data/projects.yml). The PDF is a separately reviewed snapshot. [Journal entries](_data/journal.yml) reference an original article, the current argument and its limits.

## Build locally

The site uses Jekyll and GitHub Pages. With Ruby, Bundler and Node.js installed, run

```sh
bundle install
node --test _tests/test_calculations.cjs _tests/test_atlas.cjs
bundle exec jekyll serve
```

Open [the homepage](http://127.0.0.1:4000/) or [the notebook](http://127.0.0.1:4000/lab/). The [notes](_notebook/) share a [page template](lab/index.html) and the [interactive calculations](lab/calculations.js) run in the browser.
