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

照常在 `_posts/` 写 Markdown，保留原来的布局、标题和分类即可。发布后，GitHub Pages 在构建时从标题、标签、关键词和正文生成主题，更新[笔记时间线](https://zuti666.github.io/atlas/#timeline)、节点卡片和博文回链。无需记编号、维护索引、运行脚本或授权模型。

想突出某些内容时，可以在原有 YAML 中加上这一行，已有 `keywords` 就直接补充。

```yaml
keywords: [费舍尔信息矩阵, 弹性权重巩固, Taylor 展开]
```

- 也支持字符串、自然语言短语和普通 `tags`。用 `tags: [paper, LoRA, 灾难性遗忘]` 可以同时标记[论文阅读](https://zuti666.github.io/atlas/?type=paper#timeline)。
- 关键词和标题中的明确术语直接关联。正文优先采用多处出现、别名共现、开头明确介绍或有上下文支持的概念。长综述需要更多证据。只有零星提及的文章仍能从时间线找到。
- 少数需要人工修正的文章可用 `atlas: [交叉熵, 链式法则]` 指定主题，覆盖自动推断。原有的节点编号仍然有效。`atlas: false` 关闭本篇图谱关联，文章仍然公开。可选的 `atlas_label` 设置卡片短标题。
- 使用 `search: false` 仅从全文索引排除正文。带有提取码、邀请码或访问密码提示的正文也会跳过。请勿在公开仓库存放私密内容。
- 试试搜索[费舍尔信息](https://zuti666.github.io/atlas/?q=费舍尔信息#timeline)或[旧索引兼容](https://zuti666.github.io/atlas/?q=旧索引兼容#timeline)。点搜索框下方的相关概念可回到图中。勾选“同时搜索正文”后才下载全文索引。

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
