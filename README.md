# Liying Wang · Continual learning

**What should a model keep as it learns?** I study how a model can retain earlier skills and how a new retrieval model can use the document index its predecessor built.

[Homepage](https://zuti666.github.io/) · [Research notebook](https://zuti666.github.io/lab/) · [Chinese blog](https://zuti666.github.io/blog/) · [Projects](https://zuti666.github.io/project/) · [CV](https://zuti666.github.io/cv/)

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

## Build locally

The site uses Jekyll and GitHub Pages. With Ruby, Bundler and Node.js installed, run

```sh
bundle install
node --test _tests/test_calculations.cjs
bundle exec jekyll serve
```

Open [the homepage](http://127.0.0.1:4000/) or [the notebook](http://127.0.0.1:4000/lab/). The [notes](_notebook/) share a [page template](lab/index.html) and the [interactive calculations](lab/calculations.js) run in the browser.
