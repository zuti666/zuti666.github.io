"""Exercise the actual Liquid resolver in a disposable, synthetic Jekyll site.

Run python -B -m unittest discover -s _tests -p test_keywords.py at the site root.
On Windows, JEKYLL_LAUNCHER may point to a local Ruby launcher.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
PROSE = "在新任务上比较 Fisher 信息矩阵与 Hessian 的关系。使用 EWC 时以参数重要性确定正则强度。"
CASES = {
    "keywords": ({"keywords": "Ｆｉｓｈｅｒ，查询漂移补偿"}, ""),
    "list": ({"keywords": ["低秩适配", "交叉熵"]}, ""),
    "title": ({"title": "模型的 Hessian 与 Fisher"}, ""),
    "body": ({}, PROSE),
    "pair": ({}, "Fisher 信息矩阵与 EWC 的关系。"),
    "repeated": ({}, "本节先定义交叉熵。然后用交叉熵计算差异。"),
    "lead": ({}, "本文推导费舍尔信息矩阵。"),
    "both": ({"keywords": "如何用低秩适配降低灾难性遗忘"}, ""),
    "opt-in": ({"tags": ["持续学习", "梯度下降"]}, ""),
    "override": ({"atlas": ["交叉熵", "链式法则"]}, PROSE),
    "weak": ({}, "相关阅读中提到 Fisher 一次。"),
    "unrelated": ({"title": "Fisherface, sample and newcastle"},
                  "Fisherface Fisherface sample sample newcastle newcastle"),
    "code": ({}, "示例代码如下。\n\n~~~text\n" + PROSE + "\n~~~\n"),
    "link": ({}, "[网址](https://example.org/Fisher/Hessian/EWC/EWC)"),
    "spelling": ({"keywords": "Fihser"}, ""),
    "typo-in-prose": ({}, "Fihser 和 Fihser 是两处拼写练习。"),
    "old-tags": ({"tags": ["M04", "c06"]}, ""),
    "manual": ({"atlas": ["m05", "C99"]}, PROSE),
    "disabled": ({"atlas": False, "title": "Fisher", "tags": ["C05"]}, PROSE),
    "hidden": ({"published": False, "keywords": "Fisher"}, "unpublished-marker"),
    "no-search": ({"search": False}, "excluded-marker"),
    "protected": ({}, "提取码 protected-marker"),
}


def build(source, destination):
    for folder in ("_layouts", "_data", "_includes", "_posts", "atlas"):
        (source / folder).mkdir(parents=True)
    for pattern in ("_data/atlas*.json", "_includes/atlas-*.html", "atlas/posts.json", "atlas/text.json"):
        for path in ROOT.glob(pattern):
            shutil.copyfile(path, source / path.relative_to(ROOT))
    (source / "_config.yml").write_text(
        "title: Fixture\nurl: http://localhost\nbaseurl: ''\nmarkdown: kramdown\n"
        "repository: zuti666/zuti666.github.io\n", encoding="utf-8")
    (source / "_layouts/post.html").write_text(
        "---\n---\n{% include atlas-topics.html note=page %}ATLAS_BEGIN{{ atlas_ids | jsonify }}ATLAS_END\n",
        encoding="utf-8")
    for slug, (fields, body) in CASES.items():
        meta = {"layout": "post", "title": "随笔", "permalink": f"/{slug}/", **fields}
        header = "\n".join(f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in meta.items())
        (source / "_posts" / f"2020-01-01-{slug}.md").write_text(
            f"---\n{header}\n---\n\n{body}\n", encoding="utf-8")

    launcher = os.environ.get("JEKYLL_LAUNCHER")
    command = [shutil.which("bundle") or "bundle", "exec"]
    command.extend(["ruby", str(Path(launcher).resolve())] if launcher else ["jekyll"])
    command.extend(["build", "--destination", str(destination)])
    env = {**os.environ, "BUNDLE_GEMFILE": str(ROOT / "Gemfile"),
           "JEKYLL_NO_BUNDLER_REQUIRE": "true", "PAGES_REPO_NWO": "zuti666/zuti666.github.io"}
    result = subprocess.run(command, cwd=source, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    if result.returncode:
        raise AssertionError(result.stdout.decode("utf-8", errors="replace"))


class KeywordIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.out = Path(tmp.name) / "output"
        build(Path(tmp.name) / "input", cls.out)
        cls.rows = json.loads((cls.out / "atlas/posts.json").read_text(encoding="utf-8-sig"))
        cls.text = json.loads((cls.out / "atlas/text.json").read_text(encoding="utf-8-sig"))
        cls.index = {row["url"].strip("/"): row for row in cls.rows}

    def test_article_and_both_indexes_agree(self):
        self.assertEqual(set(self.index), set(CASES) - {"hidden"})
        self.assertEqual(len(self.rows), len(self.index))
        self.assertEqual(set(self.text), {row["url"] for row in self.rows})
        for slug, row in self.index.items():
            with self.subTest(slug=slug):
                article = (self.out / slug / "index.html").read_text(encoding="utf-8-sig")
                self.assertIn("ATLAS_BEGIN", article, article[:120])
                annotation = article.split("ATLAS_BEGIN")[1].split("ATLAS_END")[0]
                self.assertEqual(json.loads(annotation), row["topics"])
                self.assertEqual(len(row["matches"]), len(row["topics"]))
                self.assertEqual(len(row["topics"]), len(set(row["topics"])))
                self.assertEqual(len(row["topics"]), len(row["concepts"]))
                self.assertEqual(len(row["topics"]), len(row["evidence"]))

    def test_positive_matches_and_reasons(self):
        expected = {
            "keywords": {"M07": "keyword", "C06": "keyword"},
            "list": {"M08": "keyword", "C03": "keyword", "M05": "keyword"},
            "title": {"M07": "title"},
            "body": {"M07": "body", "C05": "context"},
            "pair": {"M07": "context", "C05": "context"},
            "repeated": {"M05": "body"},
            "lead": {"M07": "lead"},
            "both": {"M08": "keyword", "C03": "keyword", "C01": "keyword"},
            "opt-in": {"C01": "keyword", "M09": "keyword"},
            "override": {"M05": "keyword", "M04": "keyword"},
            "spelling": {"M07": "spelling"},
            "old-tags": {"M04": "explicit", "C06": "explicit"},
            "manual": {"M05": "explicit"},
        }
        for slug, matches in expected.items():
            with self.subTest(slug=slug):
                row = self.index[slug]
                self.assertEqual(dict(zip(row["topics"], row["evidence"])), matches)
        self.assertEqual(self.index["manual"]["invalid"], ["C99"])

    def test_exclusions(self):
        for slug in ("weak", "unrelated", "code", "link", "typo-in-prose", "disabled"):
            with self.subTest(slug=slug):
                self.assertEqual(self.index[slug]["topics"], [])
        self.assertFalse((self.out / "hidden").exists())
        self.assertNotIn("/hidden/", self.text)
        self.assertEqual(self.text["/no-search/"], "")
        self.assertEqual(self.text["/protected/"], "")
        self.assertIn("Fisher", self.text["/body/"])


if __name__ == "__main__":
    unittest.main()
