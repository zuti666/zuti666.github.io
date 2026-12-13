"""Rebuild /atlas/ and its Markdown reader with Python 3.10+ and Pandoc 3."""
import json
import os
import re
import subprocess
from graphlib import TopologicalSorter
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent
ROUTE_NAMES = {"math": "数学路线", "research": "研究路线"}
DEMOS = {
    "curvature": "损失曲率", "lora": "因子缩放", "forgetting": "类别竞争",
    "memory": "提示的可靠性", "cost": "记忆的成本",
}


def check_ids(ids, valid, where, *, allow_empty=False):
    if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
        raise ValueError(f"{where} must be a list of IDs")
    if not ids and not allow_empty:
        raise ValueError(f"Missing IDs in {where}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate IDs in {where}")
    unknown = set(ids).difference(valid)
    if unknown:
        raise ValueError(f"Unknown IDs in {where}: {sorted(unknown)}")


def validate_routes(routes, chapters, nodes):
    if routes.keys() != ROUTE_NAMES.keys():
        raise ValueError("routes.json needs math and research routes")
    for route, steps in routes.items():
        seen = set()
        for i, step in enumerate(steps, 1):
            where = f"{route} step {i}"
            if step.keys() != {"title", "why", "nodes", "chapters", "demo"}:
                raise ValueError(f"Invalid fields in {where}")
            if not all(step[k].strip() for k in ("title", "why")):
                raise ValueError(f"Missing title or explanation in {where}")
            if step["demo"] != "" and step["demo"] not in DEMOS:
                raise ValueError(f"Unknown demo in {where}")
            check_ids(step["nodes"], nodes, where + " nodes")
            check_ids(step["chapters"], chapters, where + " chapters")
            linked = set()
            for chapter_id in step["chapters"]:
                matches = set(chapters[chapter_id]["nodes"]).intersection(step["nodes"])
                if not matches:
                    raise ValueError(f"Unrelated chapter {chapter_id} in {where}")
                linked.update(matches)
            for key in step["nodes"]:
                if key not in linked:
                    raise ValueError(f"No linked chapter for {key} in {where}")
                if route == "math":
                    missing = set(nodes[key]["pre"]) - seen
                    if missing:
                        raise ValueError(f"{key} precedes its prerequisites {sorted(missing)}")
                seen.add(key)
        prefix = "M" if route == "math" else "C"
        missing = {key for key in nodes if key.startswith(prefix)} - seen
        if missing:
            raise ValueError(f"Missing topics in {route}: {sorted(missing)}")


def load_data(root):
    """Validate all source references before invoking Pandoc or writing files."""
    data = json.loads((root / "catalog.json").read_text(encoding="utf-8"))
    data["routes"] = json.loads((root / "routes.json").read_text(encoding="utf-8"))
    nodes = {n["id"]: n for n in data["nodes"]}
    sources = data["sources"]
    if len(nodes) != len(data["nodes"]):
        raise ValueError("Duplicate node IDs")
    for key, node in nodes.items():
        check_ids(node["pre"], nodes, key + " prerequisites", allow_empty=True)
        check_ids(node["src"], sources, key + " sources")
    # Cross-comparisons do not impose a reading order.
    TopologicalSorter({k: n["pre"] for k, n in nodes.items()}).prepare()
    used = {sid for n in nodes.values() for sid in n["src"]}
    if used != sources.keys():
        raise ValueError(f"Unlinked sources: {sorted(sources.keys() - used)}")
    pairs = set()
    for a, b, explanation in data["cross"]:
        check_ids([a, b], nodes, "cross-comparison")
        pair = frozenset((a, b))
        if pair in pairs or not explanation.strip():
            raise ValueError(f"Invalid comparison: {a}, {b}")
        pairs.add(pair)
    for source in sources.values():
        repo = source["repo"]
        commit = data["commits"][repo]
        source["url"] = f"https://github.com/zuti666/{repo}/blob/{commit}/" + quote(source["path"])

    chapters, bodies = {}, {}
    text = (root / "chapters.md").read_text(encoding="utf-8")
    for chunk in re.split(r"^## ", text, flags=re.M)[1:]:
        heading, meta, body = chunk.strip().split("\n", 2)
        cid, title = heading.split("　", 1)
        ns, ss, series = (x.strip() for x in meta.split("|"))
        if not re.fullmatch(r"[0-9]{2}", cid) or cid in chapters:
            raise ValueError(f"Invalid or duplicate chapter ID: {cid}")
        if not title.strip() or not series or not body.strip():
            raise ValueError(f"Incomplete chapter {cid}")
        check_ids(ns.split(), nodes, f"chapter {cid} nodes")
        check_ids(ss.split(), sources, f"chapter {cid} sources")
        chapters[cid] = dict(id=cid, title=title, series=series, nodes=ns.split(), src=ss.split())
        bodies[cid] = body.strip()
    data["chapters"] = chapters
    validate_routes(data["routes"], chapters, nodes)
    return data, bodies


def md(body):
    pandoc = os.environ.get("PANDOC") or "pandoc"
    proc = subprocess.run(
        [pandoc, "-f", "markdown+tex_math_dollars", "-t", "html5", "--mathml", "--wrap=none"],
        input=body, capture_output=True, check=True, encoding="utf-8",
    )
    if proc.stderr.strip():
        raise ValueError(proc.stderr)
    return proc.stdout


def reader(data, bodies):
    nodes = {n["id"]: n for n in data["nodes"]}
    sources, chapters = data["sources"], data["chapters"]
    book = [
        "# 持续学习与数学",
        "Liying Wang · 2026 年 12 月 · 研究笔记",
        "五篇曲率笔记与两篇 Fisher 笔记构成推导主线。M 表示数学主题，C 表示研究问题。"
        "可以沿数学路线逐步推导，也可以从研究路线中的一个问题进入相应章节。",
        "[交互知识图谱](https://zuti666.github.io/atlas/) · "
        "[英文笔记与交互算例](https://zuti666.github.io/lab/)",
    ]
    for key, title in ROUTE_NAMES.items():
        book.append("## " + title)
        for i, step in enumerate(data["routes"][key], 1):
            book.extend([f"### {i}　{step['title']}", step["why"]])
            refs = "、".join(step["nodes"]) + " · 第 " + "、".join(step["chapters"]) + " 篇"
            demo = step["demo"]
            if demo:
                refs += f" · [交互算例 · {DEMOS[demo]}](https://zuti666.github.io/lab/#demo-{demo})"
            book.append(refs)
    book.extend([
        "## 研究问题的横向对照",
        "这些问题可以互相参照，左右两列没有先修次序。",
        "|问题一|问题二|共同点与区别|\n|---|---|---|\n" + "\n".join(
            f"|{a} {nodes[a]['name']}|{b} {nodes[b]['name']}|{explanation}|"
            for a, b, explanation in data["cross"]
        ),
    ])
    for cid, chapter in chapters.items():
        refs = " · ".join(f"[{sources[s]['t']}]({sources[s]['url']})" for s in chapter["src"])
        book.extend([
            f"## {cid}　{chapter['title']}",
            chapter["series"] + " · " + " ".join(chapter["nodes"]),
            bodies[cid],
            "**延伸阅读**　" + refs,
        ])
    index = ["|编号|主题|直接依赖|相关章节|", "|---|---|---|---|"]
    for key, node in sorted(nodes.items()):
        pre = "、".join(node["pre"]) or "起点"
        related = "、".join(c for c, v in chapters.items() if key in v["nodes"])
        index.append(f"|{key}|{node['name']}|{pre}|{related}|")
    book.extend([
        "## 双层主题索引",
        "直接依赖列出理解当前主题所需的前置概念。独立数学支线也保留在索引中。",
        "\n".join(index),
        "## 原始资料与署名",
        "按来源路径计数，版本、课程提纲、代码和参考资料单列，不等同于原创文章数。"
        "Data-Science-Notes 的资料按 [fengdu78, Data-Science-Notes, 2019]"
        "(https://github.com/fengdu78/Data-Science-Notes) 著录，含课程译稿及配套练习。相关材料归原作者所有。",
        "[FS-EWC 预印本](https://arxiv.org/abs/2610.37145) · "
        "[QDC 论文](https://proceedings.mlr.press/v330/goswami26a.html)",
    ])
    for repo in data["commits"]:
        group = [(k, v) for k, v in sources.items() if v["repo"] == repo]
        book.append(f"### {repo} · {len(group)}")
        book.append("\n".join(f"- {k} [{v['t']}]({v['url']})　{v['note']}" for k, v in group))
    return "\n\n".join(book) + "\n"


def main(root=ROOT):
    from connections import connect

    data, bodies = load_data(root)
    fragments = {cid: md(body) for cid, body in bodies.items()}
    rendered = "\n".join(f'<article id="text-{cid}">{markup}</article>' for cid, markup in fragments.items())
    template = (root / "template.html").read_text(encoding="utf-8")
    connect(data, root)
    # First public release of these derivations. Never use a rebuild timestamp.
    published = json.loads((root / "published.json").read_text(encoding="utf-8"))
    collection = []
    for cid, chapter in data["chapters"].items():
        chapter['date'] = published[cid]
        refs = [dict(id=key, title=data["sources"][key]["t"],
                     url=data["sources"][key].get("post") or data["sources"][key]["url"])
                for key in chapter["src"]]
        routes = [dict(hash=key if i == 1 else f'{key}-{i}', name=ROUTE_NAMES[key], title=step['title'])
                  for key, steps in data['routes'].items() for i, step in enumerate(steps, 1)
                  if cid in step['chapters']]
        collection.append(dict(**chapter, refs=refs, routes=routes, html=fragments[cid]))
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    page = template.replace("@@DATA@@", payload).replace("@@ARTICLES@@", rendered)
    search = (root.parent / 'assets/js/note-search.js').read_text(encoding='utf-8')
    page = page.replace("@@search.js@@", search.rstrip())
    for name in ("network.js", "timeline.js", "network.css"):
        page = page.replace("@@" + name + "@@", (root / name).read_text(encoding="utf-8").rstrip())
    if "@@" in page:
        raise ValueError("Unresolved template placeholder")
    out = root.parent / "atlas"
    out.mkdir(exist_ok=True)
    (root / "reader.md").write_text(reader(data, bodies), encoding="utf-8")
    (out / "chapters.json").write_text(json.dumps(collection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "index.html").write_text(page, encoding="utf-8")
    print(len(data["nodes"]), "nodes,", len(data["sources"]), "sources,",
          len(data["chapters"]), "chapters,", len(page.encode("utf-8")), "bytes")


if __name__ == "__main__":
    main()

