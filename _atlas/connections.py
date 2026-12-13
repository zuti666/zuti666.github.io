"""Build the reverse index for Jekyll. Only reviewed permalinks get live links."""
import json
from urllib.parse import unquote


def connect(data, root):
    posts = json.loads((root / 'permalinks.json').read_text(encoding='utf-8'))
    # Shared topic vocabulary used by the Jekyll front-matter resolver.
    labels = {n["id"]: n["name"] for n in data["nodes"]}
    (root.parent / "_data" / "atlas_topics.json").write_text(
        json.dumps(labels, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Keep the standalone copy of the original 55 links usable offline.
    # Online, Jekyll is authoritative, including new front matter overrides.
    def mapping(name):
        return json.loads((root.parent / "_data" / name).read_text(encoding="utf-8"))

    papers, extra = mapping("atlas_papers.json"), mapping("atlas_legacy.json")
    data['offline'] = {}
    index = {}
    for key, url in posts.items():
        src = data['sources'][key]
        assert src['repo'] == 'zuti666.github.io' and url.startswith('/20')
        src['post'] = url
        index[src['path']] = {
            'id': key,
            'url': unquote(url),
            'chapters': [i for i, c in data['chapters'].items() if key in c['src']],
            'topics': [{'id': n['id'], 'title': n['name']}
                       for n in data['nodes'] if key in n['src']],
        }
        path = src['path']
        info = papers.get(path, extra.get(path, {}))
        codes = [] if path in papers else [t['id'] for t in index[path]['topics']]
        data['offline'][key] = {
            'topics': list(dict.fromkeys(codes + info.get('nodes', []))),
            'label': info.get('label', ''),
            'paper': 'Paper Reading' in path,
        }
    assert len(posts) == len(index)
    (root.parent / '_data' / 'atlas_posts.json').write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
