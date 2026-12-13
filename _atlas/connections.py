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

    vocab = {**mapping("atlas_math.json"), **mapping("atlas_cl.json")}
    assert set(vocab) == set(labels)
    data['lexicon'] = {code: [term['keyword'], *term['aliases'], *term['hints']]
                       for code, term in vocab.items()}
    review = mapping("atlas_review.json")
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
        info = review[path]
        data['offline'][key] = {
            'topics': info['keep'],
            'label': info.get('label', ''),
            'paper': 'Paper Reading' in path,
        }
    assert len(posts) == len(index)
    (root.parent / '_data' / 'atlas_posts.json').write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
