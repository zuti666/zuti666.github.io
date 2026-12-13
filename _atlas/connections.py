"""Build the reverse index for Jekyll. Only reviewed permalinks get live links."""
import json
from urllib.parse import unquote


def connect(data, root):
    posts = json.loads((root / 'permalinks.json').read_text(encoding='utf-8'))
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
    assert len(posts) == len(index)
    (root.parent / '_data' / 'atlas_posts.json').write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
