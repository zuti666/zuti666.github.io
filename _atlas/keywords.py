"""Compile optional spelling hints and inspect an actual Jekyll index.

Publication runs the shared Liquid resolver directly. This maintenance script
never enumerates _posts, rewrites an article, contacts a model or publishes.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / '_data'


def load(name):
    return json.loads((DATA / ('atlas_' + name + '.json')).read_text(encoding='utf-8'))


def norm(s):
    return re.sub(r'[\s‐‑–—−_-]', '', unicodedata.normalize('NFKC', s).lower())


def vocabulary():
    vocab = {**load('math'), **load('cl')}
    if vocab.keys() != load('topics').keys():
        raise ValueError('The vocabulary must cover every active topic.')
    for code, rule in vocab.items():
        if not rule['keyword'] or not rule['aliases']:
            raise ValueError(code)
        for group in ('aliases', 'context', 'hints'):
            terms = [norm(s) for s in rule[group]]
            if any(len(s) < 2 for s in terms) or len(terms) != len(set(terms)):
                raise ValueError(f'Empty, short or duplicate entry in {code}/{group}')
    return vocab


def spelling(vocab):
    # A missing, extra, transposed or substituted character in a long tag.
    # Do not let a deletion override another concept's correctly spelled word.
    terms = defaultdict(set)
    for code, rule in vocab.items():
        for term in rule['aliases'] + rule['hints']:
            terms[norm(term)].add(code)
    candidates = defaultdict(set)
    for term, codes in terms.items():
        if not 6 <= len(term) <= 23 or not term.isalnum():
            continue
        for key in [term] + [term[:i] + term[i + 1:] for i in range(len(term))]:
            candidates[key].add(tuple(sorted(codes)))
    return {key: list(next(iter(ids))) for key, ids in sorted(candidates.items())
            if len(ids) == 1 and (key not in terms or terms[key] == set(next(iter(ids))))}


def inspect(build, query):
    rows = json.loads((build / 'atlas' / 'posts.json').read_text(encoding='utf-8'))
    vocab = vocabulary()
    reasons, topics = Counter(), Counter()
    seen = set()
    for row in rows:
        codes = row['topics']
        if (row['url'] in seen or row['invalid'] or len(set(codes)) != len(codes)
                or len(codes) != len(row['evidence']) or len(codes) != len(row['matches'])
                or [vocab[k]['keyword'] for k in codes] != row['concepts']):
            raise ValueError(row['url'])
        seen.add(row['url'])
        topics.update(codes)
        reasons.update(row['evidence'])
        if query and norm(query) in norm(' '.join([row['title'], row['label'], *codes, *row['concepts']])):
            print(row['title'], row['url'])
            for word, term, why in zip(row['concepts'], row['matches'], row['evidence']):
                print('  ', word, '←', term, f'({why})')
    print(f'{len(rows)} posts, {sum(bool(r["topics"]) for r in rows)} mapped, '
          f'{sum(topics.values())} links across {len(topics)} topics')
    print(dict(reasons))
    print('No dated posts:', [vocab[k]['keyword'] for k in vocab if k not in topics])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile', action='store_true', help='Refresh spelling hints after vocabulary changes.')
    parser.add_argument('--site', type=Path, help='Audit a published Jekyll build directory, e.g. _site')
    parser.add_argument('--find', help='Show match origins by article title or concept')
    args = parser.parse_args()
    vocab = vocabulary()
    hints = spelling(vocab)
    target = DATA / 'atlas_spelling.json'
    if args.compile:
        target.write_text('{\n' + ',\n'.join('  ' + json.dumps(k, ensure_ascii=False) + ': ' + json.dumps(v)
                                              for k, v in hints.items()) + '\n}\n', encoding='utf-8')
    if load('spelling') != hints:
        raise SystemExit('Spelling hints out of date. Run with --compile.')
    print(f'{len(vocab)} topics, {len(hints)} spelling signatures')
    if args.site:
        inspect(args.site, args.find)
