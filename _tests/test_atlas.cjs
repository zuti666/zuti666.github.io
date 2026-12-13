'use strict';

// node --test _tests/test_atlas.cjs
// Set SITE_BUILD to a Jekyll output directory to check the published URLs too.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const root = path.resolve(__dirname, '..');
const read = file => fs.readFileSync(file, 'utf8').replace(/\r\n/g, '\n');
const source = file => read(path.join(root, file));
const json = file => JSON.parse(source(file));
const catalog = json('_atlas/catalog.json');
const routes = json('_atlas/routes.json');
const posts = json('_atlas/permalinks.json');
const reverse = json('_data/atlas_posts.json');
const html = source('atlas/index.html');
const reader = source('_atlas/reader.md');
const data = JSON.parse(html.match(/^const data=(.+);$/m)[1]);
const articles = [...html.matchAll(/<article id="text-(\d+)">([\s\S]*?)<\/article>/g)];
const chapters = Object.values(data.chapters).sort((a, b) => a.id.localeCompare(b.id));
const links = markup => [...markup.matchAll(/\bhref="([^"]+)"/g)].map(m => m[1]);
const demoIds = ['curvature', 'forgetting', 'lora', 'memory', 'cost'];

// Exercise the actual hash router without a browser. Only the elements used by
// the renderer are needed here. Visual layout and native MathML are out of scope.
function makeAtlas(searchFeed) {
  const stage = { querySelector: () => null };
  const fields = {
    '#stage': stage, '#stats': {}, '#list': {}, '#query': { value: '' }, '#repo': { value: '' },
    '#content': { content: { querySelector(selector) {
      const article = articles.find(m => selector === '#text-' + m[1]);
      return article && { outerHTML: article[0] };
    } } },
  };
  const context = {
    document: { querySelector: key => fields[key] || null, querySelectorAll: () => [] },
    window: { innerWidth: 1200, addEventListener() {}, scrollTo() {} },
    location: { hash: '' },
  };
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  vm.runInNewContext(script, context, { filename: 'atlas/index.html', timeout: 2000 });
  if (searchFeed) {
    context.feed = searchFeed;
    return query => {
      context.query = query;
      return Array.from(vm.runInNewContext('state.q=query;engine.filter(feed,state,null).map(p=>p.source)', context));
    };
  }
  return (key, query = '') => {
    context.location.hash = '#' + key;
    fields['#query'].value = query;
    context.render();
    return key === 'archive' ? fields['#list'].innerHTML : stage.innerHTML;
  };
}

test('standalone page matches its template, catalog, routes and pinned sources', () => {
  const skeleton = html.replace(/^const data=.+;$/m, 'const data=@@DATA@@;')
    .replace(/<template id="content">[\s\S]*?<\/template>/, '<template id="content">@@ARTICLES@@</template>');
  let template = source('_atlas/template.html').replace('@@search.js@@', () => source('assets/js/note-search.js').trimEnd());
  for (const file of ['network.css', 'network.js', 'timeline.js']) {
    template = template.replace('@@' + file + '@@', () => source('_atlas/' + file).trimEnd());
  }
  if (skeleton !== template) {
    const lines = template.split('\n');
    const first = skeleton.split('\n').findIndex((line, i) => line !== lines[i]);
    assert.fail('Rebuild atlas/index.html. Template differs at line ' + (first < 0 ? lines.length : first + 1));
  }
  for (const key of ['nodes', 'cross', 'commits']) assert.deepEqual(data[key], catalog[key], key);
  assert.deepEqual(data.routes, routes);
  assert.equal(Object.keys(catalog.sources).length, 148);
  assert.deepEqual(Object.keys(data.sources).sort(), Object.keys(catalog.sources).sort());
  const urls = new Set();
  for (const [id, src] of Object.entries(data.sources)) {
    const { url, post, ...metadata } = src;
    assert.deepEqual(metadata, catalog.sources[id], id);
    assert.equal(post, posts[id], id);
    const sha = catalog.commits[src.repo];
    assert.match(sha, /^[a-f0-9]{40}$/);
    assert.equal(decodeURIComponent(url), 'https://github.com/zuti666/' + src.repo + '/blob/' + sha + '/' + src.path, id);
    assert.ok(reader.includes('](' + url + ')'), id + ' is missing from reader.md');
    urls.add(decodeURIComponent(url));
  }
  assert.equal(urls.size, 148);
});

test('all 13 article bodies, formulas and source lists match the Markdown chapters', () => {
  const chunks = source('_atlas/chapters.md').split(/^## /m).slice(1);
  assert.equal(chunks.length, 13);
  assert.equal(articles.length, 13);
  assert.equal(chapters.length, 13);
  const render = makeAtlas();
  chunks.forEach((chunk, index) => {
    const [heading, metadata, ...lines] = chunk.trim().split('\n');
    const [id, title] = heading.split('　');
    const [ns, ss, series] = metadata.split('|').map(s => s.trim());
    const nodes = ns.split(/\s+/), src = ss.split(/\s+/);
    assert.equal(id, String(index + 1).padStart(2, '0'));
    assert.deepEqual(chapters[index], { id, title, series, nodes, src, date: json('_atlas/published.json')[id] }, id);
    const copy = json('atlas/chapters.json')[index];
    assert.deepEqual(copy.nodes, nodes);
    assert.equal(copy.html, articles[index][2]);
    const [article, actualId, markup] = articles[index];
    assert.equal(actualId, id);
    const body = lines.join('\n').trim();
    assert.ok(reader.includes(body), 'Stale Markdown reader chapter ' + id);
    // Pandoc retains the original TeX in each MathML annotation.
    const text = markup.replace(/<math\b[^>]*>[\s\S]*?<annotation encoding="application\/x-tex">([\s\S]*?)<\/annotation>[\s\S]*?<\/math>/g, '$1')
      .replace(/<[^>]+>/g, '').replace(/&#(\d+);/g, (_, code) => String.fromCodePoint(Number(code)))
      .replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&amp;/g, '&');
    assert.equal(text.replace(/\s/g, ''), body.replace(/^### |^- |\*\*|\$|\s/gm, ''), 'Stale HTML chapter ' + id);
    const view = render('read-' + id);
    assert.ok(view.includes(article), 'Wrong chapter at #read-' + id);
    const hrefs = links(view);
    for (const key of nodes) assert.ok(hrefs.includes('#' + key), id + ' → ' + key);
    for (const key of src) assert.ok(hrefs.includes(data.sources[key].url), id + ' → ' + key);
  });
});

test('both reading paths cover the graph, respect math prerequisites and reach all five demos', () => {
  const render = makeAtlas();
  const nodes = new Map(data.nodes.map(n => [n.id, n]));
  assert.equal(nodes.size, 32);
  assert.deepEqual(new Set(data.nodes.flatMap(n => n.src)), new Set(Object.keys(data.sources)));
  const demos = new Set(), covered = new Set();
  for (const [route, prefix] of [['math', 'M'], ['research', 'C']]) {
    const seen = new Set();
    const expected = [...nodes.keys()].filter(k => k.startsWith(prefix));
    assert.equal(expected.length, route === 'math' ? 24 : 8);
    for (const [i, step] of routes[route].entries()) {
      const key = i ? route + '-' + (i + 1) : route;
      const view = render(key);
      assert.ok(view.includes('<h2>' + step.title + '</h2>'), key);
      const hrefs = links(view);
      for (const id of step.nodes) {
        assert.ok(nodes.has(id) && hrefs.includes('#' + id), key + ' → ' + id);
        assert.ok(step.chapters.some(c => data.chapters[c].nodes.includes(id)), key + ' omits ' + id);
        if (route === 'math') {
          for (const pre of nodes.get(id).pre) assert.ok(seen.has(pre), pre + ' must precede ' + id);
        }
        seen.add(id);
      }
      for (const id of step.chapters) {
        assert.ok(hrefs.includes('#read-' + id), key + ' → ' + id);
        assert.ok(data.chapters[id].nodes.some(k => step.nodes.includes(k)), 'Unrelated chapter ' + id);
        covered.add(id);
      }
      if (step.demo) {
        assert.ok(hrefs.includes('/blog/#demo-' + step.demo), key);
        demos.add(step.demo);
      }
    }
    for (const key of expected) assert.ok(seen.has(key), route + ' misses ' + key);
  }
  assert.deepEqual(covered, new Set(Object.keys(data.chapters)));
  assert.deepEqual(demos, new Set(demoIds));
});

test('55 reviewed permalinks agree with the source archive and the reverse Jekyll index', () => {
  const render = makeAtlas();
  const archive = links(render('archive'));
  assert.equal(Object.keys(posts).length, 55);
  assert.equal(new Set(Object.values(posts).map(decodeURIComponent)).size, 55);
  assert.equal(Object.keys(reverse).length, 55);
  for (const [id, permalink] of Object.entries(posts)) {
    const src = data.sources[id];
    assert.equal(src.repo, 'zuti666.github.io');
    assert.match(permalink, /^\/20\d\d\/\d\d\/\d\d\/[^/]+\/$/);
    assert.ok(fs.existsSync(path.join(root, src.path)), src.path);
    assert.ok(archive.includes(permalink) && archive.includes(src.url), id);
    const topics = data.nodes.filter(n => n.src.includes(id)).map(n => ({ id: n.id, title: n.name }));
    const related = chapters.filter(c => c.src.includes(id)).map(c => c.id);
    assert.ok(topics.length, id);
    assert.deepEqual(reverse[src.path], { id, url: decodeURIComponent(permalink), chapters: related, topics }, id);
  }
});

test('topic links, legacy views, O11 and the two spectral examples remain navigable', () => {
  const render = makeAtlas();
  const neighbours = new Map();
  for (const n of data.nodes) {
    const view = render(n.id);
    assert.ok(view.includes('<h2>' + n.name + '</h2>'), n.id);
    const hrefs = links(view);
    assert.equal((view.match(/data-node="/g) || []).length, 32);
    assert.equal((view.match(/class="edge /g) || []).length, 82);
    const start = view.indexOf('<summary>关系与自检</summary>');
    assert.ok(start > 0);
    neighbours.set(n.id, links(view.slice(start)));
    for (const id of n.src) {
      if (!data.sources[id].post) assert.ok(hrefs.includes(data.sources[id].url), n.id + ' → ' + id);
    }
    for (const [id, info] of Object.entries(data.offline)) {
      assert.equal(hrefs.includes(posts[id]), info.topics.includes(n.id), n.id + ' → ' + id);
    }
    for (const c of chapters.filter(c => c.nodes.includes(n.id))) assert.ok(hrefs.includes('#read-' + c.id), n.id);
  }
  for (const [a, b] of data.cross) {
    assert.ok(neighbours.get(a).includes('#' + b) && neighbours.get(b).includes('#' + a), a + ' ↔ ' + b);
  }
  for (const key of ['math', 'research', 'notes', 'matrix', 'archive', 'questions']) {
    assert.ok(links(html).includes('#' + key), key);
  }
  assert.ok(render('matrix').includes('<table>'));
  for (const c of chapters) assert.ok(links(render('notes')).includes('#read-' + c.id));
  for (const n of data.nodes.filter(n => n.id.startsWith('C'))) assert.ok(links(render('questions')).includes('#' + n.id));
  const o11 = links(render('archive', 'O11'));
  assert.ok(o11.includes(data.sources.O11.url));
  for (const [id, partner] of [['03', '08'], ['08', '03']]) {
    assert.ok(data.chapters[id].src.includes('O11') && o11.includes('#read-' + id));
    // The full chapter menu also lists both IDs. Check the focused link separately.
    const extras = render('read-' + id).match(/<div class="links extras">([\s\S]*?)<\/div>/)[1];
    assert.ok(links(extras).includes('#read-' + partner), id + ' → ' + partner);
  }
  for (const demo of ['memory', 'cost']) assert.ok(links(render('read-12')).includes('/blog/#demo-' + demo));
});

test('Jekyll output links each original post back to its topics and chapters', { skip: !process.env.SITE_BUILD }, () => {
  const page = url => read(path.join(process.env.SITE_BUILD, decodeURIComponent(url), 'index.html'));
  assert.ok(page('/atlas/') === html, 'The built atlas differs from atlas/index.html');
  const home = links(page('/'));
  const entry = page('/').match(/<section class="atlas-intro [\s\S]*?<\/section>/)[0];
  assert.ok(entry.includes('<svg') && entry.includes('class="atlas-entry"'));
  assert.deepEqual(links(entry), ['/atlas/']);
  for (const href of ['/atlas/', '/blog/']) {
    assert.ok(home.includes(href), 'Homepage misses ' + href);
  }
  assert.ok(!home.includes('/journal/') && !home.includes('/lab/'));
  const lab = page('/blog/');
  assert.ok(lab.includes('id="note-library"') && lab.includes('id="notebook-reader"'));
  const library = JSON.parse(read(path.join(process.env.SITE_BUILD, 'atlas/library.json')));
  assert.equal(library.notebook.length, 6);
  assert.equal(library.demos.length, 5);
  for (const n of library.notebook) {
    assert.ok(lab.includes('id="note-'+n.key+'"') && n.title && n.body);
    assert.ok(n.topics.every(k => library.topics[k]));
  }
  for (const demo of demoIds) assert.ok(lab.includes('id="demo-' + demo + '"'), demo);
  const permalinks = new Set(Object.values(reverse).map(p => p.url));
  const originals = links(page('/journal/')).filter(h => h.startsWith('/20'));
  assert.ok(originals.length > 0);
  for (const url of originals) assert.ok(permalinks.has(decodeURIComponent(url.split('#')[0])), url);
  const feed = JSON.parse(read(path.join(process.env.SITE_BUILD, 'atlas/posts.json')));
  const full = JSON.parse(read(path.join(process.env.SITE_BUILD, 'atlas/text.json')));
  const labels = json('_data/atlas_topics.json');
  assert.deepEqual(labels, Object.fromEntries(data.nodes.map(n => [n.id, n.name])));
  assert.ok(feed.length >= 117 && feed.filter(p => p.topics.length).length >= 77);
  assert.equal(new Set(feed.map(p => p.url)).size, feed.length);
  assert.deepEqual(Object.keys(full).sort(), feed.map(p => p.url).sort());
  let previous = '9999-12-31';
  for (const post of feed) {
    assert.ok(post.title && typeof full[post.url] === 'string', post.url);
    assert.match(post.date, /^\d{4}-\d\d-\d\d$/);
    assert.ok(post.date <= previous, 'Date order at ' + post.url);
    previous = post.date;
    assert.deepEqual(post.invalid, [], 'Unknown atlas codes in ' + post.url);
    assert.deepEqual(post.topics, [...new Set(post.topics)].filter(k => Object.hasOwn(labels, k)));
    const aside = page(post.url).match(/<aside class="atlas-return"[^>]*>([\s\S]*?)<\/aside>/);
    const expected = post.topics.map(k => '/atlas/#' + k).concat((post.chapters || []).map(i => '/blog/#read-' + i));
    const month=post.date.slice(0,7);
    assert.ok(aside && links(aside[1]).includes('/blog/'), post.url);
    assert.ok(links(aside[1]).includes('/atlas/?month='+month+'#graph'),post.url);
    assert.ok(links(aside[1]).includes('/blog/?month='+month),post.url);
    if(post.revision) assert.ok(page(post.url).includes('id="revision"'), post.url);
    const actual = links(aside[1]).filter(h => h.startsWith('/atlas/#')||h.startsWith('/blog/#read-'));
    assert.deepEqual(actual, expected, post.url);
  }
  for (const item of Object.values(reverse)) {
    const post = feed.find(p => p.source === item.id);
    assert.ok(post && decodeURIComponent(post.url) === item.url, item.id);
    assert.deepEqual(post.chapters, item.chapters, item.id);
    assert.ok(page(post.url).includes('持续学习与数学 · ' + item.id));
  }
  for (const [file, info] of Object.entries(json('_data/atlas_review.json'))) {
    assert.ok(fs.existsSync(path.join(root, file)), file);
    const skip = info.skip || [];
    assert.ok(info.keep.every(k => Object.hasOwn(labels, k) && !skip.includes(k)), file);
    assert.ok(skip.every(k => Object.hasOwn(labels, k)), file);
  }
  for (const row of feed) {
    for (const field of ['concepts', 'matches', 'evidence']) {
      assert.equal(row[field].length, row.topics.length, row.url);
      assert.ok(row[field].every(Boolean), row.url);
    }
    if (row.source) assert.ok(data.offline[row.source], row.source);
  }
  const bySource = key => feed.find(row => row.source === key).topics;
  assert.ok(bySource('N55').includes('C05'));
  assert.ok(!bySource('N58').some(k => ['C05', 'C07', 'M07'].includes(k)));
  assert.ok(bySource('N25').includes('C06') && !bySource('N29').includes('C06'));
  assert.ok(bySource('N39').includes('M23'));
  assert.ok(!bySource('N02').includes('M07'));
  assert.ok(!bySource('N13').includes('C03'));
  assert.ok(!bySource('N25').includes('C01'));
  const search = makeAtlas(feed);
  assert.equal(feed.filter(p=>p.revision).length, originals.length);
  const api=vm.runInNewContext(source('assets/js/note-search.js')+';makeNoteIndex(vocabulary, names)',
    {vocabulary:data.lexicon,names:labels,URLSearchParams});
  const all=api.join(feed, library, json('atlas/chapters.json'));
  assert.equal(all.length,feed.length+19);
  const results=q=>api.filter(all,api.read(q),full);
  assert.equal(results('type=revision').length,12);
  assert.equal(results('type=notebook').length,6);
  assert.equal(results('type=chapter').length,13);
  assert.equal(results('type=demo').length,5);
  assert.ok(results('title=Finsher').some(p=>p.source==='N61'));
  assert.ok(results('tag=math&month=2025-09').some(p=>p.source==='N61'));
  assert.equal(results('type=revision&series=fisher').length,2);
  assert.ok(results('from=2025-03-30&to=2025-03-30&topic=M07').some(p=>p.source==='N55'));
  assert.ok(results('month=2025-09').every(p=>p.date.startsWith('2025-09')));
  assert.ok(search('费舍尔信息').includes('N55'));
  assert.ok(search('Fihser').includes('N61'));
  assert.ok(search('Fisher MLE EWC').includes('N55'));
  assert.ok(!search('Fisher').includes('N02'));
  assert.ok(search('旧库不重编').includes('N25'));
  assert.ok(!search('LoRA').includes('N14'), 'An old SEO category must not override topic review');
  assert.ok(search('LoRA').includes('N15'));
});
