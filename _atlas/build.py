"""Rebuild the standalone /atlas/ page with Python 3.10+ and Pandoc 3."""
import json,re,html,subprocess
from pathlib import Path
from urllib.parse import quote
from graphlib import TopologicalSorter
root=Path(__file__).resolve().parent
out=root.parent/'atlas'
out.mkdir(exist_ok=True)
data=json.loads((root/'catalog.json').read_text())
nodes={n['id']:n for n in data['nodes']}
sources=data['sources']
assert len(nodes)==len(data['nodes'])
assert all(set(n['pre'])<=nodes.keys() and set(n['src'])<=sources.keys() for n in nodes.values())
assert set(TopologicalSorter({k:n['pre'] for k,n in nodes.items()}).static_order())==set(nodes)
assert set(s for n in nodes.values() for s in n['src'])==sources.keys()
for a,b,_ in data['cross']:assert a in nodes and b in nodes
for s in sources.values():
    s['url']='https://github.com/zuti666/'+s['repo']+'/blob/'+data['commits'][s['repo']]+'/'+quote(s['path'])
def md(s):
    p=subprocess.run(['pandoc','-f','markdown+tex_math_dollars','-t','html5','--mathml','--wrap=none'],input=s,capture_output=True,check=True,text=True)
    if p.stderr.strip():raise ValueError(p.stderr)
    return p.stdout
chunks=re.split(r'^## ',(root/'chapters.md').read_text(),flags=re.M)[1:]
chapters={}
rendered=[]
book=['# 持续学习与数学','Liying Wang · 2026 年 12 月 · 研究笔记','这组笔记从五篇曲率与两篇 Fisher 旧稿出发，补上数值分析、LoRA、检索与长期记忆的连接。M 是数学概念，C 是持续学习问题。带有实验建议的段落只表示待验证的研究设计。','[交互知识图谱](https://zuti666.github.io/atlas/) · [英文笔记与交互算例](https://zuti666.github.io/lab/)']
for c in chunks:
    h,meta,s=c.strip().split('\n',2)
    id,title=h.split('　',1)
    ns,ss,series=[x.strip() for x in meta.split('|')]
    assert id not in chapters and set(ns.split())<=nodes.keys() and set(ss.split())<=sources.keys()
    chapters[id]=dict(id=id,title=title,series=series,nodes=ns.split(),src=ss.split())
    rendered.append('<article id="text-'+id+'">'+md(s)+'</article>')
    book.extend(['## '+h,series+' · '+ns,s.strip(),'**延伸阅读**　'+' · '.join('['+sources[i]['t']+']('+sources[i]['url']+')' for i in ss.split())])
data['chapters']=chapters
book+=['## 双层主题索引','下表的箭头表示从数学基础到当前主题的直接依赖。没有对应应用时保留数学分支。','|编号|主题|直接依赖|相关章节|\n|---|---|---|---|\n'+'\n'.join('|'+k+'|'+nodes[k]['name']+'|'+('、'.join(nodes[k]['pre']) or '起点')+'|'+'、'.join(c for c,v in chapters.items() if k in v['nodes'])+'|' for k in sorted(nodes,reverse=False))]
book+=['## 原始资料与署名','按来源路径计数，版本、课程提纲、代码和参考资料单列，不等同于原创文章数。Data-Science-Notes 的资料按 [fengdu78, Data-Science-Notes, 2019](https://github.com/fengdu78/Data-Science-Notes) 著录，含课程译稿及配套练习。相关材料归原作者所有。','[FS-EWC 预印本](https://arxiv.org/abs/2610.37145) · [QDC 论文](https://proceedings.mlr.press/v330/goswami26a.html)']
for repo in data['commits']:
    group=[(k,v) for k,v in sources.items() if v['repo']==repo]
    book.append('### '+repo+' · '+str(len(group)))
    book.append('\n'.join('- '+k+' ['+v['t']+']('+v['url']+')　'+v['note'] for k,v in group))
(root/'reader.md').write_text('\n\n'.join(book)+'\n')
s=(root/'template.html').read_text()
s=s.replace('@@DATA@@',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')).replace('@@ARTICLES@@','\n'.join(rendered))
assert '@@' not in s
(out/'index.html').write_text(s)
print(len(nodes),'nodes,',len(sources),'sources,',len(chapters),'chapters,',len(s.encode()),'bytes')

