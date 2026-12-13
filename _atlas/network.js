// Concept IDs are stable URLs. Positions change at narrow widths, never the relationships.
const labels={
 M01:'概率空间',M02:'二阶矩',M03:'内积与谱',M04:'链式法则',M05:'交叉熵与 KL',M06:'Taylor 展开',
 M07:'Fisher 信息',M08:'低秩几何',M09:'梯度与 HVP',M10:'风险与噪声',M11:'相似度',M12:'序列决策',
 M13:'函数与积分',M14:'抽样与估计',M15:'谱估计',M16:'拟牛顿法',M17:'线搜索',M18:'插值与拟合',
 M19:'数值积分',M20:'逻辑与图论',M21:'代数与数论',M22:'密码学',M23:'信号与滤波',M24:'近邻检索',
 C01:'获取与保持',C02:'类别竞争',C03:'低秩适配',C04:'扰动与平坦性',C05:'历史保护',C06:'检索兼容',
 C07:'顺序蒸馏',C08:'智能体记忆'
};
const focusKeys={math:['M01','M05','M06','M08','M07','M10','M12','M20'],research:routes.research.map(s=>s.nodes.find(k=>k[0]==='C'))};
const gridRows=[
 ['M14','M02','M13','M04','M03','M15','M18','M23'],
 focusKeys.math,
 ['M11','M24','M19','M09','M17','M16','M21','M22'],
 focusKeys.research
];
const dependencies=nodes.flatMap(n=>n.pre.map(a=>[a,n.id]));
const relations=[...dependencies,...cross.map(([a,b])=>[a,b])];
const adjacent=id=>relations.flatMap(([a,b])=>a===id?[b]:b===id?[a]:[]);
const narrow=()=>window.innerWidth<650;
function positions(small){
 const points={};
 const rows=[[81,57,90,62,81,56,86,59],[177,150,185,158,198,154,183,158],
             [267,293,258,284,261,288,267,287],[435,387,446,396,453,395,449,397]];
 gridRows.forEach((row,j)=>row.forEach((id,i)=>{
   const reverse=i>=4;
   points[id]=small ? [54+107*(reverse?7-i:i),59+168*j+(reverse?83:0)+(j===3?39:0)+(i%2?7:-4)]
                    : [57+106*i+([3,-4,0,3][j])*(i%2?1:-1),rows[j][i]];
 }));
 return points;
}
function drawNetwork(active,mode){
 const small=narrow(),W=small?429:858,H=small?745:503,divide=small?513:335;
 const pt=positions(small), close=adjacent(active);
 function curve(a,b,line){
  const [x,y]=pt[a],[u,v]=pt[b];
  if(line&&Math.abs(u-x)<5)return 'M'+x+' '+y+' L'+u+' '+v;
  if(line)return 'M'+x+' '+y+' C'+(x+u)/2+' '+y+' '+(x+u)/2+' '+v+' '+u+' '+v;
  const dy=Math.abs(y-v), dx=Math.abs(x-u);
  if(dy>dx*.65)return 'M'+x+' '+y+' C'+x+' '+(y+v)/2+' '+u+' '+(y+v)/2+' '+u+' '+v;
  const bend=dy<45?-Math.min(dx*.18,small?37:56):Math.min(dx*.11,40);
  return 'M'+x+' '+y+' Q'+(x+u)/2+' '+((y+v)/2+bend)+' '+u+' '+v;
 }
 const edges=relations.map(([a,b])=>{
  const kind=a[0]!==b[0]?'between':a[0]==='M'?'within-m':'within-c';
  return '<path data-from="'+a+'" data-to="'+b+'" class="edge '+kind+([a,b].includes(active)?' direct':'')+'" d="'+curve(a,b,false)+'"/>';
 }).sort((a,b)=>Number(a.includes(' direct'))-Number(b.includes(' direct'))).join('');
 const paths=Object.entries(focusKeys).map(([name,ids])=>
   '<g class="ribbon '+name+(mode&&mode!==name?' muted':'')+'">'+
   ids.slice(1).map((id,i)=>'<path d="'+curve(ids[i],id,true)+'"/>').join('')+'</g>').join('');
 const points=Object.entries(pt).map(([id,[x,y]])=>{
  const name=id[0]==='M'?'math':'research',index=focusKeys[name].indexOf(id);
  const target=mode===name&&index!==-1?station(name,index):'#'+id;
  const isRoute=index>=0, on=active===id&&(!filtered||!feedReady||lit.size>0||location.hash==='#'+id);
  const shape=name==='math'?'<circle class="bead" r="'+(isRoute?15:9)+'"/>':'<rect class="bead" width="30" height="30" rx="8" x="-15" y="-15"/>';
  return '<a href="'+target+'" data-node="'+id+'" class="vertex '+name+(on?' picked':'')+(isRoute?' numbered':'')+(close.includes(id)?' near':'')+
    (mode&&name!==mode&&!on?' dim':'')+(filtered&&feedReady?(lit.has(id)?' hit':' unlit'):'')+'" aria-label="'+id+' '+esc(N[id].name)+'"'+(on?' aria-current="true"':'')+'>'+
    '<title>'+id+' · '+esc(N[id].name)+' — '+esc(N[id].q)+'</title><g transform="translate('+x+' '+y+')">'+
    '<rect x="-47" y="-21" width="94" height="61" fill="transparent"/>'+
    (on?'<circle class="halo" r="22"/>':'')+shape+
    (isRoute?'<text class="step" y="4.5">'+num(index)+'</text>':'')+
    '<text class="caption" y="'+(isRoute?35:29)+'">'+esc(labels[id])+'</text></g></a>';
 }).join('');
 const layer=(y,n,t)=>'<text class="layer-name" x="17" y="'+y+'">'+n+'　'+t+'</text>';
 return '<svg class="concept-net" viewBox="0 0 '+W+' '+H+'" aria-label="上层为数学知识网络，下层为持续学习研究问题。点选节点查看笔记。">'+
   '<rect width="'+W+'" height="'+divide+'" fill="#f3f8f6"/><rect y="'+divide+'" width="'+W+'" height="'+(H-divide)+'" fill="#fcf5ee"/>'+
   '<path d="M0 '+divide+'H'+W+'" stroke="#ccd9d5"/><g class="links-layer">'+edges+'</g>'+paths+
   '<g class="math">'+layer(24,'M','数学基础')+'</g><g class="research">'+layer(divide+24,'C','持续学习问题')+'</g>'+points+'</svg>';
}
function postUrl(url){
 return location.protocol==='file:' && url.startsWith('/')?'https://zuti666.github.io'+url:url;
}
function nodePaper(id){
 if(id==='C05')return '<a href="/#fs-ewc">FS-EWC · 论文与图示 ↗</a>';
 if(id==='C06')return '<a href="/#qdc">Query Drift Compensation · 论文与代码 ↗</a>';
 return '';
}
function detail(n,mode,i){
 const id=n.id,name=id[0]==='M'?'math':'research',step=mode?routes[mode][i]:null;
 const related=lessons.filter(l=>l.nodes.includes(id)),direct=step?step.chapters.map(k=>chapters[k]):related;
 if(filtered&&feedReady&&!lit.size&&!mode&&location.hash!=='#'+id){
  return '<aside class="concept-card math" id="detail" tabindex="-1"><div class="concept-head"><h2>没有对应节点</h2><p>'+
   (selectedPosts.length?'本次筛选的文章还没有数学或研究标签。仍可按日期阅读这些原文。':'没有符合这些条件的笔记。')+
   '</p><p><a href="'+esc(notesUrl())+'">返回笔记筛选 ↗</a>　<a href="/atlas/">浏览完整图谱</a></p></div></aside>';
 }
 const refs=n.src.filter(k=>!sources[k].post);
 const list=(filtered&&feedReady?selectedPosts:posts).filter(p=>p.topics.includes(id)&&(filtered||p.kind!=='chapter'));
 const link=p=>'<div class="node-line"><a class="linked-note" href="'+esc(postUrl(p.url))+'"><time>'+p.date+'</time><span>'+esc(p.kind==='post'?p.label||p.title:p.title)+'</span></a>'+
  (p.revision?'<a class="node-extra" href="'+esc(postUrl(p.url))+'#revision">修订 · '+esc(p.revision.summary)+' ↗</a>':'')+
  (p.demo?'<a class="node-extra" href="'+esc(p.demo.url)+'">交互算例 ↗</a>':'')+'</div>';
 const preview=4;
 const more=list.length>preview?'<details><summary>展开其余 '+(list.length-preview)+' 篇笔记</summary>'+list.slice(preview).map(link).join('')+'</details>':'';

 return '<aside class="concept-card '+name+'" id="detail" aria-label="当前节点和笔记" tabindex="-1">'+
   '<div class="concept-head"><div class="title"><span class="eyebrow">'+id+'　/　'+esc(n.group)+'</span><button type="button" class="map-return" data-map>回到图中 ↑</button></div>'+
   '<h2>'+esc(n.name)+'</h2><p class="guiding">'+esc(n.q)+'</p><p>'+esc(n.desc)+'</p>'+
   '<div class="equation">'+esc(n.eq)+'</div></div>'+
   '<div class="node-notes"><div class="title"><h3>相关笔记 <small>'+list.length+'</small></h3>'+
   '<a class="all-linked" href="'+esc(notesUrl({topic:id}))+'">查看全部并搜索 ↗</a></div>'+
   (list.length?'<div class="linked-list">'+list.slice(0,preview).map(link).join('')+more+'</div>':
    '<p class="hint">'+(filtered?'本次筛选下没有关联笔记。':'暂无直接关联的原文，可从专题推导和课程资料读起。')+'</p>')+
   (!filtered?'<h3>专题推导</h3>'+direct.map(c=>reading(c.id)).join(''):'')+
   (nodePaper(id)?'<p class="paper">'+nodePaper(id)+'</p>':'')+
   (refs.length?'<details><summary>课程材料与原始资料 · '+refs.length+'</summary>'+refs.map(k=>src(k)).join('')+'</details>':'')+
   '<details><summary>关系与自检</summary><p>'+esc(n.test)+'</p>'+tags(name==='math'?'直接先修':'数学依据',n.pre)+
   tags(name==='math'?'后续概念与应用':'相邻研究问题',adjacent(id).filter(k=>!n.pre.includes(k)))+
   cross.filter(([a,b])=>a===id||b===id).map(([a,b,why])=>'<p class="hint">'+(id===a?b:a)+' · '+esc(why)+'</p>').join('')+
   related.filter(l=>!direct.includes(l)).map(l=>reading(l.id)).join('')+'</details></div></aside>';
}
function directions(mode,i){
 if(!mode)return '';
 const steps=routes[mode],step=steps[i];
 return '<section class="path-step '+mode+'" tabindex="-1"><div class="title"><span class="eyebrow">'+routeLabel[mode]+'　'+num(i)+' / '+steps.length+'</span>'+
   '<div class="walk">'+(i?'<a href="'+station(mode,i-1)+'">← 上一站</a>':'')+
    (i+1<steps.length?'<a href="'+station(mode,i+1)+'">下一站 →</a>':'<a href="#graph">返回全图</a>')+'</div></div>'+
   '<h2>'+esc(step.title)+'</h2><p>'+esc(step.why)+'</p>'+chips(step.nodes)+
   '<div class="extras">'+step.chapters.map(k=>'<a href="#read-'+k+'">推导 '+k+' ↗</a>').join('')+demoLink(step.demo)+historyLink(step.chapters[0])+'</div></section>';
}
function network(n,mode='',i=0){
 const picker=nodes.slice().sort((a,b)=>b.id[0].localeCompare(a.id[0])||a.id.localeCompare(b.id));
 return '<div class="network-grid"><div class="network-left"><div class="visual" id="network" tabindex="-1">'+
  '<div class="controls"><div class="views"><a href="#graph" '+(!mode?'aria-current="page"':'')+'>双层网络</a>'+
  '<a href="#math" class="math" '+(mode==='math'?'aria-current="page"':'')+'>数学路径</a>'+
  '<a href="#research" class="research" '+(mode==='research'?'aria-current="page"':'')+'>研究路径</a></div>'+
  '<select id="jump" aria-label="定位知识点或研究问题">'+picker.map(x=>'<option value="'+x.id+'" '+(n.id===x.id?'selected':'')+'>'+x.id+' · '+esc(labels[x.id])+'</option>').join('')+'</select></div>'+
  drawNetwork(n.id,mode)+
  '<div class="legend"><span>编号实线 · 阅读顺序</span><span>细线 · 层内关系</span><span>虚线 · 跨层应用</span><a href="#matrix">关系矩阵 ↗</a></div></div>'+
  directions(mode,i)+
  '<form class="jump-search" id="jump-form" action="/blog/"><strong>在「'+esc(labels[n.id])+'」中查找</strong>'+
  '<input type="hidden" name="topic" value="'+n.id+'">'+
  '<input name="q" type="search" placeholder="关键词" aria-label="笔记关键词" value="'+esc(state.q)+'">'+
  '<input name="title" type="search" placeholder="标题" aria-label="笔记标题" value="'+esc(state.title)+'">'+
  '<input name="month" type="month" aria-label="笔记月份" value="'+esc(state.month)+'">'+
  '<button>查笔记 ↗</button></form></div>'+detail(n,mode,i)+'</div>';
}
