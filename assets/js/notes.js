// One dated archive. Revisions and demos belong to the notes they annotate.
(() => {
 'use strict';
 const $=s=>document.querySelector(s), root=$('#note-library');
 if(!root)return;
 const esc=x=>String(x??'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
 const same=(h)=>Array.from(document.querySelectorAll('#notebook-reader article.reader-view')).some(a=>'#'+a.id===h);
 const perPage=10;
 let data, index, state, all, chapters, full=null, busy=false, failed=false, ready=false;
 const load=async file=>{
  const r=await fetch('/atlas/'+file+'.json',{cache:'no-cache'});
  if(!r.ok)throw Error(file);
  return r.json();
 };
 const months=d=>d.slice(0,7);
 const topic=(id,name)=>'<a class="node-tag '+id[0]+'" href="/atlas/#'+id+'">'+esc(name||data.topics[id])+'</a>';
 const monthLink=d=>'<a class="note-date" aria-label="'+esc(d)+'，查看同月图谱" title="查看同月图谱" href="/atlas/?month='+months(d)+'#graph"><time datetime="'+d+'">'+d+'</time></a>';
 const kept=h=>index.query(state)+h;
 const addr=p=>p.kind==='post'?p.url:kept(p.url.slice(p.url.indexOf('#')));
 const labels={notebook:'研究手记',chapter:'专题推导',post:'博文'};
 function row(p){
  const revision=p.revision;
  const text=p.label&&p.label!==p.title?p.label:'';
  const badges=p.topics.map((id,i)=>topic(id,p.concepts?.[i])).join('');
  const other=index.tags(p).slice(0,3).map(t=>'<a class="other-tag" title="查看同标签图谱" href="/atlas/?tag='+encodeURIComponent(t)+'#graph">'+esc(t)+'</a>').join('');
  const jump=revision?'<a class="revisit" href="'+esc(p.url)+'#revision">修订与反例 · '+esc(revision.summary)+' ↗</a>':'';
  const demo=p.demo?'<a class="revisit" href="'+esc(kept('#demo-'+p.demo.key))+'">交互算例 · '+esc(p.demo.title)+' ↗</a>':'';
  return '<article class="post-row"><div>'+monthLink(p.date)+'<span class="kind">'+(p.paper?'论文阅读':labels[p.kind])+'</span></div><div>'+
   '<h3><a href="'+esc(addr(p))+'">'+esc(p.title)+'</a></h3>'+
   (text?'<p>'+esc(text)+'</p>':'')+jump+demo+'<div class="row-tags">'+(badges||other)+'</div></div></article>';
 }
 function byDay(rows){
  // Collapse only same-day book releases in the unfiltered archive. Ordinary
  // posts always retain a row even if several were published on the same day.
  if(hasFilter())return rows.map(p=>[p]);
  const blocks=[];
  for(const p of rows){
   const b=blocks[blocks.length-1];
   if(p.kind!=='post'&&b&&b[0].kind===p.kind&&b[0].date===p.date)b.push(p);
   else blocks.push([p]);
  }
  return blocks;
 }
 function block(group){
  if(group.length===1)return row(group[0]);
  const a=group[0],book=a.kind==='notebook';
  return '<details class="volume"><summary><time>'+a.date+'</time><span><b>'+labels[a.kind]+' · '+group.length+' 篇</b>'+
   '<small>'+esc(book?'低秩适配、遗忘与智能体记忆':'从链式法则、二阶曲率到历史保护')+'</small></span><i aria-hidden="true"></i></summary>'+
   group.map(row).join('')+'</details>';
 }
 const hasFilter=()=>['topic','q','title','tag','month','year','from','to','type','series'].some(k=>state[k]);
 function render(save=false){
  if(!ready)return;
  const rows=index.filter(all,state,full),groups=byDay(rows);
  const pages=Math.max(1,Math.ceil(groups.length/perPage)),page=Math.min(pages,state.page);
  if(!state.text||full)state.page=page;
  if(save)history.replaceState(null,'','/blog/'+index.query(state)+location.hash);
  const recognized=index.conceptsFor(state.q);
  $('#recognized').innerHTML=recognized.map(id=>topic(id)).join('');
  $('#series-line').hidden=state.type!=='revision'&&!state.series;
  $('#result-count').textContent=rows.length+' 篇'+(pages>1?'　/　第 '+page+' 页，共 '+pages+' 页':'');
  $('#results').innerHTML=rows.length?groups.slice((page-1)*perPage,page*perPage).map(block).join(''):
    '<p class="none">'+(state.from&&state.to&&state.from>state.to?'起始日期晚于结束日期。':'没有符合这些条件的笔记。')+' <button data-clear>清除筛选</button></p>';
  const typeNames={'':'全部',notebook:'研究手记',chapter:'专题推导',paper:'论文阅读',revision:'修订与反例',post:'博文',demo:'交互算例'};
  if(state.type&&!Object.hasOwn(typeNames,state.type))typeNames[state.type]=index.kinds[state.type];
  $('#kinds').innerHTML=Object.entries(typeNames).map(([v,n])=>'<button data-kind="'+v+'" aria-pressed="'+(state.type===v)+'">'+n+'</button>').join('');
  const tagNames={year:'年份',tag:'标签',topic:'概念',month:'月份',from:'开始',to:'结束',title:'标题',q:'关键词',series:'系列'};
  $('#active-filters').innerHTML=Object.keys(tagNames).filter(k=>state[k]).map(k=>{
   const name=k==='topic'?data.topics[state[k]]:state[k];
   return '<button data-unset="'+k+'">'+tagNames[k]+' · '+esc(name)+' ×</button>';
  }).join('');
  const button=(i,t)=>'<button data-page="'+i+'"'+(i===page?' aria-current="page"':'')+(i<1||i>pages?' disabled':'')+'>'+t+'</button>';
  const nav=[];
  for(let i=1;i<=pages;i++){
   if(i===1||i===pages||Math.abs(i-page)<2)nav.push(button(i,i));
   else if(i===2||i===pages-1)nav.push('<span>…</span>');
  }
  $('#pagination').innerHTML=pages===1?'':button(page-1,'上一页')+nav.join('')+button(page+1,'下一页');
  $('#feed-status').textContent=busy?'正在读取正文…':failed?'暂时无法读取全文。标题和关键词仍可搜索。':
    state.type==='revision'?'按原文日期排列，修订是后续补充。':state.type==='demo'?'按所属手记的日期排列。':'日期按首次公开收录时间。点击日期查看同月图谱。';
  const query=index.query({...state,order:'',page:1});
  for(const a of [$('#to-map'),$('#graph-results')]){
   a.href='/atlas/'+query+'#'+(state.topic||'graph');
   a.textContent=hasFilter()?'在图谱中看这 '+rows.length+' 篇 ↗':'打开 Atlas 总览 ↗';
  }
 }
 const fields={q:'words',title:'title',tag:'tag',month:'month',topic:'topic-filter',series:'series',from:'from',to:'to',order:'order',text:'full-text'};
 function sync(){
  for(const [key,id] of Object.entries(fields)){
   const el=$('#'+id);
   if(key==='text')el.checked=state.text;else el.value=state[key];
  }
  if(state.from||state.to)$('#more-dates').open=true;
 }
 async function texts(){
  if(!state.text||full||busy)return;
  busy=true;failed=false;render();
  try{full=await load('text')}
  catch{failed=true;state.text=false;sync()}
  busy=false;
  if(!root.hidden)render(true);
 }
 function change(key,v){
  if(key!=='page')state.page=1;
  if(key==='type')state.series='';
  if(key==='month'){state.from='';state.to='';state.year=''}
  if(['from','to'].includes(key)){state.month='';state.year=''}
  state[key]=v;sync();render(true);texts();
 }
 function bind(){
  function options(selector,pairs){
   const box=$(selector);
   for(const [v,label] of pairs)box.add(new Option(label,v));
  }
  options('#tag',[...new Set(all.flatMap(index.tags))].sort().map(t=>[t,t]));
  options('#month',[...new Set(all.map(p=>months(p.date)))].map(d=>[d,d]));
  options('#topic-filter',Object.entries(data.topics));
  options('#series',data.series.map(x=>[x.id,x.name]));
  for(const [k,id] of Object.entries(fields)){
   const el=$('#'+id);
   el.addEventListener(el.type==='search'?'input':'change',()=>change(k,k==='text'?el.checked:el.value));
  }
  root.addEventListener('click',e=>{
   const b=e.target.closest('button');
   if(!b)return;
   if(b.id==='advanced-toggle'){
    const open=b.getAttribute('aria-expanded')!=='true';
    b.setAttribute('aria-expanded',String(open));
    b.textContent=open?'收起筛选 ↑':'时间范围、概念与标签 ↓';
    $('.find').classList.toggle('expanded',open);
   }else if(b.hasAttribute('data-clear')){
    state=index.read('');sync();render(true);$('#words').focus({preventScroll:true});
   }else if(b.hasAttribute('data-kind'))change('type',b.dataset.kind);
   else if(b.dataset.unset)change(b.dataset.unset,'');
   else if(b.dataset.page){
    change('page',Number(b.dataset.page));
    $('#list').scrollIntoView();$('#list').focus({preventScroll:true});
   }
  });
 }
 function chapter(c){
  const i=chapters.indexOf(c), target=$('#chapter-reader');
  const sectionDemo={'03':'curvature','08':'curvature','09':'lora','11':'forgetting','12':'memory'};
  const demo=sectionDemo[c.id];
  const refs=c.refs.map(r=>'<li><a href="'+esc(r.url)+'">'+esc(r.title)+' ↗</a></li>').join('');
  const nearby=(ch,label)=>ch?'<a href="#read-'+ch.id+'">'+label+' · '+esc(ch.title)+'</a>':'';
  const entries=all.filter(p=>p.revision?.chapter===c.id);
  const links=entries.map(p=>'<a href="'+esc(p.url)+'#revision">修订 · '+esc(p.revision.summary)+' ↗</a>').join('');
  const routes=c.routes.map(t=>'<a href="/atlas/#'+t.hash+'">'+t.name+' · '+esc(t.title)+'</a>').join('');
  const other=c.id==='03'?'08':c.id==='08'?'03':'';
  target.innerHTML='<header><a href="#list">← 返回笔记</a>　'+monthLink(c.date)+'<p class="folio">专题推导　'+c.id+' / '+chapters.length+'</p>'+
    '<h1>'+esc(c.title)+'</h1><div class="row-tags">'+c.nodes.map(id=>topic(id)).join('')+'</div></header>'+
    '<article class="lesson">'+c.html+'</article><nav class="chapter-actions">'+routes+links+
    (demo?'<a href="#demo-'+demo+'">交互算例 ↗</a>':'')+(c.id==='12'?'<a href="#demo-cost">复用成本 ↗</a>':'')+
    (other?'<a href="#read-'+other+'">对照推导 · '+other+'</a>':'')+'</nav><h2>原文与练习</h2><ul>'+refs+'</ul>'+
    '<nav class="chapter-actions">'+nearby(chapters[i-1],'上一篇')+nearby(chapters[i+1],'下一篇')+
    '<a href="/atlas/#notes">回到 Atlas 专题总览 ↗</a></nav>';
  document.title=c.title+' · Notes';target.hidden=false;window.scrollTo(0,0);target.focus({preventScroll:true});
 }
 function route(){
  const h=location.hash,ch=chapters?.find(c=>'#read-'+c.id===h);
  $('#chapter-reader').hidden=!ch;
  root.hidden=!!ch||same(h);
  if(!ready)return;
  if(ch){chapter(ch);return}
  if(root.hidden)return;
  document.title='Notes · 笔记与推导 · Liying Wang';
  state=index.read(location.search);sync();render();texts();
  if(h==='#list')$('#list').scrollIntoView();
 }
 async function init(){
  route();
  try{
   const [originals,lib,book]=await Promise.all(['posts','library','chapters'].map(load));
   data=lib;chapters=book;
   const vocab=Object.fromEntries(Object.entries({...lib.math,...lib.cl}).map(([k,r])=>[k,[r.keyword,...r.aliases,...r.hints]]));
   index=makeNoteIndex(vocab,lib.topics);
   const parser=new DOMParser();
   for(const c of chapters)c.body=parser.parseFromString(c.html,'text/html').body.textContent;
   all=index.join(originals,data,chapters);bind();
   $('#plain-list').hidden=true;$('#library-interactive').hidden=false;
   ready=true;route();
  }catch(e){
   $('#load-status').textContent='索引暂时无法载入，仍可按日期阅读原文。';
   $('#plain-list').hidden=false;$('#library-interactive').hidden=true;
   console.error('Notes',e);
  }
 }
 window.addEventListener('hashchange',route);
 window.addEventListener('popstate',route);
 init();
})();
