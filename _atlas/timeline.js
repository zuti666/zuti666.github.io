// Jekyll enumerates published posts. A pinned subset is still available offline.
const backupPosts=Object.entries(sources).filter(([,s])=>s.post).map(([id,s])=>({
 url:s.post, title:s.t, date:s.post.slice(1,11).replace(/\//g,'-'), ...data.offline[id],
 categories:[],tags:[],source:id
})).sort((a,b)=>b.date.localeCompare(a.date));
let posts=backupPosts, current=null, readingMode='', currentStep=0;
let fullText=null, textBusy=false, textError=false, feedReady=false;
function readFilters(){
 const searchParams=typeof URLSearchParams==='undefined'?null:new URLSearchParams(location.search);
 return {q:searchParams?.get('q')||'',topic:searchParams?.get('topic')||'',year:searchParams?.get('year')||'',
 type:searchParams?.get('type')||'',page:Math.max(1,parseInt(searchParams?.get('page'),10)||1),text:searchParams?.get('text')==='1'};
}
const state=readFilters();
window.addEventListener('popstate',()=>Object.assign(state,readFilters()));
const pageSize=8;
// Use the publication vocabulary for discovery as well. Text search remains
// literal; spelling tolerance and aliases are scoped to known concepts.
const norm=s=>String(s||'').normalize('NFKC').toLowerCase().replace(/[\s·‐‑–—−_-]+/g,'');
const topicList=()=>[...M,...C].sort((a,b)=>b.id[0].localeCompare(a.id[0])||a.id.localeCompare(b.id));
const dictionary=Object.entries(data.lexicon||{}).flatMap(([code,items])=>items.map(term=>[code,norm(term)]));
function nearWord(a,b){
 if(a===b)return true;
 if(Math.max(a.length,b.length)<6||Math.abs(a.length-b.length)>1)return false;
 let i=0;
 while(a[i]===b[i])i++;
 if(a.length!==b.length)return a.length>b.length?a.slice(i+1)===b.slice(i):a.slice(i)===b.slice(i+1);
 return a.slice(i+1)===b.slice(i+1)||(a[i]===b[i+1]&&a[i+1]===b[i]&&a.slice(i+2)===b.slice(i+2));
}
function literal(text,word){
 if(!word)return false;
 if(!/^[a-z]{2,}$/.test(word))return norm(text).includes(word);
 const v=String(text||'').normalize('NFKC').toLowerCase();
 let i=-1;
 while((i=v.indexOf(word,i+1))>=0){
  if(!/[a-z]/.test(v.charAt(i-1)+v.charAt(i+word.length)))return true;
 }
 return false;
}
function conceptsFor(q){
 const w=norm(q);
 if(w.length<2)return [];
 const exact=dictionary.filter(([,a])=>a===w);
 if(exact.length)return [...new Set(exact.map(([k])=>k))];
 const hits=dictionary.filter(([,a])=>a.length>=2&&literal(q,a));
 const chosen=hits.filter(([,a])=>!hits.some(([,b])=>b.length>a.length&&b.includes(a)));
 return [...new Set((chosen.length?chosen:dictionary.filter(([,a])=>nearWord(w,a))).map(([k])=>k))];
}
function filterPosts(){
 const q=state.q.trim(), tokens=q.split(/[\s,，、;；]+/).filter(Boolean);
 const concepts=conceptsFor(q);
 const terms=tokens.map(s=>({w:norm(s),ids:conceptsFor(s)}));
 const panel=$('#recognized');
 if(panel)panel.innerHTML=concepts.length?'<span>相关概念</span>'+concepts.map(id=>'<a class="chip '+id[0].toLowerCase()+'" href="#'+id+'">'+esc(labels[id])+'</a>').join(''):'';
 const phrase=dictionary.some(([,a])=>a===norm(q));
 return posts.filter(p=>{
  if(state.topic && !p.topics.includes(state.topic))return false;
  if(state.year && !p.date.startsWith(state.year))return false;
  if(state.type==='mapped'&&!p.topics.length)return false;
  if(state.type==='other'&&p.topics.length)return false;
  if(state.type==='paper'&&!p.paper)return false;
  if(!q)return true;
  if(phrase&&concepts.some(id=>p.topics.includes(id)))return true;
  const fields=[p.title,p.label,p.date,p.source,...(p.matches||[]),...(p.concepts||[]),...p.topics.flatMap(id=>[id,N[id]?.name,labels[id]]),state.text&&fullText?fullText[p.url]:''];
  return terms.every(({w,ids})=>fields.some(t=>literal(t,w))||
   (ids.length?ids.every(id=>p.topics.includes(id)):[p.keywords,...p.tags,...p.categories].some(t=>literal(t,w))));
 });
}
const evidenceNames={lead:'开篇介绍',body:'正文多次出现或多个相关术语',context:'正文与相关术语',keyword:'作者关键词',title:'文章标题',spelling:'关键词近似匹配',explicit:'作者指定',review:'旧文整理'};
function conceptLinks(p){
 return p.topics.map((id,i)=>{
  const kind=evidenceNames[p.evidence?.[i]], term=p.matches?.[i];
  const tip=kind?kind+' · '+term:N[id].name;
  return '<a class="chip '+id[0].toLowerCase()+'" title="'+esc(tip)+'" href="#'+id+'">'+esc(p.concepts?.[i]||N[id].name)+'</a>';
 }).join('');
}
function timeline(){
 return '<div class="chronicle"><div class="chron-main"><div class="title"><h2>笔记时间线</h2><span class="hint" id="result-count" aria-live="polite"></span></div>'+
  '<div id="results"></div><div id="pagination" class="pages" role="navigation" aria-label="笔记分页"></div></div>'+
  '<aside class="search-panel"><h3>搜索笔记</h3><div class="search-grid">'+
  '<input type="search" id="words" autocomplete="off" placeholder="输入概念或关键词，如费舍尔信息" aria-label="搜索笔记" value="'+esc(state.q)+'">'+
  '<div id="recognized" aria-live="polite"></div>'+
  '<label class="text-check"><input id="full-text" type="checkbox" '+(state.text?'checked':'')+'> 同时搜索正文</label>'+
  '<select id="topic-filter" aria-label="按节点筛选"><option value="">全部知识点与问题</option>'+topicList().map(n=>'<option value="'+n.id+'">'+esc(n.name)+'</option>').join('')+'</select>'+
  '<select id="type-filter" aria-label="按内容筛选"><option value="">全部笔记</option><option value="paper">论文阅读</option><option value="mapped">已关联图谱</option><option value="other">其他文章</option></select>'+
  '<select id="year-filter" aria-label="选择年份"><option value="">所有年份</option>'+[...new Set(posts.map(p=>p.date.slice(0,4)))].sort().reverse().map(y=>'<option>'+y+'</option>').join('')+'</select></div>'+
  '<button data-clear type="button">清除筛选</button><div class="hint" id="feed-status"></div>'+
  '<div class="extras"><a href="#notes">13 篇专题推导 ↗</a><a href="#archive">原始资料索引 ↗</a><a href="/blog/">博客归档 ↗</a></div></aside></div>';
}
function drawList(update=false){
 if(!$('#results'))return;
 const rows=filterPosts(),pages=Math.max(1,Math.ceil(rows.length/pageSize));
 const page=Math.min(pages,Math.max(1,state.page));
 if((feedReady||update)&&(!state.text||fullText))state.page=page;
 $('#result-count').textContent=rows.length+' 篇  ·  按日期倒序';
 $('#results').innerHTML=rows.length?rows.slice((page-1)*pageSize,page*pageSize).map(p=>{
   const second=p.label&&p.label!==p.title?p.label:'';
   return '<article class="post-row"><time datetime="'+p.date+'">'+p.date+'</time><div><h3><a href="'+esc(postUrl(p.url))+'">'+esc(p.title)+'</a></h3>'+
    (second?'<p>'+esc(second)+'</p>':'')+'<div class="post-meta">'+(p.paper?'<span>论文阅读</span>':'')+
    (p.topics.length?conceptLinks(p):esc(p.categories.slice(0,2).join(' · ')))+'</div></div></article>'
 }).join(''):'<p class="empty">没有符合条件的笔记。<button data-clear type="button">查看全部笔记</button></p>';
 const button=(i,t,disabled=false)=>'<button type="button" data-page="'+i+'" '+(disabled?'disabled':'')+(page===i?' aria-current="page"':'')+'>'+t+'</button>';
 let items=[];
 for(let i=1;i<=pages;i++){
  if(i===1||i===pages||Math.abs(i-page)<=1)items.push(button(i,i));
  else if(i===2||i===pages-1)items.push('<span>…</span>');
 }
 $('#pagination').innerHTML=pages===1?'':button(page-1,'上一页',page===1)+items.join('')+button(page+1,'下一页',page===pages);
 $('#feed-status').textContent=!feedReady?'当前展示固定版索引。联网后可读取完整博客。':textError?'正文暂不可用，已保留标题和标签搜索。':textBusy?'正在读取博客正文…':'已收录 '+posts.length+' 篇公开文章，其中 '+posts.filter(p=>p.topics.length).length+' 篇关联图谱。';
 if(update){
  const u=new URL(location.href);
  for(const [key,value] of Object.entries(state)){
   if(!value||(key==='page'&&value===1))u.searchParams.delete(key);
   else u.searchParams.set(key,key==='text'?'1':String(value));
  }
  history.replaceState(null,'',u);
 }
}
async function loadTexts(){
 if(!state.text||fullText||textBusy)return;
 textBusy=true;textError=false;drawList();
 try{
  const res=await fetch('./text.json',{cache:'no-cache'});
  if(!res.ok)throw Error('text');
  fullText=await res.json();
 }catch{state.text=false;textError=true;if($('#full-text'))$('#full-text').checked=false}
 textBusy=false;drawList(true);
}
function connectTimeline(){
 const area=$('#chronology');
 if(!area)return;
 area.hidden=!current;
 if(!current)return;
 area.innerHTML=timeline();
 for(const key of ['topic','year','type']){
   const select=$('#'+key+'-filter');
   select.value=state[key];if(select.selectedIndex<0){if(feedReady)state[key]='';select.value=''}
   select.onchange=()=>{state[key]=select.value;state.page=1;drawList(true)};
 }
 $('#words').oninput=e=>{state.q=e.target.value;state.page=1;drawList(true)};
 $('#full-text').onchange=e=>{state.text=e.target.checked;state.page=1;drawList(true);loadTexts()};
 drawList();if(state.text&&feedReady)loadTexts();
}
function resetFilter(topic=''){
 Object.assign(state,{q:'',topic,year:'',type:'',text:false,page:1});
 connectTimeline();drawList(true);
}
function mountMap(){
 if(!current)return;
 if($('#jump'))$('#jump').onchange=e=>{location.hash=e.target.value};
 const map=$('.concept-net');
 if(map){
  const illuminate=event=>{
   const node=event.target.closest('a[data-node]');
   if(!node){map.classList.remove('exploring');return}
   const key=node.dataset.node;
   if(map.classList.contains('exploring')&&map.dataset.lit===key)return;
   map.classList.add('exploring');map.dataset.lit=key;
   map.querySelectorAll('.edge').forEach(el=>el.classList.toggle('lit',el.dataset.from===key||el.dataset.to===key));
   const reachable=[...adjacent(key),key];
   map.querySelectorAll('.vertex').forEach(el=>el.classList.toggle('lit-node',reachable.includes(el.dataset.node)));
  };
  map.addEventListener('pointermove',illuminate);
  map.addEventListener('focusin',illuminate);
  for(const evt of ['pointerleave','focusout'])map.addEventListener(evt,()=>map.classList.remove('exploring'));
 }
}
window.addEventListener('click',e=>{
 const button=e.target.closest('button');
 if(!button){
  const href=e.target.closest('a[href^="#"]')?.getAttribute('href');
  if(href===location.hash&&current&&!e.ctrlKey&&!e.metaKey&&!e.shiftKey){
   e.preventDefault();
   const target=href==='#timeline'?'#chronology':window.innerWidth<981&&href!=='#graph'?(readingMode?'.path-step':'#detail'):'#network';
   $(target)?.scrollIntoView();
  }
  return;
 }
 if(button.dataset.page){
   state.page=Number(button.dataset.page);drawList(true);
   $('#chronology').scrollIntoView();$('#chronology').focus({preventScroll:true});
 }else if(button.hasAttribute('data-clear')){
   resetFilter();$('#words').focus({preventScroll:true});
 }else if(button.dataset.filter){
   resetFilter(button.dataset.filter);$('#chronology').scrollIntoView();
 }else if(button.hasAttribute('data-map'))$('#network').scrollIntoView();
});
async function loadFeed(){
 if(typeof fetch!=='function'||location.protocol==='file:')return;
 try{
  const response=await fetch('./posts.json',{cache:'no-cache'});
  if(!response.ok)throw Error('feed');
  const list=await response.json();
  if(!Array.isArray(list)||!list.length)throw Error('empty');
  posts=list.filter(p=>/^\/(?!\/)/.test(p.url)&&Array.isArray(p.topics)).map(p=>({...p,topics:p.topics.filter(k=>Object.hasOwn(N,k)),tags:p.tags||[],categories:p.categories||[]}));
  feedReady=true;
  stats[3]=[posts.length,'公开博文'];showStats();
  if(location.hash==='#archive')list();
  if($('#detail')&&current){
   const open=Array.from($('#detail').querySelectorAll('details[open] summary'),s=>s.textContent);
   $('#detail').outerHTML=detail(current,readingMode,currentStep);
   $('#detail').querySelectorAll('details').forEach(d=>d.open=open.includes(d.querySelector('summary').textContent));
  }
  if(current)connectTimeline();
  if(location.hash==='#timeline'&&$('#chronology'))$('#chronology').scrollIntoView();
 }catch{if($('#feed-status'))$('#feed-status').textContent='完整索引暂时不可用，已显示固定版。'}
}
