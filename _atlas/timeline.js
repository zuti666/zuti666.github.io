// The atlas shows connections. Dated results live in Notes.
const backupPosts=Object.entries(sources).filter(([,s])=>s.post).map(([id,s])=>({
 url:s.post, title:s.t, date:s.post.slice(1,11).replace(/\//g,'-'), ...data.offline[id],
 categories:[],tags:[],source:id,kind:'post'
})).sort((a,b)=>b.date.localeCompare(a.date));
const engine=makeNoteIndex(data.lexicon,Object.fromEntries(nodes.map(n=>[n.id,n.name])));
const state=engine.read(location.search);
const filtered=['q','title','year','month','from','to','tag','topic','type','series'].some(k=>state[k]);
let posts=backupPosts, current=null, readingMode='', currentStep=0;
let feedReady=false, lib={notebook:[],demos:[]}, selectedPosts=[], lit=new Set(), feedError=false;
const web=location.protocol==='http:'||location.protocol==='https:';
const notesUrl=(extra={})=>'/blog/'+(typeof URLSearchParams==='undefined'?'':engine.query({...state,...extra,page:1}));
function overview(){
 const trails=[
  ['优化与几何','一次更新能走多远？','从梯度的局部预测出发，比较有限步长、低秩分解与曲率的影响。',['M06','M07','M08','C04'],['curvature','lora'],['curvature','fisher','lora']],
  ['保持与检索','旧能力在哪一步丢失？','先区分旧类之间的错误和新类竞争，再看查询漂移如何改变旧索引中的排序。',['C01','C02','C05','C06'],['forgetting'],['retention']],
  ['智能体记忆','什么时候值得记住？','分别检验检索提示的可靠性、参数更新的代价与经验能复用多少次。',['M12','C08'],['memory','weights','cost'],['memory']]
 ];
 const groups=trails.map(([area,question,brief,ids,keys,series],i)=>{
  const hand=lib.notebook.filter(n=>keys.includes(n.key));
  const edits=posts.filter(p=>p.revision&&series.includes(p.revision.topic));
  return '<section class="trail-row"><div><div class="eyebrow">0'+(i+1)+'　'+area+'</div><h3>'+question+'</h3><p>'+brief+'</p><div>'+chips(ids)+'</div></div>'+
   '<div><h4>研究手记与算例</h4>'+hand.map(n=>{
    const d=lib.demos.find(d=>d.key===n.key);
    return '<div class="guide-line"><a href="'+esc(n.url)+'">'+esc(n.title)+'</a>'+(d?'<a class="try" href="'+esc(d.url)+'">动手算 ↗</a>':'')+'</div>';
   }).join('')+'<a class="hint" href="'+['#read-03','#read-11','#read-12'][i]+'">相关专题推导 →</a></div>'+
   '<div><h4>原文修订与反例</h4>'+edits.map(p=>'<a class="guide-line" href="'+esc(p.url)+'#revision">'+esc(p.revision.summary)+'</a>').join('')+'</div></section>';
 }).join('');
 return '<section class="study-guide"><div class="title"><h2>研究总览</h2><a href="/blog/">按时间浏览全部笔记 ↗</a></div>'+groups+
 '<div class="guide-end"><a href="/blog/?type=notebook">全部研究手记</a><a href="/blog/?type=demo">交互算例</a><a href="/blog/?type=revision">全部修订</a><a href="/blog/#reading">论文与延伸阅读 ↗</a></div></section>';
}
function context(){
 if(!filtered)return '';
 const parts=[state.year,state.month,state.from?'从 '+state.from:'',state.to?'至 '+state.to:'',state.tag,state.title,state.q,engine.kinds[state.type],state.series,N[state.topic]?.name].filter(Boolean).map(esc).join(' · ');
 const total=selectedPosts.length, unrelated=selectedPosts.filter(p=>!p.topics.length).length;
 return '<div class="graph-context" role="status"><div><b>'+parts+'</b>　'+
  (feedError?'索引暂时不可用':!feedReady?'正在载入…':total+' 篇笔记，点亮 '+lit.size+' 个节点'+(unrelated?'，其中 '+unrelated+' 篇暂无概念关联':''))+'</div>'+
  '<div><a href="'+esc(notesUrl())+'">查看这组笔记 ↗</a>　<a href="/atlas/#graph">清除筛选</a></div></div>';
}
function graphLinks(){
 const panel=$('#stage');
 if(!panel?.querySelector('#network'))return;
 const find=panel.querySelector('#jump-form');
 if(find)find.onsubmit=e=>{
  e.preventDefault();
  const values=Object.fromEntries(new FormData(find));
  location.href=notesUrl({q:values.q,title:values.title,month:values.month,topic:current.id,
    ...(values.month?{from:'',to:'',year:''}:{})});
 };
}
function shortcuts(){
 return '<div class="title atlas-next"><div><b>研究总览</b><span>从问题、算例和反例进入笔记</span></div><a href="#overview">浏览三个研究主题 →</a></div>';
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
 graphLinks();
}
function directLinks(){
 if(!web||!document.querySelectorAll)return;
 for(const a of document.querySelectorAll('#stage a[href^="#read-"]'))a.setAttribute('href','/blog/'+a.getAttribute('href'));
}
window.addEventListener('click',e=>{
 if(e.target.closest('[data-map]'))$('#network')?.scrollIntoView();
 const href=e.target.closest('a[href^="#"]')?.getAttribute('href');
 if(href===location.hash&&current&&!e.ctrlKey&&!e.metaKey&&!e.shiftKey){
  e.preventDefault();
  const target=window.innerWidth<981&&href!=='#graph'?(readingMode?'.path-step':'#detail'):'#network';
  $(target)?.scrollIntoView();
 }
});
async function loadFeed(){
 if(typeof fetch!=='function'||!web)return;
 try{
  const get=async file=>{
   const response=await fetch('./'+file+'.json',{cache:'no-cache'});
   if(!response.ok)throw Error('Missing '+file);
   return response.json();
  };
  const [originals,library,full]=await Promise.all([get('posts'),get('library'),state.text?get('text'):null]);
  lib=library;
  if(state.text)for(const c of lessons)c.body=$('#content').content.querySelector('#text-'+c.id).textContent;
  posts=engine.join(originals,lib,lessons);
  selectedPosts=engine.filter(posts,state,full);
  lit=new Set(selectedPosts.flatMap(p=>p.topics));
  feedReady=true;
  stats[3]=[posts.length,'篇笔记'];showStats();
  if(current||location.hash==='#overview'){
   const form=$('#jump-form'),focused=document.activeElement?.name;
   const pending=form&&form.contains(document.activeElement)?new FormData(form):null;
   const expanded=Array.from(document.querySelectorAll('#detail details[open] summary'),s=>s.textContent);
   render();
   if(pending&&$('#jump-form')){
    const fields=$('#jump-form').elements;
    for(const field of ['title','month','q'])fields[field].value=pending.get(field)||'';
    fields[focused]?.focus({preventScroll:true});
   }
   document.querySelectorAll('#detail details').forEach(d=>d.open=expanded.includes(d.querySelector('summary').textContent));
  }
  if(location.hash==='#archive')list();
 }catch(error){
  feedError=true;
  if(current||location.hash==='#overview')render();
  console.error(error);
 }
}
