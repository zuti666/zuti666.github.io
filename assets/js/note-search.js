// Notes and Atlas share these filters. Dates are calendar dates from Jekyll.
function makeNoteIndex(vocabulary, names) {
const norm=s=>String(s||'').normalize('NFKC').toLowerCase().replace(/[\s·‐‑–—−_-]+/g,'');
const dictionary=Object.entries(vocabulary).flatMap(([code,items])=>items.map(term=>[code,norm(term)]));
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

const kinds={paper:'论文阅读',revision:'修订与反例',notebook:'研究手记',chapter:'专题推导',post:'原始博文',mapped:'已关联图谱',other:'未关联图谱',demo:'交互算例'};
const validKeys=['q','title','topic','tag','month','year','from','to','type','series','text','order','page'];
function read(query){
 const s=typeof URLSearchParams==='undefined'?null:new URLSearchParams(query);
 const state=Object.fromEntries(validKeys.map(k=>[k,s?.get(k)||'']));
 if(!Object.hasOwn(kinds,state.type))state.type='';
 if(!Object.hasOwn(names,state.topic))state.topic='';
 if(state.order!=='oldest')state.order='';
 state.text=state.text==='1';
 state.page=Math.max(1,parseInt(state.page,10)||1);
 return state;
}
function query(state){
 const s=new URLSearchParams();
 for(const k of validKeys){
  if(state[k]&&!(k==='page'&&Number(state[k])===1))s.set(k,k==='text'?'1':state[k]);
 }
 return s.size?'?'+s.toString():'';
}
function tags(p){return [...new Set([...(p.tags||[]),...(p.categories||[])].filter(Boolean))]}
function join(originals,lib,chapters){
 const list=originals.filter(p=>/^\/(?!\/)/.test(p.url)).map(p=>({...p,kind:'post'}));
 for(const n of lib.notebook)list.push({...n,kind:'notebook',demo:lib.demos.find(d=>d.key===n.key)});
 for(const c of chapters)list.push({...c,kind:'chapter',topics:c.nodes,label:c.series,url:'/blog/#read-'+c.id});
 for(const p of list)p.topics=p.topics.filter(k=>Object.hasOwn(names,k));
 return list.sort((a,b)=>b.date.localeCompare(a.date));
}
function filter(posts,state,fullText){
 const q=state.q.trim(), tokens=q.split(/[\s,，、;；]+/).filter(Boolean);
 const concepts=conceptsFor(q);
 const terms=tokens.map(s=>({w:norm(s),ids:conceptsFor(s)}));
 const phrase=dictionary.some(([,a])=>a===norm(q));
 const wanted=norm(state.title);
 const rows=posts.filter(p=>{
  const r=p.revision;
  if(state.topic&&!p.topics.includes(state.topic))return false;
  if(state.month&&!p.date.startsWith(state.month))return false;
  if(state.year&&!p.date.startsWith(state.year))return false;
  if((state.from&&p.date<state.from)||(state.to&&p.date>state.to))return false;
  if(state.series&&r?.topic!==state.series)return false;
  if(state.tag&&!tags(p).some(t=>norm(t)===norm(state.tag)))return false;
  if(state.type==='mapped'&&!p.topics.length)return false;
  if(state.type==='other'&&p.topics.length)return false;
  if(state.type==='paper'&&!p.paper)return false;
  if(state.type==='revision'&&!r)return false;
  if(state.type==='demo'&&!p.demo)return false;
  if(['notebook','chapter','post'].includes(state.type)&&p.kind!==state.type)return false;
  const titles=[p.title,p.kind==='post'?null:p.label,r?.question,r?.original,r?.summary,p.demo?.title,p.demo?.label];
  if(wanted&&!titles.some(t=>norm(t).includes(wanted)))return false;
  if(!q)return true;
  if(phrase&&concepts.some(id=>p.topics.includes(id)))return true;
  const fields=[...titles,p.label,p.date,p.source,p.excerpt,r?.series,...(p.matches||[]),...(p.concepts||[]),...p.topics.flatMap(id=>[id,names[id]])];
  if(state.text)fields.push(p.body||fullText?.[p.url]||'',r?.text);
  return terms.every(({w,ids})=>fields.some(t=>literal(t,w))||
   (ids.length?ids.every(id=>p.topics.includes(id)):[p.keywords,...tags(p)].some(t=>literal(t,w))));
 });
 if(state.order==='oldest')rows.sort((a,b)=>a.date.localeCompare(b.date));
 return rows;
}
return {read,query,tags,join,conceptsFor,kinds,filter,norm};
}
