const nodes=JSON.parse(document.getElementById('nodes').textContent);
const map=document.querySelector('.map'),panel=document.getElementById('details'),body=document.getElementById('details-body');
const KIND={agent:'Done by a model',code:'Plain code',loop:'Repeats until a condition holds',foreach:'Runs once for each item',
parallel:'Runs its steps at the same time',pipeline:'Runs another pipeline',terminal:''};
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function section([title,value,style]){
  let html='<h3>'+esc(title)+'</h3>';
  if(style==='pre')return html+'<pre>'+esc(value)+'</pre>';
  if(style==='code')return html+'<span class="code">'+esc(value)+'</span>';
  if(style==='list')return html+'<ul>'+value.map(v=>'<li>'+esc(v)+'</li>').join('')+'</ul>';
  if(style==='table')return html+'<table>'+value.map(([a,b,c])=>'<tr><td>'+esc(a)+'</td><td><code>'+esc(b)+'</code>'+(c?'<br><small>'+esc(c)+'</small>':'')+'</td></tr>').join('')+'</table>';
  return html+'<p>'+esc(value)+'</p>';
}
function links(title,keys){
  if(!keys.length)return '';
  return '<h3>'+title+'</h3><p class="links">'+keys.map(k=>'<button type="button" data-go="'+esc(k)+'">'+esc(nodes[k].title)+'</button>').join('')+'</p>';
}
function select(key){
  const n=nodes[key];if(!n)return;
  document.querySelectorAll('[data-node]').forEach(el=>{
    const k=el.dataset.node;el.classList.toggle('selected',k===key);
    el.classList.toggle('reads',n.reads.includes(k));el.classList.toggle('readby',n.readBy.includes(k));
  });
  map.classList.add('focus');
  body.innerHTML='<h2>'+esc(n.title)+'</h2><p class="kind kind-'+n.kind+'">'+esc(KIND[n.kind]||'')+'</p>'
    +n.sections.map(section).join('')+links('Reads from',n.reads)+links('Used by',n.readBy);
  panel.hidden=false;history.replaceState(null,'','#'+encodeURIComponent(key));
  const el=document.querySelector('[data-node="'+CSS.escape(key)+'"]');
  if(el)el.scrollIntoView({block:matchMedia('(max-width:760px)').matches?'start':'nearest'});
}
function close(){panel.hidden=true;map.classList.remove('focus');
  document.querySelectorAll('.selected,.reads,.readby').forEach(el=>el.classList.remove('selected','reads','readby'));
  history.replaceState(null,'',location.pathname+location.search);}
document.addEventListener('click',e=>{
  const go=e.target.closest('[data-go]');
  if(go){select(go.dataset.go);document.querySelector('[data-node="'+CSS.escape(go.dataset.go)+'"]')?.focus();return;}
  const el=e.target.closest('[data-node]');if(el){select(el.dataset.node);return;}
  if(!panel.contains(e.target))close();
});
document.getElementById('close').addEventListener('click',close);
document.addEventListener('keydown',e=>{if(e.key==='Escape')close();});
function fromHash(){if(location.hash)select(decodeURIComponent(location.hash.slice(1)));}
addEventListener('hashchange',fromHash);fromHash();
