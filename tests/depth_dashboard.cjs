/* Test the panel's progressive updates before and after a threshold is exceeded. */
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const page=fs.readFileSync('scripts/nv_dashboard.html','utf8');
const script=page.split('// depth comparison js\n')[1].split('// end depth comparison js')[0];
class Element{
  constructor(){
    this.textContent='';
    this.children=[];
    this.dataset={};
    this.style={};
    this.classList={toggle:()=>{}};
    this.nodes={};
  }
  setAttribute(k,v){this[k]=v}
  addEventListener(k,v){this[k]=v}
  querySelector(sel){return this.nodes[sel] ||= new Element()}
  set innerHTML(s){this.html=s;this.children=[true]}
  get innerHTML(){return this.html}
}
const ids={};
const fields=[...page.matchAll(/\sid="([\w-]+)"/g)].map(m=>m[1]);
for(const id of fields)ids[id]=new Element();
const $=id=>{
  if(/^e13Model\d+$/.test(id))ids[id] ||= new Element();
  assert(ids[id],id+' is missing from the dashboard');
  return ids[id];
};
const buttons=[100,250,500].map(ms=>{let el=new Element();el.dataset.depthDelay=ms;return el});
const sandbox={document:{querySelectorAll:q=>buttons},$,text:(id,t)=>{$(id).textContent=t},num:x=>Number.isFinite(x)?String(x):'—'};
vm.runInNewContext(script,sandbox);
const v={depth_cards_ready:1,depth_v16e8_500h:410,depth_v16e8_b:150e6};
$('e13Tier').value='p';
for (const h of [100,250,500]){
  const key='depth_r'+h;
  for(const [letter,val] of Object.entries({h:550,o:10,c:4,m:523,u:88,x:4,w:400,a:555}))v[key+letter]=val;
}
sandbox.e13Paint(v);
assert.match($('e13DevTable').innerHTML,/410/);
assert.doesNotMatch($('e13DevTable').innerHTML,/undefined|NaN/);
assert.equal($('e13Results').hidden,true);
v.depth_cards_test=1;
sandbox.e13Paint(v);
assert.equal($('e13Results').hidden,false);
assert.match($('e13Sentence').textContent,/0 of 4/);
for(const ms of [100,250,500])for(const size of [16,12,8,6,'6f'])for(const tier of ['p','s','g']){
  const key='depth_'+tier+ms+'_'+size+'_';
  const ok=size===8, base=tier==='p'?528:tier==='s'?515:480;
  const alerts=size===16?13:5, similar=size===12?7:2;
  const data={b:99000000,h:ok?base:base-18,o:alerts,c:similar,e:8,w:445,u:99,x:10,a:540,g:10,d:32};
  v['depth_r'+ms+'n']=10;v['depth_r'+ms+'y']=5;
  if(size!==16){data.n=10;data.y=size===6?6:5}
  if(size===8)data.l=8;
  for(const [letter,val] of Object.entries(data))v[key+letter]=val;
}
v.depth_cards_test=15;
sandbox.e13Paint(v);
assert.match($('e13Sentence').textContent,/8 layers retain/);
assert.match($('e13Coda').textContent,/99.0 MB/);
assert.match($('e13Model12').querySelector('.e13status').textContent,/soundalike/);
assert.match($('e13Model16').querySelector('.e13status').textContent,/ordinary/);
assert.equal($('e13Model6').querySelector('.e13status').textContent,'Within limits');
const old=$('e13Model8').querySelector('.e13rail i');
buttons[0].click();
assert.equal(buttons[0]['aria-pressed'],'true');
assert.match($('e13Tag').textContent,/100 ms/);
assert.match($('e13Listen').href,/#100$/);
assert.equal(old,$('e13Model8').querySelector('.e13rail i'));
$('e13Tier').value='s';
$('e13Tier').change();
assert.match($('e13Sentence').textContent,/35 fewer/);
assert.match($('e13Listen').href,/#100\/strict$/);
assert.equal($('e13Long').hidden,false);
assert.match($('e13Checks').innerHTML,/Yes/);
assert.match($('e13Checks').innerHTML,/No/);
assert.match($('e13Checks').innerHTML,/—/);
assert.doesNotMatch($('e13Checks').innerHTML,/NaN|undefined/);
assert.doesNotMatch($('e13Detail').innerHTML,/NaN|undefined/);
assert.equal($('e13Precision').hidden,true);
for(const ms of [100,250,500])for(const size of [16,12,8,6])for(const tier of ['p','s','g']){
  const prefix='depth_fp'+tier+ms+'_'+size+'_';
  const data={b:size*44e6,h:ms+size,o:size,c:tier==='g'?5:2};
  for(const [letter,val] of Object.entries(data))v[prefix+letter]=val;
}
v.depth_fp_ready=36;
sandbox.e13Paint(v);
assert.equal($('e13Precision').hidden,false);
assert.match($('e13FPScores').innerHTML,/704.0 MB/);
assert.match($('e13FPScores').innerHTML,/× 16 \/ 2/);
assert.match($('e13FPScores').innerHTML,/✓ 8 \/ 2/);
assert.match($('e13FPNote').textContent,/108 against 550/);
buttons[2].click();
assert.match($('e13FPNote').textContent,/508 against 550/);
$('e13Tier').value='g';
$('e13Tier').change();
assert.match($('e13FPNote').textContent,/All four/);
assert.match($('e13Listen').href,/#500\/guard$/);
assert.doesNotMatch($('e13FPScores').innerHTML,/NaN|undefined/);
assert.equal(old,$('e13Model8').querySelector('.e13rail i'));
assert.equal($('e13Speed').hidden,true);
for(const k of ['teacher','d16_e08','d12_e08','d08_e08','d08_e12','d06_e08','d06_e08_half']){
 const key='depth_time_'+k;
 v[key]=k==='teacher'?2:5;
 v[key+'_p95']=12.67;
 v[key+'_long']=k==='teacher'?12:0;
}
for(const k of ['original','tuned','bird','e02'])v['depth_earlier_'+k]=6.32;
v.depth_time_ready=7;
sandbox.e13Paint(v);
assert.equal($('e13Speed').hidden,false);
assert.match($('e13SpeedNote').textContent,/2.50×/);
assert.match($('e13OtherTime').textContent,/6.32×/);
assert.match($('e13Speeds').innerHTML,/12.67<\/td><td>0<\/td>/);
assert.doesNotMatch($('e13Speeds').innerHTML,/NaN|undefined/);
assert.equal(($('e13Speeds').innerHTML.match(/<tr>/g)||[]).length,7);
console.log('Progress, budget flags, delay switching, FP16 comparison, speed and row reuse passed.');

// Optional end-to-end check against the saved selections after a finished run.
if(process.argv.includes('--saved')){
 const root='artifacts/detection/depth/';
 const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
 const actual=read('artifacts/matchbox/naturalvoices/dashboard-results.json').evaluation;
 const a=read(root+'w4/results/summary.json'),b=read(root+'w16/results/summary.json');
 const listener=read(root+'listening.json');
 const extra=read(root+'validation/summary.json');
 assert.equal(actual.depth_fp_ready,36);
 assert.equal(actual.depth_time_ready,7);
 const pick=(set,ms,tier,size)=>set.rows.filter(r=>r.selected&&r.tier===tier&&r.ms===ms&&r.depth===size&&!r.half);
 sandbox.e13Paint(actual);
 for(const [tier,short] of [['primary','p'],['strict','s'],['guard','g']])for(const [i,ms] of [100,250,500].entries()){
   $('e13Tier').value=short;
   $('e13Tier').change();
   buttons[i].click();
   const ref=a.controls[ms].historical;
   assert.equal($('e13Model0').querySelector('.e13hits span').textContent,ref.accepted+' of 938');
   assert.equal($('e13Listen').href.split('#')[1],String(ms)+(tier==='primary'?'':'/'+tier));
   const fpRows=$('e13FPScores').innerHTML.split('<tr>').slice(1);
   assert.equal(fpRows.length,4);
   for(const [j,n] of [16,12,8,6].entries()){
     const m=pick(a,ms,tier,n),p=pick(b,ms,tier,n);
     assert.equal(m.length,1);
     assert.equal(p.length,1);
     const q=m[0].stats, f=p[0].stats;
     const el=$('e13Model'+n);
     assert.equal(el.querySelector('.e13hits span').textContent,q.accepted+' of 938');
     assert.equal(el.querySelector('.e13check small').textContent,q.ordinary+' ordinary · '+q.confusable+' similar');
     assert.equal(el.className,m[0].within?'e13row within':'e13row exceeded');
     assert.equal(el.querySelector('.e13rail em').style.left,100*ref.accepted/938+'%');
     assert(fpRows[j].includes('<td>'+q.accepted+'</td><td>'+f.accepted+'</td>'));
     assert(fpRows[j].includes((p[0].within?'✓ ':'× ')+f.ordinary+' / '+f.confusable));
     const k='depth_'+short+ms+'_'+n+'_';
     for(const [key,set] of [['l','long'],['y','confusable'],['n','ordinary']]){
       const rec=extra.rows.find(r=>r.tag===m[0].tag&&r.ms===ms&&r.tier===tier&&r.set===set);
       assert.equal(actual[k+key],rec.app.stats.extra);
     }
     const record=listener.rows[tier][ms][n];
     assert.equal(record.epoch,m[0].epoch);
     assert.deepEqual(record.benchmark,[q.accepted,q.ordinary,q.confusable]);
   }
   for(const id of ['e13FPNote','e13Coda','e13Extra','e13Timing','e13SpeedNote','e13OtherTime','e13Sentence']){
     assert.doesNotMatch($(id).textContent,/undefined|NaN|Infinity/);
   }
 }
 console.log('All nine saved views agree with both precision reports, new speech controls and the player.');
}
