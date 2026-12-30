// Run with node --test matchbox/tests/dashboard.test.js from the project root.
// No network, private audio, running trainer, or browser required.
const {test} = require('node:test');
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');

function renderHarness(location) {
  const html = fs.readFileSync('scripts/nv_dashboard.html', 'utf8');
  const el = Object.fromEntries(Array.from(html.matchAll(/\bid="(.*?)"/g), m => [
    m[1], {style:{},setAttribute:()=>{},addEventListener:()=>{},classList:{remove:()=>{},add:()=>{},toggle:()=>{}}}
  ]));
  const links = Array.from(html.matchAll(/<a [^>]*?href="(http:\/\/127\.0\.0\.1:[^"]+)"/g), m=>new URL(m[1]));
  const source = html.match(/<script>([\s\S]+)<\/script>/)[1];
  const context = vm.createContext({
    location,
    document: {hidden:true, links, getElementById:id=>el[id], addEventListener:()=>{}, querySelectorAll:()=>[]},
    setInterval:()=>{},
  });
  vm.runInContext(source, context);
  return {el, render:obj=>context.draw(obj), context};
}

test('companion players follow the dashboard host and offline links stay local', () => {
  const online=renderHarness({hostname:'demo.example',protocol:'http:',port:'8767',hash:''});
  const offline=renderHarness();
  assert.ok(online.context.document.links.length >= 5);
  assert.ok(online.context.document.links.every(l=>l.hostname==='demo.example'));
  assert.ok(offline.context.document.links.every(l=>l.hostname==='127.0.0.1'));
});

const run = {
  name:'nv-full',phase:'train',epoch:3,epochs:24,batch:120,batches:766,
  total_steps:19464,completed_steps:1742,batch_size:64,updated:100,
  elapsed:176,history:[{epoch:1,seconds:35,train_loss:.56,dev_loss:.12,dev_frame_f1:.6}]
};
const base = {name:'phonetic',targets:100,full:10,false_per_hour:2.5,score:.1};
const control = {...base,name:'nv-control',full:30,false_per_hour:1.25,score:.3};
const warm = {...base,name:'nv-warm',full:27,false_per_hour:1.4,score:.29};
const page = {
  parts:[],counts:{},results:{},alerts:[],now:100,clips:100,published:{},
  validation:[control,warm,base],retained:{},runs:[
    run, ...['nv-warm','nv-control','nv-first','nv-pilot'].map(name=>({...run,name,phase:'complete'}))
  ]
};

test('20 ms training shows both stages and the batch denominator',()=>{
 const {el,render}=renderHarness();
 const draw=data=>render({...page,results:{evaluation:Object.fromEntries(Object.entries({updated:99,...data}).map(([k,v])=>['c20_'+k,v]))}});
 draw({running:1,online:1,h100:1,phase:2,epoch:2,epochs:7,batch:75,batches:551,done:626,total:3857,all_done:3381,all_total:6612,rate:6.4,loss:0.016});
 assert.match(el.cadenceTitle.textContent,/24 layers/);
 assert.match(el.cadenceStatus.innerHTML,/Epoch 2 of 7 · Batch 75 of 551/);
 assert.match(el.cadenceStatus.innerHTML,/3,381 of 6,612/);
 draw({trained:1,received:1,locked:1,test_passes:2,test_model:2,test_clips:273,test_size:10610});
 assert.match(el.cadenceStatus.innerHTML,/Pass 2 of 2 · 273 of 10,610 clips/);
 assert.doesNotMatch(el.cadenceStatus.innerHTML,/undefined|NaN/);
});

test('20 ms scoring never trades soundalike errors for ordinary errors',()=>{
 const {el,render}=renderHarness();
 const data={updated:99,targets:938,graded:1,ready:1,finished:1};
 for(const grid of [20,10])for(const ms of [100,250,500]){
   for(const key of ['prior','old','slow_primary','thin_primary','fast_primary']){
     const isNew=key==='fast_primary';
     const obj={accepted:isNew?100+grid:100,full:9,open:320,ordinary:isNew?14:18,
       confusable:isNew&&ms===250?10:9,unmatched:3};
     for(const ref of ['prior','old','slow','thin']){
       obj[ref+'_addedPass']=grid+10;obj[ref+'_lostPass']=10;
     }
     for(const [k,v] of Object.entries(obj))data['g'+grid+'_'+ms+'_'+key+'_'+k]=v;
   }
 }
 render({...page,results:{evaluation:Object.fromEntries(Object.entries(data).map(([k,v])=>['c20_'+k,v]))}});
 assert.match(el.cadenceScores.innerHTML,/2 of 3 delays improved within both limits/);
 assert.match(el.cadenceScores.innerHTML,/Over limit/);
 assert.match(el.cadenceScores.innerHTML,/20 gained · 10 lost/);
 assert.match(el.cadenceScores.innerHTML,/Both 90, Gained 20, Lost 10, Neither 818/);
 assert.equal((el.cadenceScores.innerHTML.match(/h\.01/g)||[]).length,938);
 assert.match(el.cadenceScores.innerHTML,/data-window="500" aria-pressed="true"/);
 assert.match(el.hearLink.href,/#listen-500-10-primary$/);
 assert.equal(el.state.textContent,'Complete');
 el.cadenceGrid.value='20';el.cadenceGrid.onchange();
 assert.match(el.hearLink.href,/#listen-500-20-primary$/);
 assert.match(el.cadenceScores.innerHTML,/30 gained · 10 lost/);
 el.cadenceBase.value='thin';el.cadenceBase.onchange();
 assert.match(el.cadenceScores.innerHTML,/every fourth decision/);
 assert.doesNotMatch(el.cadenceScores.innerHTML,/NaN|undefined/);
});

test('The run history fixes edit precision and checks the baseline against the original study',()=>{
 const {context,el}=renderHarness();
 const v={c20_targets:938,tune_targets:938,pilot_final_n:938,
  recovery_ordinary_hours:10,pilot_final_early_fp:3.4,pilot_final_early_near:16};
 for(const ms of [100,250,500]){
   Object.assign(v,{['pilot_final_early_'+ms]:532,['pilot_final_early_full_'+ms]:83,['pilot_final_early_open_'+ms]:299});
   const keys=['nemo','adaptive','verifier','frozen_primary','tuned_primary','tuned_matched'].map(k=>'tune_'+ms+'_'+k);
   for(const prefix of [...keys,'recovery_d'+ms,'c20_g20_'+ms+'_prior','c20_g20_'+ms+'_fast_primary','c20_g10_'+ms+'_fast_primary']){
     const n=prefix.startsWith('c20_g10')?602:prefix.endsWith('fast_primary')?599:589;
     for(const [k,count] of Object.entries({accepted:n,open:123,full:92,ordinary:31,confusable:15}))v[prefix+'_'+k]=count;
   }
   const rows=context.runSeries(v,ms);
   assert.equal(rows.length,9);
   assert.equal(rows[1].get('ordinary'),34);
   assert.equal(rows.at(-1).get('accepted'),599);
   assert.equal(rows.find(r=>r.leader).name,({100:'Adaptive Earlybird',250:'Direct classifier',500:'Staged Nemotron'})[ms]);
 }
 context.acrossRuns({results:{evaluation:v}});
 assert.match(el.acrossRuns.innerHTML,/10 more words on time/);
 assert.match(el.acrossRuns.innerHTML,/Original 20 ms cuts/);
 assert.equal(context.runSeries({...v,c20_g20_250_prior_ordinary:22},250).length,0);
 assert.equal(context.runSeries({...v,pilot_final_n:385},100).length,0);
 assert.equal(context.runSeries({...v,pilot_final_early_fp:3.41},500).length,0);
});

test('Training history separates validation choice from final loss and test scores',()=>{
 const {context}=renderHarness();
 const data={history_size:12,winner:8,all_done:6612,model_clips:30768,minutes:12.916,cost:0.9716129,h100:1};
 for(let i=1;i<=12;i++){
   data['epoch_'+i+'_loss']=i===8?.01504:.00808;
   data['epoch_'+i+'_seconds']=16;
   data['epoch_'+i+'_stage']=i<=5?1:2;
 }
 for(const i of [8,12])for(const ms of [100,250,500]){
   const name='checkpoint_'+i+'_'+ms+'_';
   data[name+'accepted']=i===8?526:418;
   data[name+'ordinary']=9;
   data[name+'confusable']=3;
 }
 const html=context.trainingView(k=>data[k]);
 assert.equal((html.match(/<circle /g)||[]).length,12);
 assert.match(html,/Epoch 8 \/ 12/);
 assert.match(html,/6,612/);
 assert.match(html,/0\.01504/);
 assert.match(html,/764 development targets/);
 assert.match(html,/526[\s\S]*418/);
 assert.doesNotMatch(html,/undefined|NaN/);
});

test('Changing the delay and polling reuse the mounted coverage card',()=>{
 const {el,render,context}=renderHarness();
 const data={...page,results:{evaluation:{c20_updated:99,c20_targets:938,c20_ready:1,c20_finished:1}}};
 render(data);
 const panel=el.cadenceScores;
 assert.match(panel.innerHTML,/id="stageGrid"/);
 // The string-based harness has no HTML parser. Mark the first result as
 // mounted and catch any attempt to replace it on the next render.
 panel.firstElementChild={};
 panel.querySelector=()=>null;
 el.scoreSummary.querySelectorAll=()=>[];
 Object.defineProperty(panel,'innerHTML',{set(){assert.fail('Results were remounted');}});
 const visits=[];
 context.updateCoverage=(stage,d)=>{
   assert.equal(stage,el.stageGrid);
   visits.push(d.ms);
 };
 const tap=ms=>panel.onclick({target:{closest:()=>({dataset:{window:String(ms)}})}});
 tap(100);
 tap(250);
 render(data);
 tap(500);
 assert.deepEqual(visits,[100,250,250,500]);
 assert.match(el.hearLink.href,/#listen-500-10-primary$/);
});

test('Coverage transitions keep every dot present, even when reversed mid-flight',()=>{
 const {context}=renderHarness();
 const dots=context.lattice(938);
 const whole=dots.path(0,938);
 const frame=(both,accepted,lost,alerts)=>context.scoreFrame({
   shares:both,lost,prev:()=>alerts+1,now:k=>k==='accepted'?accepted:alerts
 },938);
 const short=frame(48,156,54,16),long=frame(638,700,103,23);
 const turn=context.betweenScores(long,short,.37);
 assert.ok(turn[1]>short[1]&&turn[1]<long[1]);
 for(const [from,to] of [[long,short],[turn,long]]){
   for(let step=0;step<=20;step++){
     const frame=context.betweenScores(from,to,step/20);
     const [both,accepted,end,total]=frame;
     assert.ok(0<=both&&both<=accepted&&accepted<=end&&end<=total);
     assert.equal(total,938);
     assert.equal(dots.path(0,both)+dots.path(both,accepted)+dots.path(accepted,end)+dots.path(end,total),whole);
     if(step===0)assert.deepEqual(frame,from);
     if(step===20)assert.deepEqual(frame,to);
   }
 }
});

test('Legend highlights preserve the original grid and explain a miss',()=>{
 const {context}=renderHarness();
 const keys=['gained','missed'].map(focus=>({dataset:{focus,hint:focus+' explanation'},setAttribute:(k,v)=>{states[focus]=v;}}));
 const states={},hint={};
 const board={dataset:{emphasis:''},querySelectorAll:()=>keys,querySelector:()=>hint};
 const select=k=>context.document.getElementById('cadenceScores').onclick({target:{closest:()=>({...k,closest:()=>board})}});
 select(keys[1]);
 assert.deepEqual(states,{gained:'false',missed:'true'});
 assert.equal(hint.textContent,'missed explanation');
 select(keys[1]);
 assert.equal(board.dataset.emphasis,'');
 assert.match(hint.textContent,/One dot per target word/);
});

test('20 ms playback and offset checks keep their own baselines',()=>{
 const {el,render}=renderHarness();
 const data={updated:99,ready:1,trained:1,received:1,graded:1,live_ready:1,offsets_ready:1,finished:1,story:1};
 for(const ms of [100,250,500]){
   const stem='g10_'+ms+'_';
   for(const [role,n,fp] of [['prior',100,9],['slow_primary',105,14],['fast_primary',122,11]]){
     const entry={accepted:n,full:25,open:221,ordinary:fp,confusable:2,unmatched:2,
       prior_addedPass:42,prior_lostPass:20,slow_addedPass:27,slow_lostPass:10};
     for(const [k,v] of Object.entries(entry))data[stem+role+'_'+k]=v;
   }
   for(const [role,n] of [['prior',55],['primary',49]]){
     for(const [k,v] of Object.entries({accepted:n,open:42,ordinary:1,confusable:1,p50:8,p99:29}))
       data['live_10_'+ms+'_'+role+'_'+k]=v;
   }
   data['offsets_10_'+ms+'_all']=75;
   for(const shift of [0,20,40,60])for(const [k,v] of Object.entries({accepted:122-shift,ordinary:11,confusable:2}))
     data['offsets_10_'+ms+'_'+shift+'_'+k]=v;
 }
 render({...page,results:{evaluation:Object.fromEntries(Object.entries(data).map(([k,v])=>['c20_'+k,v]))}});
 el.cadenceBase.value='slow';el.cadenceBase.onchange();
 const text=el.cadenceScores.innerHTML;
 assert.match(text,/0 of 3 delays improved/);
 assert.match(text,/55 → 49 \/ 116/);
 assert.match(text,/11\/2/);
 assert.match(text,/>75</);
 assert.match(text,/8772/);
 assert.doesNotMatch(text,/undefined|NaN/);
});

test('Earlybird follow-up keeps the completed primary benchmark visible',()=>{
 const {el,render}=renderHarness();
 const draw=data=>render({...page,results:{evaluation:Object.fromEntries(Object.entries({updated:99,finished:1,trained:1,received:1,...data}).map(([k,v])=>['c20_'+k,v]))}});
 draw({bird_shift:1,bird_done:1024,bird_size:42440,bird_shift_pct:.024,bird_left:360});
 assert.match(el.cadenceTitle.textContent,/Earlybird/);
 assert.match(el.cadenceStatus.innerHTML,/Four recording offsets/);
 assert.match(el.cadenceStatus.innerHTML,/Both models are frozen/);
 draw({bird_serial:1,bird_verified:10,bird_selected:25});
 assert.match(el.cadenceStatus.innerHTML,/10 of 25 clips/);
 draw({bird_serial:0,bird_shift:0});
 assert.equal(el.cadenceStatus.innerHTML,'');
});

test('Matched Earlybird offsets use two separate alert comparisons on each recording',()=>{
 const {el,render}=renderHarness();
 const data={updated:99,ready:1,trained:1,received:1,graded:1,bird_paired:1,finished:1};
 for(const ms of [100,250,500])for(const role of ['prior','fast_primary']){
   const stem='g10_'+ms+'_'+role+'_';
   for(const key of ['ordinary','accepted','unmatched','open','full','confusable','prior_addedPass','prior_lostPass'])data[stem+key]=1;
 }
 for(const [role,a] of [['primary',150],['adaptive',100]]){
   data['bird_10_'+role+'_all']=a-20;
   for(const p of [0,20,40,60])for(const [k,v] of Object.entries({accepted:a,ordinary:12,confusable:4}))data['bird_10_'+role+'_'+p+'_'+k]=v;
 }
 data.bird_10_primary_20_ordinary=13;
 data.bird_10_primary_40_confusable=5;
 render({...page,results:{evaluation:Object.fromEntries(Object.entries(data).map(([k,v])=>['c20_'+k,v]))}});
 const panel=el.cadenceScores.innerHTML.split('Earlybird on the same offsets')[1];
 assert.equal((panel.match(/Over limit/g)||[]).length,2);
 assert.equal((panel.match(/Improved/g)||[]).length,2);
 assert.match(panel,/80 → 130/);
 assert.doesNotMatch(panel,/NaN|undefined/);
});

test('Nemotron distinguishes upload, encoder updates and replay',()=>{
 const {el,render}=renderHarness();
 const draw=vals=>render({...page,results:{evaluation:Object.fromEntries(Object.entries({updated:95,...vals}).map(([k,v])=>['tune_'+k,v]))}});
 draw({upload:1,prepare_train:30768,prepare_train_total:30768,transferred:4e9,bytes:5.15e9});
 assert.match(el.tuneProgress.innerHTML,/4.00 of 5.15 GB/);
 draw({running:1,online:1,verified:1,h100:1,phase:2,epoch:3,epochs:7,batch:105,batches:427,done:959,total:2989,loss:.04321});
 assert.match(el.tuneTitle.textContent,/Fine-tuning Nemotron/);
 assert.match(el.tuneProgress.innerHTML,/Epoch 3 of 7 · Batch 105 of 427/);
 assert.match(el.tuneProgress.innerHTML,/0.0432/);
 draw({running:1,trained:1,received:1,locked:1,test_clips:30,test_size:10610});
 assert.match(el.tuneProgress.innerHTML,/30 of 10,610 clips/);
 assert.doesNotMatch(el.tuneProgress.innerHTML,/NaN|undefined|training batches/);
 draw({running:1,received:1,graded:1,stream_total:14504,stream_index:2,stream_models:2,stream_done:7252,test_size:10610});
 assert.match(el.tuneProgress.innerHTML,/Model 2 of 2 · 7,252 of 14,504 audio updates/);
 assert.match(el.tuneProgress.innerHTML,/75(\.0)?%/);
});

test('tuning compares paired gains and enforces both negative groups',()=>{
 const {el,render}=renderHarness();
 const data={updated:99,targets:938,graded:1,ready:1,finished:1,player:1,grid_after:597,grid_prior:589,grid_before:582,grid_base:589,grid_lower:-6.16,grid_upper:6.73};
 Object.assign(data,{grid_service_tuned:531.37,grid_service_base:520.14,grid_ready20:0.3});
 for(const ms of [100,250,500]){
   for(const tag of ['','strict_']){
     for(const [k,v] of Object.entries({accepted:56,open:42,words:116,p50:16,p99:60,ordinary:tag?1:2,confusable:1,controlMS:1540}))data['live_'+ms+'_'+tag+k]=v;
   }
   data['live_'+ms+'_prior_accepted']=59;
   data['live_'+ms+'_prior_open']=48;
   data['live_'+ms+'_prior_ordinary']=1;
   data['live_'+ms+'_prior_confusable']=1;
   data['live_'+ms+'_prior_controlMS']=1200;
   for(const model of ['prior','tuned_primary','frozen_strict','tuned_strict']){
     const base=model==='prior'||model==='frozen_strict';
     const counts={accepted:base?100:130,full:20,open:299,ordinary:base?15:12,confusable:base?9:ms===100&&model==='tuned_primary'?10:8,unmatched:5,ordinaryMS:1000,confusableMS:1800};
     for(const [k,v] of Object.entries(counts))data[ms+'_'+model+'_'+k]=v;
   }
   for(const key of ['primary_prior','strict_frozen']){
    data[ms+'_'+key+'_addedPass']=35;data[ms+'_'+key+'_lostPass']=5;
   }
 }
 render({...page,results:{evaluation:Object.fromEntries(Object.entries(data).map(([k,v])=>['tune_'+k,v]))}});
 assert.match(el.tuneResults.innerHTML,/2 of 3 delays improved/);
 assert.match(el.tuneResults.innerHTML,/35 newly on time · 5 lost/);
 assert.match(el.tuneResults.innerHTML,/Over limit/);
 assert.match(el.tuneResults.innerHTML,/597 vs 589/);
 assert.match(el.tuneResults.innerHTML,/531.4 tuned vs 520.1 previous/);
 assert.match(el.tuneResults.innerHTML,/59 → 56/);
 assert.match(el.tuneResults.innerHTML,/48 → 42/);
 assert.match(el.tuneResults.innerHTML,/<td class="warn">1 → 2<\/td>/);
 assert.match(el.tuneResults.innerHTML,/1\.20 → 1\.54 s/);
 assert.doesNotMatch(el.tuneResults.innerHTML,/NaN|undefined/);
 assert.ok(!el.tuneOptions.hidden&&!el.tuneAudio.hidden);
 el.tuneBase.value='frozen';el.tunePolicy.value='strict';el.tuneBase.onchange();
 assert.match(el.tuneResults.innerHTML,/3 of 3 delays improved/);
 assert.doesNotMatch(el.tuneResults.innerHTML,/597 vs 589/);
 assert.doesNotMatch(el.tuneResults.innerHTML,/59 → 56|Timing check/);
 assert.doesNotMatch(el.tuneResults.innerHTML,/NaN|undefined|Over limit/);
});

test('recovery separates preflight, training and local replay',()=>{
 const {el,render}=renderHarness();
 const draw=vals=>render({...page,results:{evaluation:Object.fromEntries(Object.entries({updated:95,...vals}).map(([key,v])=>['recovery_'+key,v]))}});
 draw({cached:13,cache_total:28});
 assert.match(el.recTitle.textContent,/Waiting/);
 assert.match(el.recSteps.innerHTML,/Inference only/);
 draw({preflight:1,cuda:1,uploading:1,uploaded:1e9,bytes_total:5e9});
 assert.match(el.recSteps.innerHTML,/1.00 of 5.00 GB/);
 draw({job:2,jobs:8,epoch:7,epochs:12,batch:199,batches:500,done:9199,total:48000,loss:0.0344});
 assert.match(el.recSummary.textContent,/Epoch 7 of 12 · Batch 199 of 500/);
 assert.match(el.recSteps.innerHTML,/9,199 of 48,000/);
 assert.match(el.recSteps.innerHTML,/0.0344/);
 draw({trained:1,done:48000,locked:1});
 assert.match(el.recTitle.textContent,/locked detectors/);
 draw({trained:1,done:43491,locked:1,cache_total:10610,cached:10610,test_scored:2,test_scored_total:10,test_checkpoint_clip:5500});
 assert.match(el.recSteps.innerHTML,/Checkpoint 3 of 10 · 5,500 of 10,610 clips/);
 draw({trained:1,locked:1,preview_250_open:225,preview_250_d_rescued:45,preview_250_d_newOpen:16,preview_250_accepted:550,preview_250_d_netPass:-1,preview_250_d_ordinary:-2,preview_250_d_confusable:1});
 assert.match(el.recScores.innerHTML,/225 fully audible/);
 assert.match(el.recScores.innerHTML,/550 covered by the first-sound rule \(-1\)/);
 assert.match(el.recScores.innerHTML,/False alerts · -2 ordinary \/ \+1 similar/);
 assert.doesNotMatch(el.recScores.innerHTML,/500 ms/);
 draw({trained:1,done:43491,locked:1,probe_job:3,probe_bytes_total:2800,probe_done:250,probe_total:42000,probe_epoch:2,probe_batch:250,probe_batches:500});
 assert.match(el.recSteps.innerHTML,/Nemotron layer 24/);
 assert.match(el.recSteps.innerHTML,/Run 3 of 7 · Epoch 2 of 12 · Batch 250 of 500/);
});

test('Verifier reports gross and net saves and treats either false alert increase as a failure',()=>{
 const {el,render}=renderHarness();
 const values={updated:98,trained:1,listen:1,finished:1,test_clips:10610,targets:938,ordinary_hours:9.25,confusable_hours:1.7,
  speed:23.2,mac_s:88.6,modal_s:3.8,upload_s:376,layers_ready:1,layer_progress:3500,layer_total:14504,projected:1};
 for(const ms of [100,250,500]){
  for(const key of ['eb','nm','v','a','g','p','w','d','pair','f_middle','f_final','f_both','f_sound','f_cross','f_combined']){
   Object.assign(values,{[key+ms+'_ordinary']:key==='v'?7:8,[key+ms+'_confusable']:key==='v'?5:4,[key+ms+'_full']:4,
    [key+ms+'_accepted']:key==='f_middle'?521:201,[key+ms+'_open']:213});
   for(const base of ['eb','nm']){
    const prefix=key+ms+'_'+base+'_';
    Object.assign(values,{[prefix+'rescued']:base==='eb'?14:5,[prefix+'lost']:6,[prefix+'pass']:2});
   }
  }
 }
 render({...page,results:{evaluation:Object.fromEntries(Object.entries(values).map(([k,v])=>['recovery_'+k,v]))}});
 assert.equal(el.recAudio.hidden,false);
 assert.equal(el.recOptions.hidden,false);
 assert.match(el.recScores.innerHTML,/8 fewer fully audible/);
 assert.match(el.recScores.innerHTML,/14 partly or fully muted · 6 newly missed/);
 assert.match(el.recScores.innerHTML,/More false alerts · -1 ordinary \/ \+1 similar/);
 assert.match(el.recScores.innerHTML,/521<br>/);
 assert.match(el.recScores.innerHTML,/23.2×/);
 assert.match(el.recSteps.innerHTML,/3,500 of 14,504 audio blocks/);
 assert.match(el.recScores.innerHTML,/Both layers at recorded speed/);
 assert.doesNotMatch(el.recScores.innerHTML,/undefined|NaN/);
 el.recBase.value='nm';
 el.recBase.onchange();
 assert.match(el.recScores.innerHTML,/1 more fully audible/);
 el.recPolicy.value='g';
 el.recPolicy.onchange();
 assert.match(el.recScores.innerHTML,/No increase · 0 ordinary \/ 0 similar/);
 assert.match(el.recScores.innerHTML,/Stricter development limits/);
 el.recPolicy.value='d';
 el.recPolicy.onchange();
 assert.match(el.recScores.innerHTML,/Both heads vote/);
 el.recPolicy.value='w';
 el.recPolicy.onchange();
 assert.match(el.recScores.innerHTML,/Wait one extra update/);
 Object.assign(values,{continuous_complete:1,continuous_choices:1,cont_service:56,cont_fixed:58,cont_steps:14504,cont_late:922,mean_speed:19.4485});
 Object.assign(values,{nm250_unmatched:16,d250_unmatched:18,w250_unmatched:14});
 for(const ms of [100,250,500]){
  for(const key of ['eb','nm','v','a','g','p','w','d','pair']){
   Object.assign(values,{['cont_'+key+ms+'_accepted']:key==='pair'?51:key==='w'?46:59,['cont_'+key+ms+'_open']:key==='w'?45:42});
  }
 }
 render({...page,results:{evaluation:Object.fromEntries(Object.entries(values).map(([k,v])=>['recovery_'+k,v]))}});
 assert.match(el.recScores.innerHTML,/19.4× using the Mac/);
 assert.match(el.recScores.innerHTML,/922 of 14,504 updates/);
 assert.match(el.recScores.innerHTML,/without queueing gives 56, or 58/);
 assert.match(el.recScores.innerHTML,/Wait<\/td><td>46 \/ 45/);
 assert.match(el.recScores.innerHTML,/-2 unmatched alerts in clips with target words/);
 assert.doesNotMatch(el.recSteps.innerHTML,/3,500 of 14,504 audio blocks/);
 el.recPolicy.value='d';
 el.recPolicy.onchange();
 assert.match(el.recScores.innerHTML,/Direct<\/td><td>59 \/ 42/);
 assert.match(el.recScores.innerHTML,/\+2 unmatched alerts in clips with target words/);
 assert.doesNotMatch(el.recScores.innerHTML,/undefined|NaN|46 \/ 45/);
});

test('Shows local stages, minibatches, dev epochs and timed test scores separately',()=>{
  const {el,render}=renderHarness();
  render(page);
  assert.equal(el.birdPilot.hidden,true);
  const d={pilot_stage:4,pilot_done:1200,pilot_total:2400,pilot_stamp:99,pilot_batch:11,pilot_batches:24,pilot_eta:79,pilot_clips:200};
  render({...page,results:{evaluation:d}});
  assert.equal(el.pilotPercent.textContent,'50.0%');
  assert.match(el.pilotSteps.textContent,/200 clips saved/);
  Object.assign(d,{pilot_stage:6,pilot_epoch:4,pilot_epochs:12,pilot_kind:0,pilot_run:1,pilot_runs:1,pilot_dev_n:764,pilot_r1_epoch:2,pilot_r1_100:13,pilot_r1_250:387,pilot_r1_500:552,pilot_r1_fp:2.46});
  render({...page,results:{evaluation:d}});
  assert.match(el.pilotSteps.textContent,/Epoch 4 of 12 · Batch 11 of 24/);
  assert.match(el.pilotNumbers.innerHTML,/1 \/ 2/);
  assert.match(el.pilotNumbers.innerHTML,/Nemotron/);
  assert.match(el.pilotNumbers.innerHTML,/50.7%/);
  Object.assign(d,{pilot_r1_calibrated:1,pilot_r1_variant:0,pilot_runs:2,pilot_r2_variant:1,pilot_r2_epoch:1,pilot_r2_100:0,pilot_r2_250:254,pilot_r2_500:532,pilot_r2_fp:2.46});
  render({...page,results:{evaluation:d}});
  assert.match(el.pilotNumbers.innerHTML,/Joint 1 \/ 2 ✓/);
  assert.match(el.pilotNumbers.innerHTML,/Later 2 \/ 1/);
  Object.assign(d,{pilot_stage:10,pilot_final_n:938,pilot_final_early_250:469,pilot_final_nemo_250:387});
  render({...page,results:{evaluation:d}});
  assert.match(el.pilotNumbers.innerHTML,/Test · 938/);
  assert.match(el.pilotNumbers.innerHTML,/50.0%/);
  assert.match(el.pilotNumbers.innerHTML,/41.3%/);
  Object.assign(d,{pilot_final_early_compute:4.22,pilot_final_nemo_compute:9.31,pilot_final_run:1,pilot_final_tuned_250:566,pilot_final_fp_250:3.71});
  render({...page,results:{evaluation:d}});
  assert.match(el.pilotNumbers.innerHTML,/4.22 ms/);
  assert.match(el.pilotNumbers.innerHTML,/Adaptive end/);
  assert.match(el.pilotNumbers.innerHTML,/60.3%/);
  assert.match(el.pilotNumbers.innerHTML,/3.71/);
  Object.assign(d,{pilot_paired_n:116,pilot_reference_ms:15.76,pilot_queue80_ms:4,pilot_paced40_ms:6,pilot_queue80_250:58});
  render({...page,results:{evaluation:d}});
  assert.match(el.pilotNumbers.innerHTML,/Continuous · 116 words/);
  assert.match(el.pilotNumbers.innerHTML,/Queue 80/);
  assert.match(el.pilotNumbers.innerHTML,/Paced 40/);
  assert.match(el.pilotNumbers.innerHTML,/15.76/);
  assert.doesNotMatch(el.pilotNumbers.innerHTML,/undefined|NaN/);
});

test('Local verification preserves the locked scores and needs no audio in the snapshot',()=>{
  const {el,render}=renderHarness();
  const d={pilot_stage:10,pilot_done:10610,pilot_total:10610,pilot_port_stamp:99,pilot_port_count:250,
    pilot_port_total:1000,pilot_port_diff:2,pilot_final_n:938,pilot_final_early_250:469};
  render({...page,results:{evaluation:d}});
  assert.equal(el.pilotAudio.hidden,true);
  assert.match(el.pilotCheck.textContent,/25.0%.*250 .*1,000.*2 with different alerts/);
  assert.match(el.pilotNumbers.innerHTML,/469 · 50.0%/);
  d.pilot_port_count=1000;
  render({...page,results:{evaluation:d}});
  assert.match(el.pilotCheck.textContent,/check · complete/);
  assert.match(el.pilotCount.textContent,/10,610 clips/);
});

test('Other speech is a separate fixed-cost check with control-only narration',()=>{
  const {el,render}=renderHarness();
  const d={pilot_stage:10,pilot_done:10610,pilot_total:10610,pilot_final_n:938,pilot_final_early_250:532};
  for(const set of ['interviews','cv_adapt','calls','libri']){
    const k='pilot_other_'+set+'_';
    d[k+'n']=set==='libri'?0:42;
    d[k+'hours']=2.559;
    for(const method of ['early','nemo']){
      d[k+method+'_fp']=1.356;
      if(d[k+'n']){
        d[k+method+'_accepted']=11;
        d[k+method+'_playOpen']=8;
      }
    }
  }
  render({...page,results:{evaluation:d}});
  const result=el.pilotNumbers.innerHTML;
  assert.match(result,/Other speech · 250 ms/);
  assert.match(result,/11 covered.*8 uncut/);
  assert.match(result,/Narration.*Clean only.*1.36 false/);
  assert.match(result,/532 · 56.7%/);
  assert.doesNotMatch(result,/undefined|NaN/);
});

test('The pilot selector updates isolated coverage without re-labelling the continuous test',()=>{
  const {el,render}=renderHarness();
  const d={
    pilot_stage:10,pilot_done:10610,pilot_total:10610,pilot_final_n:938,pilot_final_run:5,
    pilot_final_early_250:469,pilot_final_nemo_250:387,
    pilot_final_early_full_250:100,pilot_final_nemo_full_250:10,
    pilot_final_fixed_250:420,pilot_final_tuned_250:511,
    pilot_final_fixed_full_250:42,pilot_final_tuned_full_250:124,
    pilot_final_similar_250:21,pilot_final_fp_250:3,
    pilot_final_shared:654,pilot_final_delta:-81,pilot_paired_n:116,
    pilot_paced80_250:58,pilot_paced80_ms:4.5,pilot_paced80_open250:44,pilot_reference_open250:28,
    pilot_final_early_compute:4,pilot_final_early_open_250:140,pilot_final_nemo_open_250:95,
    pilot_final_early_played_250:92000,pilot_final_nemo_played_250:82000
  };
  render({...page,results:{evaluation:d}});
  assert.equal(el.pilotMode.hidden,false);
  assert.match(el.pilotCount.textContent,/10,610 clips/);
  assert.match(el.pilotNumbers.innerHTML,/82 more words/);
  assert.match(el.pilotNumbers.innerHTML,/81 ms earlier/);
  assert.match(el.pilotNumbers.innerHTML,/469 · 50.0%/);
  assert.match(el.pilotNumbers.innerHTML,/remained fully audible/);
  assert.match(el.pilotNumbers.innerHTML,/92.00 s/);
  assert.match(el.pilotNumbers.innerHTML,/82.00 s/);
  el.pilotRule.value='strict';
  el.pilotRule.onchange();
  assert.match(el.pilotNumbers.innerHTML,/90 more words/);
  assert.match(el.pilotNumbers.innerHTML,/100 · 10.7%/);
  assert.match(el.pilotNumbers.innerHTML,/13.2%/);
  assert.match(el.pilotNumbers.innerHTML,/50.0%/);
  assert.match(el.pilotNumbers.innerHTML,/First sound allowed/);
  assert.doesNotMatch(el.pilotNumbers.innerHTML,/469 · 50.0%|undefined|NaN/);
  assert.equal(el.pilotSweep.hidden,true);
  for(let ms=50;ms<=500;ms+=25)for(const name of ['early','nemo']){
    d['pilot_final_curve_'+name+'_accepted_'+ms]=ms;
    d['pilot_final_curve_'+name+'_full_'+ms]=ms/5;
    d['pilot_final_curve_'+name+'_open_'+ms]=600-ms;
  }
  el.pilotRule.onchange();
  assert.equal(el.pilotSweep.hidden,false);
  assert.equal(el.pilotDelayValue.textContent,'250 ms');
  assert.match(el.pilotChart.innerHTML,/Earlybird 50 · 5.3%/);
  el.pilotDelay.value='175';
  el.pilotDelay.oninput();
  assert.match(el.pilotChart.innerHTML,/Nemotron 35 · 3.7%/);
  el.pilotRule.value='first';
  el.pilotRule.onchange();
  assert.match(el.pilotChart.innerHTML,/Earlybird 175 · 18.7%/);
  assert.match(el.pilotCurveDelta.textContent,/At 175 ms/);
  assert.match(el.pilotCurveDelta.textContent,/425 fully audible/);
  assert.doesNotMatch(el.pilotChart.innerHTML,/undefined|NaN/);
});

test('Earlybird shows evaluation progress and keeps the two test populations separate',()=>{
  const {el,render}=renderHarness();
  render(page);
  assert.equal(el.birdPanel.hidden,true);
  const evaluation={eb_stage:3,eb_done:60,eb_total:240,eb_batch:3,eb_batches:12,
    eb_clips:90,eb_totalClips:360,eb_eta:450,eb_stamp:100,eb_paired_n:116,eb_corpus_n:938};
  for (const sample of ['paired','corpus'])for(const name of ['earlybird','nemotron']){
    const prefix='eb_'+sample+'_'+name+'_';
    for(const ms of [100,250,500]){
      evaluation[prefix+ms+'_first']=24;
      evaluation[prefix+ms+'_strict']=8;
    }
    evaluation[prefix+'latency']=300;
    evaluation[prefix+'hits']=77;
    evaluation[prefix+'false']=1.25;
  }
  render({...page,results:{evaluation}});
  assert.equal(el.birdPanel.hidden,false);
  assert.equal(el.birdPercent.textContent,'25.0%');
  assert.match(el.birdDone.textContent,/Batch 3 \/ 12/);
  assert.match(el.birdResults.innerHTML,/116 target words/);
  assert.match(el.birdResults.innerHTML,/938 target words/);
  assert.match(el.birdResults.innerHTML,/24 · 20.7%/);
  el.birdScore.value='strict';
  el.birdScore.onchange();
  assert.match(el.birdResults.innerHTML,/8 · 6.9%/);
  assert.doesNotMatch(el.birdResults.innerHTML,/NaN|undefined|24 ·/);
  render({...page,results:{evaluation:{...evaluation,eb_stage:5}}});
  assert.match(el.birdStatus.textContent,/paused/);
  assert.equal(el.birdEstimate.textContent,'Verified subset');
  assert.match(el.birdStage.textContent,/Comparison complete/);
});

test('Shows current batch, same-sample outcomes and progress across the six planned runs',()=>{
  const {el,render}=renderHarness();
  render(page);
  assert.equal(el.experimentCount.textContent,'2 of 6 trained');
  assert.equal(el.tested.textContent,'2 of 6 scored');
  assert.equal(el.focusValue.textContent,'30.0%');
  assert.match(el.delta.textContent,/20 more words/);
  assert.match(el.delta.textContent,/1.25 fewer/);
  assert.match(el.summary.textContent,/Batch 120 of 766/);
  assert.match(el.trials.innerHTML,/Retuned/);
  assert.match(el.trials.innerHTML,/Control ★/);
  assert.match(el.trials.innerHTML,/Planned/);
  assert.equal((el.segments.innerHTML.match(/<span/g)||[]).length,6);
  assert.doesNotMatch(el.run.innerHTML,/NaN|Validation loss/);
  assert.match(el.lossPlot.innerHTML,/Validation loss/);
  el.select.value='nv-pilot';
  el.select.onchange();
  assert.match(el.from.textContent,/1,888/);
  assert.match(el.summary.textContent,/Batch 120 of 766/);
  assert.equal(el.focusValue.textContent,'30.0%');
});

test('Shows measured 500 ms deadlines and rendered coverage separately from estimated input time',()=>{
 const {el,render}=renderHarness();
 const v={phase:9,done:70,total:100,field_set:1,field_model:1,batch:15,batches:20,
   test_nemo80_hits:8,test_offline_targets:12,test_matchbox_timed_targets:10,
   replay_1_hours:1.1,replay_1_clips:20,replay_1_int4_rtf:.125,replay_1_int4_prefill50:65,replay_1_int4_prefill95:82};
 for (const [id, n] of [['stagedtext',7],['balanced',6]]){
   const row={timed_targets:10, by500:n,by250:1, clean_rate:1.3, clean_alarms:5, clean_hours:4,
     median:350, timed_hits:8,full:n-1,partial:1,missed:10-n,ordinary_muted_seconds_per_hour:1.22};
   for(const [k,x] of Object.entries(row))v['replay_1_int4_'+id+'_'+k]=x;
 }
 const data=()=>({...page,results:{evaluation:Object.fromEntries(Object.entries(v).map(([k,n])=>['detection_'+k,n]))}});
 render(data());
 assert.equal(el.replayFocus.hidden,false);
 assert.equal(el.liveSetting.value,'stagedtext');
 assert.match(el.liveMetric.textContent,/7 of 10/);
 assert.equal(el.liveFraction.textContent,'70.0%');
 assert.match(el.editNote.textContent,/6 words covered in full/);
 assert.match(el.prefillNote.textContent,/65.0 ms/);
 assert.match(el.liveComparison.innerHTML,/8.0×/);
 assert.match(el.liveComparison.innerHTML,/<td>4-bit<\/td><td>7<\/td><td>6<\/td><td>1.30<\/td><td>8.0×<\/td>/);
 assert.equal(el.heardNote.hidden,true);
 assert.equal(el.liveWeights.hidden,true);
 assert.equal(el.phoneWindow.hidden,true);
 assert.equal(el.whyLate.hidden,true);
 assert.equal(el.generalization.hidden,true);
 Object.assign(v,{replay_5_int4_stagedtext_timed_targets:3,replay_5_int4_stagedtext_by500:1,
   replay_5_int4_stagedtext_full:0,replay_5_int4_stagedtext_clean_rate:2.75,
   replay_6_int4_stagedtext_timed_targets:0,replay_6_int4_stagedtext_clean_rate:0});
 Object.assign(v,{playback_complete:1,playback_stagedtext_recognized_before:9,playback_stagedtext_still_recognized:0,
   replay_1_int4_source_speed:6.95,replay_1_int4_stagedtext_by100:0,
   replay_1_int4_stagedtext_reason_on_time:7,replay_1_int4_stagedtext_reason_input_late:2,
   replay_1_int4_stagedtext_reason_no_compute_time:1,replay_1_int4_stagedtext_reason_compute_or_queue:0});
 render(data());
 assert.equal(el.whyLate.hidden,false);
 assert.equal(el.generalization.hidden,false);
 assert.match(el.sourceRows.innerHTML,/Calls<\/td><td>1 \/ 3<\/td><td>0<\/td><td>2.75/);
 assert.match(el.sourceRows.innerHTML,/Audiobooks<\/td><td>—<\/td><td>—<\/td><td>0.00/);
 assert.match(el.liveComparison.innerHTML,/7.0×/);
 assert.equal(el.heardNote.hidden,false);
 assert.match(el.heardNote.textContent,/0 of 9/);
 assert.match(el.liveBudget.textContent,/0 were caught in under 100 ms, 1 by 250 ms and 7 by 500 ms/);
 assert.match(el.lateCounts.innerHTML,/Processing or backlog<\/td><td>0/);
 assert.match(el.lateCounts.innerHTML,/more than 500 ms of audio<\/td><td>2/);
 Object.assign(v,{phone_aligned:9,phone_targets:10});
 for(const ms of [99,100,250,500]){
   const k='phone_int4_stagedtext_'+ms+'_';
   for(const [label,val] of Object.entries({full:2,first_only:2,accepted:4,f_full:1,
     f_accepted:3,f_targets:6,minus40:3,plus40:5}))v[k+label]=val;
 }
 render(data());
 assert.equal(el.phoneWindow.hidden,false);
 assert.match(el.phoneTable.innerHTML,/250 ms<\/td><td>2<\/td><td>\+2<\/td><td>40.0%/);
 assert.match(el.phoneEvidence.textContent,/from 1 to 3 of 6/);
 assert.match(el.phoneEvidence.textContent,/30.0% to 50.0%/);
 assert.equal(el.phoneListening.hidden,true);
 Object.assign(v,{opening_250_reference:2,opening_250_recognized_before:2,opening_250_still_recognized:0});
 render(data());
 assert.equal(el.phoneListening.hidden,false);
 assert.match(el.phoneListening.textContent,/identified 0 of the 2/);
 Object.assign(v,{opening_250_f_recognized_before:1,opening_250_other_recognized_before:1,
   opening_250_f_still_recognized:0,opening_250_other_still_recognized:0});
 render(data());
 assert.match(el.phoneListening.textContent,/0 of 1 starting with .f. and 0 of 1 with other sounds/);
 for(const [k,n] of Object.entries(v))if(k.includes('_int4_'))v[k.replace('_int4_','_teacher_')]=n;
 Object.assign(v,{replay_1_teacher_stagedtext_by500:8,replay_1_teacher_stagedtext_full:7,
   replay_1_teacher_source_speed:5.3,replay_5_teacher_stagedtext_by500:2});
 render(data());
 assert.equal(el.liveWeights.hidden,false);
 el.liveWeights.value='teacher';el.liveWeights.onchange();
 assert.match(el.liveComparison.innerHTML,/<td>FP16<\/td><td>8<\/td><td>7<\/td><td>1.30<\/td><td>5.3×<\/td>/);
 assert.match(el.liveMetric.textContent,/8 of 10 on time · FP16/);
 assert.equal(el.heardNote.hidden,true);
 assert.equal(el.phoneListening.hidden,true);
 assert.match(el.sourceRows.innerHTML,/Calls<\/td><td>2 \/ 3/);
 assert.match(el.liveBudget.textContent,/FP16/);
 render(data());
 assert.equal(el.liveWeights.value,'teacher');
 el.liveWeights.value='int4';el.liveWeights.onchange();
 assert.equal(el.heardNote.hidden,false);
 assert.equal(el.phoneListening.hidden,false);
 el.detAllowance.checked=true;el.detDelay.value='250';el.detDelay.onchange();
 assert.equal(el.liveFraction.textContent,'70.0%');
 el.liveSetting.value='balanced';el.liveSetting.onchange();
 assert.equal(el.liveFraction.textContent,'60.0%');
 assert.equal(el.phoneWindow.hidden,true);
 assert.equal(el.phoneListening.hidden,true);
 assert.equal(el.heardNote.hidden,true);
 assert.equal(el.whyLate.hidden,true);
 assert.equal(el.generalization.hidden,true);
 assert.match(el.editNote.textContent,/5 words covered in full/);
});

test('Live estimates count down separately from confirmed steps across recordings and batches',()=>{
  const {el,render}=renderHarness();
  const v={phase:9,field_set:5,field_model:1,done:200,total:1000,eta:80,updated:100,
    batch:1,batches:3,call_steps_2:500,replay_1_teacher_rtf:.16};
  const sets=[5,4,1,6,7];
  for(const i of sets){
    v['replay_'+i+'_steps']=1000;
    v['replay_'+i+'_int4_rtf']=.12;
  }
  const show=now=>render({...page,now,results:{evaluation:Object.fromEntries(Object.entries(v).map(([k,n])=>['detection_'+k,n]))}});
  show(110);
  assert.match(el.detStatus.textContent,/1 of 3 calls complete/);
  assert.equal(el.checkpoint.hidden,false);
  assert.match(el.checkpoint.textContent,/40s audio · 10s elapsed · Next count in ~40s/);
  assert.equal(el.detPct.textContent,'20.0%');
  assert.equal(el.allProgress.textContent,'Both sizes combined 62.0%');
  assert.equal(el.replayOrder.hidden,false);
  assert.match(el.orderHeading.textContent,/6 of 10 complete/);
  assert.match(el.orderRows.innerHTML,/Calls<\/td><td>Done<\/td><td>20.0%/);
  assert.match(el.orderRows.innerHTML,/Interviews<\/td><td>Done<\/td><td>Pending/);
  el.replayOrder.open=true;
  assert.match(el.allTime.textContent,/6m 10s/);
  show(120);
  assert.match(el.checkpoint.textContent,/20s elapsed · Next count in ~30s/);
  assert.equal(el.detCount.textContent,'200 / 1,000 steps');
  assert.equal(el.replayOrder.open,true);
  assert.equal(el.detPct.textContent,'20.0%');
  assert.equal(el.allProgress.textContent,'Both sizes combined 62.0%');
  show(220);
  assert.match(el.checkpoint.textContent,/Update overdue/);
  assert.equal(el.allTime.textContent,'');
  assert.equal(el.detTime.textContent,'Awaiting count');
  for(const i of sets)v['replay_'+i+'_teacher_rtf']=.16;
  Object.assign(v,{phase:15,done:24,total:881,batch:1,batches:37,eta:420,updated:230});
  show(234);
  assert.equal(el.detMode.textContent,'Audio check');
  assert.match(el.orderHeading.textContent,/10 of 10 complete/);
  assert.doesNotMatch(el.orderRows.innerHTML,/Pending/);
  assert.match(el.detStatus.textContent,/1 of 37 batches complete/);
  assert.match(el.checkpoint.textContent,/batch 4s ago/);
  assert.match(el.allProgress.textContent,/500 ms replay complete/);
  assert.equal(el.detCount.textContent,'24 / 881 clips');
  Object.assign(v,{phase:6,done:18,total:18,playback_complete:1,playback_clips:881});
  show(600);
  assert.equal(el.checkpoint.hidden,true);
  assert.equal(el.overallReplay.hidden,true);
  assert.equal(el.detTitle.textContent,'500 ms replay complete');
  assert.equal(el.detCount.textContent,'10,000 steps');
  assert.equal(el.detTime.textContent,'881 clips checked after editing');
  assert.match(el.orderNote.textContent,/audio check is complete/);
});

test('Short-delay experiments have separate goals and count a genuine zero',()=>{
  const {el,render}=renderHarness();
  const v={phase:14,epoch:5,epochs:14,target_delay:100,batch:40,batches:226,done:944,total:3164,
    prefix_epoch:3,prefix_latest_epoch:4,prefix_timed:10,prefix_last:0,prefix_best:2,prefix_epoch_3:2,
    prefix_epoch_4:0,prefix_reserve:40};
  for (const id of ['matchbox','balanced','prefix']){
    const row={hits:6,targets:12,timed_targets:10,by100:id==='prefix'?1:0,r100:0,
               by250:3,r250:2,clean_alarms:2,clean_rate:1};
    for(const [key,x] of Object.entries(row))v['dev_'+id+'_'+key]=x;
  }
  const data=()=>({...page,results:{evaluation:Object.fromEntries(Object.entries(v).map(([k,n])=>['detection_'+k,n]))}});
  el.detDelay.value='100';el.detAllowance.checked=true;
  render(data());
  assert.match(el.detTitle.textContent,/under 100/);
  assert.match(el.epochDetail.textContent,/Last 0.0%/);
  assert.match(el.fastLog.innerHTML,/20.0% ✓/);
  assert.equal(el.pairHeading.textContent,'Caught under 100 ms');
  assert.match(el.detRows.innerHTML,/Prefix/);
  assert.match(el.detStatus.textContent,/Batch 40 of 226/);
  assert.equal(el.extraSpace.hidden,false);
  v.target_delay=250;
  render(data());
  assert.match(el.detTitle.textContent,/250 ms/);
});

test('Detection view follows training, real deadlines, alternate settings and the selected split',()=>{
  const {el,render}=renderHarness();
  const values={phase:4,done:100,total:400,batch:50,batches:100,epoch:2,epochs:4,head_timed:80,
    head_epoch:1,head_best:52,head_last:52,head_reserve:40,head_epoch_1:52,head_latest_epoch:1,
    nemo80_rtf:.2,nemo80_compute:18,nemo80_over:0};
  for(const split of ['dev','test'])for(const name of ['matchbox','offline','nemo80','nemo80fast','combo','strict','head']){
    const prefix=split+'_'+name+'_';
    const extra={targets:100,clean_hours:10,clean_rate:2.2,clean_alarms:22,near_rate:1.3,hits:split==='dev'?87:84,
      timed_targets:80,by500:name==='nemo80fast'?20:56,by750:67,median:410,p95:580};
    for(const [k,v] of Object.entries(extra))values[prefix+k]=v;
  }
  const show=()=>render({...page,results:{evaluation:Object.fromEntries(Object.entries(values).map(([k,v])=>['detection_'+k,v]))}});
  show();
  assert.equal(el.previous.open,false);
  assert.equal(el.detCohort.value,'dev');
  assert.match(el.detStatus.textContent,/Epoch 2 \/ 4 · Batch 50 of 100/);
  assert.match(el.epochDetail.textContent,/Best 65.0% at epoch 1/);
  assert.match(el.detLog.innerHTML,/65.0% ✓/);
  assert.match(el.detSpeed.innerHTML,/5.0×/);
  assert.match(el.detNote.textContent,/Joint/);
  assert.match(el.detRows.innerHTML,/25.0%/);
  assert.match(el.detLatencies.innerHTML,/56 \/ 80/);
  el.detDelay.value='750';el.detDelay.onchange();
  assert.match(el.detLatencies.innerHTML,/67 \/ 80/);
  el.detCohort.value='test';el.detCohort.onchange();
  assert.match(el.detRows.innerHTML,/84.0%/);
  values.phase=7;values.distill=1;show();
  assert.equal(el.detCohort.value,'test');
  assert.match(el.detTitle.textContent,/Distilling/);
  assert.doesNotMatch(el.detRows.innerHTML+el.detControl.innerHTML+el.detSpeed.innerHTML,/NaN|undefined/);
});

test('Replay shows measured timing, separate controls and model choices independent of a reserve',()=>{
  const {el,render}=renderHarness();
  const values={phase:9,done:321,total:1200,batch:7,batches:34,field_set:5,field_model:1,
    test_offline_targets:12,test_offline_hits:10,test_offline_clean_hours:3,test_offline_clean_rate:.6,
    test_nemo80_hits:8,student_rtf:.005,student_compute:.9,student_over:2,
    replay_5_hours:4.8,replay_5_clips:34,replay_5_student_rtf:.006,replay_5_student_p95:.71,
    replay_5_student_student_timed_targets:16,replay_5_student_student_timed_hits:2,
    replay_5_student_student_by500:2,replay_5_student_student_by750:2,
    replay_5_student_student_clean_rate:6.557,replay_5_student_student_clean_hours:3.354,
    replay_6_clips:200,replay_6_hours:1.8,replay_6_student_student_timed_targets:0,
    replay_6_student_student_clean_rate:.36,replay_6_student_student_clean_hours:1.8,
    compressed_4_mb:410,compressed_4_dev_timed_targets:10,compressed_4_dev_by500_reserve:6,
    compressed_4_dev_clean_rate:2,compressed_4_p95:7,compressed_choice:4};
  for(const [id,hit] of [['matchbox',3],['balanced',7],['nemo80',1],['student',5],['blendtext',8]]){
    const record={targets:12,hits:hit+1,clean_alarms:3,clean_rate:1,near_rate:4,
                  by500:hit,r500:hit-1,by750:hit+1,r750:hit,timed_targets:10,median:360,p95:625};
    if(id==='balanced') for(let i=0;i<6;i++){
      record['w'+i+'_count']=2;record['w'+i+'_by']=2;record['w'+i+'_r']=1;
    }
    for(const [k,v] of Object.entries(record))values['test_'+id+'_'+k]=v;
  }
  const show=()=>render({...page,results:{evaluation:Object.fromEntries(Object.entries(values).map(([k,v])=>['detection_'+k,v]))}});
  show();
  assert.equal(el.detTitle.textContent,'Calls · Large detector');
  assert.equal(el.pairChoice.value,'balanced');
  assert.match(el.pairBars.innerHTML,/70.0%/);
  assert.match(el.detSpeed.innerHTML,/200.0×/);
  assert.match(el.replayContext.textContent,/34 recordings/);
  assert.match(el.replayRows.innerHTML,/2 \/ 16/);
  assert.match(el.replayRows.innerHTML,/6.56/);
  assert.match(el.replaySpeed.innerHTML,/0.71 ms/);
  assert.match(el.compressedRows.innerHTML,/60.0%/);
  assert.match(el.compressedNote.textContent,/selected 4-bit/);
  el.detAllowance.checked=true;el.detAllowance.onchange();
  assert.match(el.pairBars.innerHTML,/60.0%/);
  assert.match(el.wordCounts.innerHTML,/1 \/ 2/);
  assert.match(el.replayRows.innerHTML,/2 \/ 16/);
  el.pairChoice.value='student';el.pairChoice.onchange();
  assert.match(el.pairDetail.textContent,/Distilled caught 4/);
  el.replayChoice.value='6';el.replayChoice.onchange();
  show();
  assert.match(el.replayNote.textContent,/No marked words/);
  assert.match(el.replayRows.innerHTML,/0.36/);
  assert.equal(el.pairChoice.value,'student');
  assert.doesNotMatch(el.replayRows.innerHTML+el.wordCounts.innerHTML+el.pairBars.innerHTML,/undefined|NaN/);
});

test('Separates parallel evaluation from training and keeps missing outcomes blank',()=>{
  const {el,render}=renderHarness();
  const calibration={recipe:2,pool:0,scored:1100,clips:9153,done:0,total:425};
  render({...page,validation:[control,base],results:{calibration}});
  assert.equal(el.parallel.hidden,false);
  assert.match(el.otherModel.textContent,/Warm start/);
  assert.match(el.otherStage.textContent,/1,100 \/ 9,153/);
  assert.match(el.trials.innerHTML,/Scoring/);
  assert.equal(el.tested.textContent,'1 of 6 scored');
  render({...page,runs:[],validation:[],results:{calibration}});
  assert.equal(el.focus.hidden,true);
  assert.equal(el.headline.textContent,'Checking development clips');
});

test('After selection compare only held-out outcomes and identify the Mac replay',()=>{
  const {el,render}=renderHarness();
  const candidate={targets:160,matched:90,full:48,false_per_hour:2,
    full_250:4,full_500:48,full_750:61,audio_250:.05,audio_500:.33,audio_750:.43,
    quiet_full:16,quiet_false:.4};
  const tuned={...candidate,full:17,false_per_hour:1.8};
  const frozen={...page,selected:true,selected_model:'nv-control',
    runs:page.runs.map(r=>({...r,phase:'complete'}))};
  render({...frozen,results:{candidate,tuned,verification:{done:200,total:400}}});
  assert.match(el.headline.textContent,/Checking the native/);
  assert.equal(el.pct.textContent,'50.0%');
  const native={...candidate,full:50};
  render({...frozen,results:{candidate,tuned,native}});
  assert.equal(el.headline.textContent,'Native replay complete');
  assert.match(el.trials.innerHTML,/Control ✓/);
  assert.match(el.delta.textContent,/33 more words/);
  assert.match(el.delta.textContent,/0.20 more/);
  assert.match(el.wordCount.textContent,/50 of 160/);
  assert.equal(el.delayTest.hidden,false);
  assert.match(el.delays.innerHTML,/43.0%/);
  assert.match(el.out.innerHTML,/Quiet/);
  assert.match(el.out.innerHTML,/Core ML/);
  assert.equal(el.missTest.hidden,true);
  assert.match(el.delays.innerHTML,/13 more words/);
});

test('Distinguishes a missed detection from exposed audio and reports no benefit from extra delay',()=>{
  const {el,render}=renderHarness();
  const candidate={targets:100,matched:40,full:30,unmatched:60,unmatched_but_masked:1,
    boundary_gap:10,deadline_only:0,false:4,clean_hours:2,false_seconds:1.88,
    audio_partial:13,audio_untouched:56,audio_complete:31,
    hard_false:5.2,false_per_hour:2,full_250:0,full_450:23,full_500:30,full_750:30,
    audio_250:.11,audio_450:.35,audio_500:.39,audio_750:.39};
  render({...page,selected:true,results:{candidate}});
  assert.equal(el.missTest.hidden,false);
  assert.match(el.misses.innerHTML,/69 of 100/);
  assert.match(el.misses.innerHTML,/56 were untouched and 13/);
  assert.match(el.misses.innerHTML,/4 false cuts replaced 1.88 seconds/);
  assert.match(el.misses.innerHTML,/5.20 per hour/);
  assert.match(el.delays.innerHTML,/covered no more words/);
  assert.match(el.delays.innerHTML,/450 ms/);
  assert.doesNotMatch(el.misses.innerHTML+el.delays.innerHTML,/NaN|undefined/);
  render({...page,selected:true,results:{candidate:{...candidate,unmatched:80}}});
  assert.equal(el.missTest.hidden,true);
});

test('Phone choices preserve the comparison and distinguish simulated timing from app rules', () => {
  const {el,context} = renderHarness();
  context.drawChoices();
  const row = el.pcRowstaged, track = el.pcBarAstaged;
  assert.equal(el.pcSample.value, 'held');
  assert.equal(el.pcMode.value, 'app');
  assert.equal(el.pcNstaged.textContent, '20 / 22');
  assert.equal(el.pcNrapid.textContent, '16 / 22');
  assert.equal(el.pcRowdirect.hidden, false);
  assert.match(el.pcTermsBody.innerHTML,/No examples/);
  el.pc250.onclick();
  assert.equal(el.pcNstaged.textContent, '17 / 22');
  assert.equal(el.pcNrapid.textContent, '16 / 22');
  assert.equal(el.pcRowdirect.hidden, true);
  el.pcMode.value = 'common'; el.pcMode.onchange();
  assert.equal(el.pcNstaged.textContent, '13 / 22');
  assert.equal(el.pcNrapid.textContent, '16 / 22');
  assert.equal(el.pcRowstaged, row);
  assert.equal(el.pcBarAstaged, track);
  assert.equal(parseFloat(track.style.width), 13 / 22 * 100);
  el.pcSample.value = 'old'; el.pcSample.onchange();
  assert.equal(el.pcNrapid.textContent, '607 / 938');
  el.pcMode.value = 'app'; el.pcMode.onchange();
  assert.equal(el.pcNstaged.textContent, '547 / 938');
  assert.equal(el.pcNrapid.textContent, '610 / 938');
  el.pc100.onclick();
  assert.equal(el.pcCrapid.textContent, 389);
  assert.match(el.pcHeading.textContent, /testing only/);
  el.pc500.onclick();
  assert.equal(el.pcNstaged.textContent, '755 / 938');
  assert.equal(el.pcCstaged.textContent, 100);
  assert.equal(el.pcNrapid.textContent, '702 / 938');
  assert.equal(el.pcCrapid.textContent, 222);
  assert.equal(el.pcSample.value, 'old');
  assert.match(el.pcTermsBody.innerHTML,/251 \/ 295/);
  assert.match(el.pcTermsBody.innerHTML,/214 \/ 295/);
  assert.match(el.pcTermsBody.innerHTML,/<small>295 total<\/small>/);
  assert.match(el.pcTermsBody.innerHTML,/aria-label="251 \/ 295">251<\/td>/);
  assert.doesNotMatch(el.pcTermsBody.innerHTML,/>251 \/ 295</);
  assert.doesNotMatch(el.pcTermsBody.innerHTML,/No examples/);
});

test('Phone choices expose only paired samples and never turn a pending control into zero', () => {
  const {el,context} = renderHarness();
  context.drawChoices();
  for (const [tag, control] of [['long','pcLong'],['other','pcOther'],['mfa','pcMfa'],['carryheld','pcCarryHeld'],['carryother','pcCarryOther']]) {
    const data = vm.runInContext('phoneData.cells["'+tag+'-500-app"]',context);
    assert.equal(el[control].disabled, !(data?.rapid && data?.staged));
    if (el[control].disabled) continue;
    el.pcSample.value=tag; el.pcSample.onchange();
    assert.equal(el.pcSample.value,tag);
    assert.doesNotMatch(el.pcStabilityRows.innerHTML+el.pcNote.textContent,/NaN|undefined/);
    assert.equal(el.pcFirstMetric.textContent,tag.startsWith('carry')?'Gained':'Whole word');
  }
  const original = vm.runInContext('phoneData.cells["ordinary-500-app"]',context);
  if (original && original.rapid) delete original.rapid;
  el.pc250.onclick(); el.pc500.onclick();
  assert.match(el.pcCleanRows.innerHTML, /Pending/);
  assert.doesNotMatch(el.pcCleanRows.innerHTML, /NaN|undefined|Infinity/);
});

test('Phone choices separate hourly interruptions, stricter gates and first sounds', () => {
  const {el,context} = renderHarness();
  context.drawChoices();
  assert.match(el.pcCleanRows.innerHTML, /6\.28\/h/);
  assert.match(el.pcCleanRows.innerHTML, /3\.36\/h/);
  assert.match(el.pcCleanRows.innerHTML, /4\.82\/h/);
  assert.match(el.pcCleanRows.innerHTML, /11 alerts\*/);
  assert.equal(el.pcCutoff.hidden,false);
  assert.match(el.pcCutoffRows.innerHTML, /663/);
  assert.equal(el.pcPrefix.hidden,false);
  el.pc250.onclick();
  assert.match(el.pcCutoffRows.innerHTML, /469/);
  assert.match(el.pcCutoffNote.textContent, /limit is 5/);
  assert.match(el.pcCleanRows.innerHTML, /3\.81\/h/);
  assert.doesNotMatch(el.pcCleanRows.innerHTML, /Earlybird|undefined|NaN/);
  el.pcSample.value='long'; el.pcSample.onchange();
  assert.equal(el.pcNrapid.textContent, '12 / 22');
  assert.equal(el.pcListen.hash,'250');
  el.pc100.onclick();
  assert.equal(el.pcNrapid.textContent, '2 / 22');
  assert.equal(el.pcListen.hash,'100');
});

test('Listening modes compare benefits at the same preview length with separate denominators', () => {
 const {el,context} = renderHarness();
 context.location={hash:'#tradeoffs'};
 context.setLabView();
 assert.equal(el.screenTitle.textContent,'Listening tradeoffs');
 assert.equal(el.ptModel.textContent,'Original Nemotron · 500 ms');
 assert.match(el.ptDelta.textContent,/53 more words in time.*rose from 30 to 56/);
 assert.match(el.ptDuration.textContent,/5\.10 seconds per hour.*3\.12 seconds per hour/);
 assert.match(el.ptGaps.textContent,/Original made 54 separate cuts.*Tuned made 30/);
 assert.match(el.ptGaps.textContent,/Switching to Original avoids 17 gaps and adds 41/);
 assert.equal(el.ptCountstaged500.textContent,'755 of 938');
 assert.equal(el.ptValuerapid500.textContent,'74.8%');
 assert.equal(el.ptCountdirect500.textContent,'663 of 938');
 assert.equal(el.ptRatestaged500.textContent,'6.28');
 assert.equal(el.ptRaterapid500.textContent,'3.36');
 assert.equal(el.ptAlertsrapid500.textContent,'30 alerts');
 assert.equal(el.ptCountrapid250.textContent,'610 of 938');
 assert.equal(el.ptCountstaged250.textContent,'547 of 938');
 assert.match(el.ptLabelstaged250.textContent,/Over limit/);
 assert.equal(el.ptCountstaged100.textContent,'22 of 938');
 assert.match(el.ptLabelstaged100.textContent,/Over limit/);
 assert.equal(el.ptCountrapid100.textContent,'173 of 938');
 const original=el.ptRowstaged500,bar=el.ptHitBarrapid500;
 el.ptAccurate.onclick();
 assert.equal(el.ptModel.textContent,'Tuned 20 ms · 500 ms');
 assert.match(el.ptDelta.textContent,/53 fewer words in time.*fell from 56 to 30/);
 assert.match(el.ptGaps.textContent,/Switching to Tuned avoids 41 gaps and adds 17/);
 el.ptControls.value='ordinary';el.ptControls.onchange();
 assert.match(el.ptDelta.textContent,/from 11 to 10/);
 assert.match(el.ptDuration.textContent,/1\.29 seconds per hour.*1\.28 seconds per hour/);
 assert.match(el.ptGaps.textContent,/Tuned made 10 separate cuts.*Original made 11/);
 assert.match(el.ptGaps.textContent,/Switching to Tuned avoids 9 gaps and adds 8/);
 assert.equal(el.ptCountstaged500.textContent,'755 of 938');
 el.ptControls.value='confusable';el.ptControls.onchange();
 assert.match(el.ptDelta.textContent,/from 11 to 3/);
 assert.equal(el.ptRaterapid500.textContent,'2.79');
 el.ptTargets.value='mfa';el.ptTargets.onchange();
 assert.equal(el.ptCountstaged500.textContent,'30 of 41');
 assert.equal(el.ptCountrapid500.textContent,'26 of 41');
 assert.match(el.ptSource.textContent,/12 interviews/);
 el.ptTargets.value='carryother';el.ptTargets.onchange();
 assert.equal(el.ptCountstaged500.textContent,'70 of 77');
 assert.equal(el.ptCountrapid500.textContent,'66 of 77');
 el.ptTargets.value='old';el.ptTargets.onchange();
 el.ptTargets.value='other';el.ptTargets.onchange();
 assert.equal(el.ptCountdirect500.textContent,'68 of 77');
 assert.match(el.ptDelta.textContent,/same number/);
 assert.equal(el.ptRaterapid500.textContent,'2.79');
 assert.equal(el.ptRowstaged500,original);
 assert.equal(el.ptHitBarrapid500,bar);
 assert.equal(parseFloat(bar.style.width),100*64/77);
 el.ptSafe.onclick();
 assert.equal(el.ptModel.textContent,'Original Nemotron · 500 ms');
 assert.equal(el.ptControls.value,'confusable');
});

test('Listening tradeoffs handle missing controls and experimental limits honestly', () => {
 const {el,context}=renderHarness();
 vm.runInContext('delete phoneData.cells["long-500-app"].rapid',context);
 context.drawTradeoffs();
 assert.match(el.ptDelta.textContent,/Waiting/);
 assert.equal(el.ptAlertsrapid500.textContent,'Pending');
 assert.equal(el.ptRaterapid500.textContent,'—');
 assert.equal(el.ptDuration.hidden,true);
 vm.runInContext('phoneData.cells["old-500-app"].student={...phoneData.cells["old-500-app"].rapid,ordinary:27}',context);
 el.ptAccurate.onclick();
 assert.match(el.ptLabelstudent500.textContent,/Over limit/);
 assert.equal(el.ptRowstudent500.hidden,false);
 assert.doesNotMatch(el.ptDelta.textContent+el.ptSource.textContent,/undefined|Infinity|NaN/);
});

test('E02 separates the five runs from held-out playback and return verification',()=>{
 const {el,context}=renderHarness();
 const update=metrics=>context.drawStudent({now:500,results:{evaluation:{
    kd_updated:499,kd_ntrain:30768,kd_worker:1,kd_runs:5,kd_variant:2,kd_epochs:6,kd_epoch:3,
    kd_batch:500,kd_batches:1679,kd_steps:50370,kd_step:13932,kd_h100:1,...metrics
 }}});
 update({});
 assert.match(el.studentNote.textContent,/H100/);
 assert.match(el.studentBars.innerHTML,/50,370/);
 assert.equal((el.studentRuns.innerHTML.match(/runLine/g)||[]).length,5);
 assert.match(el.studentRuns.innerHTML,/Labels alone.*Done.*Original teacher.*38\.3%.*Tuned teacher.*Next/);
 update({kd_returned:100,kd_return_total:1000});
 assert.match(el.studentTitle.textContent,/Verifying/);
 update({kd_trained:1,kd_to_score:55176,kd_scored:9300});
 assert.match(el.studentBars.innerHTML,/Pass 2 of 6.*104 of 9,196/);
 assert.match(el.studentNote.textContent,/Labels alone/);
 update({kd_trained:1,kd_to_score:55176,kd_scored:55176,kd_checks:70,kd_checked:10});
 assert.match(el.studentBars.innerHTML,/504 of 3,600/);
 update({kd_trained:1,kd_to_score:55176,kd_scored:55176,kd_checks:70,kd_checked:70});
 assert.match(el.studentBars.innerHTML,/3,600 of 3,600/);
 update({kd_trained:1,kd_local_phase:1,kd_local_done:300,kd_local_total:10610});
 assert.match(el.studentTitle.textContent,/held-out/);
 assert.match(el.studentBars.innerHTML,/300 of 10,610/);
 assert.equal(el.studentRuns.hidden,true);
 update({kd_benchmark:1,kd_local_phase:4,kd_local_done:100,kd_local_total:6140});
 assert.equal(el.studentTitle.textContent,'New speech');
 assert.match(el.studentBars.innerHTML,/100 of 6,140/);
 update({kd_local_phase:4,kd_local_done:6124,kd_local_total:6140,kd_audio_done:450,kd_audio_total:986});
 assert.match(el.studentBars.innerHTML,/7\.5 of 16\.4 hours/);
 assert.match(el.studentNote.textContent,/last 16 conversations/);
 update({kd_finished:1});
 assert.equal(el.studentTitle.textContent,'Earlybird missed the compact target');
 assert.equal(el.studentNext.hidden,false);
});

test('Compact comparison distinguishes locked choices, stricter checks and both alert limits',()=>{
  const {el,context}=renderHarness();
  vm.runInContext("delete phoneData.study",context);
  context.drawStudy();
  assert.equal(el.ptStudy.hidden,true);
  const study={};
  for(const ms of [100,250,500]){
    study[ms]={goal:741,referenceOpen:101};
    for(const tier of ['primary','strict']){
      study[ms][tier]=Object.fromEntries(['labels','original','rapid','both','features'].map(arm=>
       [arm,{epoch:6,chosen:+(tier==='primary'&&arm==='both'),retained:0,within:0,accepted:tier==='primary'?615:600,
        ordinary:tier==='primary'?28:21,confusable:tier==='primary'?15:5,open:222}]));
    }
  }
  vm.runInContext('phoneData.study='+JSON.stringify(study),context);
  context.drawStudy();
  assert.equal(el.ptStudy.hidden,false);
  assert.match(el.ptStudyVerdict.textContent,/Both at epoch 6.*exceeded/);
  assert.match(el.ptStudyRef.innerHTML,/Original · full.*741.*101.*26.*13/);
  assert.match(el.ptStudyVerdict.textContent,/89 catches short/);
  assert.match(el.ptStudyRanges.textContent,/704 timely/);
  assert.match(el.ptStudyBody.innerHTML,/28 ↑.*15 ↑/);
  el.ptStudyRules.value='strict';el.ptStudyRules.onchange();
  assert.match(el.ptStudyVerdict.textContent,/15 fewer.*28 to 21.*15 to 5/);
  assert.doesNotMatch(el.ptStudyBody.innerHTML,/ ↑/);
  el.ptStudyDelay.value='100';el.ptStudyDelay.onchange();
  assert.match(el.ptStudyBody.innerHTML,/5 ↑/);
  assert.doesNotMatch(el.ptStudyBody.innerHTML,/21 ↑|NaN|undefined/);
});

test('E02 progress separates training permission, batches and local reference replay', () => {
  const {el,context} = renderHarness();
  const draw = metrics => context.drawStudent({now:101,results:{evaluation:{
    kd_updated:100, kd_ntrain:30768, kd_native_done:500, kd_native_total:1000,
    kd_replay_all:2000, kd_native_model:1, kd_native_set:6, ...metrics
  }}});
  draw({kd_waiting:1, kd_ready:1});
  assert.match(el.studentTitle.textContent,/Awaiting/);
  assert.match(el.studentNote.textContent,/No fitting/);
  assert.match(el.studentBars.innerHTML,/Phoneme cross-check/);
  assert.match(el.studentBars.innerHTML,/500 of 2,000 packets/);
  assert.equal(el.pcReplay.hidden,false);
  assert.equal(el.pcReplayBar.style.width,'25%');
  assert.match(el.pcProgressLink.textContent,/25.0%/);
  draw({kd_waiting:1,kd_ready:1,kd_native_done:2000,kd_native_total:2000});
  assert.equal(el.pcReplayStatus.textContent, 'Baseline checks complete');
  assert.equal(el.pcProgressLink.textContent,'Training pending →');
  draw({kd_runs:5,kd_variant:4,kd_epoch:5,kd_epochs:6,kd_step:517,kd_steps:900,
        kd_batches:30,kd_batch:17,kd_joint:1});
  assert.match(el.studentTitle.textContent,/Both teachers/);
  assert.match(el.studentBars.innerHTML,/517 of 900 batches/);
  assert.match(el.studentBars.innerHTML,/17 of 30 batches/);
  assert.doesNotMatch(el.studentBars.innerHTML,/NaN|undefined/);
});

test('Waiting for training approval becomes idle when local checks finish', () => {
  const {el,render}=renderHarness();
  const evaluation={kd_updated:100,kd_waiting:1,kd_ready:1,kd_native_total:1000,kd_native_done:1000};
  render({...page,results:{evaluation}});
  assert.equal(el.state.textContent,'Idle');
  render({...page,results:{evaluation:{...evaluation,kd_native_done:950}}});
  assert.equal(el.state.textContent,'Live');
  render({...page,results:{evaluation:{...evaluation,kd_waiting:0,kd_transfer:1}}});
  assert.equal(el.state.textContent,'Live');
});
