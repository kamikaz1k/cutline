// Exercise the emitted private player without sending speech to a browser or a speaker.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const folder = 'artifacts/detection/depth/';
const index = JSON.parse(fs.readFileSync(folder+'listening.json'));
const html = fs.readFileSync(folder+'listen.html','utf8');
const digest=data=>crypto.createHash('sha256').update(data).digest('hex');
assert.equal(digest(html),index.html);
const code=html.split('<script>')[1].split('</script>')[0];
assert.doesNotMatch(code,/fetch\(|XMLHttpRequest|getUserMedia|WebSocket|localStorage|navigator\.sendBeacon/);
class Element{
  constructor(){
    this.dataset={};this.textContent='';this.value='';this.hidden=false;
    this.classList={toggle:(key,value)=>this[key]=value};
    this.children=[];
  }
  append(child){this.children.push(child)}
  setAttribute(k,v){this[k]=v}
  toggleAttribute(k,v){this[k]=v}
  getBoundingClientRect(){return {width:380,height:70}}
  getContext(){return {setTransform(){},fillRect(){},clearRect(){}}}
}
const fields=Object.fromEntries([...html.matchAll(/ id="([\w-]+)"/g)].map(m=>[m[1],new Element()]));
const $=id=>{assert(fields[id],id+' missing');return fields[id]};
$('policy').value='primary';
let groups={ms:{},model:{}};
for(const [,kind,val] of html.matchAll(/<button data-(ms|model)="([^"]+)"/g)){
 let el=groups[kind][val]=new Element();el.dataset[kind]=val;
}
const mockDocument={
 getElementById:$,
 querySelectorAll:selector=>Object.values(groups[selector.match(/\[data-(\w+)\]/)[1]]),
 createElement:()=>new Element(),
};
let player, active;
class AudioMock{
 constructor(){
  player=this;
  this.currentTime=0;this.state='suspended';
 }
 async resume(){this.state='running'}
 createBuffer(n,count,rate){
  assert.equal(n,1);assert.equal(rate,16000);assert.equal(count,index.samples);
  let data=new Float32Array(count);return {getChannelData:()=>data};
 }
 createBufferSource(){
   return {connect(){},disconnect(){},stop(){this.stopped=true},
           start(when,t){assert(!active||active.stopped);active=this;this.time=t;this.when=when}};
 }
}
let frame;
const sandbox={
 document:mockDocument,
 location:{hash:'#500'},
 requestAnimationFrame:cb=>{frame=cb;return 1},cancelAnimationFrame:()=>{frame=null},
 window:{addEventListener(){},devicePixelRatio:2,AudioContext:AudioMock},atob:s=>Buffer.from(s,'base64').toString('latin1')
};
vm.runInNewContext(code,sandbox);
function packetHash(){
 const x=active.buffer.getChannelData(0);
 const pcm=Int16Array.from(x,s=>s*32768);
 return digest(Buffer.from(pcm.buffer));
}
async function test(){
 assert.equal(active,undefined);
 assert.equal($('clip').children.length,12);
 assert.equal(groups.ms[500]['aria-pressed'],'true');
 assert.equal(groups.model.prior['aria-pressed'],'true');
 await $('play').onclick();
 assert.equal(packetHash(),index.rows.primary[500].prior.pcm);
 player.currentTime=2.123;
 frame();
 assert.equal($('seek').value,'2.123');
 for(const ms of [100,250,500]){
   groups.ms[ms].onclick();
   for(const policy of ['primary','strict','guard']){
     $('policy').value=policy;$('policy').onchange();
     for(const k of ['prior','16','12','8','6','small']){
       if(k==='small'){$('compact').checked=true;$('compact').onchange()}
       else {$('compact').checked=false;groups.model[k].onclick()}
       assert.equal(active.time,2.123);
       const record=index.rows[policy][ms][k];
       assert.equal(packetHash(),record.pcm,policy+' '+ms+' '+k);
       assert.equal($('hit').textContent,record.accepted+' / 8');
       assert.equal($('heard').textContent,record.open+' / 8');
       assert.equal($('budget').over,!record.pass);
       assert.equal($('ordinary').textContent,record.controlMS+' ms');
       assert.equal($('score').textContent,record.benchmark[0]+' of 938 in time on the main test');
     }
   }
 }
 groups.model.raw.onclick();
 assert.equal(packetHash(),index.digest);
 assert.equal($('budget').textContent,'');
 $('next').onclick();
 assert.equal(active.time,index.clips[1].a/1000);
 $('previous').onclick();
 assert.equal(active.time,index.clips[0].a/1000);
 $('clip').value=3;$('clip').onchange();
 $('loop').onclick();assert(active.loop);
 assert.equal(active.loopStart,index.clips[3].a/1000);
 assert.equal(active.loopEnd,index.clips[3].b/1000);
 player.currentTime+=5.6;frame();
 const pos=Number($('seek').value);
 assert(pos>=active.loopStart && pos<active.loopEnd);
 groups.model[8].onclick();
 assert.equal(active.time,pos);
 $('rewind').onclick();
 assert.equal(active.time,active.loopStart);
 $('loop').onclick();assert(!active.loop);
 $('seek').value=33.333;$('seek').oninput();
 assert.equal(active.time,33.333);
 await $('play').onclick();assert(active.stopped);
 const paused=active;
 groups.model[16].onclick();assert.equal(active,paused);
 assert.equal($('play')['aria-label'],'Play');
 await $('play').onclick();assert.equal(active.time,33.333);
 active.stopped=true;active.onended();
 assert.equal($('play')['aria-label'],'Play');
 await $('play').onclick();assert.equal(active.time,0);
 await $('play').onclick();assert(active.stopped);
 assert.equal($('err').textContent,'');
 sandbox.location.hash='#100/guard/4';
 sandbox.fromLink();
 assert.equal($('policy').value,'guard');
 assert.equal($('loop')['aria-pressed'],'true');
 assert.equal(groups.ms[100]['aria-pressed'],'true');
 assert.equal($('clip').value,'3');
 assert.equal($('play')['aria-label'],'Play');
 $('compact').checked=true;
 $('compact').onchange();
 assert.equal($('version').textContent,'Most restrictive');
 await $('play').onclick();
 assert.equal(packetHash(),index.rows.guard[100].small.pcm);
 assert.equal(active.loopStart,index.clips[3].a/1000);
 sandbox.location.hash='#500/primary/5';
 sandbox.fromLink();
 assert.equal($('clip').value,'4');
 assert.equal($('play')['aria-label'],'Play');
 assert(active.stopped);
 sandbox.location.hash='#123/__proto__/900';
 sandbox.fromLink();
 assert.equal($('policy').value,'primary');
 assert.equal(groups.ms[500]['aria-pressed'],'true');
 console.log('Verified 54 edited streams and raw PCM, seamless selection, loop, direct links and playback controls.');
}
test().catch(e=>{console.error(e);process.exitCode=1});

