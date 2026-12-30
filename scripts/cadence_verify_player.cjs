// Offline integration check of the actual private page. No hardware audio or network.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const crypto = require('node:crypto');
const vm = require('node:vm');
const folder = 'artifacts/detection/cadence20/';
const load = file => fs.readFileSync(folder + file, 'utf8');
const text = load(process.argv.includes('--preview') ? 'story-preview.html' : 'story.html');
const script = text.split('<script>')[1].split('</script>')[0];
const mix = JSON.parse(load('continuous/mix-scores.json'));
const trials = JSON.parse(load('review.json')).selected;
const digest = data => crypto.createHash('sha256').update(data).digest('hex');

function referenceMix(grid,ms) {
  const trace = path=>JSON.parse(fs.readFileSync('artifacts/detection/'+path,'utf8')).results;
  let item;
  if(grid==='10'){
    const fine=trace('nemotron-finetune/continuous/mix-grid.json');
    item=fine[ms][ms==='250'?'matched':'baseline'];
  }else if(ms==='250'){
    item=trace('earlybird-recovery/continuous/mix-alternatives.json')[ms].direct;
  }else{
    item=trace('earlybird-recovery/continuous/mix-scores.json')[ms][ms==='100'?'adaptive':'nemotron'];
  }
  const wav=fs.readFileSync('podcasts/App/Resources/PodcastMix.wav');
  assert.equal(wav.toString('ascii',36,40),'data');
  const pcm=wav.subarray(44);
  assert.equal(digest(pcm),mix.source);
  for(const [a,b] of item.cuts) pcm.fill(0,a*32,b*32);
  return digest(pcm);
}

function simulatedPage() {
  let rendered = null;
  const view = {};
  const groups = {};
  const element = () => ({
    style:{}, dataset:{},
    addEventListener(name, action) { this['on'+name] = action; },
    setAttribute(name, value) { this[name] = value; },
    querySelectorAll(key) { return groups[key]; },
  });
  for(const [,name] of text.matchAll(/\bid="([^"]+)"/g)) view[name]=element();
  for(const [,k,v] of text.matchAll(/<button [^>]*data-(delay|audio|pick|trial)="([^"]+)"/g)){
    const b = element();
    b.dataset[k] = v;
    (groups['[data-'+k+']'] ||= []).push(b);
  }
  view.grid.value = '10';
  view.tier.value = 'primary';
  view.base.value = 'prior';
  class SilentContext {
    currentTime=0;
    async resume(){}
    createBuffer(channels,n,rate) {
      assert.equal(channels,1);
      assert.equal(rate,16000);
      const data=new Float32Array(n);
      return {getChannelData:()=>data};
    }
    createBufferSource() {
      return {stop(){},disconnect(){},connect(){},start(){
        const src=this.buffer.getChannelData(0);
        const pcm=new Int16Array(src.length);
        for(let j=0;j<src.length;++j) pcm[j]=src[j]*32768;
        rendered=digest(Buffer.from(pcm.buffer));
      }};
    }
  }
  const listeners={};
  const tab=Object.assign(new EventTarget(), {AudioContext:SilentContext});
  const context=vm.createContext({
    window:tab, location:{hash:''}, Event, atob, requestAnimationFrame:()=>0,
    cancelAnimationFrame(){}, document:{
      getElementById:k=>view[k], querySelector:k=>view[k.slice(1)],querySelectorAll:k=>groups[k],
      addEventListener(name,fn){(listeners[name] ||= []).push(fn);},
      dispatchEvent(e){for(const fn of listeners[e.type] || []) fn();}
    }
  });
  vm.runInContext(script,context,{timeout:10000});
  return {view,groups,hash:()=>rendered,visit:next=>{
    context.location.hash=next;
    tab.dispatchEvent(new Event('hashchange'));
  }};
}

async function check() {
  const {view,groups,hash,visit}=simulatedPage();
  visit('#listen-250-20-strict');
  assert.equal(hash(),null);
  assert.match(view.nowListening.textContent,/250 ms delay · 20 ms edits · strict/);
  visit('#listen-500-99-bad');
  assert.match(view.nowListening.textContent,/250 ms delay · 20 ms edits · strict/);
  visit('#listen-100');
  await view.play.onclick();
  assert.equal(hash(),mix.results[10][100].primary.pcm);
  let total=0;
  for(const g of ['10','20']){
    view.grid.value=g;
    for(const tier of ['strict','primary','matched']){
      view.tier.value=tier;
      for(const b of groups['[data-delay]']){
        b.onclick();
        const ms=b.dataset.delay;
        assert.equal(hash(),mix.results[g][ms][tier].pcm);
        visit('#listen-'+ms+'-'+g+'-'+tier);
        assert.equal(hash(),mix.results[g][ms][tier].pcm);
        if(tier==='primary'){
          groups['[data-audio]'][1].onclick();
          assert.equal(hash(),referenceMix(g,ms));
          groups['[data-audio]'][2].onclick();
          assert.equal(hash(),mix.results[g][ms][tier].pcm);
        }
        ++total;
      }
    }
  }
  groups['[data-audio]'][0].onclick();
  assert.equal(hash(),mix.source);
  assert.equal(trials.length,8);
  for(let i=0;i<trials.length;i++){
    const values=[];
    for(const b of groups['[data-trial]'].slice(0,2)){
      await b.onclick();
      values.push(hash());
    }
    assert.equal(view.play.textContent,'Play');
    assert.deepEqual(values.slice().sort(),trials[i].renders.slice().sort());
    view.reveal.onclick();
    const win = trials[i].renders[Number(trials[i].newWon)];
    const name = win===values[0]?'A':'B';
    assert.ok(view.outcome.textContent.includes(trials[i].control?name+' left this clean clip': 'Only '+name+' covered'));
    if(i<trials.length-1)view.nextTrial.onclick();
  }
  await view.play.onclick();
  assert.equal(view.play.textContent,'Pause');
  visit('#article');
  assert.equal(view.play.textContent,'Play');
  console.log('Matched original PCM, six prior edits, '+total+' new edits and '+(trials.length*2)+' blinded renders and identities. Reader pauses playback.');
}
check().catch(e=>{console.error(e.message);process.exitCode=1;});
