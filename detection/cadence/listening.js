/* All samples and edit boundaries stay inside this page. No network or microphone. */
function makePlayer(mix) {
  const root = document.querySelector('#player');
  if (!root || !mix) return () => {};
  const byId = id => document.getElementById(id);
  const play = byId('play'), seek = byId('scrub'), status = byId('playState');
  let active = 'fast', group, settings, context, node, track, changes=[], t=0, start=0;
  let frameRequest=0, intended=false;
  const sources = {raw:'Original', prior:'Prior best', fast:'20 ms'};
  const duration = mix.duration/1000;
  const fmt = x => {
    const s = x>=duration-.001 ? Math.round(duration) : Math.floor(x);
    return Math.floor(s/60)+':'+String(s%60).padStart(2,'0');
  };
  const bytes = Uint8Array.from(atob(mix.samples), s => s.charCodeAt(0));
  const src = new Int16Array(bytes.buffer);
  const y = Float32Array.from(src, s => s / 32768);
  function coverage(clips, piece) {
    return clips.map(([a,b])=>[Math.max(piece.start,a),Math.min(piece.end,b)])
      .filter(([a,b])=>b>a);
  }
  let d='';
  const width=600;
  for(let j=0; j<300; ++j) {
    let peak=0;
    for(let k=Math.floor(y.length*j/300); k<Math.floor(y.length*(j+1)/300); k++)
      peak=Math.max(peak,Math.abs(y[k]));
    let h=1+Math.floor(35*Math.sqrt(peak));
    d+='M'+(j*2+1)+' '+(40-h)+'v'+(h*2);
  }
  byId('peaks').setAttribute('d',d);
  seek.max=mix.duration;
  const clock=()=>node?Math.min(duration,Math.max(0,context.currentTime-start)):t;
  function progress(){
    let pos=clock();
    seek.value=Math.round(pos*1000);
    seek.setAttribute('aria-valuetext',fmt(pos)+' of '+fmt(duration));
    byId('counter').textContent=fmt(pos)+' / '+fmt(duration);
    byId('cursor').style.left=(100*pos/duration)+'%';
    if(node) frameRequest=requestAnimationFrame(progress);
  }
  function pause(){
    t=clock();
    if(node) {node.onended=null;node.stop();node.disconnect();node=null;}
    cancelAnimationFrame(frameRequest);
    play.textContent='Play';
    play.setAttribute('aria-label','Play the selected example');
    progress();
  }
  function startAt(pos) {
    pause();
    t=pos>=duration-0.001?0:pos;
    if(!context || !intended){progress();return;}
    if(!track) {
      track=context.createBuffer(1,y.length,mix.rate);
      const dest=track.getChannelData(0);
      dest.set(y);
      if(active!=='raw') for(const [a,b] of group[active].cuts) dest.fill(0,a*16,b*16);
    }
    node=context.createBufferSource();
    node.buffer=track;
    node.connect(context.destination);
    node.onended=()=>{ intended=false; node=null;t=duration; pause(); };
    start=context.currentTime-t;
    node.start(0,t);
    play.textContent='Pause';
    play.setAttribute('aria-label','Pause the selected example');
    progress();
  }
  play.addEventListener('click',async () => {
    if(intended){intended=false;pause();return;}
    try {
      document.dispatchEvent(new Event('playmix'));
      intended=true;
      if(!context) context = new (window.AudioContext||window.webkitAudioContext)();
      await context.resume();
      if(intended) startAt(t);
    } catch(e) {
      intended=false;pause();status.textContent='Audio is unavailable in this browser. Try Safari.';
    }
  });
  seek.addEventListener('input',()=>startAt(Number(seek.value)/1000));
  function change(sign) {
    const pos=clock();
    const candidates=changes.map(v=>Math.max(0,v/1000-0.23));
    const dest=sign>0?candidates.find(x=>x>pos+.35)??candidates[0]:
      candidates.slice().reverse().find(x=>x<pos-.35)??candidates.at(-1);
    if(Number.isFinite(dest)) startAt(dest);
  }
  byId('back').onclick=()=>change(-1);
  byId('next').onclick=()=>change(1);
  document.addEventListener('visibilitychange',()=>{if(document.hidden){intended=false;pause();}});
  document.addEventListener('playtrial',()=>{intended=false;pause();});
  window.addEventListener('hashchange',()=>{if(location.hash==='#article'){intended=false;pause();}});
  function refresh(){
    const pos=clock();
    const cuts=active==='raw'?[]:group[active].cuts;
    const x=ms=>ms*width/mix.duration;
    byId('audioCuts').innerHTML=cuts.map(([a,b])=>'<rect x="'+x(a)+'" width="'+(x(b)-x(a))+'" y="0" height="80"/>').join('');
    byId('wave').setAttribute('aria-label',sources[active]+' waveform, '+cuts.length+' muted sections');
    root.querySelectorAll('[data-audio]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.audio===active)));
    const s=group[active];
    status.textContent=s?s.accepted+' of 8 on time · '+s.open+' fully audible · '+(s.controlMS/1000).toFixed(2)+' s of controls muted':'Original speech · Explicit language';
    byId('diffCount').textContent=changes.length+' of 12 excerpts have different edits';
    byId('back').disabled=byId('next').disabled=changes.length===0;
    const label={primary:'primary',strict:'strict',matched:'less restrictive'}[settings.tier];
    byId('nowListening').textContent=settings.ms+' ms delay · '+settings.grid+' ms edits · '+label;
    track=null;
    startAt(pos);
  }
  root.querySelectorAll('[data-audio]').forEach(b=>b.addEventListener('click',()=>{
    active=b.dataset.audio;refresh();
  }));
  return function update(state) {
    settings={...state};
    const q=mix.scores[state.grid][state.ms];
    group={prior:q.prior,fast:q[state.tier]};
    changes=mix.clips.filter(piece=>JSON.stringify(coverage(group.fast.cuts,piece))!==JSON.stringify(coverage(group.prior.cuts,piece))).map(piece=>piece.start);
    refresh();
  };
}

