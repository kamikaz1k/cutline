/* Randomize model identity within each local trial and retain preferences only in memory. */
function tryPairs(rows) {
  const get=k=>document.getElementById(k);
  const play=Array.from(document.querySelectorAll('[data-trial]'));
  const vote=Array.from(document.querySelectorAll('[data-pick]'));
  const fmt=['A','B','Original'];
  const first=rows.map(()=>Math.random()<0.5?0:1);
  const picks=rows.map(()=>undefined), heard=rows.map(()=>[false,false]);
  let index=0, src=null, context=null, current=-1, nonce=0;
  const side=k=>k===2?2:(k+first[index])%2;
  const names=()=>[{100:'Adaptive Earlybird',250:'tuned Nemotron',500:'staged Nemotron'}[rows[index].delay],'20 ms detector','tie'];
  function draw(){
    const r=rows[index], revealed=picks[index]!==undefined;
    const okay=heard[index].every(Boolean);
    play.forEach((b,j)=>{
      b.setAttribute('aria-pressed',String(j===current));
      b.textContent=j===current?'Stop '+(j===2?'audio':fmt[j]):j===2?'Original':'Play '+fmt[j];
    });
    vote.forEach(b=>b.disabled=!okay);
    get('vote').hidden=revealed;
    get('trialGuide').textContent=revealed?'Replay any version to compare.':okay?'Which version would you prefer to hear?':'Play both edits to the end to vote, or reveal without choosing.';
    get('trialNumber').textContent='Clip '+(index+1)+' of '+rows.length;
    get('trialDelay').textContent=r.delay+' ms delay';
    get('prevTrial').disabled=index===0;
    get('nextTrial').disabled=index===rows.length-1;
    get('reveal').disabled=revealed;
    get('outcome').hidden=!revealed;
    if(revealed){
      const best=fmt[side(r.newWon?1:0)];
      const meaning=r.control?best+' left this clean clip untouched.':'Only '+best+' covered the target in time.';
      const result=picks[index]===null?'':picks[index]===2?'You chose a tie. ':'You preferred '+fmt[side(picks[index])]+'. ';
      get('outcome').textContent=result+'A = '+names()[side(0)]+'. B = '+names()[side(1)]+'. '+meaning;
    }
    const count=j=>picks.filter(x=>x===j).length;
    get('countVotes').textContent='Your votes · 20 ms '+count(1)+' · Prior '+count(0)+' · Ties '+count(2);
  }
  function stop(){
    ++nonce;
    if(src){src.onended=null;src.stop();src.disconnect();src=null;}
    current=-1;draw();
  }
  async function start(k){
    if(current===k){stop();return;}
    stop();
    document.dispatchEvent(new Event('playtrial'));
    const ticket=nonce;
    try {
      if(!context) context=new (window.AudioContext||window.webkitAudioContext)();
      await context.resume();
      if(ticket!==nonce)return;
      const r=rows[index], pcm=new Int16Array(Uint8Array.from(atob(r.samples),ch=>ch.charCodeAt(0)).buffer);
      const track=context.createBuffer(1,pcm.length,16000);
      const data=track.getChannelData(0);
      for(let j=0;j<pcm.length;j++) data[j]=pcm[j]/32768;
      if(k!==2)for(const [a,b] of r.edits[side(k)])data.fill(0,a,b);
      src=context.createBufferSource();
      src.buffer=track;
      src.connect(context.destination);
      src.onended=()=>{
        if(ticket!==nonce)return;
        src.disconnect();src=null;
        if(k<2)heard[index][k]=true;
        current=-1;draw();
      };
      src.start();current=k;draw();
    } catch(e) {
      stop();get('trialGuide').textContent='Could not play this sample. Try Safari.';
    }
  }
  function decide(pick){stop();picks[index]=pick;draw();}
  play.forEach((b,j)=>b.onclick=()=>start(j));
  vote.forEach((b,j)=>b.onclick=()=>{if(heard[index].every(Boolean))decide(side(j));});
  get('reveal').onclick=()=>decide(null);
  get('prevTrial').onclick=()=>{stop();index=Math.max(0,index-1);draw();};
  get('nextTrial').onclick=()=>{stop();index=Math.min(rows.length-1,index+1);draw();};
  get('blind').ontoggle=()=>{if(!get('blind').open)stop();};
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
  document.addEventListener('playmix',stop);
  window.addEventListener('hashchange',()=>{if(location.hash==='#article')stop();});
  draw();
}
