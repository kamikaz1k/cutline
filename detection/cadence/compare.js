function startComparison(data, mix) {
  const id = key=>document.getElementById(key);
  const pct = n=>(100*n/938).toFixed(1)+'%';
  const change = n=>n>0?'+'+n:String(n).replace('-','−');
  const buttons = document.querySelectorAll('[data-delay]');
  const controller = mix ? makePlayer(mix) : null;
  const state={ms:100,grid:10,tier:'primary',base:'prior'};
  function reference(ms) {
    switch(state.base) {
      case 'slow':return '80 ms, recalibrated';
      case 'thin':return 'One decision in four';
      case 'old':return 'Tuned Nemotron at 80 ms';
      default:return ms===100?'Adaptive Earlybird':ms===500?'Staged Nemotron':state.grid===10?'Tuned Nemotron':'Direct classifier';
    }
  }
  function view(ms) {
    const group=data[state.grid][ms], prior=group.prior;
    const fast=group['fast-'+state.tier];
    const before=group[['thin','slow'].includes(state.base)?state.base+'-'+state.tier:state.base];
    const delta=fast.accepted-before.accepted;
    const qualifies=fast.ordinary<=prior.ordinary && fast.confusable<=prior.confusable;
    const within=fast.ordinary<=before.ordinary && fast.confusable<=before.confusable;
    return {delta,fast,before,qualifies,within,prior,comparison:fast.versus[state.base]};
  }
  function refresh() {
    state.grid=Number(id('grid').value);state.tier=id('tier').value;state.base=id('base').value;
    const {ms,tier,grid,base}=state;
    for(const button of buttons) {
      const time=Number(button.dataset.delay);
      const {delta,fast,within,qualifies}=view(time);
      button.setAttribute('aria-pressed',String(time===ms));
      const verdict=(!within||!qualifies)?'Over limit':delta===0?'Tied':'In limits';
      button.innerHTML='<span>'+time+' ms</span><b>'+fast.accepted+'</b><small>'+change(delta)+' · '+verdict+'</small>';
    }
    const {delta,fast,before,within,qualifies,prior,comparison}=view(ms);
    const outcome=!qualifies?'Over the historical limits':!within?'More false alerts than this comparison':delta>0?'More on time within both limits':delta===0?'Same on-time count':'Lower on-time count';
    const colour=qualifies&&within&&delta>0?'good':!qualifies||!within?'bad':'muted';
    const previous=reference(ms);
    const row=(k,label,limit=false)=>{
      const cls=limit&&fast[k]>before[k]?'bad':'';
      return '<tr><th scope="row">'+label+'</th><td>'+before[k]+'</td><td class="'+cls+'">'+fast[k]+'</td><td class="'+cls+'">'+change(fast[k]-before[k])+'</td></tr>';
    };
    const bar=(caption,n,cls)=>'<div class="meter '+cls+'"><div class="topline"><span>'+caption+'</span><b>'+n+' · '+pct(n)+'</b></div><div class="track"><span style="width:'+pct(n)+'"></span></div></div>';
    const uncertain=comparison.ci&&comparison.ci[0]<=0&&comparison.ci[1]>=0;
    let interval=comparison.ci?' Paired 95% interval for the change in coverage is '+change(Number(comparison.ci[0].toFixed(1)))+' to '+change(Number(comparison.ci[1].toFixed(1)))+' percentage points.'+(uncertain?' A tie is plausible.':''):'';
    id('verdict').innerHTML=
       '<div class="comp"><div class="onTime"><p class="outcome '+colour+'">'+outcome+'</p>'+
       '<div class="number">'+change(delta)+' <span>words on time</span></div>'+
       bar('20 ms decisions',fast.accepted,'new')+bar(previous,before.accepted,'old')+
       '<p class="paired">'+comparison.addedPass+' newly on time, '+comparison.lostPass+' lost.'+interval+'</p></div>'+
       '<div><table><thead><tr><th>Count</th><th>Before</th><th>Now</th><th>Δ</th></tr></thead><tbody>'+
       row('ordinary','Ordinary alerts',true)+row('confusable','Soundalike alerts',true)+row('unmatched','Extra alerts¹',true)+
       row('full','Entire word muted')+row('open','Fully audible')+'</tbody></table>'+
       '<p class="small">The historical limits are '+prior.ordinary+' ordinary alerts in 10.36 hours and '+prior.confusable+' soundalike alerts in 1.88 hours. ¹Extra alerts have no target match on clips with marked words.</p></div></div>';
    const choice={prior:'The previous best at '+ms+' ms is '+previous+'.',
      slow:'The same new model can act every fourth tick, using its own validation thresholds.',
      thin:'Identical model, smoothing and thresholds. Only every fourth decision can change the audio.',
      old:'The previous tuned encoder used one 80 ms speech stream and its matched thresholds.'};
    id('context').textContent=(tier==='primary'?'Primary setting. ':'Sensitivity check with a separately locked setting. ')+choice[base]+
       ' The '+grid+' ms grid changes where a cut may begin. Every replay includes a 20 ms safety margin and estimated processing time.';
    if(controller) controller(state);
  }
  for(const button of buttons) button.onclick=()=>{state.ms=Number(button.dataset.delay);refresh();};
  for(const key of ['grid','tier','base']) id(key).addEventListener('change',refresh);
  function followSelection(){
    const picked=/^#listen-(100|250|500)(?:-(10|20)-(primary|strict|matched))?$/.exec(location.hash);
    if(!picked) return false;
    state.ms=Number(picked[1]);
    id('grid').value=picked[2]||'10';
    id('tier').value=picked[3]||'primary';
    // The listening montage always compares with the previous winner at this delay.
    id('base').value='prior';
    refresh();
    requestAnimationFrame(()=>id('listen').scrollIntoView({block:'start'}));
    return true;
  }
  if(controller) window.addEventListener('hashchange',followSelection);
  if(!controller||!followSelection()) refresh();
}

