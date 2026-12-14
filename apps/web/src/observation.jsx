import React from 'react';

const number=v=>Number.isFinite(v)?v.toPrecision(5):'—';
const stateText={unrouted:'未路由至此专家',not_captured:'未采集此通道或位置',layer_not_captured:'未采集此层',nonfinite:'非有限值',route_not_recorded:'缺少路由记录'};

export function ActivationTrace({values,position,onPick}){
  const bound=Math.max(...values.filter(Number.isFinite).map(Math.abs),1e-12);
  const x=i=>8+204*i/Math.max(1,values.length-1),y=v=>29-22*v/bound;
  const segments=[];
  let line=[];
  values.forEach((v,i)=>{
    if(Number.isFinite(v))line.push([x(i),y(v)]);
    else if(line.length){segments.push(line);line=[];}
  });
  if(line.length)segments.push(line);
  return <figure className="trace"><figcaption>逐 Token 激活 <small>{values.filter(Number.isFinite).length} / {values.length} 有值</small></figcaption>
    <svg viewBox="0 0 220 58" role="img" aria-label="逐 Token 激活，缺失位置断线" onClick={e=>{
      const box=e.currentTarget.getBoundingClientRect(),px=(e.clientX-box.left)*220/box.width;
      onPick(Math.min(values.length-1,Math.max(0,Math.round((px-8)/204*(values.length-1)))));
    }}>
      <path d="M8 29H212" stroke="#546271" strokeDasharray="3 4"/>
      <path d={'M'+x(position)+' 3v52'} stroke="#faf2a7" strokeDasharray="2 3"/>
      {segments.map((pts,j)=>pts.length===1?<circle key={j} cx={pts[0][0]} cy={pts[0][1]} r="2.4" fill="#ede7db"/>:<polyline key={j} points={pts.map(p=>p.join(',')).join(' ')} fill="none" stroke="#e7e4d9" strokeWidth="1.8"/>)}
      {values.map((v,i)=>v===0&&i!==position?<circle key={i} cx={x(i)} cy={y(0)} r="1.8" fill="#ede7db"/>:null)}
      {Number.isFinite(values[position])&&<circle cx={x(position)} cy={y(values[position])} r="3.3" fill="#f9ec70" stroke="#111921"/>}
    </svg><small>横轴为 Token 位置 · 水平虚线为零 · 点击跳转</small></figure>;
}

export function Observation({sample,openParent}){
  const {current,reference,prediction,parent,reason,run,address,position}=sample;
  const query=new URLSearchParams({address,position,download:'true'});
  return <section className="observation">
    <h3>{parent?'与直接父运行对照':'观察证据'}</h3>
    {parent&&<><div className="run-pair"><button title={parent} onClick={()=>openParent(parent)}>父 {parent.slice(0,7)}</button><span>→</span><code title={run}>{run.slice(0,7)}</code></div>
      {reason?<p className="comparison-note">{reason}，当前位置显示本次原始激活。</p>:<>
        <dl><dt>父运行通道值</dt><dd>{number(reference?.after)}</dd><dt>本次通道值</dt><dd>{number(current.after)}</dd>
          <dt>通道差值</dt><dd>{number(sample.activation_delta)}</dd></dl>
        {sample.delta_error_bound>0&&<p>父子联合量化误差上界 ±{number(sample.delta_error_bound)}。{Math.abs(sample.activation_delta)<=sample.delta_error_bound?'该差值在误差范围内，无法据此判定激活发生变化。':'该差值已超出存储量化误差。'}</p>}
        {(stateText[reference?.execution]||stateText[current.execution])&&<small>{[['父运行',reference],['本次',current]].filter(([,v])=>stateText[v?.execution]).map(([k,v])=>k+' '+stateText[v.execution]).join(' · ')}</small>}
        {prediction?.probability_scope==='极简仅保存通道峰值'&&<p>极简记录未保存概率。</p>}{prediction&&prediction.probability_scope!=='极简仅保存通道峰值'&&<><p>下一词 #{prediction.target} <small>{prediction.target_selection}</small></p><dl>
          <dt>原始概率变化</dt><dd>{Number.isFinite(prediction.delta)?number(prediction.delta*100)+' 个百分点':'目标概率未保存'}</dd>
          <dt title="所有下一词概率绝对差之和的一半，范围为 0 到 1">总变差距离 TV</dt><dd>{Number.isFinite(prediction.total_variation)?number(prediction.total_variation):'需完整词表'}</dd></dl></>}
      </>}</>}
    <a className="evidence-link" href={'/api/runs/'+run+'/observation?'+query} download>导出此位置的证据 JSON ↓</a>
  </section>;
}
