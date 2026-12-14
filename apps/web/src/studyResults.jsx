import React,{useState} from 'react';

const pp=v=>Number.isFinite(v)?(100*v).toLocaleString('zh-CN',{maximumSignificantDigits:4}):'—';
export function StudyResults({result}){
  const [split,Split]=useState('holdout');
  const list=result.stats.filter(row=>row.split===split).slice().sort((a,b)=>a.dose-b.dose);
  const extent=Math.max(1e-12,...list.flatMap(r=>[r.mean_delta,r.control_mean_delta]).filter(Number.isFinite).map(Math.abs));
  const px=d=>list.length===1?108:12+192*(d-list[0].dose)/(list.at(-1).dose-list[0].dose||1);
  const py=v=>44-35*v/extent;
  return <section className="study-results"><h3>剂量与下一词概率</h3>
    <p>{result.address.address} · 目标词 #{result.spec.target} · 随机对照 L{result.address.layer}N{result.control}</p>
    <nav>{[['holdout','留出集'],['discovery','发现集']].map(([key,label])=><button key={key} className={split===key?'active':''} onClick={()=>Split(key)}>{label}</button>)}</nav>
    {list.length?<><p>每个剂量 {list[0].n} 条提示，取提示末位置。表中为相对各自基线的平均变化，单位为百分点。</p>
      <figure className="dose-plot"><svg viewBox="0 0 216 88" aria-label="剂量响应，实线为目标通道，虚线为随机对照"><path d="M8 44H208" stroke="#526475"/>
        {[['mean_delta','#f0e276'],['control_mean_delta','#d4d8e2']].map(([key,color],idx)=><g key={key}>
          <polyline points={list.filter(r=>Number.isFinite(r[key])).map(r=>px(r.dose)+','+py(r[key])).join(' ')} fill="none" stroke={color} strokeWidth="2" strokeDasharray={idx?'4 3':undefined}/>
          {list.filter(r=>Number.isFinite(r[key])).map((r,j)=><circle key={j} cx={px(r.dose)} cy={py(r[key])} r={idx?2:3} fill={color}/>)}</g>)}</svg>
        <figcaption>横轴为剂量，水平线为零。实线为目标，虚线为对照。</figcaption></figure>
      <table><thead><tr><th>剂量</th><th>目标通道</th><th>随机对照</th></tr></thead><tbody>{list.map((r,i)=><tr key={i}><td>{r.dose}</td><td>{pp(r.mean_delta)}</td><td>{pp(r.control_mean_delta)}</td></tr>)}</tbody></table>
      <details><summary>按提示重采样的 95% 区间</summary>{list.map((r,i)=><p key={i}>剂量 {r.dose}　{r.bootstrap95?r.bootstrap95.map(pp).join(' 至 ')+' 个百分点':'仅一条提示，无法估计区间'}</p>)}</details></>:<p>本次未设置此样本集。</p>}
    {!result.evidence_version&&<p>历史格式未汇总随机对照均值；原始表中对照行的激活和梯度字段取自目标通道。概率字段可用于比较。</p>}
    <a href={'/api/studies/'+result.study+'/evidence'} download>下载逐提示原始数据（Parquet）↓</a>
    <details><summary>实验定义与快照</summary><pre>{JSON.stringify({study:result.study,snapshot:result.snapshot,...result.spec},null,2)}</pre></details>
  </section>;
}
