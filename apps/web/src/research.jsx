import {StudyResults} from './studyResults';
import React,{useEffect,useState} from 'react';

export function Research({model,run,address,api,target,expertModel,onInspect}){
  const [kind,K]=useState('studies'),[body,B]=useState(''),[result,R]=useState(null),[error,E]=useState(''),[job,J]=useState(null);
  const [advanced,Advanced]=useState(false),[history,H]=useState([]),[prompts,P]=useState('山川与河流\n河水流入海洋'),[held,Held]=useState('冬天河面结冰'),[doses,Doses]=useState('-1, 0, 1'),[targetId,T]=useState('');
  const lines=text=>text.split('\n').map(x=>x.trim()).filter(Boolean);
  useEffect(()=>{let live=true;if(kind==='studies')api('studies?'+new URLSearchParams({model,address})).then(rows=>live&&H(rows)).catch(e=>live&&E(e.message));return()=>{live=false;};},[model,address,kind,job]);
  const examples={
    components:{name:'run_summary',parameters:{run:run||''}},
    'weight-edits':{model:'tiny-bpe',prompt:'河流流向',target_new:'大海',controls:['春天的树木'],layer:1,steps:2},
    compression:{model:'tiny-bpe',prompts:['河流穿过群山。','树林覆盖山坡。']},
    benchmarks:{model:'tiny-bpe',task:'arc_easy',limit:4,seed:42},
    inspect:{targets:{[run||'生成记录编号']:'预期续写'}},
    search:{model,address,prompts:['河水','山川'],holdout:['平原'],target:1,trials:3,lower:-1,upper:1},
    studies:{model,address,prompts:lines(prompts),holdout:lines(held),target:Number(targetId||target||0),doses:doses.trim().split(/[,，\s]+/).filter(Boolean).map(Number)},
    evaluations:{model,prompts:['河流','山脉'],completions:['向东流。','绵延千里。']},
    'checkpoint-comparisons':{model:'tiny',checkpoint:model,prompt:'山河之间',address,target:1},
    alignment:{model:'tiny-bpe',method:'dpo',samples:[{prompt:'天空是',chosen:'蓝色。',rejected:'方形。'},{prompt:'冰融化成',chosen:'水。',rejected:'石头。'}],steps:1},
    fits:{method:'sae',discovery:run?[run]:[],holdout:[],layer:0,steps:20,features:16},
    experiments:{model,prompt:'群山之间有一条河流。',rules:[],capture:{layers:[0],max_mib:64}}
  };
  const text=body||JSON.stringify(examples[kind],null,2);
  async function submit(){
    try{E('');R(null);const spec=kind==='studies'&&!advanced?examples.studies:JSON.parse(text);
      if(kind==='studies'){
        if(!spec.prompts?.length)throw Error('请至少填写一条发现集提示。');
        const all=[...spec.prompts,...(spec.holdout||[])];
        if(new Set(all).size!==all.length)throw Error('发现集和留出集有重复提示。每条提示只能出现一次。');
        if(!spec.doses?.length||spec.doses.some(x=>!Number.isFinite(x))||new Set(spec.doses).size!==spec.doses.length)throw Error('请填入互不重复的有限剂量，以逗号或空格分隔。');
      }
      const {job}=await api(kind,'POST',spec);J(job);
      for(;;){const s=await api('jobs/'+job);if(['failed','cancelled','interrupted'].includes(s.status))throw Error(s.message);R(s.result??s.message);if(s.status==='complete')break;await new Promise(r=>setTimeout(r,500));}
    }catch(e){R(null);E(e.message);}finally{J(null);}
  }
return <><label>研究任务<select value={kind} disabled={!!job} onChange={e=>{K(e.target.value);B('');R(null);}}>{Object.entries({studies:'剂量扫描、消融与恢复',search:'Optuna 剂量搜索',evaluations:'固定续写评测',benchmarks:'ARC-Easy 标准评测',inspect:'Inspect AI 生成结果评分','checkpoint-comparisons':'检查点的参数、梯度与效应','weight-edits':'EasyEdit 局部知识编辑',compression:'LLM Compressor 压缩',alignment:'对齐、奖励与 QLoRA',fits:'探针、SAE 与 Tuned Lens',experiments:'自定义采集与多通道干预',components:'插件与可视化面板'}).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select></label>
    {kind==='studies'&&<><label>已保存研究<select aria-label="已保存研究" value={result?.study||''} onChange={async e=>{try{R(e.target.value?await api('studies/'+e.target.value):null);}catch(ex){E(ex.message);}}}><option value="">选择同模型、同通道的研究</option>{history.map(h=><option value={h.study} key={h.study}>{h.study.slice(0,8)} · 词 #{h.target} · 快照 {h.snapshot.slice(0,7)}</option>)}</select></label>
      <label><input type="checkbox" checked={advanced} onChange={e=>Advanced(e.target.checked)}/> 编辑完整 JSON</label>
      {!advanced&&<fieldset disabled={!!job}><legend>{model} · {address}</legend><label>发现集，每行一条提示<textarea rows="2" value={prompts} onChange={e=>P(e.target.value)}/></label>
        <label>留出集，每行一条提示<textarea rows="2" value={held} onChange={e=>Held(e.target.value)}/></label>
        <label>下一词目标 ID<input type="number" min="0" placeholder={String(target??0)} value={targetId} onChange={e=>T(e.target.value)}/></label>
        <label>加性剂量<input value={doses} onChange={e=>Doses(e.target.value)}/></label></fieldset>}</>}
    {(kind!=='studies'||advanced)&&<label>实验定义<textarea aria-label="研究任务 JSON" rows="13" value={text} onChange={e=>B(e.target.value)}/></label>}
    {kind==='studies'&&expertModel&&<p>剂量扫描支持稠密 FFN。专家模型可以在通道检查器做消融并查看路由。{onInspect&&<button onClick={onInspect}>检查专家通道</button>}</p>}
    <button className="primary" disabled={!!job||(kind==='studies'&&expertModel&&!advanced)} onClick={submit}>提交研究任务</button>{job&&<button onClick={()=>api('jobs/'+job+'/cancel','POST')}>取消计算</button>}
    {run&&<button className="wide" onClick={async()=>{try{R(await api('runs/'+run+'/track','POST'));}catch(e){E(e.message);}}}>登记到本地 MLflow</button>}
    {error&&<p>{error}</p>}{result?.study&&result?.stats?<StudyResults result={result}/>:result?.type==='metrics'?<section><h3>{result.title}</h3>{result.items.map(x=><div className="prob" key={x.label}><span>{x.label}</span><b>{Number(x.value.toFixed(4))}</b></div>)}</section>:result&&<pre className="research-result">{typeof result==='string'?result:JSON.stringify(result,null,2)}</pre>}</>;
}
