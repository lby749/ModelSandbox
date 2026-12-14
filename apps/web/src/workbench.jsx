import React,{useEffect,useRef,useState} from 'react';
import {markerStyles} from './editMarks';
export function Badge({kind,children}){return <span className="action-badge" style={{'--dot':'var(--ui-'+kind+')'}}><i aria-hidden="true"/>{children}</span>}
export async function resultOf(api,path,params,update=()=>{}){
  const {job}=await api(path,'POST',params);
  for(;;){const s=await api('jobs/'+job);update(s.message);
    if(s.status==='complete')return s.result;
    if(['failed','interrupted','cancelled'].includes(s.status))throw Error(s.message);
    await new Promise(r=>setTimeout(r,300));}
}
export function Panel({title,close,children,wide=false}){
  return <div className={'desk-panel '+(wide?'broad':'')} role="dialog" aria-label={title}><header><h2>{title}</h2><button onClick={close} aria-label="关闭面板">×</button></header>{children}</div>;
}
const tensorNames={block_input:'层输入',pre:'通道干预前',post:'通道干预后',ffn_output:'FFN 输出投影后',residual:'层输出残差',final:'下一 Token 全词表概率',route_ids:'路由专家 ID',route_weights:'路由权重'};
export function Inspector({tab,setTab,m,address,pos,i,detail,frame,api,branch,onTag,onEdges,onTarget,close,notify}){
  const [value,V]=useState(0),[operation,Op]=useState('clamp'),[scope,Scope]=useState('position'),[rows,R]=useState({}),[kv,K]=useState(null);
  const [labels,L]=useState([]),[tag,T]=useState(''),[level,Level]=useState('假设'),[note,N]=useState(''),[busy,B]=useState(''),[err,E]=useState('');
  const [weights,W]=useState([]),[edge,G]=useState(null),[dest,D]=useState(''),[weightChanged,Ft]=useState(null);
  const drag=useRef(null),ident=useRef('');
  useEffect(()=>{if(detail?.after!=null)V(detail.after);},[address,pos,detail?.after]);ident.current=m.run+address+pos;
  useEffect(()=>{let live=true;K(null);E('');W([]);G(null);Ft(null);V(detail?.after??0);
    api('runs/'+m.run+'/tensors?layer='+i+'&position='+pos).then(s=>live&&R(s.tensors)).catch(e=>live&&E(e.message));
    api('runs/'+m.run+'/labels?address='+address).then(x=>live&&L(x)).catch(e=>live&&E(e.message));
    return()=>{live=false;};},[m.run,address,pos]);
  async function task(fn){const id=ident.current;B('处理中');E('');try{await fn(()=>id===ident.current);}catch(e){if(id===ident.current)E(e.message);}finally{B('');}}
  useEffect(()=>{if(tab!=='连接')return;let live=true;B('读取真实投影权重');
    resultOf(api,'diagnostic/weights',{run:m.run,address,position:pos}).then(x=>{if(live){W(x.edges);onEdges(x.edges);Ft(x.finetune_delta??null);G(x.edges[0]||null);}}).catch(e=>live&&E(e.message)).finally(()=>live&&B(''));
    return()=>{live=false;};},[tab,address,m.run,pos]);
  async function editActivation(){const phase=scope==='all'?'both':scope==='prefill'?'prefill':scope==='decode'?'decode':pos<m.prompt_length?'prefill':'decode';
    const rule={op:operation,address,value:Number(value),upper:Number(value),phase,position:scope==='position'?pos:'all'};
    if(operation.endsWith('median_add'))rule.source=m.spec.parent||m.run;
    await branch({rules:[...m.spec.rules,rule]},i,address,pos);}
  async function writeEdge(){
    if(!edge)return;const previous=m.spec.connections||[],actual=dest.trim()||edge.destination;
    const target=edge.kind==='ffn_link'?await api('resolve?'+new URLSearchParams({run:m.run,address:actual})):null;
    const position=edge.position??'all', changed=e=>e.kind===edge.kind&&e.source===edge.source&&(e.position??'all')===position;
    const keep=previous.filter(e=>!(changed(e)&&(e.destination===edge.destination||e.destination===actual)));
    if(actual!==edge.destination && edge.kind==='projection')keep.push({kind:edge.kind,source:edge.source,destination:edge.destination,position,value:0});
    const next={kind:edge.kind,source:edge.source,destination:actual,value:Number(edge.value),position};
    await branch({backend:'native',connections:[...keep,next]},target?.layer??i,address,pos);}
  const visible=weights.slice(0,5),activeEdges=m.resolved_connections||[];
  const choose=e=>{const saved=activeEdges.find(x=>x.source===e.source&&x.destination===e.destination);
    G({...e,position:e.position??saved?.position??'all',value:saved?.value??e.value});D('');};
  return <Panel title={address+' · 通道检查器'} close={close} wide><nav>{['输入输出','缓存','调激活','连接','标签'].map(v=><button key={v} className={tab===v?'active':''} onClick={()=>setTab(v)}>{v}</button>)}</nav>
  <small>Token {pos} · {m.tokens[pos]} · {m.model.family}</small>
  {tab==='输入输出'&&<><h3>输入提示</h3><p>{m.spec.prompt}</p><small>输入 Token ID</small><pre>{m.ids.slice(0,m.prompt_length).join(' ')}</pre><h3>模型回复</h3><p>{m.generated_text||'本次只计算了下一 Token 的分布。'}</p>
    <h3>选中通道</h3><p>干预前 {detail?.before??'—'} → 干预后 {detail?.after??'—'}</p>
    <h3>预测下一个 Token</h3>{frame?.final?.top?.slice(0,4).map(x=><div key={x.id}>{x.text} · {(100*x.p).toFixed(3)}%</div>)}</>}
  {tab==='缓存'&&<><h3>运行时保存的张量</h3>{Object.entries(rows).map(([k,v])=><details key={k}><summary>{tensorNames[k]||k}　[{v.shape.join(' × ')}]　{v.dtype}</summary><pre>{JSON.stringify(v.values)}</pre></details>)}
    <p>这条机制记录按前缀重算。KV 可用同一快照独立重算。轻量档校对摘要中保存的词概率，完整档校对全词表。</p><button disabled={!!busy} onClick={()=>task(async valid=>{const r=await resultOf(api,'diagnostic/kv',{run:m.run,address,position:pos},B);if(valid())K(r);})}>读取真实 KV／循环状态</button>
    {kv&&<><small>{kv.type} · {kv.probability_check_scope||'完整词表'}概率最大差 {kv.probability_max_diff}</small>{Object.entries(kv.tensors).map(([k,v])=><details key={k} open><summary>{k} · [{v.shape.join(' × ')}]</summary><pre>{JSON.stringify(v.values)}</pre></details>)}</>}</>}
  {tab==='调激活'&&<><p>当前值 <strong>{detail?.after??'—'}</strong></p><label>操作<select value={operation} onChange={e=>Op(e.target.value)}>{Object.entries({clamp:'设为指定值',add:'加上数值',scale:'乘以倍率',zero:'消融置零',tk_z_median_add:'tk/core.py · 校准剂量',residual_median_add:'src/steer.py · 校准剂量'}).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select></label>
    {operation!=='zero'&&<label>数值／剂量<input type="number" step="any" value={value} onChange={e=>V(e.target.value)}/></label>}
    <label>生效范围<select value={scope} onChange={e=>Scope(e.target.value)}>{Object.entries({position:'当前 Token',prefill:'整个输入提示',decode:'生成位置',all:'输入与生成'}).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select></label>
    <button className="primary" disabled={!!busy} onClick={()=>task(editActivation)}>应用并比较分支</button></>}
  {tab==='连接'&&<><small>灰白实线是原始投影，粉色表示连接改动，虚线表示新增的跨层连接。选线后上下拖动改系数，拖动末端到另一个目标可改接。</small>
    <svg className="wire-editor" viewBox="0 0 440 190" onPointerMove={e=>{if(drag.current?.type==='gain'){const d=drag.current;G({...d.edge,value:+(d.edge.value+(d.y-e.clientY)*.01).toFixed(5)});}}}
    onPointerUp={e=>{const d=drag.current;if(d?.type==='end'){const rect=e.currentTarget.getBoundingClientRect(),y=(e.clientY-rect.top)*190/rect.height;
      const idx=Math.round((y-22)/35);if(visible[idx])D(visible[idx].destination);}drag.current=null;}}>
      <text x="5" y="100">{address}</text>{visible.map((x,j)=>{const y=22+j*35,a=activeEdges.some(e=>e.source===x.source&&e.destination===x.destination);
        return <g key={x.destination}><path d={'M100 95 Q210 95 306 '+y} fill="none" stroke={a?'var(--ui-connection)':'#d8e1ed'} strokeWidth={edge?.destination===x.destination?4:2}/>
        <path d={'M100 95 Q210 95 306 '+y} fill="none" stroke="transparent" strokeWidth="16" onPointerDown={e=>{choose(x);drag.current={type:'gain',edge:{...x,value:activeEdges.find(v=>v.source===x.source&&v.destination===x.destination)?.value??x.value},y:e.clientY};e.target.setPointerCapture(e.pointerId);}}/>
        <circle cx="306" cy={y} r="7" fill="#fff7dd" onPointerDown={e=>{choose(x);drag.current={type:'end'};e.target.setPointerCapture(e.pointerId);}}/><text x="319" y={y+4}>{x.destination}</text></g>})}</svg>
    <button onClick={()=>{onTarget(address);close();}}>从此通道连到后续层的神经元</button>
    {activeEdges.filter(x=>x.source===address).map(x=><button key={x.destination} onClick={()=>choose(x)}>{x.source} → {x.destination}</button>)}
    {edge&&<><label>目标<input value={dest||edge.destination} onChange={e=>D(e.target.value)}/></label><label>系数<input type="number" value={edge.value} step=".01" onChange={e=>G({...edge,value:e.target.value})}/></label>
    <button className="primary" disabled={!!busy} onClick={()=>task(writeEdge)}>应用连接改动</button></>}
    {weightChanged>0&&<Badge kind="training">参数变化 L2 {weightChanged.toPrecision(4)}</Badge>}</>}
  {tab==='标签'&&<><h3>用途与解释证据</h3>{labels.map(x=><div key={x.tag}><Badge kind="tag">{x.tag}</Badge> {x.level} · {x.note}<small>　记录 {x.run.slice(0,8)}{x.position!=null?' · Token '+x.position:''}</small><button onClick={()=>task(async()=>{const y=await api('labels','POST',{run:m.run,address,position:pos,tag:x.tag,remove:true});L(y.labels);onTag(x,null);})}>删除</button></div>)}
    <label>用途标签<input value={tag} onChange={e=>T(e.target.value)} placeholder="例如：数词提示上高激活"/></label><select value={level} onChange={e=>Level(e.target.value)}>{['假设','观察','已验证'].map(x=><option key={x}>{x}</option>)}</select>
    <label>证据备注<textarea value={note} onChange={e=>N(e.target.value)}/></label><button className="primary" disabled={!tag.trim()||!!busy} onClick={()=>task(async()=>{const y=await api('labels','POST',{run:m.run,address,position:pos,tag,level,note});L(y.labels);T('');N('');onTag(labels.find(x=>x.tag===y.tag)||null,y.labels.find(x=>x.tag===y.tag));})}>保存标签与实验来源</button></>}
  {busy&&<p>{busy}</p>}{err&&<p className="issue">{err}</p>}</Panel>;
}

export function ChatPanel({api,models,model,capture,choose,close,openRun}){
  const [threads,Threads]=useState(()=>JSON.parse(localStorage.getItem('ms-chat-v1')||'{}')),[text,T]=useState(''),[pending,P]=useState(null),[job,J]=useState(null),[error,E]=useState(''),[max,Max]=useState(96),[think,Think]=useState(false);
  const entries=threads[model]||[];
  useEffect(()=>{let live=true;api('conversations?model='+encodeURIComponent(model)).then(rows=>{if(live&&rows.length)Threads(old=>({...old,[model]:rows}));}).catch(e=>live&&E(e.message));return()=>{live=false;};},[model]);
  function store(xs){const next={...threads,[model]:xs};Threads(next);localStorage.setItem('ms-chat-v1',JSON.stringify(next));}
  async function send(){if(!text.trim()||job)return;const user=text.trim();T('');E('');P({user,answer:''});
    try{const history=entries.flatMap(x=>[{role:'user',content:x.user},{role:'assistant',content:x.answer||'（空回复）'}]);
      const {job}=await api('chat','POST',{model,messages:[...history,{role:'user',content:user}],max_tokens:+max,thinking:think,desktop_history:true});J(job);
      for(;;){const s=await api('jobs/'+job);const v=await api('chat/'+job);P({...v,user});
        if(s.status==='complete'){store([...entries,{user,answer:v.answer,reasoning:v.reasoning,id:job}]);break;}
        if(['failed','cancelled','interrupted'].includes(s.status))throw Error(s.message);await new Promise(r=>setTimeout(r,250));}
    }catch(e){E(e.message);T(user);}finally{J(null);P(null);}}
  return <Panel title="模型对话" close={close} wide><select disabled={!!job} value={model} onChange={e=>choose(e.target.value)}>{models.map(x=><option key={x.key} value={x.key}>{x.name||x.key}</option>)}</select>
    <div className="conversation">{[...entries,...(pending?[pending]:[])].map((x,k)=><section key={k}><b>你</b><p>{x.user}</p><b>模型</b>{x.reasoning&&<details><summary>思考过程</summary><p>{x.reasoning}</p></details>}<p>{x.answer||'…'}</p>{x.id&&<button onClick={async()=>{try{const v=await resultOf(api,'observe-chat',{conversation:x.id,capture});await openRun(v.run);close();}catch(e){E(e.message);}}}>在 3D 中观察这一轮</button>}</section>)}</div>
    <textarea aria-label="对话输入" value={text} onChange={e=>T(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.nativeEvent.isComposing){e.preventDefault();send();}}} placeholder="输入问题，Enter 发送"/>
    <div className="panel-actions"><label>回复上限<input type="number" min="1" max="2048" value={max} onChange={e=>Max(e.target.value)}/></label><label><input type="checkbox" checked={think} onChange={e=>Think(e.target.checked)}/>模板思考模式</label>
    {job?<button onClick={()=>api('jobs/'+job+'/cancel','POST')}>停止生成</button>:<button onClick={send} disabled={!text.trim()}>发送</button>}</div>{error&&<p className="issue">{error}</p>}</Panel>;
}

export function actionKind(e){
  const a=e.action;if(e.params.connections?.length||a==='connection_edit')return 'connection';
  if(e.params.rules?.some(x=>x.op==='zero'))return 'ablation';
  if(e.params.rules?.length||a==='activation_branch')return 'activation';
  if(/train|alignment|edit|compress/.test(a))return 'training';
  if(/label/.test(a))return 'tag';return 'view';
}
export function Timeline({events,close,show,follow,Follow}){
  const [only,O]=useState(false),[speed,Speed]=useState(1),[playing,P]=useState(false),[cursor,C]=useState(0);
  const generation=useRef(0),[page,Page]=useState(0);
  const filtered=events.filter(x=>!only||x.actor==='MCP'),batch=useRef([]),timer=useRef(null);
  const pageCount=Math.max(1,Math.ceil(filtered.length/80)),shownPage=Math.min(page,pageCount-1),end=Math.max(0,filtered.length-80*shownPage),start=Math.max(0,end-80);
  function stop(){generation.current++;clearTimeout(timer.current);P(false);}
  useEffect(()=>()=>{generation.current++;clearTimeout(timer.current);},[]);
  function play(){if(playing){stop();return;}batch.current=filtered.slice();const id=++generation.current;P(true);
    const next=async n=>{if(n>=batch.current.length){stop();return;}C(n);await show(batch.current[n]);if(generation.current!==id)return;timer.current=setTimeout(()=>next(n+1),800/speed);};next(cursor>=filtered.length-1?0:cursor);}
  return <Panel title="操作轨迹 · 按事件重绘" close={close}><div className="panel-actions"><button onClick={play}>{playing?'暂停':'播放流程'}</button><select value={speed} onChange={e=>Speed(+e.target.value)}>{[.5,1,2,4].map(s=><option value={s} key={s}>{s}×</option>)}</select></div>
    <label><input type="checkbox" checked={only} onChange={e=>{O(e.target.checked);C(0);Page(0);stop();}}/> 只看 Agent</label><label><input type="checkbox" checked={follow} onChange={e=>Follow(e.target.checked)}/> 跟随 Agent</label>
    <input aria-label="流程游标" type="range" min={0} max={Math.max(0,filtered.length-1)} value={Math.min(cursor,Math.max(0,filtered.length-1))} onChange={e=>{stop();C(+e.target.value);if(filtered[+e.target.value])show(filtered[+e.target.value]);}}/>
    {pageCount>1&&<div className="panel-actions"><button disabled={shownPage===0} onClick={()=>Page(shownPage-1)}>较新步骤</button><small>{shownPage+1} / {pageCount}</small><button disabled={shownPage>=pageCount-1} onClick={()=>Page(shownPage+1)}>较早步骤</button></div>}
    <div className="flow-nodes">{filtered.slice(start,end).reverse().map((e,j)=><button key={e.seq} className={filtered[cursor]?.seq===e.seq?'active':''} onClick={()=>{stop();C(end-1-j);show(e);}}><Badge kind={actionKind(e)}>{e.actor}</Badge><b>{e.action}</b><small>{e.params.address||e.params.source||e.params.model||''}　{e.display_status||e.status}</small></button>)}</div></Panel>;
}
export function ReplayCard({event,api,close}){
  const [data,setData]=useState(null),[plot,Plot]=useState(null),[error,fail]=useState('');
  useEffect(()=>{let live=true;setData(null);Plot(null);fail('');
    async function read(){
      let detail=null;
      const phase=event.outcome.phase,finished=phase==='complete';
      if(event.artifacts.conversation&&finished){const c=await api('chat/'+event.artifacts.conversation);
        detail={输入:c.messages.at(-1)?.content,回复:c.answer,生成数量:c.output_ids.length};
      }else if(event.job&&finished){const j=await api('jobs/'+event.job),r=j.result||{};
        const metrics=r.metrics?.at?.(-1);
        const losses=(Array.isArray(r.metrics)?r.metrics:[]).map(x=>x.loss).filter(Number.isFinite);
        if(live&&losses.length>1)Plot(losses);
        detail=Object.fromEntries(Object.entries({...r,...metrics}).filter(([k,v])=>typeof v==='number'||typeof v==='boolean').slice(0,8));
        if(r.metrics?.length)detail['各步损失']=r.metrics.map(x=>Number.isFinite(x.loss)?x.loss.toPrecision(4):'').filter(Boolean).join(' → ');
        if(r.tensors)detail['缓存形状']=Object.entries(r.tensors).map(([k,v])=>k+' ['+v.shape.join(' × ')+']').join('，');
      }else if(event.params.run&&/cached_tensors/.test(event.action)&&event.params.layer!=null){
        const p=event.params,v=await api('runs/'+p.run+'/tensors?'+new URLSearchParams({layer:p.layer,position:p.position||0,start:p.start||0}));
        detail=Object.fromEntries(Object.entries(v.tensors).map(([k,x])=>[k,x.shape.join(' × ')]));
      }else if(event.params.run&&event.params.address&&/查询|activation_query|检查通道|scene_card/.test(event.action)){
        const p=event.params, v=await api('runs/'+p.run+'/neuron?'+new URLSearchParams({address:p.address,position:p.position??0}));
        detail={'干预前':v.before,'干预后':v.after};
      }
      if(live)setData(detail);
    }
    read().catch(e=>live&&fail(e.message));return ()=>{live=false;};
  },[event.seq]);
  return <div className="step-card"><div><Badge kind={actionKind(event)}>{event.actor}</Badge> <strong>{event.action}</strong><button aria-label="关闭回放步骤" onClick={close}>×</button></div>
    <small>{[event.params.panel,event.params.address,event.params.model,event.params.tag,event.params.position!=null?'Token '+event.params.position:''].filter(Boolean).join(' · ')}</small>
    <p>{event.display_status||event.outcome.phase||('HTTP '+event.status)}</p>{plot&&<svg viewBox="0 0 220 54" width="220" height="54" aria-label="各优化步的实测损失"><polyline fill="none" stroke="var(--ui-training)" strokeWidth="3" points={plot.map((y,i)=>[3+214*i/(plot.length-1),48-42*(y-Math.min(...plot))/(Math.max(...plot)-Math.min(...plot)||1)].join(',')).join(' ')}/></svg>}{data&&Object.entries(data).map(([k,v])=><div key={k}><b>{k}</b>　{String(v)}</div>)}{error&&<small>{error}</small>}</div>;
}

