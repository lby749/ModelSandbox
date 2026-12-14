import React,{useEffect,useRef,useState} from 'react';
import {createRoot} from 'react-dom/client';
import {Observation,ActivationTrace} from './observation';
import {defaults,Theme,Palette} from './theme';
import {useJournal} from './journal';
import {World} from './world';
import {Research} from './research';
import {TokenProfile} from './tokenProfile';
import {TokenReplay} from './tokenReplay';
import {ComputePanel} from './compute';
import {colorRows,difference} from './colors';
import {pack,unpack,searchRanges} from './selection';
import './style.css';
import './layout.css';
import {Inspector,ChatPanel,Timeline,Panel,Badge,ReplayCard,actionKind} from './workbench';
import './workbench.css';
import './lab.css';

const sessionKey=sessionStorage.getItem('ms-action-session')||crypto.randomUUID();
sessionStorage.setItem('ms-action-session',sessionKey);

async function api(path,method='GET',body){
  const res=await fetch('/api/'+path,{method,headers:{'x-sandbox-actor':'GUI','x-sandbox-session':sessionKey,...(body?{'Content-Type':'application/json'}:{})},body:body?JSON.stringify(body):undefined});
  if(!res.ok){const e=await res.json();throw Error(typeof e.detail==='string'?e.detail:JSON.stringify(e.detail));}
  return res.json();
}
const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const fmt=v=>Number.isFinite(v)?Number(v).toPrecision(5):'—';
const pct=v=>(v*100).toFixed(3)+'%';
const names={tiny:'自建 GPT‑2 · 中文', 'tiny-bpe':'自建 GPT‑2 · BPE',qwen:'Qwen2.5 · 0.5B',gpa:'GPA‑v1.5 · 文本主干','qwen35-0.8B':'Qwen3.5 · 0.8B','qwen35-2B':'Qwen3.5 · 2B','qwen35-4B':'Qwen3.5 · 4B','gemma3-4b':'Gemma 3 · 4B IT','granite-moe':'Granite 3.1 · 1B MoE'};
function label(meta,i,n){return meta?.expert_width?'L'+i+'E'+Math.floor(n/meta.expert_width)+'N'+n%meta.expert_width:'L'+i+'N'+n;}
function Prob({title,obj}){
  return <section><h3>{title}</h3>{obj?.top.map(t=><div className="prob" key={t.id}><code>{t.text.trim()||'␣'} <small>#{t.id}</small></code><span>{pct(t.p)}</span></div>)}{obj&&<small>其余词表（Top {obj.top.length} 以外） {pct(obj.other)}</small>}</section>;
}
function App(){
  const [historyMatches,HistoryMatches]=useState(null);
  const [capture,Capture]=useState({profile:'compact',precision:'int8',budget_kib:128}),[draftCapture,DraftCapture]=useState(null);
  useEffect(()=>{let live=true;api('settings/capture').then(c=>live&&Capture(c)).catch(e=>live&&E(e.message));return()=>{live=false;};},[]);
  function captureSettings(){DraftCapture({...capture});Desk('capture');}
  const [fixedBound,FixedBound]=useState('');
  const [colors,Colors]=useState(defaults),[paletteDraft,PaletteDraft]=useState(null),[savingColors,SavingColors]=useState(false);
  const palette=paletteDraft||colors;
  const [sides,Sides]=useState({left:true,right:true}),nav=useJournal(),edits=useJournal(),commandLock=useRef(false);
  const [commandBusy,CommandBusy]=useState(false),keyHandler=useRef(null);
  useEffect(()=>{let live=true;api('settings/colors').then(x=>live&&Colors({...defaults,...x})).catch(e=>live&&E(e.message));return()=>{live=false;};},[]);
  useEffect(()=>{for(const [key,color] of Object.entries(palette))document.documentElement.style.setProperty('--ui-'+key,color);},[palette]);
  async function saveColors(){
    SavingColors(true);try{const value=await api('settings/colors','PUT',paletteDraft);Colors({...defaults,...value});PaletteDraft(null);Desk('');Notice('配色已保存');}
    catch(e){E(e.message);}finally{SavingColors(false);}
  }
  const [preview,Preview]=useState(null),previewing=useRef(true);
  const [notice,Notice]=useState(''),[switching,Switching]=useState(false),[refreshing,Refreshing]=useState(false);
  const navigation=useRef(0),pendingChoice=useRef(false),writes=useRef(Promise.resolve()),dirtyDraft=useRef(false),refreshAction=useRef(null);
  const [drawer,Drawer]=useState(''),[historyQuery,HistoryQuery]=useState('');
  const [desk,Desk]=useState(''),[tab,Tab]=useState('输入输出'),[menu,Menu]=useState(null),[missing,Missing]=useState(null),[panorama,Panorama]=useState(true);
  useEffect(()=>{if(desk!=='settings'&&paletteDraft)PaletteDraft(null);},[desk,paletteDraft]);
  const [wireSource,WireSource]=useState(null),[edges,Edges]=useState([]),[tags,Tags]=useState([]),[path,Path]=useState(''),[tagRev,TagRev]=useState(0);
  const [changes,Changes]=useState(null);
  const [activity,Activity]=useState([]),[stepCard,StepCard]=useState(null),[follow,Follow]=useState(false);const activityCursor=useRef(0),followed=useRef(0);
  const [models,setModels]=useState([]),[model,setModel]=useState('tiny'),[runs,setRuns]=useState([]),[m,M]=useState(null),[prompt,P]=useState('山河之间'),[steps,Steps]=useState(0);
  const [pos,X]=useState(0),[selected,S]=useState({i:0,n:0}),[search,Q]=useState('L0N0'),[focus,F]=useState(null),[spacing,Spacing]=useState(2.6),[view,V]=useState(0);
  const [buf,B]=useState(null),[detail,D]=useState(null),[frame,A]=useState(null),[rank,K]=useState([]),[mode,Mode]=useState('raw'),[readError,ReadError]=useState('');
  const [original,Original]=useState(null),[dual,Dual]=useState(false),sync=useRef({});
  const [lensIds,LensIds]=useState([]),[trained,Trained]=useState(null);
  const [ranges,Ranges]=useState([]),[loop,Loop]=useState([0,0]);
  const [liveFrame,LiveFrame]=useState(null);
  const [backend,Backend]=useState('auto');
  const [pose,Pose]=useState(null),past=useRef([]),[pinned,Pinned]=useState([]);
  const [play,Play]=useState(0),[speed,Speed]=useState(1),[err,E]=useState(''),[busy,Busy]=useState(''),[job,J]=useState(null),[op,Op]=useState('zero'),[dose,Dose]=useState(1);
  useEffect(()=>{if(job)localStorage.setItem('ms-last-job',job);},[job]);
  const [panel,setSidePanel]=useState('神经元'),[favorites,Favs]=useState(()=>JSON.parse(localStorage.getItem('ms-favs')||'[]')),[method,Method]=useState('continue');
  const revision=useRef(0),epoch=useRef(0),active=useRef(null),[training,Tlog]=useState(null);
  const address=label(m?.model,selected.i,selected.n);
  const sample=detail?.run===m?.run&&detail?.address===address&&detail?.position===pos?detail:null;
  const shown=sample?.current,paired=!!sample?.prediction,showDual=dual&&paired,displayMode=mode==='delta'&&!paired?'raw':mode;
  useEffect(()=>{let live=true;HistoryMatches(null);
    const q=historyQuery.trim();if(!q)return;
    const t=setTimeout(()=>api('runs?q='+encodeURIComponent(q)).then(rows=>live&&HistoryMatches({q,rows})).catch(e=>live&&E(e.message)),180);
    return()=>{live=false;clearTimeout(t);};},[historyQuery,runs]);
  const filteredRuns=historyMatches?.q===historyQuery.trim()?historyMatches.rows:runs.filter(r=>(r.prompt+' '+r.model+' '+r.run+' '+(r.parent?'分支':'基线')).toLowerCase().includes(historyQuery.trim().toLowerCase()));
  useEffect(()=>{const escape=e=>{if(e.key==='Escape'){if(menu)Menu(null);else if(desk){PaletteDraft(null);Desk('');}else Drawer('');}};window.addEventListener('keydown',escape);return()=>window.removeEventListener('keydown',escape);},[menu,desk]);
  function remember(loc){
    const current=nav.state.entries[nav.state.index];
    if(!current||current.run!==loc.run||current.model!==loc.model)nav.push(loc);
  }
  function here(){return {model,run:m?.run,address,position:pos,focus,camera:pose,layout:'horizontal-stack'};}
  useEffect(()=>{
    const current=nav.state.entries[nav.state.index];
    if(m&&current?.run===m.run)Object.assign(current,{address,position:pos,focus,camera:pose});
  },[m,address,pos,focus,pose]);
  async function restore(loc){
    if(!loc.run)return chooseModel(loc.model);
    const target={address:loc.address,position:loc.position,focus:loc.focus,camera:loc.camera,layout:'horizontal-stack'};
    return openShared(loc.run,false,++navigation.current,loc.address?target:null);
  }
  async function backForward(direction){
    const index=nav.state.index+direction,item=nav.state.entries[index];if(!item)return;
    const old=nav.state.index;nav.state.entries[old]=here();nav.move(index);
    if(!await restore(item))nav.move(old);
  }
  async function editStep(direction){
    let entry=edits.state.entries[edits.state.index+(direction>0?1:0)];
    if(direction<0&&m?.spec.parent&&(!entry||entry.after.run!==m.run)){
      entry={kind:'run',before:{model,run:m.spec.parent},after:here()};edits.insertAncestor(entry);
    }
    if(!entry)return;
    const to=direction<0?entry.before:entry.after;
    if(entry.kind==='tag'){
      const expected=direction<0?entry.newTag:entry.oldTag,replacement=direction<0?entry.oldTag:entry.newTag;
      const mutation=replacement||{run:entry.after.run,address:entry.after.address,tag:entry.tag,position:entry.after.position,remove:true};
      await api('labels','POST',{...mutation,expected:expected??null});
      TagRev(n=>n+1);Notice(direction<0?'已撤销标签改动':'已重做标签改动');
    }else if(!await restore(to))return;
    edits.move(edits.state.index+direction);
  }
  async function perform(action){
    if(busy||switching||commandLock.current)return;commandLock.current=true;CommandBusy(true);
    try{await action();}catch(e){E(e.message);}finally{commandLock.current=false;CommandBusy(false);}
  }
  const lastEdit=edits.state.entries[edits.state.index],nextEdit=edits.state.entries[edits.state.index+1];
  const canUndo=!!m&&(lastEdit?.after.run===m.run||!!m.spec.parent),canRedo=!!m&&nextEdit?.before.run===m.run;
  keyHandler.current=e=>{
    if(e.altKey&&(e.key==='ArrowLeft'||e.key==='ArrowRight')){e.preventDefault();perform(()=>backForward(e.key==='ArrowLeft'?-1:1));return;}
    if(!(e.ctrlKey||e.metaKey)||e.target.closest?.('input,textarea,select,[contenteditable=true]'))return;
    const k=e.key.toLowerCase(),redo=k==='y'||(k==='z'&&e.shiftKey);
    if(k==='z'||k==='y'){e.preventDefault();if(redo?canRedo:canUndo)perform(()=>editStep(redo?1:-1));}
  };
  useEffect(()=>{const key=e=>keyHandler.current(e);window.addEventListener('keydown',key);return()=>window.removeEventListener('keydown',key);},[]);
  async function refresh(){const [catalog,history]=await Promise.all([api('models'),api('runs')]);setModels(catalog);setRuns(history);return history;}
  function initialLocation(rec){
    const winner=rec.capture_format?.ranking?.[0];
    return winner?{address:winner.address,position:winner.position}:{address:label(rec.model,rec.layers[0],0),position:rec.prompt_length-1};
  }
  async function open(run,state,record){
    const id=++epoch.current,rec=record||await api('runs/'+run);if(id!==epoch.current)return;
    const preferred=initialLocation(rec),a=state?.address||preferred.address,parsed=await api('resolve?'+new URLSearchParams({run,address:a}));
    if(id!==epoch.current)return;
    if(rec.run!==active.current){Dual(false);Mode('raw');FixedBound('');Panorama(true);Notice('已打开 '+modelName(rec.model.key)+' · '+run.slice(0,7));}Original(null);
    remember({model:rec.model.key,run,address:a,position:state?.position??preferred.position,focus:state?.focus??null,camera:state?.camera??null});previewing.current=false;Preview(null);active.current=run;M(rec);setModel(rec.model.key);
    if(!dirtyDraft.current){P(rec.spec.prompt);Steps(rec.spec.steps);Backend(rec.spec.backend||'auto');}
    D(null);A(null);K([]);
    S({i:parsed.layer,n:parsed.flat_channel});Ranges(state?.ranges||[[parsed.layer,parsed.flat_channel,parsed.flat_channel]]);Q(parsed.address);X(state?.position??preferred.position);Loop([0,rec.ids.length-1]);F(state?.layout==='horizontal-stack'?state.focus??null:null);Pose(state?.layout==='horizontal-stack'?state.camera??null:null);Play(0);B(null);E('');Missing(null);Menu(null);Edges([]);
  }
  function queueSceneWrite(commit){
    const task=writes.current.then(commit,commit);
    writes.current=task;
    return task;
  }
  const latestCamera=useRef(null);
  async function select(i,n,p=pos,zoom=true,group=null){
    if(!m.layers.includes(i)){Missing(i);return false;}
    const a=label(m.model,i,n);
    const ticket=navigation.current;
    try{return await queueSceneWrite(async()=>{
      if(ticket!==navigation.current)return false;
      const saved=latestCamera.current;
      const camera=saved?.ticket===ticket&&saved.view===view&&saved.focus===focus?saved.camera:pose;
      const next=await api('scene','PUT',{run:m.run,address:a,position:p,revision:revision.current,ranges:group??[[i,n,n]],focus:zoom?i:focus,camera:zoom?null:camera,layout:'horizontal-stack'});
      revision.current=next.revision;
      if(ticket!==navigation.current)return false;
      if(zoom)latestCamera.current=null;
      S({i,n});Ranges(next.ranges);Q(a);X(p);if(zoom){past.current.push({focus,pose});Pose(null);F(i);}E('');return true;
    });}catch(e){E(e.message);}
  }
  async function openShared(run,keepPosition=false,ticket=++navigation.current,location=null){
    if(ticket!==navigation.current)return false;
    pendingChoice.current=true;++epoch.current;
    try{const rec=await api('runs/'+run);
      if(ticket!==navigation.current)return;
      const loc=location||(keepPosition&&rec.layers.includes(selected.i)?{address,position:Math.min(pos,rec.ids.length-1),focus:selected.i,layout:'horizontal-stack'}:{...initialLocation(rec),...(keepPosition?{position:Math.min(pos,rec.ids.length-1)}:{})});
      const commit=async()=>{
        if(ticket!==navigation.current)return;
        const prior=await api('scene');
        if(ticket!==navigation.current)return;
        const state=await api('scene','PUT',{run,...loc,revision:prior.revision});
        revision.current=Math.max(revision.current,state.revision);
        if(ticket===navigation.current)await open(run,state,rec);
      };
      await queueSceneWrite(commit);return ticket===navigation.current;
    }catch(e){if(ticket===navigation.current)E(e.message);return false;}
    finally{if(ticket===navigation.current){pendingChoice.current=false;Switching(false);}}
  }
  function modelName(key){return names[key]||models.find(item=>item.key===key)?.name||key;}
  async function chooseModel(key){
    const ticket=++navigation.current;++epoch.current;pendingChoice.current=true;
    Switching(true);Drawer('');setModel(key);M(null);Preview(null);previewing.current=true;active.current=null;F(null);Pose(null);Panorama(true);past.current=[];
    S({i:0,n:0});X(0);Q('L0N0');Ranges([]);D(null);A(null);K([]);Pinned([]);Tags([]);Trained(null);ReadError('');
    WireSource(null);StepCard(null);Menu(null);Missing(null);Play(0);E('');
    Notice('正在切换到 '+modelName(key)+'…');
    try{
      const [meta,rows]=await Promise.all([api('model/'+encodeURIComponent(key)+'/structure'),api('runs?'+new URLSearchParams({model:key,limit:1}))]);
      if(ticket!==navigation.current)return;
      remember({model:key});Preview({meta,recent:rows[0]});Notice('正在查看 '+modelName(key)+' 的结构');return true;
    }catch(e){if(ticket===navigation.current){Notice('切换未完成');E(e.message);}}
    finally{if(ticket===navigation.current){pendingChoice.current=false;Switching(false);}}
  }
  async function refreshWorkspace(){
    if(refreshing||pendingChoice.current)return;
    const ticket=navigation.current,runId=active.current;
    Refreshing(true);E('');Notice('正在刷新…');
    try{
      await refresh();
      if(ticket!==navigation.current)return;
      if(runId){const rec=await api('runs/'+runId);if(ticket!==navigation.current||active.current!==runId)return;M(rec);}
      else if(preview){const [meta,rows]=await Promise.all([api('model/'+encodeURIComponent(model)+'/structure'),api('runs?'+new URLSearchParams({model,limit:1}))]);if(ticket!==navigation.current||active.current)return;Preview({meta,recent:rows[0]});}
      else{await chooseModel(model);return;}
      Notice('已刷新 · '+new Date().toLocaleTimeString('zh-CN',{hour12:false}));
    }catch(e){if(ticket===navigation.current){Notice('刷新失败');E(e.message);}}
    finally{Refreshing(false);}
  }
  refreshAction.current=refreshWorkspace;
  useEffect(()=>{
    const key=e=>{if(e.key==='F5'||((e.ctrlKey||e.metaKey)&&!e.shiftKey&&e.key.toLowerCase()==='r')){e.preventDefault();if(!e.repeat)refreshAction.current();}};
    window.addEventListener('keydown',key,true);return()=>window.removeEventListener('keydown',key,true);
  },[]);
  async function branch(change,layer=iSafe(),addr=address,position=pos){
    if(!m||busy)throw Error('当前已有计算任务');const submittedAt=navigation.current;Busy('提交实验分支');E('');
    try{const spec={...m.spec,...change,parent:m.run,capture:{...m.spec.capture,...capture,...change.capture,layers:[...new Set([...m.layers,layer,selected.i,...(change.capture?.layers||[])])].sort((a,b)=>a-b)}};
      const {job}=await api('experiments','POST',spec);J(job);for(;;){const s=await api('jobs/'+job);Busy(s.message);if(s.status==='complete'){
        await refresh();
        if(submittedAt===navigation.current&&await openShared(s.result.run,false,submittedAt,{address:addr,position,layout:'horizontal-stack'}))edits.push({kind:'run',before:here(),after:{model,run:s.result.run,address:addr,position}});
        break;}if(['failed','cancelled','interrupted'].includes(s.status))throw Error(s.message);await pause(250);}
    }catch(e){E(e.message);throw e;}finally{Busy('');J(null);}
  }
  async function recapture(layers){
    if(!m||busy)return;const submittedAt=navigation.current;Busy('正在补采激活');E('');
    try{const spec={...m.spec,capture:{...m.spec.capture,...capture,layers,channels:null,positions:null,every:1,statistics_only:false}};
      const {job}=await api('experiments','POST',spec);J(job);
      for(;;){const status=await api('jobs/'+job);Busy(status.message);
        if(status.status==='complete'){await refresh();if(submittedAt===navigation.current)await openShared(status.result.run);break;}
        if(['failed','interrupted','cancelled'].includes(status.status))throw Error(status.message);await pause(350);}
    }catch(e){E(e.message);}finally{Busy('');J(null);}
  }
  function focusStructure(i){S({i,n:0});focusLayer(i);}
  function iSafe(){return selected.i;}
  async function pick(i,n,add){if(wireSource){const a=label(m.model,i,n);if(i<=wireSource.i){E('目标需要位于源通道之后的层');return;}
    const src=wireSource.address;WireSource(null);await branch({backend:'native',connections:[...(m.spec.connections||[]),{kind:'ffn_link',source:src,destination:a,value:1}],capture:{layers:[wireSource.i,i]}},i,a,pos);return;}
    await select(i,n,pos,false,add?pack([...unpack(ranges),[i,n]]):null);}
  function gesture(action,extra={}){api('activity/gesture','POST',{action,run:m?.run,address,position:pos,...extra}).catch(e=>E(e.message));}
  function inspect(name){Tab(name);Desk('inspect');Menu(null);gesture('检查通道',{panel:name});}
  async function replayAction(event){
    if(!event)return;++navigation.current;pendingChoice.current=false;Switching(false);StepCard(event);Menu(null);
    const run=event.artifacts?.run||event.outcome?.run||event.params.run||event.params.parent;
    if(run){try{const rec=await api('runs/'+run),layer=rec.layers.includes(event.params.layer)?event.params.layer:rec.layers[0],a=event.params.address||event.params.rules?.at(-1)?.address||event.params.connections?.at(-1)?.source||label(rec.model,layer,0);
      await open(run,{address:a,position:Math.min(rec.ids.length-1,event.params.position??(rec.prompt_length-1+(event.params.generation_step||0))),focus:event.params.focus??event.params.layer,layout:'horizontal-stack',camera:event.params.camera});if(event.params.mode)Mode(event.params.mode);if(['神经元','预测','训练','研究'].includes(event.params.panel))setSidePanel(event.params.panel);}catch(e){E(e.message);}}
  }
  useEffect(()=>{let live=true;
    const tick=async()=>{try{const fresh=await api('activity?after='+Math.max(0,activityCursor.current-32)+'&limit=400');if(live&&fresh.length){
      activityCursor.current=Math.max(activityCursor.current,fresh.at(-1).seq);Activity(old=>{const map=new Map(old.map(x=>[x.seq,x]));fresh.forEach(e=>map.set(e.seq,e));return [...map.values()].sort((a,b)=>a.seq-b.seq);});}}catch(e){if(live)E(e.message);}};
    tick();const t=setInterval(tick,1800);return()=>{live=false;clearInterval(t);};},[]);
  useEffect(()=>{const a=activity.filter(x=>x.actor==='MCP').at(-1);if(follow&&a&&a.seq>followed.current){followed.current=a.seq;replayAction(a);}},[activity,follow]);
  useEffect(()=>{let live=true;if(m)api('runs/'+m.run+'/labels').then(v=>live&&Tags(v)).catch(e=>live&&E(e.message));return()=>{live=false;};},[m,tagRev]);
  useEffect(()=>{let live=true;Changes(null);if(m?.model.key.startsWith('ck-'))api('runs/'+m.run+'/parameter-changes?layer='+selected.i).then(v=>live&&Changes(v)).catch(e=>live&&E(e.message));return ()=>{live=false;};},[m,selected.i]);
  async function addModel(){try{const item=await api('models/import','POST',{path});await refresh();Desk('');await chooseModel(item.key);}catch(e){E(e.message);}}
  useEffect(()=>{if(!window.chrome?.webview)return;const receive=e=>{if(e.data?.folder){Path(e.data.folder);Desk('import');}};window.chrome.webview.addEventListener('message',receive);return()=>window.chrome.webview.removeEventListener('message',receive);},[]);
  async function tuned(id){
    try{const {job}=await api('lenses','POST',{run:m.run,position:pos,fit:id});for(;;){const s=await api('jobs/'+job);
      if(s.status==='complete'){Trained(s.result);break;}if(['failed','cancelled','interrupted'].includes(s.status))throw Error(s.message);await pause(300);}
    }catch(e){E(e.message);}
  }
  async function locate(s){try{const rr=await searchRanges(s,m.model,a=>api('resolve?'+new URLSearchParams({run:m.run,address:a})));await select(rr[0][0],rr[0][1],pos,true,rr);}catch(e){E(e.message);}}
  useEffect(()=>{let live=true;const initial=navigation.current;
    (async()=>{const [history,scene]=await Promise.all([refresh(),api('scene')]);
    if(!live||initial!==navigation.current||scene.revision<revision.current)return;
    revision.current=scene.revision;
    const recent=history.find(r=>r.run===scene.run);
    const key=recent?.model||(scene.run?(await api('runs/'+scene.run)).model.key:history[0]?.model)||(await api('models'))[0]?.key;
    if(key&&initial===navigation.current)await chooseModel(key);
  })().catch(e=>E(e.message));
    const t=setInterval(async()=>{if(pendingChoice.current)return;const ticket=navigation.current;
      try{const s=await api('scene');if(live&&ticket===navigation.current&&!pendingChoice.current&&s.revision>revision.current){revision.current=s.revision;if(previewing.current)return;if(s.run!==active.current)++navigation.current;await open(s.run,s);}}catch(e){if(live)E(e.message);}},1250);
    return ()=>{live=false;clearInterval(t);};
  },[]);
  useEffect(()=>{if(!m)return;let live=true;const base='runs/'+m.run;
    Trained(null);api(base+'/lenses?layer='+selected.i).then(x=>{if(live)LensIds(x);}).catch(e=>live&&E(e.message));
    A(null);K([]);ReadError('');
    Promise.all([api(base+'/frame?position='+pos+'&layer='+selected.i),api(base+'/observation?position='+pos+'&address='+address),api(base+'/candidates?position='+pos)]).then(([f,d,k])=>{if(live){A(f);D(d);K(k);}}).catch(e=>live&&ReadError(e.message));
    return ()=>{live=false;};
  },[m,pos,address]);
  useEffect(()=>{if(!m)return;let current=true;const list=favorites.filter(f=>f.startsWith(m.model.snapshot+'/')).slice(0,8);
    Promise.all(list.map(f=>api('runs/'+m.run+'/neuron?position='+pos+'&address='+f.split('/')[1]).catch(()=>null))).then(x=>{if(current)Pinned(x.filter(Boolean));});
    return ()=>{current=false;};
  },[m,pos,favorites]);
  useEffect(()=>{if(!m)return;let live=true;
    async function load(){
      const layers=focus===null?m.layers:[focus],z=displayMode==='z',parent=m.spec.parent;
      const data=await colorRows(m.run,pos,layers,z,m.model.width);
      if(!live)return;
      if(displayMode!=='delta')B(data);
      if(parent&&(displayMode==='delta'||showDual)){
        const orig=await colorRows(parent,pos,layers,z,m.model.width,z?parent:null);
        if(!live)return;Original(orig);
        if(displayMode==='delta')B(difference(data,orig));
      }
    }
    B(null);Original(null);
    load().catch(e=>{if(live)E(e.message);});return ()=>{live=false;};
  },[m,pos,displayMode,showDual,focus]);
  useEffect(()=>{if(!play||!m)return;const t=setInterval(()=>X(p=>play>0?(p>=loop[1]?loop[0]:p+1):(p<=loop[0]?loop[1]:p-1)),800/speed);return ()=>clearInterval(t);},[play,speed,m,loop]);
  async function run(branch=false,train=false){
    const submittedAt=navigation.current;
    try{Busy('提交中');E('');Play(0);LiveFrame(null);
      const spec=train?{model,method,texts:prompt.split('\n').filter(Boolean),steps:2,address}:branch?
        {...m.spec,parent:m.run,rules:[...m.spec.rules,...unpack(ranges).map(([i,n])=>({op,value:Number(dose),upper:Number(dose),address:label(m.model,i,n),source:op.endsWith('median_add')?(m.spec.parent??m.run):null,position:op==='residual_median_add'?'all':pos,phase:op==='residual_median_add'?'both':(pos<m.prompt_length?'prefill':'decode')}))]}:{model,prompt,steps:Number(steps)};
      if(!train)spec.capture={...spec.capture,...capture};
      if(!train&&!branch)spec.backend=model==='qwen'?backend:'auto';
      const {job}=await api(train?'training':'experiments','POST',spec);J(job);
      for(;;){const s=await api('jobs/'+job);Busy(s.message);
        if(!train&&s.status==='running')LiveFrame(await api('live/'+job));
        if(s.status==='complete'){
          await refresh();if(submittedAt!==navigation.current)break;
          if(train){Tlog(s.result);await chooseModel(s.result.checkpoint);}
          else if(await openShared(s.result.run,false,submittedAt,branch?{address,position:pos,layout:'horizontal-stack'}:null)&&branch)edits.push({kind:'run',before:here(),after:{model,run:s.result.run,address,position:pos}});
          break;}if(['failed','cancelled','interrupted'].includes(s.status))throw Error(s.message);await pause(350);}
    }catch(e){E(e.message);}finally{Busy('');J(null);}
  }
  function favorite(){const s=m.model.snapshot+'/'+address;const updated=favorites.includes(s)?favorites.filter(x=>x!==s):[...favorites,s];Favs(updated);localStorage.setItem('ms-favs',JSON.stringify(updated));}

  const scale=displayMode==='z'?3:Number(fixedBound)>0?Number(fixedBound):m?.scale;
  function focusLayer(layer){past.current.push({focus,pose});if(past.current.length>20)past.current.shift();Pose(null);F(layer);V(v=>v+1);}
  async function savePose(camera){
    const ticket=navigation.current;
    const sample={camera,ticket,view,focus};
    latestCamera.current=sample;
    try{await queueSceneWrite(async()=>{
      if(ticket!==navigation.current||latestCamera.current!==sample)return;
      const current=await api('scene');
      if(current.run!==m.run||ticket!==navigation.current||latestCamera.current!==sample)return;
      const updated=await api('scene','PUT',{...current,camera});
      revision.current=updated.revision;
      if(ticket===navigation.current&&latestCamera.current===sample){
        past.current.push({focus,pose:camera});
        if(past.current.length>20)past.current.shift();
      }
    });}catch(e){E(e.message);}
  }
  const marks=m?[...unpack(ranges).slice(0,256).map(([layer,n])=>({address:label(m.model,layer,n),kind:'view'})),{address,kind:"view"},...(m.spec.rules||[]).map(x=>({address:x.address,kind:x.op==='zero'?'ablation':'activation'})),
    ...(m.spec.connections||[]).flatMap(x=>[x.source,x.destination].map(address=>({address,kind:'connection'}))),
    ...(changes?.channels.includes(selected.n)?[{address,kind:'training'}]:[]),...tags.map(x=>({address:x.address,kind:'tag'})),...(stepCard?.params.address?[{address:stepCard.params.address,kind:'view'}]:[])]:[];
  const world=m?{meta:m.model,scale,selected,focus,spacing,view,sync,ranges,pose,panorama,recorded:m.layers,marks,edges:[...edges,...(m.resolved_connections||[])],
    changedChannels:changes,onPose:savePose,onExpand:focusLayer,onMissing:Missing,onMenu:async(i,n,x,y)=>{if(await select(i,n,pos,false)){Menu({x,y});}},
    onDragEdge:(e,value)=>branch({backend:'native',connections:[...(m.spec.connections||[]).filter(a=>!(a.source===e.source&&a.destination===e.destination&&a.kind===e.kind)),{kind:e.kind,source:e.source,destination:e.destination,value}]},selected.i,address,pos).catch(x=>E(x.message)),
    onBox:pts=>select(...pts[0],pos,false,pack(pts)),onPick:(i,n,add)=>pick(i,n,add).catch(x=>E(x.message))}:null;
  return <Theme.Provider value={palette}><header><b className="brand"><i>◈</i> Model Sandbox</b><span className="divider">/</span><span>机制研究实验台</span><em role="status" className="workspace-status">{busy||notice||'本地工作区'}</em><button className="workspace-refresh" title="刷新工作区（F5）" disabled={refreshing||switching} onClick={refreshWorkspace}>{refreshing?'正在刷新…':'↻ 刷新'}</button><button onClick={()=>Desk('compute')}>计算资源</button><button onClick={()=>{PaletteDraft({...colors});Desk('settings');}}>设置</button></header>
    <main className={[(sides.left?'':'hide-left'),(sides.right?'':'hide-right'),drawer?'drawer-'+drawer:''].join(' ')}><aside className="left"><button className="drawer-close" onClick={()=>Drawer('')}>返回画布 ×</button><h2>实验工作区</h2><label>模型快照<select aria-label="模型快照" value={model} disabled={!!busy} onChange={e=>chooseModel(e.target.value)}><optgroup label="本地模型">{models.filter(o=>!o.key.startsWith('ck-')).map(o=><option key={o.key} value={o.key}>{names[o.key]||o.name||o.key}</option>)}</optgroup><optgroup label="实验检查点">{models.filter(o=>o.key.startsWith('ck-')).map(o=><option key={o.key} value={o.key}>{o.key.slice(0,15)}</option>)}</optgroup></select></label>
      <button onClick={()=>Desk('import')}>接入本地模型</button><button onClick={()=>Desk('chat')}>模型对话</button><label>输入提示<textarea value={prompt} onChange={e=>{dirtyDraft.current=true;P(e.target.value);}}/></label>
      {model==='qwen'&&<label>干预后端<select value={backend} onChange={e=>{dirtyDraft.current=true;Backend(e.target.value);}}><option value="auto">自动 · TransformerLens</option><option value="nnsight">NNsight</option><option value="native">PyTorch 原生对照</option></select></label>}
      <button className="wide" onClick={captureSettings}>采集设置 · {(capture.profile==='full'?'完整 ':capture.profile==='minimal'?'极简 ':'轻量 ')+capture.precision.toUpperCase()}</button><label>生成 Token 数<input type="number" min="0" max="32" value={steps} onChange={e=>{dirtyDraft.current=true;Steps(e.target.value);}}/></label>
      <button className="primary" disabled={!!busy||switching} onClick={()=>run()}>▶ 运行实验</button>{job&&<button onClick={()=>api('jobs/'+job+'/cancel','POST')}>取消计算</button>}
      {job&&<button onClick={async()=>{try{const s=await api('jobs/'+job);await api('jobs/'+job+'/pause?paused='+!s.pause,'POST');}catch(e){E(e.message);}}}>{busy.startsWith('计算暂停')?'恢复计算':'暂停计算'}</button>}
      {job&&liveFrame?.cursor&&<section><h3>最新计算记录</h3><small>生成步 {liveFrame.cursor.step} · Token {liveFrame.cursor.last_position}</small><p>{liveFrame.final.top[0].text}　{pct(liveFrame.final.top[0].p)}</p></section>}
      <section><h3>运行记录 <small>{filteredRuns.length}{filteredRuns.length===200?'（最近 200 条）':''}</small></h3><input className="history-search" aria-label="筛选运行记录" placeholder="筛选提示、模型、编号或分支" value={historyQuery} onChange={e=>HistoryQuery(e.target.value)}/><div className="history">{!filteredRuns.length&&<p>没有匹配的运行记录</p>}{filteredRuns.map(r=><button key={r.run} className={m?.run===r.run?'row active':'row'} onClick={()=>{Drawer('');openShared(r.run);}}><span>{r.parent?'↳':'◇'} {r.prompt}</span><small>{r.model} · {r.run.slice(0,6)}</small></button>)}</div></section>
      {m&&<section><h3>层与收藏</h3><select aria-label="聚焦层" value={focus??''} onChange={e=>F(e.target.value===''?null:+e.target.value)}><option value="">全部层</option>{m.layers.map(i=><option key={i} value={i}>Layer {i}</option>)}</select>{favorites.filter(f=>f.startsWith(m.model.snapshot+'/')).map(f=><button key={f} onClick={()=>locate(f.split('/')[1])}>★ {f.split('/')[1]}</button>)}</section>}
      {m&&<section><h3>已选通道 <small>{ranges.reduce((s,[,a,b])=>s+b-a+1,0)}</small></h3><small>Ctrl 点击多选。聚焦层后 Shift 拖动框选。地址支持 L0N1..8。</small><button className="wide" onClick={()=>{const mask=new Uint8Array(m.model.width);for(const [i,a,b] of ranges)if(i===selected.i)mask.fill(1,a,b+1);const pts=[];mask.forEach((v,n)=>{if(!v)pts.push([selected.i,n]);});if(pts.length)select(...pts[0],pos,false,pack(pts));else E('该层已全部选中');}}>反选当前层</button></section>}
    </aside><article className="workspace-scene"><div className="scene-surface"><div className="scenehead"><div><h1>神经元空间</h1><small className="snapshot-name">{m?(names[m.model.key]||m.model.key)+' · '+m.run.slice(0,7):modelName(model)}</small></div><form onSubmit={e=>{e.preventDefault();if(m)locate(search);}}><input aria-label="神经元地址" value={search} onChange={e=>Q(e.target.value)}/><button disabled={!m}>定位 ↗</button></form></div>
      <div className="app-bar"><button onClick={captureSettings}>采集设置 · {(capture.profile==='full'?'完整 ':capture.profile==='minimal'?'极简 ':'轻量 ')+capture.precision.toUpperCase()}</button><button disabled={commandBusy||busy||switching||nav.state.index<1} title="Alt+←" onClick={()=>perform(()=>backForward(-1))}>← 后退</button><button disabled={commandBusy||busy||switching||nav.state.index>=nav.state.entries.length-1} title="Alt+→" onClick={()=>perform(()=>backForward(1))}>前进 →</button><button disabled={commandBusy||busy||switching||!canUndo} title="Ctrl+Z" onClick={()=>perform(()=>editStep(-1))}>撤销</button><button disabled={commandBusy||busy||switching||!canRedo} title="Ctrl+Y / Ctrl+Shift+Z" onClick={()=>perform(()=>editStep(1))}>重做</button><button className="drawer-open" onClick={()=>Drawer('left')}>实验与记录</button><button className="drawer-open" onClick={()=>Drawer('right')}>读数与研究</button><button className="side-switch" aria-expanded={sides.left} onClick={()=>Sides({...sides,left:!sides.left})}>{sides.left?'收起左栏':'展开左栏'}</button><button className="side-switch" aria-expanded={sides.right} onClick={()=>Sides({...sides,right:!sides.right})}>{sides.right?'收起右栏':'展开右栏'}</button><button onClick={()=>Desk('chat')}>对话</button><button onClick={()=>Desk('activity')}>操作轨迹</button><button disabled={!m} onClick={()=>inspect('输入输出')}>检查 {address}</button><button onClick={()=>Desk('import')}>接入模型</button>{m&&<button onClick={()=>chooseModel(model)}>只看结构</button>}{m&&<button disabled={!!busy} onClick={()=>recapture(null)}>{m.layers.length<m.model.layers?'补采全部 '+m.model.layers+' 层':'按当前设置重采'}</button>}{preview&&!m&&<><button disabled={!!busy} onClick={()=>run()}>运行并采集激活</button>{preview.recent&&<button onClick={()=>openShared(preview.recent.run)}>打开最近记录</button>}</>}</div><div className="viewport">{m?<div className="canvases">{showDual&&<div><World {...world} data={original} marks={[{address,kind:'view'}]} edges={[]} changedChannels={null}/><b>基线</b></div>}<div><World {...world} data={buf}/>{showDual&&<b>干预</b>}</div></div>:preview?<div className="canvases"><div><World meta={preview.meta} data={null} scale={1} selected={selected} recorded={[]} focus={focus} spacing={spacing} view={view} pose={pose} panorama={panorama} ranges={[]} sync={sync} onMissing={focusStructure} onExpand={focusStructure}/></div></div>:<div className="empty model-empty"><b>{modelName(model)}</b><p>{switching?'正在打开运行记录…':notice==='切换未完成'?'读取记录失败，请刷新重试。':'此模型尚无可显示的运行记录。'}</p>{!switching&&<button className="primary" disabled={!!busy||!models.some(x=>x.key===model)} onClick={()=>run()}>运行当前提示并显示 3D</button>}</div>}
      {m&&<div className="selection-chips"><b>{address}</b>{[...new Set(marks.filter(x=>x.address===address).map(x=>x.kind))].map(kind=><Badge kind={kind} key={kind}>{{view:'查看',activation:'激活',ablation:'消融',connection:'连接',training:'微调',tag:'标签'}[kind]}</Badge>)}{tags.filter(x=>x.address===address).map(x=><span key={x.tag}>{x.tag}</span>)}</div>}
      </div><div className="tools">{(m||preview)&&<label className="layer-picker">层<select aria-label="画布层导航" value={focus??''} onChange={e=>{if(e.target.value===''){Panorama(true);focusLayer(null);}else{const i=Number(e.target.value);if(!m)focusStructure(i);else if(m.layers.includes(i))select(i,selected.n,pos,true);else Missing(i);}}}><option value="">全栈</option>{Array.from({length:(m?.model||preview.meta).layers},(_,i)=><option key={i} value={i}>L{i}{!m||m.layers.includes(i)?'':' · 可补采'}</option>)}</select></label>}{Object.entries({left:"←",right:"→",near:"＋",far:"−"}).map(([cmd,title])=><button key={cmd} aria-label={"相机 "+cmd} onClick={()=>window.dispatchEvent(new CustomEvent("sandbox-camera",{detail:cmd}))}>{title}</button>)}<button onClick={()=>{Panorama(true);focusLayer(null);}}>全景</button><button onClick={()=>{Panorama(false);focusLayer(selected.i);}}>{m?'定位选中':'聚焦层'}</button>{past.current.length>0&&<button onClick={()=>{const prev=past.current.pop();F(prev.focus);Pose(prev.pose);V(v=>v+1);}}>上一视角</button>}<label>层距<input type="range" aria-label="组件层距" min=".8" max="50" step=".1" value={spacing} onChange={e=>{Pose(null);Spacing(+e.target.value);}}/><output>{spacing.toFixed(1)}</output></label></div>
      {(m||preview)&&<details className="scene-details"><summary>层栈信息 · {(m?.model||preview.meta).layers} 层</summary>
      {preview&&!m&&<div className="overlay"><b>结构预览 · {preview.meta.layers} 层{focus!==null?' · L'+focus:''}</b><span>灰色网格表示层结构，当前未显示激活。</span></div>}
      {m&&<div className="overlay"><b>{focus===null?'全栈':'L'+focus+' / '+m.model.layers+' 层'}</b><span>运行记录 {m.run.slice(0,7)} · 输入「{m.spec.prompt.slice(0,36)}」</span><span>{m.capture_format?.selection?(m.capture_format.profile==='minimal'?'极简 · 全模型 '+m.capture_format.unique_channels+' 个通道':'轻量 · 每层每位置最多 '+m.capture_format.top_channels+' 个通道')+' · '+m.capture_format.precision.toUpperCase():m.capture_format?'历史轻量 · 每层 '+m.capture_format.channels_per_layer+' 通道':'完整 '+(m.full_storage?.precision||'fp32').toUpperCase()}{m.stored_bytes!=null?' · 记录 '+(m.stored_bytes/1024).toFixed(1)+' KiB':''}</span><span>横放层栈 · {m.model.layers} 层 × {m.model.expert_width?m.model.experts+' 个专家 × '+m.model.expert_width:m.model.width.toLocaleString()} 个通道</span>{m.layers.length<m.model.layers&&<span>本次记录 {m.layers.map(l=>'L'+l).join('、')} · 灰色网格为未采集层</span>}{focus===null&&m.model.layers*m.model.width>80000&&<span>总览显示块内有值通道的均值 · 点击展开通道</span>}</div>}
      </details>}
      <div className="mark-key">{["training","activation","ablation","connection","view","tag"].map((k,j)=><Badge key={k} kind={k}>{["微调","激活","消融","连线","查看","标签"][j]}</Badge>)}</div><div className="nav-hint">WASD 移动 · 空格 / Ctrl 升降 · Shift 加速 · 左拖旋转 · 右拖平移 · 右键检查</div>{m&&<div className="legend"><span>{displayMode==='delta'?'Δ 激活':displayMode==='z'?'z 分数':'激活'}</span><span>−{fmt(scale)}</span><i/><span>+{fmt(scale)}</span><select aria-label="固定色标模式" value={mode} onChange={e=>{Mode(e.target.value);gesture('切换色标',{mode:e.target.value});if(e.target.value==='delta')Dual(false);}}><option value="raw">原始激活</option><option value="z" disabled={m?.capture_format?.profile==='minimal'}>{m?.capture_format?.selection?'z 分数 · 仅按已保存的提示位置':'基线提示逐通道 z 分数'}</option>{m?.spec.parent&&<option value="delta">干预差值</option>}</select>{m?.spec.parent&&<button onClick={()=>{if(mode==='delta')Mode('raw');Dual(v=>!v);}}>双视图</button>}{m&&displayMode!=='z'&&<details className="color-settings"><summary>色阶</summary><label>固定对称上限<input aria-label="固定对称上限" type="number" min="0" step="any" placeholder={String(m.scale)} value={fixedBound} onChange={e=>FixedBound(e.target.value)}/></label><button onClick={()=>FixedBound('')}>还原记录色阶</button></details>}</div>}
      {sample?.reason&&<small className="pair-warning">{sample.reason} · 显示本次读数</small>}
      </div>
      {m&&<TokenReplay record={m} position={pos} onPick={i=>select(selected.i,selected.n,i,false)}
        onSeek={X} play={play} onPlay={Play} speed={speed} onSpeed={Speed}/>}
    </article><aside className="right"><button className="drawer-close" onClick={()=>Drawer('')}>返回画布 ×</button><nav>{['神经元','预测','训练','研究'].map(v=><button key={v} className={panel===v?'active':''} onClick={()=>{setSidePanel(v);gesture('打开面板',{panel:v});}}>{v}</button>)}</nav>
    {panel==='研究'&&<Research key={model+address} model={model} run={m?.run} address={address} api={api} expertModel={models.find(item=>item.key===model)?.family==='granitemoe'} onInspect={model===m?.model.key?()=>inspect('调激活'):null} target={model===m?.model.key?frame?.final?.top?.[0]?.id:null}/>}
    {panel==='神经元'&&m&&shown&&<details><summary>按 Token 查看激活</summary><TokenProfile tokens={m.tokens} values={shown.series} scale={m.scale} onPick={i=>select(selected.i,selected.n,i,false,ranges)}/></details>}
    {panel==='神经元'&&pinned.length>0&&<section><h3>固定观察</h3>{pinned.map(v=><div className="prob" key={v.address}><button onClick={()=>locate(v.address)}>{v.address}</button><code>{fmt(v.after)}</code></div>)}</section>}
    {panel==='神经元'&&m&&<details><summary>回放范围与步进</summary><label>循环起点<input type="number" min="0" max={loop[1]} value={loop[0]} onChange={e=>Loop([Math.max(0,Math.min(+e.target.value,loop[1])),loop[1]])}/></label><label>循环终点<input type="number" min={loop[0]} max={m.ids.length-1} value={loop[1]} onChange={e=>Loop([loop[0],Math.min(m.ids.length-1,Math.max(loop[0],+e.target.value))])}/></label>{[-1,1].map(d=><button key={d} onClick={()=>{const layer=m.layers[(m.layers.indexOf(selected.i)+d+m.layers.length)%m.layers.length];select(layer,selected.n,pos,true);}}>{d<0?'上一层':'下一层'}</button>)}</details>}
    {panel==='神经元'&&shown?.execution==='not_captured'&&<p>这次采样跳过了此通道或 Token。<button onClick={()=>branch({capture:{channels:[...new Set([...(m.spec.capture.channels||[]),selected.n])],positions:[...new Set([...(m.spec.capture.positions||[]),pos])],statistics_only:false,every:1}},selected.i,address,pos).catch(e=>E(e.message))}>补采选中位置</button></p>}
    {panel==='神经元'&&shown?.expert!=null&&<p>专家 E{shown.expert} · {{unrouted:'当前 Token 未路由到此专家',executed:'已执行',nonfinite:'记录值非有限数',route_not_recorded:'旧记录缺少显式路由表'}[shown.execution]}</p>}
    {panel==='神经元'&&m&&<><div className="id"><h2>{address}</h2><button onClick={favorite}>☆</button></div><small className="path">{shown?.module_path} · {m.model.stage}</small><section><h3>当前激活</h3><strong>{fmt(shown?.after)}</strong>{shown?.importance!=null&&<small>本位置投影贡献 {fmt(shown.importance)}</small>}{shown?.storage_error_bound>0&&<small>量化读数 · 本行绝对误差上界 {fmt(shown.storage_error_bound)}</small>}{shown?.execution==='not_captured'&&<small>该通道或位置未采集</small>}{shown?.execution==='nonfinite'&&<small>采集值为非有限数</small>}{mode==='raw'&&Math.abs(shown?.after)>scale&&<small>颜色已饱和，原值如上</small>}<small>Token {pos} · {m.tokens[pos]}</small>{shown&&<ActivationTrace values={shown.series} position={pos} onPick={p=>select(selected.i,selected.n,p,false,ranges)}/>}</section>
    {readError&&<p role="status">{readError}</p>}{sample&&<Observation sample={sample} openParent={id=>openShared(id,true)}/>}
    <section><h3>选中通道干预</h3><select aria-label="干预算子" value={op} onChange={e=>Op(e.target.value)}><option value="zero">置零</option><option value="add">加性调整</option><option value="scale">缩放</option><option value="clamp">固定值钳制</option><option value="tk_z_median_add">tk/core.py · 投影输入范数</option><option value="residual_median_add">src/steer.py · 层输出残差范数</option></select>{op!=='zero'&&<input aria-label="干预剂量" type="number" value={dose} onChange={e=>Dose(e.target.value)}/>}<button disabled={!!busy} className="wide" onClick={()=>run(true)}>创建干预分支 ↗</button></section>
    <section><h3>候选通道 <small>{m.capture_format?.selection?'按局部投影贡献':m.capture_format?'已采样 · 按 |激活|':'按 |激活|'}</small></h3>{rank.slice(0,5).map(v=><button className="row pair" key={v.address} onClick={()=>locate(v.address)}>{v.address}<code>{v.score!=null?'贡献 '+fmt(v.score):fmt(v.value)}</code></button>)}</section></>}
    {m?.capture_format?.selection&&panel==='神经元'&&<section><h3>{m.capture_format.profile==='minimal'?'全模型关键通道':'贡献峰值'}</h3>{m.capture_format.ranking.map(v=><button className="row" key={v.address} onClick={()=>select(v.layer,v.channel,v.position,true)}><span>{v.address}{v.pinned?' · 指定保留':''} · Token {v.position}</span><small>贡献 {fmt(v.score)}</small></button>)}</section>}
    {panel==='预测'&&m?.capture_format?.profile==='minimal'&&<p>极简记录只保存关键通道观测。需要预测概率时请选择轻量或完整档。</p>}
    {panel==='预测'&&frame&&m?.capture_format?.profile!=='minimal'&&<><p>输入位置 {pos} → 预测位置 {pos+1}</p>{frame.lens?<Prob title={'L'+selected.i+' 解码估计 · Logit Lens'} obj={frame.lens}/>:<p>逐层 Lens 需要完整档采集。</p>}{lensIds.map(id=><button key={id} onClick={()=>tuned(id)}>Tuned Lens · {id.slice(0,8)}</button>)}{trained?.run===m?.run&&trained.position===pos&&trained.layer===selected.i&&<Prob title="匹配解码器 · Tuned Lens" obj={trained}/>}<Prob title="最终原始分布" obj={frame.final}/><Prob title="采样分布" obj={frame.sampling}/></>}
    {panel==='训练'&&<><h2>训练与检查点</h2><label>方法<select value={method} onChange={e=>Method(e.target.value)}>{['continue','scratch','freeze','sft','lora','distill','edit','prune','nf4'].map(v=><option key={v}>{v}</option>)}</select></label><p>使用左侧输入，每行一个样本。训练执行两个优化器步，产物可作为新快照运行。</p><button className="primary" disabled={!!busy} onClick={()=>run(false,true)}>提交任务</button>{training&&<pre>{JSON.stringify(training.metrics,null,2)}</pre>}</>}
    </aside>{drawer&&<button className="drawer-scrim" aria-label="收起侧栏" onClick={()=>Drawer('')}/>}</main>
    {menu&&<div className="context-screen" onPointerDown={()=>Menu(null)}><div role="menu" className="context-menu" style={{left:Math.min(menu.x,window.innerWidth-194),top:Math.min(menu.y,window.innerHeight-252)}} onPointerDown={e=>e.stopPropagation()}><b>{address}</b>{['输入输出','缓存','调激活','连接','标签'].map(v=><button role="menuitem" key={v} onClick={()=>inspect(v)}>{v}</button>)}</div></div>}
    {desk==='inspect'&&m&&<Inspector key={m.run+address+':'+tagRev} {...{tab,setTab:v=>{Tab(v);gesture('检查通道',{panel:v});},m,address,pos,i:selected.i,detail:shown,frame,api,branch,close:()=>Desk(''),onTag:(oldTag,newTag)=>{edits.push({kind:'tag',before:here(),after:here(),oldTag,newTag,tag:(newTag||oldTag).tag});TagRev(v=>v+1);},onEdges:Edges,onTarget:()=>{WireSource({address,i:selected.i});if(focus!==null)focusLayer(null);}}}/>}
    {desk==='capture'&&draftCapture&&<Panel title="采集设置" close={()=>Desk('')}><label>记录内容<select aria-label="记录内容" value={draftCapture.profile} onChange={e=>DraftCapture({...draftCapture,profile:e.target.value})}><option value="compact">轻量 · 按输出贡献排名</option><option value="minimal">极简 · 全模型关键通道峰值</option><option value="full">完整 · 全通道、残差与全词表</option></select></label>
      <label>激活存储精度<select aria-label="激活存储精度" value={draftCapture.precision} onChange={e=>DraftCapture({...draftCapture,precision:e.target.value})}><option value="fp4">FP4 · E2M1 分块 4 位</option><option value="int8">INT8 · 缩放量化</option><option value="fp16">FP16 · 缩放半精度</option><option value="bf16">BF16 · 原生 bfloat16</option><option value="fp32">FP32 · 保留原始读数</option></select></label>
      {draftCapture.profile==='minimal'&&<><label>全模型保留通道数<select aria-label="全模型保留通道数" value={draftCapture.top_channels??8} onChange={e=>DraftCapture({...draftCapture,top_channels:+e.target.value})}>{[1,2,4,8,16,32,64].map(n=><option key={n} value={n}>{n} 个</option>)}</select></label><p>跨层比较各通道的最大投影贡献，保留峰值位置的干预前后读数。指定通道和干预端点优先占用名额。极简记录省略词表概率和逐步事件。</p></>}
      {draftCapture.profile!=='full'&&<small>贡献分数 = |干预后激活| × 输出投影列的 L2 范数；专家通道再乘本 Token 的路由权重。</small>}
      {draftCapture.profile==='compact'&&<><label>采样激活预算<select aria-label="采样激活预算" value={draftCapture.budget_kib} onChange={e=>DraftCapture({...draftCapture,budget_kib:+e.target.value})}>{[16,32,64,128,256,512,1024].map(n=><option key={n} value={n}>{n} KiB</option>)}</select></label><p>各层、各位置按贡献从高到低保留，预算分给通道地址、分数和激活。BF16 和 FP16 占用相同的采样位数。索引、路由和概率摘要另占空间。低精度读数有舍入误差，记录保留下一词 Top 8 和指定目标。</p></>}
      {draftCapture.profile==='full'&&<p>{draftCapture.precision==='bf16'?'激活与残差使用原生 BF16，已能用 BF16 精确表示的值可以原样读回。':draftCapture.precision!=='fp32'?'每 32 个激活或残差共用一个缩放值。所有通道都保留，细小变化可能舍入为零。':'激活和残差逐位无损保存，重复数据块共用一份。'}全词表概率和专家路由均无损保存。</p>}
      <small>设置用于后续运行和补采，模型推理继续使用模型自身的精度。</small><button className="primary" onClick={async()=>{try{Capture(await api('settings/capture','PUT',draftCapture));Desk('');Notice('采集设置已保存');}catch(e){E(e.message);}}}>保存采集设置</button></Panel>}
    {desk==='settings'&&paletteDraft&&<Palette value={paletteDraft} change={PaletteDraft} save={saveColors} pending={savingColors} cancel={()=>{PaletteDraft(null);Desk('');}}/>}
    {desk==='compute'&&<ComputePanel api={api} lastJob={job} close={()=>Desk('')} onOpenRun={async run=>{if(await openShared(run))Desk('');}}/>}
    {desk==='chat'&&<ChatPanel {...{api,models,model,capture,choose:chooseModel,close:()=>Desk(''),openRun:openShared}}/>}
    {desk==='activity'&&<Timeline events={activity} close={()=>Desk('')} show={replayAction} {...{follow,Follow}}/>}
    {desk==='import'&&<Panel title="接入模型目录" close={()=>Desk('')}><p>填写计算主机上含 config.json、分词器和 safetensors 权重的目录。登记路径后即可从模型列表打开。</p><label>模型目录<input value={path} onChange={e=>Path(e.target.value)} placeholder="模型文件夹的绝对路径"/></label>{window.chrome?.webview&&!window.modelSandboxAttached&&<button onClick={()=>window.chrome.webview.postMessage('choose-folder')}>选择文件夹…</button>}<button className="primary" onClick={addModel}>登记模型</button></Panel>}
    {missing!==null&&m&&<Panel title={'L'+missing+' 的采集范围'} close={()=>Missing(null)}><p>此记录采集了 {m.layers.map(x=>'L'+x).join('、')}。可在同一输入上重新运行，同时保存 L{missing}。</p><button disabled={!!busy} onClick={()=>recapture([...new Set([...m.layers,missing])])}>补采 L{missing}</button></Panel>}
    {wireSource&&<div className="wire-prompt">从 {wireSource.address} 连出：点击后续层的目标通道。<button onClick={()=>WireSource(null)}>取消</button></div>}
    {stepCard&&<ReplayCard event={stepCard} api={api} close={()=>StepCard(null)}/>} 
    {err&&<div role="alert">{err}<button onClick={()=>E('')}>关闭</button></div>}</Theme.Provider>;
}
createRoot(document.getElementById('root')).render(<App/>);
