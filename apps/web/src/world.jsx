import React,{useEffect,useLayoutEffect,useMemo,useRef} from 'react';
import {Canvas,useFrame,useThree} from '@react-three/fiber';
import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {useTheme} from './theme';
import {GroundGrid} from './groundGrid';

const cube=new T.BoxGeometry(1,1,1);
// Keep the measuring face faithful to the color scale; shade only the other box faces.
const normals=cube.getAttribute('normal'),shades=[];
for(let i=0;i<normals.count;i++){
  const brightness=normals.getY(i)>.5?1:normals.getZ(i)>.5?.77:.59;
  shades.push(brightness,brightness,brightness);
}
cube.setAttribute('color',new T.Float32BufferAttribute(shades,3));
function coords(n,count,expertWidth){
  if(!expertWidth){const side=Math.ceil(Math.sqrt(count));return [(n%side+.5)/side-.5,(Math.floor(n/side)+.5)/side-.5,1/side];}
  const e=Math.floor(n/expertWidth),unit=n%expertWidth,blocks=Math.ceil(Math.sqrt(count/expertWidth)),side=Math.ceil(Math.sqrt(expertWidth));
  return [(e%blocks+.04+.92*(unit%side+.5)/side)/blocks-.5,(Math.floor(e/blocks)+.04+.92*(Math.floor(unit/side)+.5)/side)/blocks-.5,.9/(side*blocks)];
}
function LayerLabel({i}){
  const tex=useMemo(()=>{
    const canvas=document.createElement('canvas');canvas.width=128;canvas.height=48;
    const g=canvas.getContext('2d');g.fillStyle='#e1e6e9';g.font='bold 32px monospace';g.fillText('L'+String(i).padStart(2,'0'),2,34);
    return new T.CanvasTexture(canvas);
  },[i]);
  useEffect(()=>()=>tex.dispose(),[tex]);
  return (<sprite position={[-4.95,.12,3.8]} scale={[1.45,.54,1]}><spriteMaterial map={tex} transparent depthWrite={false}/></sprite>);
}

function structureTexture(meta,baseColor){
  const el=document.createElement('canvas');el.width=256;el.height=256;
  const ctx=el.getContext('2d');ctx.fillStyle=baseColor;ctx.fillRect(0,0,256,256);
  const groups=Math.min(8,Math.ceil(Math.sqrt(meta.experts||1)));
  const divisionsPerGroup=Math.max(1,Math.min(Math.ceil(Math.sqrt(meta.expert_width||meta.width)),Math.floor(24/groups)));
  const divisions=groups*divisionsPerGroup;
  for(let n=0;n<=divisions;n++){
    const at=Math.round(n*256/divisions),boundary=n%divisionsPerGroup===0;
    ctx.fillStyle='#'+new T.Color(baseColor).lerp(new T.Color('#ffffff'),boundary?.34:.13).getHexString();
    ctx.fillRect(at,0,boundary?2:1,256);ctx.fillRect(0,at,256,boundary?2:1);
  }
  const texture=new T.CanvasTexture(el);texture.colorSpace=T.SRGBColorSpace;return texture;
}

function StructurePlate({i,total,spacing,texture,context,onChoose}){
  return <group rotation={[0,0,-Math.PI/2]} position={[(i-(total-1)/2)*spacing,0,0]}>
    <mesh onClick={context?undefined:e=>{if(e.delta<4){e.stopPropagation();onChoose(i);}}}>
      <boxGeometry args={[9.16,.18,9.16]}/><meshBasicMaterial map={texture} toneMapped={false} transparent={context} opacity={context ? .18 : 1} depthWrite={!context}/>
    </mesh><LayerLabel i={i}/>
  </group>;
}
function Slab({i,count,total,data,scale,palette,selected,onPick,onMenu,spacing,expertWidth,overview,onExpand,ranges}) {
  const ref=useRef(),stride=overview?Math.max(1,Math.ceil(count/512)):1,instances=Math.ceil(count/stride);
  useLayoutEffect(()=>{
    const o=new T.Object3D();
    for(let n=0;n<instances;n++){
      const [x,z,unit]=coords(n,overview?instances:count,overview?null:expertWidth),cell=9*unit;
      o.position.set(x*9,0,z*9);
      o.scale.set(cell*.88,Math.max(.075,cell*.84),cell*.88);
      o.updateMatrix();ref.current.setMatrixAt(n,o.matrix);
    }
    ref.current.instanceMatrix.needsUpdate=true;
    ref.current.computeBoundingSphere();
  },[count,instances,expertWidth,overview]);
  useLayoutEffect(()=>{
    const c=new T.Color(),ink=new T.Color(palette.zero),blue=new T.Color(palette.low),amber=new T.Color(palette.high);
    const values=data?.get(i);
    
    for(let n=0;n<instances;n++){
      let v=values?.[n*stride];
      if(overview && values){
        let sum=0,seen=0;for(let j=n*stride;j<Math.min(count,(n+1)*stride);j++){const x=values[j];if(Number.isFinite(x)){sum+=x;seen++;}}
        v=seen?sum/seen:NaN;
      }
      if(!Number.isFinite(v)) c.set(palette.missing);
      else c.copy(ink).lerp(v<0?blue:amber,Math.min(1,Math.abs(v)/scale));
      ref.current.setColorAt(n,c);
    }
    ref.current.instanceColor.needsUpdate=true;
  },[data,scale,count,i,stride,instances,overview,palette]);
  const rightStart=useRef(null);
  return <group rotation={[0,0,-Math.PI/2]} position={[(i-(total-1)/2)*spacing,0,0]}>
    <mesh position={[0,-.14,0]}><boxGeometry args={[9.16,.18,9.16]}/><meshStandardMaterial color="#354657"/></mesh>
    <instancedMesh ref={ref} args={[cube,undefined,instances]} onPointerDown={e=>{if(e.button===2)rightStart.current=[e.clientX,e.clientY];}}
      onPointerUp={e=>{if(e.button===2&&rightStart.current){const [x,y]=rightStart.current;rightStart.current=null;if(Math.hypot(e.clientX-x,e.clientY-y)<5){e.stopPropagation();if(overview)onExpand(i);else onMenu(i,e.instanceId,x,y);}}}}
      onClick={e=>{e.stopPropagation();if(e.button===0&&e.delta<4){if(overview)onExpand(i);else onPick(i,e.instanceId,e.ctrlKey||e.metaKey);}}}><meshBasicMaterial vertexColors toneMapped={false}/></instancedMesh>
    <LayerLabel i={i}/>
  </group>;
}
function Camera({focus,total,spacing,view,selected,count,expertWidth,sync,pose,onPose,panorama}){
  const {camera,gl,size}=useThree(),orbit=useRef(),target=useRef(),eye=useRef(),keys=useRef(new Set());
  const manualView=useRef(false),lastFraming=useRef(null);
  const moved=useRef(false),forward=useMemo(()=>new T.Vector3(),[]),right=useMemo(()=>new T.Vector3(),[]),step=useMemo(()=>new T.Vector3(),[]);
  const latest=useRef(onPose);latest.current=onPose;
  useEffect(()=>{
    const el=gl.domElement,ctrl=new OrbitControls(camera,el);ctrl.enableDamping=false;ctrl.minDistance=.6;ctrl.maxDistance=1000;
    ctrl.zoomSpeed=4;
    el.tabIndex=0;el.setAttribute('aria-label','三维模型画布，WASD 移动，空格上升，Ctrl 下降，Shift 加速');
    function take(){el.focus({preventScroll:true});manualView.current=true;eye.current=null;target.current=null;if(sync)sync.current.owner=ctrl;}
    function finish(){if(moved.current){latest.current?.([...camera.position.toArray(),...ctrl.target.toArray()]);moved.current=false;}}
    function down(e){if(e.altKey||e.metaKey||!(document.activeElement===el||document.activeElement===document.body))return;
      if(!['KeyW','KeyA','KeyS','KeyD','Space','ControlLeft','ControlRight','ShiftLeft','ShiftRight'].includes(e.code))return;
      if(document.activeElement!==el&&sync?.current.owner&&sync.current.owner!==ctrl)return;
      e.preventDefault();take();keys.current.add(e.code);}
    function up(e){keys.current.delete(e.code);if(![...keys.current].some(k=>!k.startsWith('Shift')))finish();}
    function blur(){keys.current.clear();finish();}
    function menu(e){e.preventDefault();}
    function command(e){if(sync?.current.owner&&sync.current.owner!==ctrl)return;take();const v=new T.Vector3();camera.getWorldDirection(v);
      if(e.detail==='near'||e.detail==='far'){camera.position.addScaledVector(v,(e.detail==='near'?1:-1)*Math.max(.3,camera.position.distanceTo(ctrl.target)*.18));}
      else {v.cross(camera.up).normalize().multiplyScalar(e.detail==='left'?-1.5:1.5);camera.position.add(v);ctrl.target.add(v);}
      ctrl.update();moved.current=true;finish();}
    function pointer(e){take();if(e.ctrlKey){keys.current.delete('ControlLeft');keys.current.delete('ControlRight');}}
    el.addEventListener('pointerdown',pointer,true);el.addEventListener('contextmenu',menu);el.addEventListener('blur',blur);
    window.addEventListener('keydown',down);window.addEventListener('keyup',up);window.addEventListener('blur',blur);window.addEventListener('sandbox-camera',command);
    let from;
    ctrl.addEventListener('start',()=>{from=[...camera.position.toArray(),...ctrl.target.toArray()];manualView.current=true;eye.current=null;target.current=null;if(sync)sync.current.owner=ctrl;});orbit.current=ctrl;
    ctrl.addEventListener('end',()=>{const current=[...camera.position.toArray(),...ctrl.target.toArray()];if(from&&current.some((x,i)=>Math.abs(x-from[i])>1e-4))latest.current?.(current);from=null;});
    return ()=>{el.removeEventListener('pointerdown',pointer,true);el.removeEventListener('contextmenu',menu);el.removeEventListener('blur',blur);
      window.removeEventListener('keydown',down);window.removeEventListener('keyup',up);window.removeEventListener('blur',blur);window.removeEventListener('sandbox-camera',command);ctrl.dispose();};
  },[camera,gl,sync]);
  useEffect(()=>{
    if(size.width<=0||size.height<=0)return;
    // Resizing the viewport may reframe an overview, but preserve a user's
    // chosen camera until a navigation or framing control actually changes.
    const framing=[focus,total,spacing,view,selected.i,selected.n,count,expertWidth,pose,panorama];
    const resizeOnly=lastFraming.current?.every((v,i)=>Object.is(v,framing[i]));
    lastFraming.current=framing;
    if(resizeOnly&&(manualView.current||sync?.current.owner))return;
    manualView.current=false;
    const extent=Math.max(10,total*spacing+5),cx=(selected.i-(total-1)/2)*spacing;
    const [x,z]=coords(selected.n,count,expertWidth);
    target.current=focus===null?new T.Vector3(panorama?0:cx,0,0):new T.Vector3((focus-(total-1)/2)*spacing,-x*9,z*9);
    const direction=new T.Vector3(.46,.42,1).normalize(),horizontal=new T.Vector3().crossVectors(camera.up,direction).normalize(),vertical=new T.Vector3().crossVectors(direction,horizontal);
    const ty=Math.tan(camera.fov*Math.PI/360),tx=ty*size.width/size.height;
    let fit=1;for(const px of [-1,1])for(const py of [-1,1])for(const pz of [-1,1]){
      const p=new T.Vector3(px*((total-1)*spacing/2+.3),py*5.1,pz*4.7);
      fit=Math.max(fit,p.dot(direction)+Math.max(Math.abs(p.dot(horizontal))/tx,Math.abs(p.dot(vertical))/ty));}
    const distance=panorama?fit*1.08:16.5;
    const maxDistance=Math.max(1000,fit*1.5);
    if(orbit.current)orbit.current.maxDistance=maxDistance;
    const far=Math.max(1500,maxDistance+extent);
    if(camera.far!==far){camera.far=far;camera.updateProjectionMatrix();}
    eye.current=target.current.clone().add(focus===null?new T.Vector3(.46,.42,1).normalize().multiplyScalar(distance):new T.Vector3(6,1.9,3.5));
    if(pose){eye.current=new T.Vector3(...pose.slice(0,3));target.current=new T.Vector3(...pose.slice(3));}
    if(sync)sync.current.owner=null;
  },[focus,total,spacing,view,selected.i,selected.n,count,expertWidth,pose,panorama,size.width,size.height]);
  useFrame((_,dt)=>{const ctrl=orbit.current;if(!ctrl)return;
    const k=keys.current;if(k.size){camera.getWorldDirection(forward);forward.y=0;forward.normalize();right.crossVectors(forward,camera.up).normalize();
      step.set(0,0,0).addScaledVector(forward,Number(k.has('KeyW'))-Number(k.has('KeyS'))).addScaledVector(right,Number(k.has('KeyD'))-Number(k.has('KeyA')));
      step.y=Number(k.has('Space'))-Number(k.has('ControlLeft')||k.has('ControlRight'));
      if(step.lengthSq()){
        const speed=T.MathUtils.clamp(camera.position.distanceTo(ctrl.target)*.55,2,Math.max(36,spacing*2));
        step.normalize().multiplyScalar(Math.min(dt,.1)*speed*(k.has('ShiftLeft')||k.has('ShiftRight')?3:1));
        camera.position.add(step);ctrl.target.add(step);moved.current=true;
      }}
    if(sync?.current.owner && sync.current.owner!==ctrl){camera.position.copy(sync.current.owner.object.position);ctrl.target.copy(sync.current.owner.target);}
    else if(eye.current){camera.position.lerp(eye.current,.16);ctrl.target.lerp(target.current,.16);if(camera.position.distanceToSquared(eye.current)<1e-6){camera.position.copy(eye.current);ctrl.target.copy(target.current);eye.current=null;}}ctrl.update();});
  return null;
}
function BoxSelection({meta,focus,spacing,onBox}){
  const {camera,gl}=useThree();
  useEffect(()=>{
    const el=gl.domElement;let start;
    function down(e){if(!e.shiftKey||focus===null)return;e.stopImmediatePropagation();start=[e.clientX,e.clientY];el.setPointerCapture(e.pointerId);}
    function up(e){if(!start)return;e.stopImmediatePropagation();const rect=el.getBoundingClientRect(),out=[],point=new T.Vector3();
      const minX=Math.min(start[0],e.clientX),maxX=Math.max(start[0],e.clientX),minY=Math.min(start[1],e.clientY),maxY=Math.max(start[1],e.clientY);
      for(let n=0;n<meta.width;n++){const [x,z]=coords(n,meta.width,meta.expert_width);point.set((focus-(meta.layers-1)/2)*spacing,-x*9,z*9).project(camera);
        const px=rect.left+(point.x+1)*rect.width/2,py=rect.top+(1-point.y)*rect.height/2;
        if(point.z>=-1&&point.z<=1&&px>=minX&&px<=maxX&&py>=minY&&py<=maxY)out.push([focus,n]);}
      start=null;if(out.length)onBox(out);}
    el.addEventListener('pointerdown',down,true);el.addEventListener('pointerup',up,true);
    return ()=>{el.removeEventListener('pointerdown',down,true);el.removeEventListener('pointerup',up,true);};
  },[camera,gl,meta,focus,spacing,onBox]);
  return null;
}
function anchored(addr,meta,spacing){
  const a=/^L(\d+)(?:E(\d+))?N(\d+)$/.exec(addr);if(!a){const b=/^L(\d+)R(\d+)$/.exec(addr);
    if(!b)return null;return new T.Vector3((+b[1]-(meta.layers-1)/2)*spacing+.55,4.85,((+b[2]%33)/32-.5)*8);}
  const n=(+a[2]||0)*(meta.expert_width||0)+ +a[3];
  const [x,z]=coords(n,meta.width,meta.expert_width);
  return new T.Vector3((+a[1]-(meta.layers-1)/2)*spacing+.17,-x*9,z*9);
}
function Wire({edge,meta,spacing,onDrag,palette}){
  const drag=useRef(null),[draft,D]=React.useState(null);
  const geometry=useMemo(()=>{const a=anchored(edge.source,meta,spacing),b=anchored(edge.destination,meta,spacing);
    if(!a||!b)return null;const mid=a.clone().lerp(b,.5);mid.x+=.55;mid.z+=.4+(draft??0)*.04;
    const curve=new T.QuadraticBezierCurve3(a,mid,b);return {tube:new T.TubeGeometry(curve,24,edge.original_value!==undefined?.035:.022,5,false),line:new T.BufferGeometry().setFromPoints(curve.getPoints(48))};
  },[edge.source,edge.destination,spacing,meta,draft]);
  useEffect(()=>()=>{geometry?.tube.dispose();geometry?.line.dispose();},[geometry]);if(!geometry)return null;
  const synthetic=edge.kind==='ffn_link';
  return <group>{synthetic&&<line geometry={geometry.line} onUpdate={line=>line.computeLineDistances()}><lineDashedMaterial color={palette.connection} dashSize={.22} gapSize={.12} toneMapped={false}/></line>}<mesh geometry={geometry.tube} onPointerDown={e=>{if(e.button!==0)return;e.stopPropagation();e.target.setPointerCapture(e.pointerId);drag.current=e.clientY;}}
    onPointerMove={e=>{if(drag.current!==null){e.stopPropagation();D((drag.current-e.clientY)*.01);}}}
    onPointerUp={e=>{if(drag.current===null)return;e.stopPropagation();const delta=(drag.current-e.clientY)*.01;drag.current=null;D(null);if(Math.abs(delta)>=.03)onDrag(edge,+(edge.value+delta).toFixed(5));}}>
    <meshBasicMaterial color={edge.original_value!==undefined||draft!==null?palette.connection:'#d8e1ed'} toneMapped={false} transparent={synthetic} opacity={synthetic?0:1} depthWrite={!synthetic}/></mesh></group>;
}
function ParameterMarks({changes,meta,spacing,palette}){
  const ref=useRef(null);
  useLayoutEffect(()=>{if(!ref.current)return;const dummy=new T.Object3D();
    const radius=Math.max(.016,Math.min(.17,3/Math.sqrt(meta.width)));
    for(const [j,n] of changes.channels.entries()){
      const p=anchored('L'+changes.layer+'N'+n,meta,spacing);
      dummy.position.copy(p);dummy.position.y+=radius;dummy.position.z+=radius;dummy.rotation.y=Math.PI/2;dummy.scale.setScalar(radius);dummy.updateMatrix();ref.current.setMatrixAt(j,dummy.matrix);
    }
    ref.current.instanceMatrix.needsUpdate=true;ref.current.computeBoundingSphere();
  },[changes,meta,spacing]);
  return <instancedMesh ref={ref} args={[undefined,undefined,changes.channels.length]}><circleGeometry args={[.43,8]}/><meshBasicMaterial color={palette.training} side={T.DoubleSide} toneMapped={false}/></instancedMesh>;
}
function Markers({marks,meta,spacing,palette}){
  const group=useRef(null);
  const nodes=useMemo(()=>{
    const grouped=new Map();
    for(const {address,kind} of marks){
      if(!grouped.has(address))grouped.set(address,new Set());
      grouped.get(address).add(kind);
    }
    return [...grouped.entries()].slice(-512).map(([address,kinds])=>{
      const p=anchored(address,meta,spacing);
      if(!p)return null;
      const n=Number(address.match(/N(\d+)$/)?.[1]??0);
      const cell=9*coords(n,meta.width,meta.expert_width)[2];
      // Place screen-sized dots just outside the selected cell's projected extent.
      if(address.includes('N'))p.x-=.17;
      return {address,p,radius:Math.max(.12,cell*.9),kinds:[...kinds]};
    }).filter(Boolean);
  },[marks,meta,spacing]);
  const eyeSpace=useMemo(()=>new T.Vector3(),[]);
  useFrame(({camera,size})=>{
    const factor=2*Math.tan(camera.fov*Math.PI/360)/Math.max(1,size.height);
    for(const node of group.current?.children||[]){
      node.quaternion.copy(camera.quaternion);
      const pixel=Math.max(.0001,-eyeSpace.copy(node.position).applyMatrix4(camera.matrixWorldInverse).z*factor);
      const items=node.children;
      for(let j=0;j<items.length;j++){
        items[j].position.set((j-(items.length-1)/2)*8*pixel,node.userData.radius+4*pixel,0);
        items[j].scale.setScalar(pixel);
      }
    }
  });
  return <group ref={group}>{nodes.map(({address,p,radius,kinds})=><group key={address} position={p} userData={{radius}}>
    {kinds.map(kind=><group key={kind}>
      <mesh renderOrder={10} raycast={()=>null}><circleGeometry args={[3.7,16]}/><meshBasicMaterial color="#14161a" depthTest={false} depthWrite={false} toneMapped={false}/></mesh>
      <mesh renderOrder={11} raycast={()=>null}><circleGeometry args={[2.8,16]}/><meshBasicMaterial color={palette[kind]} depthTest={false} depthWrite={false} toneMapped={false}/></mesh>
    </group>)}
  </group>)}</group>;
}
export function World({meta,data,scale,selected,onPick,onMenu,onMissing,recorded,focus,spacing,view,onExpand,sync,ranges,onBox,pose,onPose,panorama,marks=[],edges=[],onDragEdge,changedChannels}){
  const palette=useTheme();
  const texture=useMemo(()=>structureTexture(meta,palette.structure),[meta.width,meta.expert_width,meta.experts,palette.structure]);
  useEffect(()=>()=>texture.dispose(),[texture]);
  const layers=Array.from({length:meta.layers},(_,i)=>i);
  return <Canvas camera={{position:[9,6,15],fov:38,near:.05,far:1500}} dpr={[1,1.5]} gl={{antialias:true,preserveDrawingBuffer:true}}>
    <color attach="background" args={[palette.canvas]}/><ambientLight intensity={1.8}/><directionalLight position={[4,16,10]} intensity={2}/>
    <GroundGrid background={palette.canvas} color={palette.grid}/>
    {layers.map(i=>recorded.includes(i)&&(focus===null||i===focus)?<Slab key={i} i={i} total={meta.layers} count={meta.width} expertWidth={meta.expert_width} overview={focus===null&&meta.layers*meta.width>80000} {...{data,scale,palette,selected,onPick,onMenu,spacing,onExpand,ranges}}/>:
      <StructurePlate key={i} i={i} total={meta.layers} spacing={spacing} texture={texture} context={focus!==null&&focus!==i} onChoose={recorded.includes(i)?onExpand:onMissing}/>)}
    {onBox&&<BoxSelection {...{meta,focus,spacing,onBox}}/>}
    {[...new Map(edges.map(e=>[e.kind+e.source+e.destination,e])).values()].map(e=><Wire key={e.kind+e.source+e.destination} edge={e} {...{meta,spacing,palette}} onDrag={onDragEdge}/>)}
    {changedChannels?.channels.length>0&&(focus===null||focus===changedChannels.layer)&&<ParameterMarks changes={changedChannels} {...{meta,spacing,palette}}/>}
    <Markers marks={marks} {...{meta,spacing,palette}}/>
    <Camera total={meta.layers} count={meta.width} expertWidth={meta.expert_width} {...{focus,spacing,view,selected,sync,pose,onPose,panorama}}/>
  </Canvas>;
}
