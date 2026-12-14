import React,{createContext,useContext} from 'react';
import {markerStyles} from './editMarks';

export const colorGroups=[
  ['界面',[['background','页面背景','#10151c'],['panel','面板','#19212a'],['text','正文','#f4f4f5'],['accent','主按钮','#a9c9bc']]],
  ['三维画布与热图',[['canvas','画布','#141b22'],['grid','地面网格','#35424f'],['structure','结构层板','#606369'],['low','负激活','#629acb'],['zero','零激活','#757b86'],['high','正激活','#dd995c'],['missing','无采样值','#4c4656']]],
  ['操作标记',Object.entries(markerStyles).map(([key,style])=>[key,style.name,style.color])]
];
export const defaults=Object.fromEntries(colorGroups.flatMap(([,rows])=>rows.map(([key,,value])=>[key,value])));
export const Theme=createContext(defaults);
export const useTheme=()=>useContext(Theme);
export function Palette({value,change,save,cancel,pending}){
  return <div className="desk-panel palette" role="dialog" aria-label="外观设置"><header><h2>外观设置</h2><button aria-label="取消配色" onClick={cancel}>×</button></header>
    {colorGroups.map(([name,items])=><fieldset key={name}><legend>{name}</legend><div className="palette-grid">{items.map(([key,label])=><label key={key}>
      <input type="color" aria-label={label+'颜色'} value={value[key]} onChange={e=>change({...value,[key]:e.target.value})}/>{label}</label>)}</div></fieldset>)}
    <div className="panel-actions"><button onClick={()=>change({...defaults})}>恢复默认</button><button onClick={cancel}>取消</button><button disabled={pending} onClick={save}>保存配色</button></div></div>;
}
