// Adapted from OpenAI Transformer Debugger tokenHeatmap.tsx (MIT).
// Native tooltip, signed fixed scale, explicit missing values, stable React keys.
import React from 'react';
import {getInterpolatedColor} from './upstream/colors';
import {formatToken} from './upstream/tokenRendering';
import {useTheme} from './theme';
export function TokenProfile({tokens,values,scale,onPick}){
  const theme=useTheme();const palette=[theme.low,theme.zero,theme.high].map(hex=>({r:parseInt(hex.slice(1,3),16),g:parseInt(hex.slice(3,5),16),b:parseInt(hex.slice(5,7),16)}));
  return <div className="token-profile">{tokens.map((t,i)=>{
    const v=values[i],c=Number.isFinite(v)?getInterpolatedColor(palette,[-1,0,1],Math.max(-1,Math.min(1,v/scale))):null;
    return <button key={i} title={'Token '+i+' · '+(c?v:'无已记录激活')} onClick={()=>onPick(i)}
      style={{background:c?'rgba('+[c.r,c.g,c.b,.55].join(',')+')':theme.missing}}>{formatToken(t,false)||'␣'}</button>;
  })}</div>;
}
