export function pack(points){
  const map=new Map();
  for(const [i,n] of points){if(!map.has(i))map.set(i,new Set());map.get(i).add(n);}
  const result=[];
  for(const [i,set] of [...map].sort((a,b)=>a[0]-b[0])){
    for(const n of [...set].sort((a,b)=>a-b)){
      const last=result.at(-1);
      if(last&&last[0]===i&&last[2]+1===n)last[2]=n;
      else result.push([i,n,n]);
    }
  }
  return result;
}
export function unpack(ranges){
  return ranges.flatMap(([i,start,end])=>Array.from({length:end-start+1},(_,n)=>[i,start+n]));
}
export async function searchRanges(input,meta,resolve){
  const ranges=[];
  for(const term of input.split(/[,，;；]/)){
    const parts=term.trim().split(/\.\.|~/);
    if(parts.length>2)throw Error('地址范围格式有误');
    const first=await resolve(parts[0]);
    let last=first;
    if(parts.length===2){const end=/^\d+$/.test(parts[1])?first.address.replace(/N\d+$/,'N'+parts[1]):parts[1];
      last=await resolve(end);
      if(first.layer!==last.layer||first.expert!==last.expert||first.channel>last.channel)throw Error('范围应属于同一层和专家，且起点不大于终点');}
    ranges.push([first.layer,first.flat_channel,last.flat_channel]);
  }
  return pack(unpack(ranges));
}
