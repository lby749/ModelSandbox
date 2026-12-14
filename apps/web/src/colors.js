const cache=new Map();
let retainedBytes=0;
const limit=16*1024*1024;

export async function colorRows(run,position,layers,standardized,width,calibration){
  const query=new URLSearchParams({position,compact:'true',sampled:'true',layers:layers.join(','),standardized:String(standardized)});
  if(standardized&&calibration)query.set('calibration',calibration);
  const key='/api/runs/'+run+'/colors?'+query;
  if(cache.has(key)){
    const item=cache.get(key);cache.delete(key);cache.set(key,item);
    return item.rows;
  }
  const response=await fetch(key);
  if(!response.ok)throw Error('激活颜色切片读取失败');
  const indices=response.headers.get('X-Layer-Indices').split(',').map(Number);
  const buffer=await response.arrayBuffer(),rows=new Map();
  if(response.headers.get('X-Color-Format')==='sparse-v2'){
    const input=new DataView(buffer);let offset=0;
    for(const layer of indices){
      const n=input.getUint32(offset,true);offset+=4;
      if(n>width||offset+n*8>buffer.byteLength)throw Error('采样行长度无效');
      const ids=new Uint32Array(buffer,offset,n),vals=new Float32Array(buffer,offset+4*n,n);
      const dense=new Float32Array(width).fill(NaN);
      ids.forEach((id,k)=>{if(id>=width)throw Error('采样通道越界');dense[id]=vals[k];});
      rows.set(layer,dense);offset+=8*n;
    }
    if(offset!==buffer.byteLength)throw Error('采样切片长度无效');
  }else{
  const sparse=response.headers.get('X-Color-Format')==='sparse-v1';
  const count=sparse?new DataView(buffer).getUint32(0,true):width;
  if(count>width)throw Error('采样通道数超出模型宽度');
  const cols=sparse?new Uint32Array(buffer,4,count):null;
  const values=new Float32Array(buffer,sparse?4*(1+count):0);
  if(values.length!==indices.length*count||cols&&cols.some(n=>n>=width))throw Error('返回的颜色切片形状与模型快照不一致');
  indices.forEach((layer,j)=>{
    const slice=values.subarray(j*count,(j+1)*count);
    if(!sparse){rows.set(layer,slice);return;}
    const dense=new Float32Array(width).fill(NaN);
    cols.forEach((n,k)=>{dense[n]=slice[k];});rows.set(layer,dense);
  });
  }
  const bytes=4*indices.length*width;
  if(bytes<=limit&&!cache.has(key)){
    while(retainedBytes+bytes>limit&&cache.size){
      const oldest=cache.keys().next().value;retainedBytes-=cache.get(oldest).bytes;cache.delete(oldest);
    }
    cache.set(key,{rows,bytes});retainedBytes+=bytes;
  }
  return rows;
}

export function difference(after,before){
  const result=new Map();
  for(const [layer,values] of after){const source=before.get(layer);
    result.set(layer,Float32Array.from(values,(value,i)=>source?value-source[i]:NaN));}
  return result;
}
