import type { InferenceSession } from 'onnxruntime-web';
type Kind='person'|'walls';
type Request={id:number;kind:Kind;root:string;input:Float32Array;dims:number[]};
const scope=self as unknown as {onmessage:((ev:MessageEvent<Request>)=>void)|null;postMessage:(data:unknown,transfer?:Transferable[])=>void};
let runtime:Promise<typeof import('onnxruntime-web/wasm')>|undefined;
const sessions=new Map<Kind,Promise<InferenceSession>>();
async function getRuntime(root:string){
 if(!runtime)runtime=(async()=>{
  // Load the distribution module unbundled: ORT resolves its own WASM modules
  // relative to this file. No nested proxy worker and no document in this worker.
  const url=new URL('ort/ort.wasm.min.mjs',root).href;
  const ort=await import(/* @vite-ignore */ url) as typeof import('onnxruntime-web/wasm');
  ort.env.wasm.numThreads=1;
  ort.env.wasm.proxy=false;
  ort.env.wasm.wasmPaths=new URL('ort/',root).href;
  return ort;
 })().catch(e=>{runtime=undefined;throw e;});
 return runtime;
}
function status(q:Request,phase:string,loaded?:number,total?:number){
 scope.postMessage({id:q.id,progress:{kind:q.kind,phase,loaded,total}});
}
async function fetchPart(url:string,expected:number):Promise<Uint8Array>{
 let last:unknown;
 for(let attempt=0;attempt<3;attempt++){
  const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),60000);
  try{
   const response=await fetch(url,{signal:controller.signal,cache:'force-cache'});
   if(!response.ok)throw Error('HTTP '+response.status+' '+url);
   const data=new Uint8Array(await response.arrayBuffer());
   if(data.length!==expected)throw Error('Неполный файл модели: '+url);
   return data;
  }catch(e){last=e;}finally{clearTimeout(timer);}
 }
 throw Error('Не удалось скачать файл модели: '+String(last));
}
async function loadModel(q:Request):Promise<Uint8Array>{
 status(q,'download',0);
 const res=await fetch(new URL(q.kind+'.json',q.root).href,{cache:'no-cache'});
 if(!res.ok)throw Error('Не удалось загрузить описание модели: HTTP '+res.status);
 const manifest=await res.json() as {bytes:number;parts:{name:string;bytes:number}[]};
 if(!Number.isSafeInteger(manifest.bytes)||manifest.bytes<1||manifest.bytes>400*1024*1024||!Array.isArray(manifest.parts)||!manifest.parts.length)throw Error('Некорректное описание модели');
 const output=new Uint8Array(manifest.bytes);
 let offset=0;
 const parts=manifest.parts.map(p=>{
  if(!/^(person|walls)-[0-9a-f]{20}\.bin$/.test(p.name)||!Number.isInteger(p.bytes)||p.bytes<1||p.bytes>8*1024*1024)throw Error('Некорректная часть модели');
  const start=offset;offset+=p.bytes;return {...p,start};
 });
 if(offset!==output.length)throw Error('Некорректный размер модели');
 let next=0,loaded=0;
 status(q,'download',0,output.length);
 await Promise.all(Array.from({length:Math.min(4,parts.length)},async()=>{
  while(next<parts.length){
   const p=parts[next++];
   const bytes=await fetchPart(new URL(p.name,q.root).href,p.bytes);
   output.set(bytes,p.start);loaded+=bytes.length;status(q,'download',loaded,output.length);
  }
 }));
 return output;
}
async function run(q:Request){
 const ort=await getRuntime(q.root);
 let pending=sessions.get(q.kind);
 if(!pending){
  pending=(async()=>{
   const model=await loadModel(q);
   status(q,'initialize');
   return ort.InferenceSession.create(model,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
  })().catch(e=>{sessions.delete(q.kind);throw e;});
  sessions.set(q.kind,pending);
 }
 const session=await pending;
 status(q,'inference');
 const tensor=new ort.Tensor('float32',q.input,q.dims);
 try{
  const result=await session.run({[session.inputNames[0]]:tensor});
  try{
   const logits=result[session.outputNames[0]],dims=Array.from(logits.dims);
   const values=logits.data as Float32Array;
   if(q.kind==='person'){
    if(dims.length!==4||dims[0]!==1||dims[1]!==256||dims[2]!==256||dims[3]!==6)throw Error('Invalid person model dimensions: '+dims);
    const data=new Float32Array(256*256),faceData=new Float32Array(256*256);
    for(let i=0;i<data.length;i++){
     const j=i*6;let max=-Infinity;
     for(let c=0;c<6;c++)max=Math.max(max,values[j+c]);
     if(!Number.isFinite(max))throw Error('Invalid person model logits');
     let total=0;for(let c=0;c<6;c++)total+=Math.exp(values[j+c]-max);
     const bg=Math.exp(values[j]-max)/total,t=Math.max(0,Math.min(1,(1-bg-.10)/.30));
     data[i]=t*t*(3-2*t);
     faceData[i]=Math.exp(values[j+3]-max)/total;
    }
    return {width:256,height:256,data,faceData};
   }
   const [batch,classes,h,w]=dims;
   if(batch!==1||classes!==150||!w||!h)throw Error('Invalid wall model dimensions: '+dims);
   const count=w*h,data=new Float32Array(count);
   for(let i=0;i<count;i++){
    let other=-Infinity;
    for(let c=1;c<classes;c++)other=Math.max(other,values[c*count+i]);
    const gap=values[i]-other;
    if(!Number.isFinite(gap))throw Error('Invalid wall model logits');
    const t=Math.max(0,Math.min(1,(gap+.15)/1.25));data[i]=t*t*(3-2*t);
   }
   return {width:w,height:h,data};
  }finally{for(const value of Object.values(result))value.dispose();}
 }finally{tensor.dispose();}
}
let queue=Promise.resolve();
scope.onmessage=ev=>{
 const q=ev.data;
 queue=queue.then(async()=>{
  try{
   const value=await run(q);
   scope.postMessage({id:q.id,value},value.faceData?[value.data.buffer,value.faceData.buffer]:[value.data.buffer]);
  }catch(e){scope.postMessage({id:q.id,error:e instanceof Error?e.message:String(e)});}
 });
};
