import type { PersonMask } from './colorCorrection';
export type InferenceProgress={kind:'person'|'walls';phase:string;loaded?:number;total?:number};
const listeners=new Set<(v:InferenceProgress)=>void>();
export function subscribeInferenceProgress(fn:(v:InferenceProgress)=>void){listeners.add(fn);return ()=>{listeners.delete(fn);};}
type Pending={resolve:(v:PersonMask)=>void;reject:(e:Error)=>void;timer:ReturnType<typeof setTimeout>};
let worker:Worker|undefined,nextId=0;
const pending=new Map<number,Pending>();
function reset(error:Error){
 worker?.terminate();worker=undefined;
 for(const p of pending.values()){clearTimeout(p.timer);p.reject(error);}
 pending.clear();
}
function getWorker(){
 if(worker)return worker;
 const w=new Worker(new URL('./inference.worker.ts',import.meta.url),{type:'module'});
 w.onmessage=(e:MessageEvent<{id:number;value?:PersonMask;error?:string;progress?:InferenceProgress}>)=>{
  const p=pending.get(e.data.id);if(!p)return;
  if(e.data.progress){for(const fn of listeners)fn(e.data.progress);return;}
  clearTimeout(p.timer);pending.delete(e.data.id);
  if(e.data.error||!e.data.value)p.reject(Error(e.data.error||'No segmentation result'));
  else p.resolve(e.data.value);
 };
 w.onerror=e=>reset(Error(e.message||'Ошибка запуска модели распознавания'));
 w.onmessageerror=()=>reset(Error('Ошибка передачи данных модели'));
 worker=w;return w;
}
export function inferMask(kind:'person'|'walls',input:Float32Array,dims:number[]):Promise<PersonMask>{
 return new Promise((resolve,reject)=>{
  const w=getWorker(),id=++nextId;
  const timer=setTimeout(()=>reset(Error('Превышено время распознавания изображения')),600000);
  pending.set(id,{resolve,reject,timer});
  try{w.postMessage({id,kind,root:new URL('./vision/',document.baseURI).href,input,dims},[input.buffer]);}
  catch(e){clearTimeout(timer);pending.delete(id);reject(e);}
 });
}
