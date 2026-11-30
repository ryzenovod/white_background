import type { PersonMask } from './colorCorrection';

let sessionPromise: Promise<{ort: typeof import('onnxruntime-web/wasm'); session: import('onnxruntime-web').InferenceSession}> | undefined;
async function getSession() {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const ort = await import('onnxruntime-web/wasm');
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.wasmPaths = new URL('./vision/ort/', document.baseURI).href;
      const session = await ort.InferenceSession.create(new URL('./vision/walls.onnx', document.baseURI).href, {executionProviders:['wasm'],graphOptimizationLevel:'all'});
      return {ort,session};
    })().catch(err=>{sessionPromise=undefined;throw err;});
  }
  return sessionPromise;
}

/** ADE20K semantic segmentation: label 0 = wall. Every other class is excluded. */
export async function buildWallMask(image: CanvasImageSource): Promise<PersonMask> {
  const {ort,session}=await getSession();
  const size=512, plane=size*size;
  const canvas=document.createElement('canvas');
  canvas.width=size;canvas.height=size;
  const ctx=canvas.getContext('2d',{willReadFrequently:true});
  if(!ctx)throw new Error('Canvas 2D недоступен');
  ctx.drawImage(image,0,0,size,size);
  const pixels=ctx.getImageData(0,0,size,size).data;
  canvas.width=0;canvas.height=0;
  const input=new Float32Array(3*plane);
  const mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225];
  for(let c=0;c<3;c++)for(let i=0;i<plane;i++)input[c*plane+i]=(pixels[4*i+c]/255-mean[c])/std[c];
  const result=await session.run({[session.inputNames[0]]:new ort.Tensor('float32',input,[1,3,size,size])});
  const logits=result[session.outputNames[0]];
  const [batch,classes,h,w]=logits.dims;
  if(batch!==1||classes!==150||!w||!h)throw new Error('Некорректная модель сегментации стены');
  const values=logits.data as Float32Array, count=w*h;
  const mask=new Float32Array(count);
  for(let i=0;i<count;i++){
    let other=-Infinity;
    for(let c=1;c<classes;c++)other=Math.max(other,values[c*count+i]);
    const gap=values[i]-other;
    // A competing object class wins rather than allowing a color-only fallback.
    const t=Math.max(0,Math.min(1,(gap+0.15)/1.25));
    mask[i]=t*t*(3-2*t);
  }
  return {width:w,height:h,data:mask};
}
