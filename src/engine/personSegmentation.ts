import type { PersonMask } from './colorCorrection';

let sessionPromise: Promise<{ort: typeof import('onnxruntime-web/wasm'); session: import('onnxruntime-web').InferenceSession}> | undefined;
async function getSession(){
  if(!sessionPromise){
    sessionPromise=(async()=>{
      const ort=await import('onnxruntime-web/wasm');
      ort.env.wasm.numThreads=1;
      ort.env.wasm.proxy=true;
      ort.env.wasm.wasmPaths=new URL('./vision/ort/',document.baseURI).href;
      const session=await ort.InferenceSession.create(new URL('./vision/person.onnx',document.baseURI).href,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
      return {ort,session};
    })().catch(err=>{sessionPromise=undefined;throw err;});
  }
  return sessionPromise;
}

/** Original Google six-class selfie model converted to ONNX.
 * CPU/WASM only, no WebGL. RGB normalized to [-1,1] per model metadata. */
export async function buildPersonMask(image: CanvasImageSource,width:number,height:number):Promise<PersonMask>{
  if(width<1||height<1)throw Error('Invalid portrait image dimensions');
  const {ort,session}=await getSession();
  const size=256,plane=size*size;
  const canvas=document.createElement('canvas');
  canvas.width=size;canvas.height=size;
  try{
    const ctx=canvas.getContext('2d',{willReadFrequently:true});
    if(!ctx)throw Error('Canvas 2D недоступен');
    ctx.drawImage(image,0,0,size,size);
    const pixels=ctx.getImageData(0,0,size,size).data;
    const data=new Float32Array(plane*3);
    for(let i=0;i<plane;i++)for(let c=0;c<3;c++)data[i*3+c]=pixels[i*4+c]/127.5-1;
    const tensor=new ort.Tensor('float32',data,[1,size,size,3]);
    try{
      const result=await session.run({[session.inputNames[0]]:tensor});
      try{
        const logits=result[session.outputNames[0]],dims=logits.dims;
        if(dims.length!==4||dims[0]!==1||dims[1]!==size||dims[2]!==size||dims[3]!==6)throw Error('Invalid portrait model output: '+dims.join(','));
        const values=logits.data as Float32Array,fg=new Float32Array(plane);
        for(let i=0;i<plane;i++){
          const j=i*6;
          let max=-Infinity;for(let c=0;c<6;c++)max=Math.max(max,values[j+c]);
          if(!Number.isFinite(max))throw Error('Invalid portrait model probability');
          let total=0;for(let c=0;c<6;c++)total+=Math.exp(values[j+c]-max);
          const bg=Math.exp(values[j]-max)/total;
          const t=Math.max(0,Math.min(1,(1-bg-.10)/.30));
          fg[i]=t*t*(3-2*t);
        }
        return {width:size,height:size,data:fg};
      }finally{for(const x of Object.values(result))x.dispose();}
    }finally{tensor.dispose();}
  }finally{canvas.width=0;canvas.height=0;}
}
