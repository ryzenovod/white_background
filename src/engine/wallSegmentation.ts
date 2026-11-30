import type { PersonMask } from './colorCorrection';
import { graphRegions } from './materialTrim';
import { srgbToLab } from './colorCorrection';

let sessionPromise: Promise<{ort: typeof import('onnxruntime-web/wasm'); session: import('onnxruntime-web').InferenceSession}> | undefined;
async function getSession() {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const ort = await import('onnxruntime-web/wasm');
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = true;
      ort.env.wasm.wasmPaths = new URL('./vision/ort/', document.baseURI).href;
      const session = await ort.InferenceSession.create(new URL('./vision/walls.onnx', document.baseURI).href, {executionProviders:['wasm'],graphOptimizationLevel:'all'});
      return {ort,session};
    })().catch(err=>{sessionPromise=undefined;throw err;});
  }
  return sessionPromise;
}

/** UperNet scene segmentation, followed by image-guided boundary refinement. */
export async function buildWallMask(image: CanvasImageSource, personMask?: PersonMask): Promise<PersonMask> {
  const {ort,session}=await getSession();
  const size=512,plane=size*size;
  const iw=(image as HTMLCanvasElement).width,ih=(image as HTMLCanvasElement).height;
  if(!iw||!ih)throw new Error('Invalid source dimensions');
  const canvas=document.createElement('canvas');canvas.width=size;canvas.height=size;
  const ctx=canvas.getContext('2d',{willReadFrequently:true});
  if(!ctx)throw new Error('Canvas 2D недоступен');
  const mean=[.485,.456,.406],std=[.229,.224,.225];
  async function infer(x:number,y:number,w:number,h:number):Promise<PersonMask>{
    ctx!.drawImage(image,x*iw,y*ih,w*iw,h*ih,0,0,size,size);
    const pixels=ctx!.getImageData(0,0,size,size).data;
    const input=new Float32Array(3*plane);
    for(let c=0;c<3;c++)for(let i=0;i<plane;i++)input[c*plane+i]=(pixels[4*i+c]/255-mean[c])/std[c];
    const tensor=new ort.Tensor('float32',input,[1,3,size,size]);
    const result=await session.run({[session.inputNames[0]]:tensor});
    const logits=result[session.outputNames[0]];
    const [batch,classes,hh,ww]=logits.dims;
    if(batch!==1||classes!==150||!ww||!hh)throw new Error('Invalid scene model output');
    const values=logits.data as Float32Array,count=ww*hh;
    const data=new Float32Array(count);
    for(let i=0;i<count;i++){
      let other=-Infinity;
      for(let c=1;c<classes;c++)other=Math.max(other,values[c*count+i]);
      const gap=values[i]-other;
      const t=Math.max(0,Math.min(1,(gap+.15)/1.25));
      data[i]=t*t*(3-2*t);
    }
    logits.dispose();tensor.dispose();
    return {width:ww,height:hh,data};
  }
  try{
    const global=await infer(0,0,1,1);
    return refineMask(image,global,personMask);
  }finally{canvas.width=0;canvas.height=0;}
}

// Edge-aware geodesic refinement. Erode both semantic classes to obtain reliable
// seeds, then propagate through the narrow uncertain band along actual RGB edges.
// This avoids the wide yellow cutout produced by a dilated selfie mask.
function sample(mask: PersonMask,x:number,y:number):number {
  const gx=x*(mask.width-1),gy=y*(mask.height-1);
  const ix=Math.floor(gx),iy=Math.floor(gy),jx=Math.min(ix+1,mask.width-1),jy=Math.min(iy+1,mask.height-1);
  const u=gx-ix,v=gy-iy,d=mask.data,w=mask.width;
  return (d[iy*w+ix]*(1-u)+d[iy*w+jx]*u)*(1-v)+(d[jy*w+ix]*(1-u)+d[jy*w+jx]*u)*v;
}
function maxFilter(src:Float32Array,w:number,h:number,r:number):Float32Array {
  const a=new Float32Array(src.length),b=new Float32Array(src.length);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){let v=0;for(let k=-r;k<=r;k++)v=Math.max(v,src[y*w+Math.max(0,Math.min(w-1,x+k))]);a[y*w+x]=v;}
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){let v=0;for(let k=-r;k<=r;k++)v=Math.max(v,a[Math.max(0,Math.min(h-1,y+k))*w+x]);b[y*w+x]=v;}
  return b;
}
function refineMask(image:CanvasImageSource, wall:PersonMask, person?:PersonMask):PersonMask {
  const canvas=document.createElement('canvas');
  // Preserve the image aspect ratio used by the person model.
  const iw=(image as HTMLCanvasElement).width || (image as HTMLImageElement).naturalWidth || 512;
  const ih=(image as HTMLCanvasElement).height || (image as HTMLImageElement).naturalHeight || 512;
  const scale=Math.min(1,768/Math.max(iw,ih)),w=Math.max(1,Math.round(iw*scale)),h=Math.max(1,Math.round(ih*scale));
  canvas.width=w;canvas.height=h;
  const ctx=canvas.getContext('2d',{willReadFrequently:true});if(!ctx)throw Error('Canvas unavailable');
  ctx.drawImage(image,0,0,w,h);const rgb=ctx.getImageData(0,0,w,h).data;
  canvas.width=0;canvas.height=0;
  const n=w*h,raw=new Float32Array(n),inverse=new Float32Array(n),wallOnly=new Float32Array(n),people=new Float32Array(n);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const nx=x/Math.max(1,w-1),ny=y/Math.max(1,h-1),i=y*w+x;
    const p=person?sample(person,nx,ny):0;
    wallOnly[i]=sample(wall,nx,ny);people[i]=p;
    raw[i]=wallOnly[i]*(1-p);
    inverse[i]=1-raw[i];
  }
  const radius=Math.max(4,Math.round(Math.max(w,h)*0.024));
  const nearWall=maxFilter(raw,w,h,radius),nearObject=maxFilter(inverse,w,h,radius);
  const dw=new Float32Array(n),dp=new Float32Array(n);
  for(let i=0;i<n;i++){dw[i]=nearObject[i]<0.18?0:1e6;dp[i]=nearWall[i]<0.18?0:1e6;}
  const edgesX=new Float32Array(n),edgesY=new Float32Array(n);
  function cost(i:number,j:number){let d=0;for(let c=0;c<3;c++)d+=Math.abs(rgb[4*i+c]-rgb[4*j+c]);return 1+Math.pow(d/12,1.65);}
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=y*w+x;if(x>0)edgesX[i]=cost(i,i-1);if(y>0)edgesY[i]=cost(i,i-w);}
  function update(d:Float32Array,i:number,j:number,c:number){d[i]=Math.min(d[i],d[j]+c);}
  for(let p=0;p<4;p++){
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=y*w+x;if(x){update(dw,i,i-1,edgesX[i]);update(dp,i,i-1,edgesX[i]);}if(y){update(dw,i,i-w,edgesY[i]);update(dp,i,i-w,edgesY[i]);}}
    for(let y=h-1;y>=0;y--)for(let x=w-1;x>=0;x--){const i=y*w+x;if(x<w-1){update(dw,i,i+1,edgesX[i+1]);update(dp,i,i+1,edgesX[i+1]);}if(y<h-1){update(dw,i,i+w,edgesY[i+w]);update(dp,i,i+w,edgesY[i+w]);}}
  }
  const nearPeople=maxFilter(people,w,h,Math.max(2,Math.round(radius*0.55)));
  const result=new Float32Array(n);
  for(let i=0;i<n;i++){
    if(dw[i]>1e5&&dp[i]>1e5){result[i]=raw[i];continue;}
    // A soft transition of roughly one pixel, not a wide feather.
    const t=Math.max(0,Math.min(1,0.5+(dp[i]-dw[i])/3));
    const edge=t*t*(3-2*t);
    // Do not expand wall segmentation across narrow non-person objects such as
    // wooden trim, lamps and furniture. Refine only the uncertain person border.
    const p=people[i];
    if(nearPeople[i]<0.12 || (p<0.08 && wallOnly[i]<0.30)) result[i]=raw[i];
    else result[i]=edge;
  }
  // Vote on edge-connected image regions rather than leave a soft semantic
  // border in the middle of a painted surface. Person edges retain the
  // separately refined mask, so region voting cannot make a person halo.
  const L=new Float32Array(n),A=new Float32Array(n),B=new Float32Array(n);
  for(let i=0;i<n;i++){const v=srgbToLab(rgb[i*4],rgb[i*4+1],rgb[i*4+2]);L[i]=v.L;A[i]=v.a;B[i]=v.b;}
  const labels=graphRegions(L,A,B,w,h,450);
  const size=new Int32Array(n),sum=new Float32Array(n),certain=new Int32Array(n),personCount=new Int32Array(n);
  for(let i=0;i<n;i++){const id=labels[i];size[id]++;sum[id]+=raw[i];if(raw[i]>.8)certain[id]++;if(people[i]>.25)personCount[id]++;}
  for(let i=0;i<n;i++){
   const id=labels[i],mean=sum[id]/size[id];
   if(nearPeople[i]>.12||personCount[id]/size[id]>.05)continue;
   if(size[id]>=30&&mean>.62&&certain[id]/size[id]>.35)result[i]=1;
   else if(size[id]>=30&&mean<.12)result[i]=0;
  }
  // Smooth only one/two-pixel irregularities along non-person boundaries.
  // Joint Lab weights stop the filter at real material edges; a person
  // boundary is explicitly excluded so a silhouette cannot reappear.
  let refined=result;
  for(let pass=0;pass<2;pass++){
    const next=refined.slice();
    for(let y=1;y<h-1;y++)for(let x=1;x<w-1;x++){
      const i=y*w+x;if(nearPeople[i]>.12)continue;
      let lo=refined[i],hi=lo;
      for(const j of [i-1,i+1,i-w,i+w]){lo=Math.min(lo,refined[j]);hi=Math.max(hi,refined[j]);}
      if(hi-lo<.025)continue;
      let total=0,acc=0;
      for(let dy=-2;dy<=2;dy++)for(let dx=-2;dx<=2;dx++){
        const xx=x+dx,yy=y+dy;if(xx<0||xx>=w||yy<0||yy>=h)continue;
        const j=yy*w+xx;if(nearPeople[j]>.12)continue;
        const dl=L[i]-L[j],da=A[i]-A[j],db=B[i]-B[j];
        const weight=Math.exp(-.30*(dx*dx+dy*dy)-(dl*dl+da*da+db*db)/72);
        total+=weight;acc+=weight*refined[j];
      }
      if(total>0)next[i]=acc/total;
    }
    refined=next;
  }
  return {width:w,height:h,data:refined};
}
