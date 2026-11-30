import type { PersonMask } from './colorCorrection';
import { inferMask } from './inferenceClient';
export async function buildPersonMask(image:CanvasImageSource,width:number,height:number):Promise<PersonMask>{
 if(width<1||height<1)throw Error('Invalid portrait image dimensions');
 const size=256,plane=size*size,canvas=document.createElement('canvas');
 canvas.width=size;canvas.height=size;
 try{
  const ctx=canvas.getContext('2d',{willReadFrequently:true});
  if(!ctx)throw Error('Canvas 2D недоступен');
  ctx.drawImage(image,0,0,size,size);
  const pixels=ctx.getImageData(0,0,size,size).data,data=new Float32Array(plane*3);
  for(let i=0;i<plane;i++)for(let c=0;c<3;c++)data[i*3+c]=pixels[i*4+c]/127.5-1;
  return await inferMask('person',data,[1,size,size,3]);
 }finally{canvas.width=0;canvas.height=0;}
}
