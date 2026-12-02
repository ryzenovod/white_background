import type { PersonMask } from './colorCorrection';
import { graphRegions } from './materialTrim';
import { srgbToLab } from './colorCorrection';
import { inferMask } from './inferenceClient';
import { alignArchitecturalEdges } from './architecturalEdges';

export async function buildWallMask(image:CanvasImageSource,personMask?:PersonMask):Promise<PersonMask>{
 const size=512,plane=size*size;
 const iw=(image as HTMLCanvasElement).width,ih=(image as HTMLCanvasElement).height;
 if(!iw||!ih)throw Error('Invalid source dimensions');
 const canvas=document.createElement('canvas');canvas.width=size;canvas.height=size;
 try{
  const ctx=canvas.getContext('2d',{willReadFrequently:true});
  if(!ctx)throw Error('Canvas 2D недоступен');
  ctx.drawImage(image,0,0,size,size);
  const pixels=ctx.getImageData(0,0,size,size).data,input=new Float32Array(3*plane);
  const mean=[.485,.456,.406],std=[.229,.224,.225];
  for(let c=0;c<3;c++)for(let i=0;i<plane;i++)input[c*plane+i]=(pixels[4*i+c]/255-mean[c])/std[c];
  const global=await inferMask('walls',input,[1,3,size,size]);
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
  const n=w*h,raw=new Float32Array(n),inverse=new Float32Array(n),wallOnly=new Float32Array(n),people=new Float32Array(n),face=new Float32Array(n);
  const faceMask=person?.faceData?{width:person.width,height:person.height,data:person.faceData}:undefined;
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const nx=x/Math.max(1,w-1),ny=y/Math.max(1,h-1),i=y*w+x;
    const p=person?sample(person,nx,ny):0;
    wallOnly[i]=sample(wall,nx,ny);people[i]=p;face[i]=faceMask?sample(faceMask,nx,ny):0;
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
    if(nearPeople[i]<0.12) {
      // Refine both sides of architectural boundaries using image edges,
      // not the coarse semantic contour. Keep confident interiors fixed.
      result[i]=nearObject[i]<.18?1:nearWall[i]<.18?0:edge;
    } else if(p<0.08 && wallOnly[i]<0.30) result[i]=raw[i];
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
  refined=alignArchitecturalEdges(refined,L,A,B,nearPeople,w,h);
  // Architectural alignment is a proposal, not authority to erase an object.
  // Recover compact, edge-bounded regions (lamp fittings, furniture edges,
  // wood highlights) even when the low-resolution scene model misses them.
  // Compare each region with its actual perimeter, not a global paint color:
  // smooth lighting/shadows on a wall do not have a closed contrast boundary.
  const objectLabels=graphRegions(L,A,B,w,h,650);
  const area=new Int32Array(n),perimeter=new Int32Array(n),strong=new Int32Array(n);
  const wallContacts=new Int32Array(n),sumRaw=new Float32Array(n),sumL=new Float32Array(n),sumA=new Float32Array(n),sumB=new Float32Array(n);
  // Measure continuity across region interfaces independently of the coarse
  // semantic contour. A narrow patch that shares a low-contrast boundary
  // with paint (or with furniture/ceiling) should follow that material.
  const continuousWall=new Float32Array(n),continuousObject=new Float32Array(n);
  const meanRefined=new Float32Array(n),regionPeople=new Int32Array(n);
  const extL=new Float32Array(n),extA=new Float32Array(n),extB=new Float32Array(n);
  const minX=new Int32Array(n).fill(w),minY=new Int32Array(n).fill(h),maxX=new Int32Array(n).fill(-1),maxY=new Int32Array(n).fill(-1);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const i=y*w+x,id=objectLabels[i];
    area[id]++;sumRaw[id]+=raw[i];sumL[id]+=L[i];sumA[id]+=A[i];sumB[id]+=B[i];
    meanRefined[id]+=refined[i];if(nearPeople[i]>.12)regionPeople[id]++;
    minX[id]=Math.min(minX[id],x);minY[id]=Math.min(minY[id],y);maxX[id]=Math.max(maxX[id],x);maxY[id]=Math.max(maxY[id],y);
    for(const j of [x>0?i-1:-1,x<w-1?i+1:-1,y>0?i-w:-1,y<h-1?i+w:-1]){
      if(j<0||objectLabels[j]===id)continue;
      perimeter[id]++;
      const contrast=Math.hypot(L[i]-L[j],A[i]-A[j],B[i]-B[j]);
      if(contrast>=7)strong[id]++;
      if(contrast<6&&nearPeople[j]<.12){
        const affinity=Math.exp(-contrast*contrast/18);
        if(raw[j]>.82&&refined[j]>.82)continuousWall[id]+=affinity;
        if(raw[j]<.22&&refined[j]<.18)continuousObject[id]+=affinity;
      }
      if(raw[j]>.75&&nearPeople[j]<.12){
        wallContacts[id]++;extL[id]+=L[j];extA[id]+=A[j];extB[id]+=B[j];
      }
    }
  }
  const protect=new Uint8Array(n);
  for(let id=0;id<n;id++){
    const a=area[id],p=perimeter[id],c=wallContacts[id];
    if(a<18||a>n*.018||p<12||strong[id]/p<.52||c<8||c/p<.14)continue;
    const bw=maxX[id]-minX[id]+1,bh=maxY[id]-minY[id]+1;
    if(a/(bw*bh)<.18||Math.max(bw,bh)>Math.max(w,h)*.40)continue;
    const dl=sumL[id]/a-extL[id]/c,da=sumA[id]/a-extA[id]/c,db=sumB[id]/a-extB[id]/c;
    const hueShift=Math.hypot(da,db);
    // Object-side semantic evidence or strongly distinct material appearance
    // is required in addition to the sharp perimeter; do not veto paint just
    // because it is slightly brighter or darker than neighboring paint.
    if((sumRaw[id]/a<.58&&Math.hypot(dl,da,db)>10)||
       (hueShift>15&&Math.abs(dl)>10)||
       (dl < -30 && hueShift>7))protect[id]=1;
  }
  // Correct regional semantic errors only when an independently supported
  // material continues across a genuinely weak interface. Never use a
  // rectangular mask or a position-specific correction. Preserve closed
  // objects and avoid reclassifying large surfaces or any person boundary.
  const recover=new Int8Array(n);
  for(let id=0;id<n;id++){
    const a=area[id],p=perimeter[id];
    if(a<18||a>n*.012||p<12||regionPeople[id]>0)continue;
    const ww=continuousWall[id],oo=continuousObject[id];
    const rawMean=sumRaw[id]/a,prior=meanRefined[id]/a;
    const evidence=Math.max(ww,oo);
    if(evidence<Math.max(3,p*.09))continue;
    // Strong agreement with an adjacent real object can rescue a lamp
    // body or wood highlight when the scene model labels part of it wall.
    if(oo>4*ww+2&&rawMean<.82&&prior>.08)recover[id]=-1;
    // Conversely, smooth paint continuation can fill the cutouts around
    // furniture and trim. Do not override independently protected objects.
    else if(!protect[id]&&ww>4*oo+2&&rawMean>.18&&prior<.92&&strong[id]/p<.65)recover[id]=1;
  }
  for(let i=0;i<n;i++){
    const id=objectLabels[i];
    if(protect[id]||recover[id]<0)refined[i]=0;
    else if(recover[id]>0&&nearPeople[i]<.12)refined[i]=1;
  }

  // Face micro-details can be brighter than skin and are not separate classes
  // in selfie segmentation. Protect them using actual local paint contrast.
  // Unlike dilating foreground, this leaves wall-colored pixels outside a face
  // available for whitening all the way up to the real color boundary.
  const nearFace=maxFilter(face,w,h,Math.max(3,Math.round(Math.max(w,h)*.018)));
  const notPeople=new Float32Array(n);
  for(let i=0;i<n;i++)notPeople[i]=1-people[i];
  const coreOutside=maxFilter(notPeople,w,h,Math.max(1,Math.round(Math.max(w,h)*.003)));
  const stride=w+1,sz=stride*(h+1),countIntegral=new Float64Array(sz),ai=new Float64Array(sz),bi=new Float64Array(sz),li=new Float64Array(sz);
  for(let y=0;y<h;y++){
   let sc=0,sa=0,sb=0,sl=0;
   for(let x=0;x<w;x++){
    const i=y*w+x,j=(y+1)*stride+x+1;
    if(raw[i]>.96&&nearPeople[i]<.1){sc++;sa+=A[i];sb+=B[i];sl+=L[i];}
    countIntegral[j]=countIntegral[j-stride]+sc;ai[j]=ai[j-stride]+sa;bi[j]=bi[j-stride]+sb;li[j]=li[j-stride]+sl;
   }
  }
  const rr=Math.max(12,Math.round(Math.max(w,h)*.055));
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
   const i=y*w+x;
   if(coreOutside[i]<.035){refined[i]=0;continue;}
   if(nearFace[i]<.18||nearPeople[i]<.25||refined[i]<.002)continue;
   const x0=Math.max(0,x-rr),x1=Math.min(w,x+rr+1),y0=Math.max(0,y-rr),y1=Math.min(h,y+rr+1);
   const sum=(v:Float64Array)=>v[y1*stride+x1]-v[y0*stride+x1]-v[y1*stride+x0]+v[y0*stride+x0];
   const c=sum(countIntegral);
   if(c<12){if(people[i]>.65||face[i]>.35)refined[i]=0;continue;}
   const aa=sum(ai)/c,bb=sum(bi)/c,ll=sum(li)/c;
   const colorDistance=Math.hypot(A[i]-aa,B[i]-bb);
   // Mouth, lips, nose and teeth differ from the neighboring paint. Require
   // positive face evidence or strong foreground adjacency, never a box.
   if((people[i]>.12||face[i]>.06||nearFace[i]>.5)&&
      (colorDistance>10||Math.abs(L[i]-ll)>20))refined[i]=0;
   else if(people[i]>.9&&face[i]>.3)refined[i]=0;
  }
  return {width:w,height:h,data:refined};
}
