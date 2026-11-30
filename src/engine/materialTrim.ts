// Edge-preserving graph segmentation. Regions are connected through actual
// color continuity, so thin wood, logos and dark paint shadows are not decided
// by a pixel-level brightness threshold.
export function graphRegions(L:Float32Array,A:Float32Array,B:Float32Array,w:number,h:number,k:number):Int32Array{
 const n=w*h, parent=new Int32Array(n),size=new Int32Array(n).fill(1),internal=new Float32Array(n);
 for(let i=0;i<n;i++)parent[i]=i;
 const find=(i:number)=>{while(parent[i]!==i){parent[i]=parent[parent[i]];i=parent[i];}return i;};
 const join=(a:number,b:number,d:number)=>{if(size[a]<size[b]){const t=a;a=b;b=t;}parent[b]=a;size[a]+=size[b];internal[a]=Math.max(d,internal[a],internal[b]);};
 const e1=new Int32Array(n*4),e2=new Int32Array(n*4),next=new Int32Array(n*4),buckets=new Int32Array(256).fill(-1);let count=0;
 const edge=(i:number,j:number)=>{const d=Math.min(255,Math.round(Math.hypot(L[i]-L[j],A[i]-A[j],B[i]-B[j])*3));e1[count]=i;e2[count]=j;next[count]=buckets[d];buckets[d]=count++;};
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=y*w+x;if(x+1<w)edge(i,i+1);if(y+1<h){edge(i,i+w);if(x+1<w)edge(i,i+w+1);if(x>0)edge(i,i+w-1);}}
 for(let d=0;d<256;d++)for(let j=buckets[d];j>=0;j=next[j]){const a=find(e1[j]),b=find(e2[j]);if(a!==b&&d<=Math.min(internal[a]+k/size[a],internal[b]+k/size[b]))join(a,b,d);}
 for(let d=0;d<256;d++)for(let j=buckets[d];j>=0;j=next[j]){const a=find(e1[j]),b=find(e2[j]);if(a!==b&&Math.min(size[a],size[b])<18)join(a,b,d);}
 for(let i=0;i<n;i++)parent[i]=find(i);
 return parent;
}
export function paintHueThreshold(L:Float32Array,A:Float32Array,B:Float32Array,wall:Float32Array):number{
 const ratios:number[]=[];
 for(let i=0;i<L.length;i++)if(wall[i]>.75&&B[i]>12&&L[i]>48&&L[i]<94)ratios.push(A[i]/B[i]);
 ratios.sort((a,b)=>a-b);
 return Math.max(.37,(ratios[Math.floor(ratios.length*.80)]??.25)+.15);
}
export function detectMaterialTrim(L:Float32Array,A:Float32Array,B:Float32Array,w:number,h:number,wall:Float32Array):Float32Array{
 const n=w*h,out=new Float32Array(n),q=new Int32Array(n);
 const base=paintHueThreshold(L,A,B,wall),seed=new Uint8Array(n),seen=new Uint8Array(n);
 for(let i=0;i<n;i++)if(wall[i]>.20&&A[i]>12&&B[i]>14&&A[i]/B[i]>base+.055&&L[i]<78)seed[i]=1;
 for(let j=0;j<n;j++){
  if(!seed[j]||seen[j])continue;
  let head=0,tail=1;q[0]=j;seen[j]=1;let edge=0,strong=0;
  while(head<tail){
   const i=q[head++],x=i%w,y=i/w|0;
   for(const [k,v] of [[i-1,x>0],[i+1,x<w-1],[i-w,y>0],[i+w,y<h-1]] as [number,boolean][]){
    if(!v)continue;
    if(seed[k]){if(!seen[k]){seen[k]=1;q[tail++]=k;}}
    else{edge++;if(Math.hypot(L[i]-L[k],A[i]-A[k],B[i]-B[k])>6)strong++;}
   }
  }
  if(tail<Math.max(24,n*.00010)||strong/Math.max(1,edge)<.12)continue;
  for(let k=0;k<tail;k++)out[q[k]]=1;
 }
 // Extend only through regions of the same material, using actual color edges.
 for(let iter=0;iter<5;iter++){
  const prev=out.slice();
  for(let y=1;y<h-1;y++)for(let x=1;x<w-1;x++){
   const i=y*w+x;if(prev[i]||wall[i]<.15)continue;
   let close=0,good=0;
   for(const j of [i-1,i+1,i-w,i+w])if(prev[j]){close++;if(Math.hypot(L[i]-L[j],A[i]-A[j],B[i]-B[j])<15)good++;}
   if(close>=2&&good>=1&&A[i]>8&&B[i]>9&&A[i]/B[i]>base-.13)out[i]=1;
   else if(good&&A[i]>10&&B[i]>12&&A[i]/B[i]>base-.025)out[i]=1;
  }
 }
 // Segment voting recovers wood grain and highlights inside a selected region.
 for(const k of [300,750]){
  const labels=graphRegions(L,A,B,w,h,k);
  const sizes=new Int32Array(n),hits=new Int32Array(n),avgA=new Float32Array(n),avgB=new Float32Array(n);
  for(let i=0;i<n;i++){const id=labels[i];sizes[id]++;if(out[i])hits[id]++;avgA[id]+=A[i];avgB[id]+=B[i];}
  for(let i=0;i<n;i++){const id=labels[i];if(hits[id]>8&&hits[id]/sizes[id]>.36&&avgA[id]/sizes[id]>8&&avgA[id]/Math.max(1,avgB[id])>base-.13)out[i]=1;}
 }
 // Close gaps between two already protected pixels on the same thin structure.
 // No outward dilation: a genuine wall pixel outside the object stays a wall.
 const closed=out.slice(),gap=Math.max(2,Math.round(Math.max(w,h)*.015));
 for(const vertical of [true,false]){
  const along=vertical?h:w,across=vertical?w:h,at=(a:number,c:number)=>vertical?a*w+c:c*w+a;
  for(let c=0;c<across;c++){
   let last=-1;
   for(let a=0;a<along;a++)if(out[at(a,c)]){
    if(last>=0&&a-last<=gap+1)for(let z=last+1;z<a;z++){
     const i=at(z,c);if(B[i]>7&&L[i]<85&&wall[i]>.12)closed[i]=1;
    }
    last=a;
   }
  }
 }
 return closed;
}
