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
export function detectMaterialTrim(L:Float32Array,A:Float32Array,B:Float32Array,w:number,h:number,wall?:Float32Array):Float32Array{
 const n=w*h,out=new Float32Array(n),maxSide=Math.max(w,h);
 for(const k of [125,300,700]){
  const labels=graphRegions(L,A,B,w,h,k);
  type R={n:number,x:number,y:number,xx:number,yy:number,xy:number,l:number,a:number,b:number,wall:number,edge:number,strong:number,bright:number,x0:number,x1:number,y0:number,y1:number};
  const rs=new Map<number,R>();
  for(let i=0;i<n;i++){
   const x=i%w,y=i/w|0,id=labels[i];let r=rs.get(id);
   if(!r){r={n:0,x:0,y:0,xx:0,yy:0,xy:0,l:0,a:0,b:0,wall:0,edge:0,strong:0,bright:0,x0:w,x1:0,y0:h,y1:0};rs.set(id,r);}
   r.n++;r.x+=x;r.y+=y;r.xx+=x*x;r.yy+=y*y;r.xy+=x*y;r.l+=L[i];r.a+=A[i];r.b+=B[i];r.wall+=wall?wall[i]:1;
   r.x0=Math.min(r.x0,x);r.x1=Math.max(r.x1,x);r.y0=Math.min(r.y0,y);r.y1=Math.max(r.y1,y);
   for(const [j,valid] of [[i-1,x>0],[i+1,x<w-1],[i-w,y>0],[i+w,y<h-1]] as [number,boolean][]){
    if(!valid||labels[j]===id)continue;
    r.edge++;const d=Math.hypot(L[i]-L[j],A[i]-A[j],B[i]-B[j]);if(d>7)r.strong++;if(L[j]>L[i]+9)r.bright++;
   }
  }
  const protect=new Set<number>();
  for(const [id,r] of rs){
   if(r.n<Math.max(30,maxSide*.08)||r.n>n*.10||r.wall/r.n<.20||!r.edge)continue;
   const l=r.l/r.n,a=r.a/r.n,b=r.b/r.n;
   if(l>66||l<12||a<3||b<16||b/Math.max(22,l)<.48)continue;
   const xx=r.xx/r.n-(r.x/r.n)**2,yy=r.yy/r.n-(r.y/r.n)**2,xy=r.xy/r.n-r.x*r.y/r.n**2;
   const d=Math.hypot(xx-yy,2*xy),long=Math.sqrt(6*(xx+yy+d)),short=Math.sqrt(Math.max(1,6*(xx+yy-d)));
   // Compact blobs (including circular spotlight shadows) cannot qualify.
   if(long<maxSide*.075||long/short<2.6||short>maxSide*.075)continue;
   if(r.strong/r.edge<.20||r.bright/r.edge<.13)continue;
   protect.add(id);
  }
  for(let i=0;i<n;i++)if(protect.has(labels[i]))out[i]=1;
 }
 // Fill only tiny holes in the selected regions. Never dilate into wall.
 const closed=out.slice();for(let y=1;y<h-1;y++)for(let x=1;x<w-1;x++){const i=y*w+x;if(!out[i]&&((out[i-1]&&out[i+1])||(out[i-w]&&out[i+w])))closed[i]=1;}
 return closed;
}
