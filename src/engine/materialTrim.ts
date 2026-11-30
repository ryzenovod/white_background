// Region-level protection for narrow warm architectural material. The decision
// uses the actual connected shape and sharpness of the material boundary, never
// a single dark pixel or a fixed rectangular protection band.
export function detectMaterialTrim(L:Float32Array,A:Float32Array,B:Float32Array,w:number,h:number):Float32Array {
 const n=w*h, out=new Float32Array(n), q=new Int32Array(n);
 const maxSide=Math.max(w,h);
 // Multiple material chromaticity levels account for wood under different illumination.
 for(const ratio of [.52,.66,.80,.94]){
  const eligible=new Uint8Array(n),seen=new Uint8Array(n);
  for(let i=0;i<n;i++)if(L[i]<71&&L[i]>9&&B[i]>14&&A[i]>3&&B[i]/Math.max(22,L[i])>ratio)eligible[i]=1;
  for(let seed=0;seed<n;seed++){
   if(!eligible[seed]||seen[seed])continue;
   let head=0,tail=1; q[0]=seed;seen[seed]=1;
   let sx=0,sy=0,sxx=0,syy=0,sxy=0,edgeN=0,strongN=0;
   let x0=w,x1=0,y0=h,y1=0;
   while(head<tail){
    const i=q[head++],x=i%w,y=(i/w)|0;
    sx+=x;sy+=y;sxx+=x*x;syy+=y*y;sxy+=x*y;
    x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);
    for(const [j,valid] of [[i-1,x>0],[i+1,x<w-1],[i-w,y>0],[i+w,y<h-1]] as [number,boolean][]){
     if(!valid)continue;
     if(eligible[j]){if(!seen[j]){seen[j]=1;q[tail++]=j;}}
     else{
      edgeN++;
      const dl=Math.abs(L[i]-L[j]),da=Math.abs(A[i]-A[j]),db=Math.abs(B[i]-B[j]);
      if(dl+da+db>13)strongN++;
     }
    }
   }
   if(tail<maxSide*.12||tail>n*.14||edgeN===0)continue;
   const mx=sx/tail,my=sy/tail,xx=sxx/tail-mx*mx,yy=syy/tail-my*my,xy=sxy/tail-mx*my;
   const d=Math.hypot(xx-yy,2*xy),large=(xx+yy+d)/2,small=Math.max(.25,(xx+yy-d)/2);
   const length=Math.sqrt(12*large),thick=Math.sqrt(12*small),aspect=length/thick;
   const narrow=aspect>3.1&&length>maxSide*.085&&thick<maxSide*.10;
   // A straight dark wood border has a significant sharp edge fraction; smooth
   // wall shadows have almost no abrupt color difference at their threshold.
   if(!narrow||strongN/edgeN<.16)continue;
   for(let k=0;k<tail;k++)out[q[k]]=1;
  }
 }
 // Repair only tiny interior gaps in a selected material region, no dilation.
 const closed=out.slice();
 for(let y=1;y<h-1;y++)for(let x=1;x<w-1;x++){
  const i=y*w+x;if(out[i])continue;
  if((out[i-1]&&out[i+1])||(out[i-w]&&out[i+w]))closed[i]=1;
 }
 return closed;
}
