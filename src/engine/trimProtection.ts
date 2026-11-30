// Detect long, narrow, dark architectural details by paired actual edges.
// A broad illumination gradient cannot create a pair of strong parallel edges.
export function detectTrim(L: Float32Array,B:Float32Array,w:number,h:number):Float32Array {
  const mask=new Float32Array(w*h);
  for(const vertical of [true,false]){
    const along=vertical?h:w,across=vertical?w:h;
    const at=(a:number,c:number)=>vertical?a*w+c:c*w+a;
    const edges:{a:number,c:number,sign:number}[]=[];
    for(let a=0;a<along;a++){
      const grad=new Float32Array(across);
      for(let c=3;c<across-3;c++){
        let d=0;for(let k=1;k<=3;k++)d+=(L[at(a,c+k)]-L[at(a,c-k)])-.55*(B[at(a,c+k)]-B[at(a,c-k)]);
        grad[c]=d/3;
      }
      for(let c=4;c<across-4;c++){
        const g=grad[c],abs=Math.abs(g);
        if(abs<11||abs<Math.abs(grad[c-1])||abs<=Math.abs(grad[c+1]))continue;
        if(B[at(a,c+(g<0?2:-2))]<12)continue;
        edges.push({a,c,sign:g<0?0:1});
      }
    }
    const pad=Math.ceil(along*.25)+4,bins=across+2*pad;
    let best:{s:number,lo:number,hi:number,start:number,end:number,score:number}[]=[];
    for(let si=-20;si<=20;si++){
      const s=si*.0125;
      const counts=[new Uint16Array(bins),new Uint16Array(bins)];
      const first=[new Int32Array(bins),new Int32Array(bins)],last=[new Int32Array(bins),new Int32Array(bins)];
      first[0].fill(along);first[1].fill(along);last[0].fill(-1);last[1].fill(-1);
      for(const e of edges){
        const r=Math.round(e.c-s*e.a)+pad;
        for(let k=-1;k<=1;k++){const j=r+k;if(j<0||j>=bins)continue;counts[e.sign][j]++;first[e.sign][j]=Math.min(first[e.sign][j],e.a);last[e.sign][j]=Math.max(last[e.sign][j],e.a);}
      }
      const peaks=[[],[]] as number[][];
      for(let sign=0;sign<2;sign++)for(let r=1;r<bins-1;r++){
        const c=counts[sign][r],span=last[sign][r]-first[sign][r]+1;
        if(c>=Math.max(12,along*.075)&&span>=along*.12&&c/span>.45&&c>=counts[sign][r-1]&&c>counts[sign][r+1])peaks[sign].push(r);
      }
      for(const lo of peaks[0])for(const hi of peaks[1]){
        const width=hi-lo;
        if(width<3||width>across*.10)continue;
        const start=Math.max(first[0][lo],first[1][hi]),end=Math.min(last[0][lo],last[1][hi]);
        if(end-start<along*.10)continue;
        let good=0,total=0,contrast=0;
        for(let a=start;a<=end;a+=3){
          const x1=Math.round(lo-pad+s*a),x2=Math.round(hi-pad+s*a),mid=Math.round((x1+x2)/2);
          if(x1<4||x2>=across-4)continue;
          const inside=(L[at(a,mid)]+L[at(a,Math.round((x1+mid)/2))]+L[at(a,Math.round((x2+mid)/2))])/3;
          const left=L[at(a,x1-4)],right=L[at(a,x2+4)];
          const scoreAt=(c:number)=>L[at(a,c)]-.55*B[at(a,c)];
          const g1=scoreAt(x1-3)-scoreAt(x1+3),g2=scoreAt(x2+3)-scoreAt(x2-3);
          total++;const d=Math.min(left,right)-inside;
          if(g1>7&&g2>7&&Math.max(left,right)-inside>12&&B[at(a,mid)]>15){good++;contrast+=d;}
        }
        if(total>0&&good/total>.43)best.push({s,lo:lo-pad,hi:hi-pad,start,end,score:good/total*(end-start)*Math.min(counts[0][lo],counts[1][hi])});
      }
    }
    best.sort((a,b)=>b.score-a.score);
    const chosen:typeof best=[];
    for(const line of best){
      if(chosen.some(q=>Math.abs((line.lo+line.hi)/2-(q.lo+q.hi)/2+(line.s-q.s)*along*.5)<Math.max(3,(line.hi-line.lo+q.hi-q.lo)*.35)))continue;
      chosen.push(line);if(chosen.length>=8)break;
    }
    for(const {s,lo,hi,start,end} of chosen)for(let a=Math.max(0,start-10);a<=Math.min(along-1,end+10);a++){
      let x1=Math.round(lo+s*a),x2=Math.round(hi+s*a);
      if(x1<4||x2>=across-4)continue;
      // Snap each predicted edge to the nearest local signed gradient.
      function snap(c:number,sign:number){let p=c,best=-Infinity;for(let d=-3;d<=3;d++){const q=c+d;if(q<2||q>=across-2)continue;const v=sign*((L[at(a,q+2)]-L[at(a,q-2)])-.55*(B[at(a,q+2)]-B[at(a,q-2)]))-Math.abs(d)*1.5;if(v>best){best=v;p=q;}}return best>5?p:c;}
      x1=snap(x1,-1);x2=snap(x2,1);if(x2<=x1)continue;
      const mid=Math.round((x1+x2)/2),inside=L[at(a,mid)],left=L[at(a,x1-3)],right=L[at(a,x2+3)];
      if(B[at(a,mid)]<12||Math.max(left,right)-inside<8||Math.min(left,right)-inside< -12)continue;
      for(let c=x1;c<=x2;c++)mask[at(a,c)]=1;
    }
  }
  return mask;
}
