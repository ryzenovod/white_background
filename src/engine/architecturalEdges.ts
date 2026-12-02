// Align a soft scene boundary to long, actual architectural edges.
// The Hough votes are restricted to the existing uncertain wall boundary.
// No fixed image coordinates, no whole-image dilation, no person expansion.
export function alignArchitecturalEdges(mask:Float32Array,L:Float32Array,A:Float32Array,B:Float32Array,people:Float32Array,w:number,h:number):Float32Array{
 const output=mask.slice();
 const radius=Math.max(8,Math.round(Math.max(w,h)*.032));
 const delta=(i:number,j:number)=>Math.hypot(L[i]-L[j],A[i]-A[j],B[i]-B[j]);
 for(const vertical of [true,false]){
  const along=vertical?h:w,across=vertical?w:h;
  const at=(a:number,c:number)=>vertical?a*w+c:c*w+a;
  const limit=Math.max(5,Math.round(radius*.55));
  type Point={a:number;c:number;sign:number;strength:number};
  const points:Point[]=[];
  for(let a=0;a<along;a++){
   const changes:number[]=[];
   for(let c=1;c<across;c++){
    const i=at(a,c),j=at(a,c-1);
    if((mask[i]>.5)!==(mask[j]>.5))changes.push(c);
   }
   if(!changes.length)continue;
   for(let c=2;c<across-2;c++){
    if(people[at(a,c)]>.08||!changes.some(q=>Math.abs(q-c)<=radius))continue;
    const left=at(a,Math.max(0,c-limit)),right=at(a,Math.min(across-1,c+limit));
    const diff=mask[right]-mask[left];
    if(Math.abs(diff)<.45)continue;
    const strength=delta(at(a,c-1),at(a,c));
    if(strength<2.5||strength<delta(at(a,c-2),at(a,c-1))||strength<delta(at(a,c),at(a,c+1)))continue;
    points.push({a,c,sign:diff>0?1:0,strength});
   }
  }
  const pad=Math.ceil(along*.7)+4,bins=across+pad*2;
  type Line={s:number;r:number;sign:number;start:number;end:number;score:number};
  const candidates:Line[]=[];
  for(let si=-32;si<=32;si++){
   const s=si*.02;
   const count=[new Float32Array(bins),new Float32Array(bins)];
   const first=[new Int32Array(bins).fill(along),new Int32Array(bins).fill(along)],last=[new Int32Array(bins).fill(-1),new Int32Array(bins).fill(-1)];
   for(const p of points){
    const r=Math.round(p.c-p.a*s)+pad;
    for(let d=-1;d<=1;d++){const j=r+d;if(j<1||j>=bins-1)continue;count[p.sign][j]+=Math.min(2.5,p.strength/5);first[p.sign][j]=Math.min(first[p.sign][j],p.a);last[p.sign][j]=Math.max(last[p.sign][j],p.a);}
   }
   for(let sign=0;sign<2;sign++)for(let r=1;r<bins-1;r++){
    const v=count[sign][r],span=last[sign][r]-first[sign][r]+1;
    if(span<along*.12||v<Math.max(20,along*.055)||v/span<.30||v<count[sign][r-1]||v<=count[sign][r+1])continue;
    candidates.push({s,r:r-pad,sign,start:first[sign][r],end:last[sign][r],score:v*Math.sqrt(span)});
   }
  }
  candidates.sort((a,b)=>b.score-a.score);
  const used:Line[]=[];
  for(const line of candidates){
   if(used.length>=12)break;
   const mid=(line.start+line.end)/2;
   if(used.some(q=>q.sign===line.sign&&Math.abs(q.s*mid+q.r-line.s*mid-line.r)<4&&Math.abs(q.s-line.s)<.07))continue;
   const support=new Uint8Array(along);
   for(const p of points)if(p.sign===line.sign&&Math.abs(p.c-line.r-line.s*p.a)<2) support[p.a]=1;
   const cumulative=new Int32Array(along+1);
   for(let a=0;a<along;a++)cumulative[a+1]=cumulative[a]+support[a];
   const span=line.end-line.start+1;
   if(cumulative[line.end+1]-cumulative[line.start]<span*.25)continue;
   used.push(line);
   for(let a=line.start;a<=line.end;a++){
    const q=Math.round(line.r+line.s*a);
    if(q<2||q>=across-2)continue;
    const votes=cumulative[Math.min(along,a+13)]-cumulative[Math.max(0,a-12)];
    if(votes<5)continue;
    // Use a robust local offset shared by neighboring scanlines. Independent
    // peak selection creates teeth along straight edges and can jump to
    // texture or lamp highlights. The median rejects isolated peaks.
    const offsets:number[]=[];
    for(let aa=Math.max(line.start,a-8);aa<=Math.min(line.end,a+8);aa++){
     const qq=Math.round(line.r+line.s*aa);
     if(qq<4||qq>=across-4||people[at(aa,qq)]>.08)continue;
     let offset=0,peak=0;
     for(let k=-2;k<=2;k++){
      const d=delta(at(aa,qq+k-1),at(aa,qq+k))-.6*Math.abs(k);
      if(d>peak){peak=d;offset=k;}
     }
     if(peak>=2)offsets.push(offset);
    }
    if(offsets.length<5)continue;
    offsets.sort((x,y)=>x-y);
    const edge=q+offsets[Math.floor(offsets.length/2)];
    // A fitted line is supported collectively; a weak gradient on one
    // scanline is not evidence that the architectural edge disappears.
    // Avoid alternating corrected/uncorrected columns in smooth lighting.
    const best=delta(at(a,edge-1),at(a,edge));
    const low=at(a,Math.max(0,edge-radius)),high=at(a,Math.min(across-1,edge+radius));
    if((line.sign?mask[high]-mask[low]:mask[low]-mask[high])<.55)continue;
    // Limit edits to the transition corridor, not objects entirely on one side.
    for(let c=Math.max(0,edge-radius);c<=Math.min(across-1,edge+radius);c++){
     const i=at(a,c);if(people[i]>.08)continue;
     const value=line.sign?(c>=edge?1:0):(c>=edge?0:1);
     if(Math.abs(mask[i]-value)<.02)continue;
     // A second strong boundary between the candidate and the edge belongs
     // to an occluding object, so don't cross it.
     let barrier=false;
     for(let k=Math.min(c,edge)+2;k<Math.max(c,edge)-1;k++)if(delta(at(a,k-1),at(a,k+1))>Math.max(12,best*1.1)){barrier=true;break;}
     if(!barrier){
      // Taper the correction at the ends of the supported line and at
      // the outer corridor, rather than leave a rectangular cutout.
      const endWeight=Math.min(1,(a-line.start+1)/8,(line.end-a+1)/8);
      const supportWeight=Math.min(1,votes/10);
      const corridorWeight=Math.min(1,(radius-Math.abs(c-edge)+1)/4);
      const weight=endWeight*supportWeight*corridorWeight;
      output[i]=output[i]*(1-weight)+value*weight;
     }
    }
   }
  }
 }
 return output;
}
