import {chromium} from 'playwright';
import assert from 'node:assert/strict';
const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
try{
 const page=await browser.newPage();
 page.on('console',m=>console.log('browser',m.type(),m.text()));
 page.on('pageerror',e=>console.log('pageerror',e.message));
 await page.goto('http://localhost:4173/');
 const results=await page.evaluate(async()=>{
  const {buildWallMask}=await import('/src/engine/wallSegmentation.ts');
  const {buildPersonMask}=await import('/src/engine/personSegmentation.ts');
  const {processImageBuffer,DEFAULT_SETTINGS,srgbToLab}=await import('/src/engine/colorCorrection.ts');
  const specs=[
   ['demo_office_portrait_1796029501422.jpg',[[.88,.40],[.88,.80],[.32,.10]],[[.50,.25],[.49,.68],[.10,.87],[.31,.65]]],
   ['demo_lobby_logo_1796029502622.jpg',[[.95,.09],[.89,.37],[.48,.35]],[[.85,.85],[.39,.79],[.23,.93],[.59,.24],[.675,.283]]],
   ['demo_team_meeting_1796029503121.jpg',[[.75,.14],[.49,.45],[.95,.59]],[[.79,.69],[.76,.84],[.10,.87],[.29,.51],[.428,.20],[.94,.865]]]
  ];
  const results=[];
  const {detectMaterialTrim}=await import('/src/engine/materialTrim.ts');

  for(const [name,walls,objects] of specs){
    const img=new Image();img.src='/src/assets/images/'+name;await img.decode();
    const canvas=document.createElement('canvas');canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;
    const ctx=canvas.getContext('2d');ctx.drawImage(img,0,0);
    const original=ctx.getImageData(0,0,canvas.width,canvas.height);
    const personMask=await buildPersonMask(canvas,canvas.width,canvas.height),wallMask=await buildWallMask(canvas,personMask);
    const out=processImageBuffer(original.data,canvas.width,canvas.height,{settings:DEFAULT_SETTINGS,wallMask});
    function roi([nx,ny]){
      let diff=0,yellow=0,origB=0,count=0,wall=0,person=0,origL=0,outL=0;
      for(let dy=-5;dy<=5;dy++)for(let dx=-5;dx<=5;dx++){
        const x=Math.round(nx*(canvas.width-1))+dx,y=Math.round(ny*(canvas.height-1))+dy,i=(y*canvas.width+x)*4;
        const a=srgbToLab(original.data[i],original.data[i+1],original.data[i+2]);
        const b=srgbToLab(out.output[i],out.output[i+1],out.output[i+2]);
        origB+=a.b;yellow+=Math.abs(b.b);origL+=a.L;outL+=b.L;
        diff+=Math.max(...[0,1,2].map(c=>Math.abs(out.output[i+c]-original.data[i+c])));
        wall+=wallMask.data[Math.round(y/(canvas.height-1)*(wallMask.height-1))*wallMask.width+Math.round(x/(canvas.width-1)*(wallMask.width-1))];
        person+=personMask.data[Math.round(y/(canvas.height-1)*(personMask.height-1))*personMask.width+Math.round(x/(canvas.width-1)*(personMask.width-1))];count++;
      }
      return {nx,ny,diff:diff/count,origB:origB/count,yellow:yellow/count,wall:wall/count,person:person/count,origL:origL/count,outL:outL/count};
    }
    const preview=document.createElement('canvas');
    preview.width=480;preview.height=Math.round(480*canvas.height/canvas.width);
    const pc=preview.getContext('2d');pc.drawImage(canvas,0,0,preview.width,preview.height);
    const before=preview.toDataURL('image/jpeg',0.65);
    ctx.putImageData(new ImageData(out.output,canvas.width,canvas.height),0,0);
    pc.drawImage(canvas,0,0,preview.width,preview.height);
    const after=preview.toDataURL('image/jpeg',0.65);
    // Preserve native-resolution paired views for visual QA, rather than
    // trying to judge fine edges from the 480-pixel JPEG thumbnail.
    const crops=name.includes('office')?[
      ['ceiling-and-cabinet',[0,0,.39,.62]],['face',[.43,.10,.65,.42]]
    ]:name.includes('lobby')?[
      ['ceiling-and-lamps',[.32,0,1,.20]],['furniture-and-logo',[.31,.10,1,.90]]
    ]:[
      ['ceiling-and-trim',[0,0,.45,.34]],['profile-and-mouth',[.60,.28,.81,.62]],['baseboard-and-frame',[.38,.16,1,.97]]
    ];
    const cropsQA=crops.map(([label,rect])=>{
      const [x0,y0,x1,y1]=rect;
      const x=Math.floor(x0*canvas.width),y=Math.floor(y0*canvas.height);
      const cw=Math.min(canvas.width-x,Math.ceil((x1-x0)*canvas.width)),ch=Math.min(canvas.height-y,Math.ceil((y1-y0)*canvas.height));
      const crop=document.createElement('canvas');crop.width=cw;crop.height=ch;
      const cc=crop.getContext('2d');
      cc.putImageData(original,-x,-y);
      const before=crop.toDataURL('image/jpeg',.9);
      cc.drawImage(canvas,x,y,cw,ch,0,0,cw,ch);
      return {label,before,after:crop.toDataURL('image/jpeg',.9)};
    });
    const broad=walls.map(([x,y])=>{let bad=0,total=0;for(let dy=-18;dy<=18;dy++)for(let dx=-18;dx<=18;dx++){const i=(Math.round(y*(canvas.height-1))+dy)*canvas.width*4+(Math.round(x*(canvas.width-1))+dx)*4;const l=srgbToLab(out.output[i],out.output[i+1],out.output[i+2]);if(Math.abs(l.b)>7||Math.abs(l.a)>7||l.L<75)bad++;total++;}return {x,y,bad:bad/total};});
    const rw=512,rh=Math.round(rw*canvas.height/canvas.width),L=new Float32Array(rw*rh),A=new Float32Array(rw*rh),B=new Float32Array(rw*rh),W=new Float32Array(rw*rh);
    for(let y=0;y<rh;y++)for(let x=0;x<rw;x++){const i=(Math.round(y*(canvas.height-1)/(rh-1))*canvas.width+Math.round(x*(canvas.width-1)/(rw-1)))*4,j=y*rw+x,l=srgbToLab(original.data[i],original.data[i+1],original.data[i+2]);L[j]=l.L;A[j]=l.a;B[j]=l.b;W[j]=wallMask.data[Math.round(y/(rh-1)*(wallMask.height-1))*wallMask.width+Math.round(x/(rw-1)*(wallMask.width-1))];}
    const tr=detectMaterialTrim(L,A,B,rw,rh,W);
    const detail=objects.map(([x,y])=>{const i=Math.round(y*(rh-1))*rw+Math.round(x*(rw-1));return {x,y,L:L[i],A:A[i],B:B[i],trim:tr[i]};});
    // Sample wall immediately beside architectural trim, not only its center.
    const edgePoints=name.includes('team')?[[.96,.826],[.975,.818],[.90,.84]]:name.includes('lobby')?[[.38,.035],[.42,.035],[.37,.12]]:[];
    const edgeCheck=edgePoints.map(roi);
    const strips=name.includes('office')?[
      {label:'wall beneath ceiling',box:[45,45,115,72],wall:true},
      {label:'ceiling above wall',box:[45,31,105,35],wall:false},
      {label:'wall-column top',box:[140,7,161,35],wall:true}
    ]:name.includes('lobby')?[
      {label:'wall along left junction',box:[175,26,182,125],wall:true},
      {label:'wall below ceiling',box:[240,14,300,22],wall:true},
      {label:'ceiling outside main wall',box:[115,10,150,25],wall:false}
    ]:[
      {label:'wall above baseboard',box:[419,288,469,296],wall:true},
      {label:'right vertical trim',box:[200,15,211,75],wall:false}
    ];
    const stripCheck=strips.map(({label,box,wall})=>{
      let total=0,bad=0,max=0;const [x0,y0,x1,y1]=box;
      for(let y=Math.round(y0/357*(canvas.height-1));y<=Math.round(y1/357*(canvas.height-1));y++)for(let x=Math.round(x0/479*(canvas.width-1));x<=Math.round(x1/479*(canvas.width-1));x++){
       const i=(y*canvas.width+x)*4;
       const d=Math.max(...[0,1,2].map(c=>Math.abs(original.data[i+c]-out.output[i+c])));
       const lab=srgbToLab(out.output[i],out.output[i+1],out.output[i+2]);
       if(wall?Math.abs(lab.b)>7||lab.L<72:d>3)bad++;
       max=Math.max(max,d);total++;
      }
      return {label,wall,bad:bad/total,max};
    });
    const facePoints=name.includes('team')?[[311,161],[312,160],[313,161],[310,162],[319,153],[323,171],[310,148]]:name.includes('office')?[[239,101],[244,99],[251,98]]:[];
    const faceCheck=facePoints.map(([px,py])=>{
      const cx=Math.round(px/479*(canvas.width-1)),cy=Math.round(py/357*(canvas.height-1));
      let max=0,sum=0,n=0,person=0,face=0,wall=0;
      for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){
        const x=cx+dx,y=cy+dy,i=(y*canvas.width+x)*4;
        const d=Math.max(...[0,1,2].map(k=>Math.abs(original.data[i+k]-out.output[i+k])));
        max=Math.max(max,d);sum+=d;n++;
        const p=Math.round(y/(canvas.height-1)*(personMask.height-1))*personMask.width+Math.round(x/(canvas.width-1)*(personMask.width-1));
        person+=personMask.data[p];face+=personMask.faceData?.[p]??0;
        wall+=wallMask.data[Math.round(y/(canvas.height-1)*(wallMask.height-1))*wallMask.width+Math.round(x/(canvas.width-1)*(wallMask.width-1))];
      }
      return {px,py,max,mean:sum/n,person:person/n,face:face/n,wall:wall/n};
    });
    results.push({name,walls:walls.map(roi),objects:objects.map(roi),broad,detail,faceCheck,edgeCheck,stripCheck,coverage:out.wallCoveragePercent,before,after,cropsQA});
  }
  return results;
 });
 for(const r of results){console.log('QA_BEFORE '+r.name+' '+r.before);console.log('QA_AFTER '+r.name+' '+r.after);delete r.before;delete r.after;for(const crop of r.cropsQA){console.log('QA_CROP_BEFORE '+r.name+' '+crop.label+' '+crop.before);console.log('QA_CROP_AFTER '+r.name+' '+crop.label+' '+crop.after);}delete r.cropsQA;}
 console.log('SCENE_QA '+JSON.stringify(results));
 for(const r of results){
   for(const p of r.stripCheck)assert.ok(p.bad<.03,r.name+' boundary region defect '+JSON.stringify(p));
   for(const p of r.edgeCheck)assert.ok(p.yellow<7,r.name+' wall edge still yellow '+JSON.stringify(p));
   for(const f of r.faceCheck)assert.ok(f.max<=1,r.name+' facial detail changed '+JSON.stringify(f));
   for(const o of r.objects)assert.ok(o.diff<5, r.name+' protected object changed '+JSON.stringify(o));
   for(const p of r.broad)assert.ok(p.bad<.03,r.name+' wall patch defect '+JSON.stringify(p));
   for(const w of r.walls){assert.ok(w.yellow<7,r.name+' wall still yellow '+JSON.stringify(w));assert.ok(w.outL>75,r.name+' wall too dark '+JSON.stringify(w));}
 }
}finally{await browser.close();}
