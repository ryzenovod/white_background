import { chromium, firefox, webkit } from 'playwright';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import JSZip from 'jszip';
const names=['demo_office_portrait_1796029501422.jpg','demo_lobby_logo_1796029502622.jpg','demo_team_meeting_1796029503121.jpg'];
const wallPoints=[[[.88,.4],[.88,.8],[.32,.1]],[[.95,.09],[.89,.37],[.48,.35]],[[.75,.14],[.49,.45],[.95,.59]]];
const facePoints=[[[239/479,101/357],[244/479,99/357],[251/479,98/357]],[],[[311/479,161/357],[312/479,160/357],[313/479,161/357],[310/479,162/357],[319/479,153/357],[323/479,171/357],[310/479,148/357]]];
const objectPoints=[[[.5,.25],[.49,.68],[.10,.87],[.31,.65]],[[.85,.85],[.39,.79],[.23,.93],[.59,.24],[.675,.283]],[[.79,.69],[.76,.84],[.10,.87],[.29,.51],[.428,.2],[.94,.865]]];
async function run(browserType, count) {
 const browser=await browserType.launch({headless:true});
 try {
  const page=await browser.newPage({acceptDownloads:true,viewport:{width:1440,height:1000}});
  const errors=[];page.on('pageerror',e=>{errors.push(e.message);console.log('BROWSER_ERROR',browserType.name(),e.message);});
  page.on('console',m=>{if(m.type()==='error'||m.type()==='warning'||m.text().startsWith('SEGMENTATION_TIMING'))console.log('BROWSER_CONSOLE',browserType.name(),m.type(),m.text());});
  page.on('requestfailed',r=>console.log('REQUEST_FAILED',browserType.name(),r.url(),r.failure()?.errorText));
  page.on('response',r=>{if(r.status()>=400)console.log('HTTP_ERROR',browserType.name(),r.status(),r.url());});
  await page.goto('http://127.0.0.1:4174/white_background/');
  await page.locator('input[type=file]').first().setInputFiles(names.slice(0,count).map(n=>'src/assets/images/'+n));
  await page.getByTestId('original-while-loading').locator('img').waitFor({state:'visible',timeout:10000});
  await page.waitForFunction(()=>/Стена\s*\d+\s*%/.test(document.body.innerText)||document.querySelector('[role=alert]')!==null,null,{timeout:180000}).catch(async err=>{console.log('PREVIEW_TIMEOUT_BODY',browserType.name(),(await page.locator('body').innerText()).slice(0,3000));throw err;});
  if(await page.locator('[role=alert]').count())throw Error('Preview error: '+await page.locator('[role=alert]').first().innerText());
  assert.equal(await page.locator('[role=alert]').count(),0,'Preview error');
  await page.getByText('PNG',{exact:true}).first().click();
  const downloads=[];
  page.on('download',d=>downloads.push(d));
  const started=Date.now();
  await page.getByText(/Обработать серию/).first().click();
  const ready=page.getByTestId('ready-zip');
  try {
    await ready.waitFor({state:'visible',timeout:600000});
  } catch(err) {
    console.log('EXPORT_TIMEOUT_BODY',browserType.name(),(await page.locator('body').innerText()).slice(0,5000));
    throw err;
  }
  console.log('EXPORT_READY',browserType.name(),Date.now()-started,await ready.getAttribute('download'));
  // Exercise the actual fallback link if the browser denies an asynchronous automatic download.
  let dl=downloads[0];
  if(!dl){
    const event=page.waitForEvent('download',{timeout:30000});
    await ready.click();
    dl=await event;
  }
  const path=await dl.path();assert.ok(path);
  const zip=await JSZip.loadAsync(await fs.readFile(path));
  const files=Object.values(zip.files).filter(x=>!x.dir);
  assert.equal(files.length,count,'Wrong number of exported photos');
  for(let i=0;i<count;i++){
    const file=files.find(x=>x.name===names[i].replace(/\.jpg$/,'.png'));
    assert.ok(file,'Missing PNG: '+names[i]);
    const data=(await file.async('nodebuffer')).toString('base64');
    const result=await page.evaluate(async({name,data,walls,objects,faces})=>{
      const original=new Image();original.src='./src/assets/images/'+name;await original.decode();
      const corrected=new Image();corrected.src='data:image/png;base64,'+data;await corrected.decode();
      const w=original.naturalWidth,h=original.naturalHeight;
      if(corrected.naturalWidth!==w||corrected.naturalHeight!==h)throw Error('Export resolution changed');
      const canvas=document.createElement('canvas');canvas.width=w;canvas.height=h;
      const ctx=canvas.getContext('2d');ctx.drawImage(original,0,0);const a=ctx.getImageData(0,0,w,h).data;
      ctx.drawImage(corrected,0,0);const b=ctx.getImageData(0,0,w,h).data;
      function measure([nx,ny],wall,radius=5){
        let max=0,sum=0,n=0;
        for(let dy=-radius;dy<=radius;dy++)for(let dx=-radius;dx<=radius;dx++){
         const p=((Math.round(ny*(h-1))+dy)*w+Math.round(nx*(w-1))+dx)*4;
         const diff=wall?Math.max(b[p],b[p+1],b[p+2])-Math.min(b[p],b[p+1],b[p+2]):Math.max(...[0,1,2].map(c=>Math.abs(a[p+c]-b[p+c])));
         max=Math.max(max,diff);sum+=diff;n++;
        }
        return {nx,ny,max,mean:sum/n};
      }
      return {w,h,walls:walls.map(x=>measure(x,true)),objects:objects.map(x=>measure(x,false)),faces:faces.map(x=>measure(x,false,1))};
    },{name:names[i],data,walls:wallPoints[i],objects:objectPoints[i],faces:facePoints[i]});
    console.log('PRODUCTION_EXPORT',browserType.name(),names[i],JSON.stringify(result));
    for(const p of result.walls)assert.ok(p.mean<12,'Export wall not neutral: '+JSON.stringify(p));
    for(const p of result.faces)assert.ok(p.max<=1,'Export modified facial detail: '+JSON.stringify(p));
    for(const p of result.objects)assert.ok(p.mean<5,'Export modified protected pixels: '+JSON.stringify(p));
  }
  assert.deepEqual(errors,[],'Browser JS errors');
  console.log('PRODUCTION_PASS',browserType.name(),count);
 } catch(err) { console.log('PRODUCTION_FAILURE',browserType.name(),String(err)); throw err; } finally {await browser.close();}
}
const target=process.argv[2];
const failures=[];
for(const engine of [chromium,firefox,webkit]){
 if(target&&target!==engine.name())continue;
 try{await run(engine,3);}catch(err){failures.push(engine.name()+': '+String(err));}
}
assert.deepEqual(failures,[],'Cross-browser failures');
