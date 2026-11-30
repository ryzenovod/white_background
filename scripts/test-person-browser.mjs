import { chromium } from 'playwright';
import assert from 'node:assert/strict';
const browser = await chromium.launch({headless:true,args:['--no-sandbox']});
try {
  const page=await browser.newPage();
  page.on('console', msg=>console.log('browser',msg.type(),msg.text()));
  page.on('pageerror', e=>console.log('pageerror',e.message));
  await page.goto('http://localhost:4173/');
  const results=await page.evaluate(async()=>{
    const {buildPersonMask}=await import('/src/engine/personSegmentation.ts');
    const {processImageBuffer,DEFAULT_SETTINGS}=await import('/src/engine/colorCorrection.ts');
    const img=new Image();
    img.src='/src/assets/images/demo_office_portrait_1796029501422.jpg';
    await img.decode();
    const mask=await buildPersonMask(img,img.naturalWidth,img.naturalHeight);
    let foreground=0, background=0;
    for(const v of mask.data){if(v>=0.2)foreground++;if(v<0.02)background++;}
    const center=mask.data[Math.floor(mask.height*0.46)*mask.width+Math.floor(mask.width*0.5)];
    const canvas=document.createElement('canvas');
    canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;
    const ctx=canvas.getContext('2d');ctx.drawImage(img,0,0);
    const original=ctx.getImageData(0,0,canvas.width,canvas.height);
    const out=processImageBuffer(original.data,canvas.width,canvas.height,{settings:DEFAULT_SETTINGS,personMask:mask});
    let changed=0;for(let i=0;i<out.output.length;i+=4)if(out.output[i]!==original.data[i]||out.output[i+1]!==original.data[i+1]||out.output[i+2]!==original.data[i+2])changed++;
    return {width:mask.width,height:mask.height,foreground,background,center,changed};
  });
  console.log('Model smoke result:',JSON.stringify(results));
  assert.ok(results.foreground>100 && results.background>100,'Mask must contain both person and wall');
  assert.ok(results.center>0.2,'Portrait center must be protected');
  assert.ok(results.changed>100,'Wall correction must still work');
} finally {await browser.close();}
