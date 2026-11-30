import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_SETTINGS,
  MAX_BATCH_PHOTOS,
  calibrateFromReference,
  computeSkinScore,
  enforceBatchLimit,
  estimateWallColor,
  labToSrgb,
  processImageBuffer,
  resolveOutputFilename,
  sampleWallColorAtPoint,
  srgbToLab,
} from './colorCorrection';

function fillRect(
  buf: Uint8ClampedArray,
  width: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  r: number,
  g: number,
  b: number
): void {
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const i = (y * width + x) * 4;
      buf[i] = r;
      buf[i + 1] = g;
      buf[i + 2] = b;
      buf[i + 3] = 255;
    }
  }
}

test('sRGB <-> CIE Lab round-trip preserves colors accurately', () => {
  const samples: Array<[number, number, number]> = [
    [255, 255, 255],
    [0, 0, 0],
    [232, 206, 152], // yellow-beige wall
    [214, 158, 134], // human skin
    [26, 62, 138], // blue logo
    [204, 42, 42], // red logo
  ];

  for (const [r, g, b] of samples) {
    const lab = srgbToLab(r, g, b);
    const back = labToSrgb(lab.L, lab.a, lab.b);
    assert.ok(Math.abs(back.r - r) <= 1, `R mismatch for (${r},${g},${b}): got ${back.r}`);
    assert.ok(Math.abs(back.g - g) <= 1, `G mismatch for (${r},${g},${b}): got ${back.g}`);
    assert.ok(Math.abs(back.b - b) <= 1, `B mismatch for (${r},${g},${b}): got ${back.b}`);
  }
});

test('skin detector distinguishes human skin from yellow-beige walls', () => {
  const skinLab = srgbToLab(214, 154, 132);
  const skinScore = computeSkinScore(214, 154, 132, skinLab.L, skinLab.a, skinLab.b);

  const wallLab = srgbToLab(232, 212, 165);
  const wallScore = computeSkinScore(232, 212, 165, wallLab.L, wallLab.a, wallLab.b);

  assert.ok(skinScore > 0.65, `Expected high skin score, got ${skinScore}`);
  assert.ok(wallScore < 0.1, `Expected low skin score on yellow wall, got ${wallScore}`);
});

test('turns yellow/beige wall into natural white while protecting skin, blue/red logos, text, and shadows', () => {
  const width = 120;
  const height = 90;
  const src = new Uint8ClampedArray(width * height * 4);

  // Fill entire background with warm yellow-beige wall (with a soft shadow band on left)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const shadow = x < 30 ? 0.78 : 1.0; // soft cast shadow on left side of wall
      const i = (y * width + x) * 4;
      src[i] = Math.round(234 * shadow);
      src[i + 1] = Math.round(210 * shadow);
      src[i + 2] = Math.round(156 * shadow);
      src[i + 3] = 255;
    }
  }

  // Place a person face (skin tone) + dark navy suit in center
  fillRect(src, width, 48, 25, 72, 48, 214, 154, 132); // face skin
  fillRect(src, width, 42, 48, 78, 86, 24, 38, 66); // navy blazer

  // Place a red & blue logo + black lettering on the right wall
  fillRect(src, width, 86, 16, 102, 28, 26, 62, 138); // blue logo mark
  fillRect(src, width, 86, 30, 102, 38, 204, 42, 42); // red logo mark
  fillRect(src, width, 86, 42, 106, 48, 22, 24, 28); // black text

  const result = processImageBuffer(src, width, height, {
    settings: DEFAULT_SETTINGS,
    generateMaskOverlay: true,
  });

  // 1. Lit yellow wall pixel (10, 10 -> wait, use right-upper lit wall at 110, 10) becomes neutral bright white
  const litWallIdx = (10 * width + 110) * 4;
  const origWallLab = srgbToLab(src[litWallIdx], src[litWallIdx + 1], src[litWallIdx + 2]);
  const outWallLab = srgbToLab(
    result.output[litWallIdx],
    result.output[litWallIdx + 1],
    result.output[litWallIdx + 2]
  );
  assert.ok(origWallLab.b > 20, `Original wall should be yellow, got b*=${origWallLab.b}`);
  assert.ok(Math.abs(outWallLab.b) < 5.5, `Corrected wall should be neutral white, got b*=${outWallLab.b}`);
  assert.ok(outWallLab.L > origWallLab.L + 3, `Corrected wall should brighten, got L*=${outWallLab.L} vs ${origWallLab.L}`);

  // 2. Shadowed wall pixel (10, 10) becomes neutral white-gray AND stays darker than lit wall (shadows preserved!)
  const shadowWallIdx = (10 * width + 10) * 4;
  const outShadowLab = srgbToLab(
    result.output[shadowWallIdx],
    result.output[shadowWallIdx + 1],
    result.output[shadowWallIdx + 2]
  );
  assert.ok(Math.abs(outShadowLab.b) < 6, `Shadowed wall should also lose yellow cast, got b*=${outShadowLab.b}`);
  assert.ok(
    outWallLab.L - outShadowLab.L > 10,
    `Shadow contrast must be preserved: lit L*=${outWallLab.L}, shadow L*=${outShadowLab.L}`
  );

  // 3. Human skin pixel (60, 36) stays virtually unchanged
  const skinIdx = (36 * width + 60) * 4;
  assert.ok(Math.abs(result.output[skinIdx] - src[skinIdx]) <= 4, 'Skin R shifted too much');
  assert.ok(Math.abs(result.output[skinIdx + 1] - src[skinIdx + 1]) <= 4, 'Skin G shifted too much');
  assert.ok(Math.abs(result.output[skinIdx + 2] - src[skinIdx + 2]) <= 4, 'Skin B shifted too much');

  // 4. Blue logo, red logo, navy suit, and black text stay completely intact
  for (const [px, py, label] of [
    [94, 22, 'Blue logo'],
    [94, 34, 'Red logo'],
    [94, 45, 'Black text'],
    [60, 65, 'Navy suit'],
  ] as const) {
    const idx = (py * width + px) * 4;
    const diff =
      Math.abs(result.output[idx] - src[idx]) +
      Math.abs(result.output[idx + 1] - src[idx + 1]) +
      Math.abs(result.output[idx + 2] - src[idx + 2]);
    assert.ok(diff <= 3, `${label} should be preserved untouched, got RGB diff ${diff}`);
  }

  // 5. Mask overlay was generated
  assert.ok(result.maskOverlay && result.maskOverlay.length === src.length);
  assert.ok(result.wallCoveragePercent > 40 && result.wallCoveragePercent < 85);
});

test('estimateWallColor, sampleWallColorAtPoint, and calibrateFromReference return valid profiles', () => {
  const width = 80;
  const height = 60;
  const src = new Uint8ClampedArray(width * height * 4);
  fillRect(src, width, 0, 0, width, height, 230, 204, 148);
  fillRect(src, width, 25, 20, 55, 55, 30, 40, 70);

  const wall = estimateWallColor(src, width, height);
  assert.ok(wall.lab.b > 18, `Expected estimated wall b* > 18, got ${wall.lab.b}`);

  const sampled = sampleWallColorAtPoint(src, width, height, 0.1, 0.1);
  assert.equal(sampled.source, 'eyedropper');
  assert.ok(Math.abs(sampled.rgb.r - 230) <= 2);

  const calibrated = calibrateFromReference(src, width, height);
  assert.equal(calibrated.wallSample.source, 'reference');
  assert.ok(calibrated.recommendedSettings.intensity >= 70 && calibrated.recommendedSettings.intensity <= 96);
  assert.ok(calibrated.recommendedSettings.brightness >= 2 && calibrated.recommendedSettings.brightness <= 32);
  assert.ok(calibrated.recommendedSettings.temperature < 0);
});

test('resolveOutputFilename preserves original names and avoids ZIP collisions', () => {
  const used = new Set<string>();
  assert.equal(resolveOutputFilename('IMG_001.JPG', 'original', used), 'IMG_001.jpg');
  assert.equal(resolveOutputFilename('IMG_001.jpg', 'original', used), 'IMG_001_2.jpg');
  assert.equal(resolveOutputFilename('portrait.png', 'image/webp', used), 'portrait.webp');
  assert.equal(resolveOutputFilename('studio.webp', 'image/png', used), 'studio.png');
});

test('enforceBatchLimit caps total photos at 500 and reports skipped count', () => {
  const incoming = Array.from({ length: 60 }, (_, i) => i);
  const res1 = enforceBatchLimit(470, incoming, MAX_BATCH_PHOTOS);
  assert.equal(res1.accepted.length, 30);
  assert.equal(res1.skippedCount, 30);

  const res2 = enforceBatchLimit(10, incoming, MAX_BATCH_PHOTOS);
  assert.equal(res2.accepted.length, 60);
  assert.equal(res2.skippedCount, 0);
});

test('deep warm-yellow cast shadows on wall neutralize smoothly without yellow blotches', () => {
  const width = 96;
  const height = 72;
  const src = new Uint8ClampedArray(width * height * 4);
  // Lit bright cream-yellow wall across image
  fillRect(src, width, 0, 0, width, height, 236, 218, 174);
  // Deep warm tungsten shadow on right side of the same yellow wall (higher b*, lower L*)
  fillRect(src, width, 56, 12, 88, 64, 202, 168, 96);

  const res = processImageBuffer(src, width, height, { settings: DEFAULT_SETTINGS });

  const litIdx = (20 * width + 20) * 4;
  const deepShadowIdx = (36 * width + 72) * 4;
  const litLab = srgbToLab(res.output[litIdx], res.output[litIdx + 1], res.output[litIdx + 2]);
  const shadowLab = srgbToLab(
    res.output[deepShadowIdx],
    res.output[deepShadowIdx + 1],
    res.output[deepShadowIdx + 2]
  );

  assert.ok(Math.abs(shadowLab.b) < 7, `Deep wall shadow should lose yellow cast, got b*=${shadowLab.b}`);
  assert.ok(
    litLab.L - shadowLab.L > 6,
    `Natural shadow depth must remain visible: lit L*=${litLab.L}, shadow L*=${shadowLab.L}`
  );
});

test('studio mode whitens contiguous wall across strong tungsten cast and protects subjects', () => {
  const width = 240, height = 120;
  const src = new Uint8ClampedArray(width * height * 4);
  // Samples from the reported wall: bright cream, warm spotlight, deep yellow shadow.
  const colors = [[239,208,155], [223,168,68], [175,126,56], [215,168,94]];
  for (let x=0; x<width; x++) {
    const c=colors[Math.floor(x/60)];
    fillRect(src,width,x,0,x+1,height,c[0],c[1],c[2]);
  }
  fillRect(src,width,90,40,120,80,228,171,151);
  fillRect(src,width,90,80,120,120,24,38,66);
  fillRect(src,width,160,40,190,60,204,42,42);
  const res=processImageBuffer(src,width,height,{settings:DEFAULT_SETTINGS});
  let count=0, residual=0;
  for(let y=0;y<height;y++) for(let x=0;x<width;x++){
    const i=(y*width+x)*4;
    const protectedPixel=(x>=90&&x<120&&y>=40)||(x>=160&&x<190&&y>=40&&y<60);
    if(protectedPixel){
      assert.ok(Math.abs(res.output[i]-src[i])+Math.abs(res.output[i+1]-src[i+1])+Math.abs(res.output[i+2]-src[i+2])<=4);
    }else{
      count++;
      const lab=srgbToLab(res.output[i],res.output[i+1],res.output[i+2]);
      if(Math.abs(lab.b)>5||Math.abs(lab.a)>4)residual++;
    }
  }
  assert.ok(residual/count<0.01, 'Residual yellow/colored wall fraction: '+residual/count);
  const i=(10*width+20)*4;
  assert.ok(srgbToLab(res.output[i],res.output[i+1],res.output[i+2]).L>94);
});

test('zero intensity leaves image exactly unchanged', () => {
  const src=new Uint8ClampedArray(40*40*4);
  fillRect(src,40,0,0,40,40,223,168,68);
  const res=processImageBuffer(src,40,40,{settings:{...DEFAULT_SETTINGS,intensity:0}});
  assert.deepEqual(res.output,src);
});

test('semantic person mask vetoes whitening even when skin and wall have identical color', () => {
  const w = 96, h = 80;
  const src = new Uint8ClampedArray(w*h*4);
  fillRect(src,w,0,0,w,h,235,207,168);
  const mask = new Float32Array(w*h);
  for(let y=20;y<70;y++) for(let x=32;x<64;x++) mask[y*w+x]=1;
  const out=processImageBuffer(src,w,h,{settings:DEFAULT_SETTINGS,personMask:{width:w,height:h,data:mask}}).output;
  for(let y=20;y<70;y++) for(let x=32;x<64;x++){
    const i=(y*w+x)*4;
    assert.deepEqual(out.slice(i,i+4),src.slice(i,i+4));
  }
  const i=(10*w+10)*4;
  assert.ok(Math.abs(srgbToLab(out[i],out[i+1],out[i+2]).b)<5);
});

test('semantic wall mask prevents color-matched furniture and floor from being whitened', () => {
  const w=100,h=80;
  const src=new Uint8ClampedArray(w*h*4);
  fillRect(src,w,0,0,w,h,230,194,122);
  const data=new Float32Array(w*h);
  for(let y=0;y<45;y++)for(let x=0;x<w;x++)data[y*w+x]=1;
  const out=processImageBuffer(src,w,h,{settings:DEFAULT_SETTINGS,wallMask:{width:w,height:h,data}}).output;
  assert.deepEqual(out.slice(60*w*4),src.slice(60*w*4));
  const i=(15*w+50)*4;
  assert.ok(Math.abs(srgbToLab(out[i],out[i+1],out[i+2]).b)<5);
});

test('studio wall keeps a continuous neutral gradient without speckles', () => {
  const w=320,h=180,src=new Uint8ClampedArray(w*h*4),data=new Float32Array(w*h).fill(1);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const q=.64+.36*(1-Math.hypot((x-w/2)/w,(y-h/2)/h));
    const i=(y*w+x)*4;src[i]=238*q;src[i+1]=207*q;src[i+2]=155*q;src[i+3]=255;
  }
  const out=processImageBuffer(src,w,h,{settings:DEFAULT_SETTINGS,wallMask:{width:w,height:h,data}}).output;
  let worst=0;
  for(let i=0;i<out.length;i+=4){const l=srgbToLab(out[i],out[i+1],out[i+2]);worst=Math.max(worst,Math.abs(l.b));assert.ok(l.L>80);}
  assert.ok(worst<4,'Maximum residual yellow '+worst);
});

test('tinted neutral walls remain neutral even at the edges of a smooth gradient', () => {
 const w=180,h=150,src=new Uint8ClampedArray(w*h*4),data=new Float32Array(w*h).fill(1);
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=(y*w+x)*4,q=.70+.30*(1-Math.hypot((x-w/2)/w,(y-h/2)/h));src[i]=226*q;src[i+1]=194*q;src[i+2]=187*q;src[i+3]=255;}
 const out=processImageBuffer(src,w,h,{settings:DEFAULT_SETTINGS,wallMask:{width:w,height:h,data}}).output;
 for(let i=0;i<out.length;i+=4){const l=srgbToLab(out[i],out[i+1],out[i+2]);assert.ok(Math.abs(l.a)<4&&Math.abs(l.b)<4,'Tinted wall must not have speckles');}
});

test('semantic mask keeps the person intact and whitens the first adjacent wall pixel', () => {
 const w=200,h=120,src=new Uint8ClampedArray(w*h*4),data=new Float32Array(w*h).fill(1);
 fillRect(src,w,0,0,w,h,222,190,145);
 fillRect(src,w,70,20,130,120,183,131,102);
 for(let y=20;y<h;y++)for(let x=70;x<130;x++)data[y*w+x]=0;
 const out=processImageBuffer(src,w,h,{settings:DEFAULT_SETTINGS,wallMask:{width:w,height:h,data}}).output;
 for(let y=20;y<h;y++){
  for(let x=70;x<130;x++){const i=(y*w+x)*4;assert.deepEqual(out.slice(i,i+4),src.slice(i,i+4));}
  for(const x of [68,69,130,131]){const i=(y*w+x)*4;const l=srgbToLab(out[i],out[i+1],out[i+2]);assert.ok(Math.abs(l.b)<4&&l.L>85,'Wall halo at '+x+','+y);}
 }
});

test('architectural edge refinement follows the actual straight material boundary', async () => {
 const {alignArchitecturalEdges}=await import('./architecturalEdges');
 const w=240,h=180,n=w*h,L=new Float32Array(n),A=new Float32Array(n),B=new Float32Array(n),mask=new Float32Array(n),people=new Float32Array(n);
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){
  const i=y*w+x,wall=y>=36;
  L[i]=wall?72:50;A[i]=wall?5:8;B[i]=wall?25:20;
  mask[i]=y>=36+Math.round(6*Math.sin(x*.09))?1:0;
 }
 const out=alignArchitecturalEdges(mask,L,A,B,people,w,h);
 let bad=0;
 for(let y=30;y<44;y++)for(let x=12;x<w-12;x++)if((out[y*w+x]>.5)!==(y>=36))bad++;
 assert.ok(bad<50,'Boundary follows semantic jagged contour: '+bad);
});
