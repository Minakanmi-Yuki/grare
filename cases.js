// Project XYZ/RGB samples from the observation or the annotated target.
// A depth buffer resolves the point cloud and gripper in the same frame.
'use strict';
const CaseView = (() => {
  const rad = Math.PI/180;
  const clamp = (v,lo,hi) => Math.max(lo,Math.min(hi,v));

  const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const rgba = (r,g,b) => r | (g<<8) | (b<<16) | 0xff000000;
  const memory = new WeakMap();
  function unpack(scene) {
    if (memory.has(scene)) return memory.get(scene);
    const stream = Uint8Array.from(atob(scene.points),c=>c.charCodeAt(0));
    const dv = new DataView(stream.buffer);
    const n = stream.length/9, points = new Float32Array(n*3), colors = new Uint32Array(n);
    for(let i=0; i<n; ++i) {
      for(let a=0;a<3;a++) points[i*3+a]=dv.getInt16(i*9+a*2,true)/4;
      let r=stream[i*9+6],g=stream[i*9+7],b=stream[i*9+8];
      colors[i]=rgba(r,g,b);
    }
    const data={n,points,colors};
    memory.set(scene,data);
    return data;
  }
  function basis(yaw,pitch) {
    const a=yaw*rad,b=pitch*rad,c=Math.cos(a),s=Math.sin(a),p=Math.sin(b),q=Math.cos(b);
    return [[c,s,0],[-s*p,c*p,q],[s*q,-c*q,p]];
  }
  // One camera for each group. Autonomous motion, pointer drags and keyboard input
  // all use the same angles. Resuming never snaps back to a preset orientation.
  function orbit(canvases, start, paint, {button, arc=23, tilt=0, period=16000, fps=30}={}) {
    const reduced=matchMedia('(prefers-reduced-motion: reduce)');
    const visible=new Set(), held=new Set();
    let rot=start.slice(), phase=0, prev=0, raf=0, timer=0;
    let enabled=!!button && !reduced.matches, idleAt=0, dirty=true;
    const modal=canvases[0].closest('dialog');
    function awake() {
      return visible.size && !document.hidden && (document.querySelector('dialog[open]')===modal);
    }
    function schedule() {
      if(!raf && awake())raf=requestAnimationFrame(frame);
    }
    function refresh() { dirty=true; schedule() }
    function frame(now) {
      raf=0;
      if(!awake()) {prev=0;return}
      if(enabled && !held.size && now>=idleAt) {
        if(!prev)prev=now;
        const elapsed=now-prev;
        if(elapsed>=1000/fps-1.5){
          const next=phase+Math.PI*2*Math.min(elapsed,80)/period;
          const step=Math.sin(next)-Math.sin(phase);
          rot[0]+=arc*step;
          rot[1]=clamp(rot[1]+tilt*step,-85,85);
          phase=next%(2*Math.PI);
          prev=now;
          dirty=true;
        }
        schedule();
      } else {
        prev=0;
        clearTimeout(timer);
        if(enabled && !held.size)timer=setTimeout(schedule,Math.ceil(idleAt-now));
      }
      if(dirty){paint(...rot);dirty=false}
    }
    function sleep() {
      clearTimeout(timer);cancelAnimationFrame(raf);
      prev=raf=timer=0;
    }
    function wake() {
      if(!awake())sleep();
      else refresh();
    }
    function setMotion(on) {
      enabled=on;idleAt=0;prev=0;
      if (button) {
        button.title=on?'Pause rotation':'Start rotation';
        button.setAttribute('aria-label',button.title);
        button.textContent=on?'Ⅱ':'▶';
      }
      if(!on)sleep();
      refresh();
    }
    function interact() {
      phase=prev=0;
      idleAt=performance.now()+2400;
      refresh();
    }
    function reset({immediate=false}={}) {
      rot=start.slice();interact();
      if(immediate)idleAt=0;
    }
    function move(dx,dy) {
      rot[0]+=dx;
      rot[1]=clamp(rot[1]+dy,-85,85);
      interact();
    }
    const observer=new IntersectionObserver(entries=>{
      for(const entry of entries){
        if(entry.isIntersecting)visible.add(entry.target);
        else visible.delete(entry.target);
      }
      wake();
    });
    const resize=new ResizeObserver(refresh);
    for(const canvas of canvases) {
      let last=null;
      canvas.addEventListener('pointerdown',e=>{
        if(!e.isPrimary||e.button!==0||last)return;
        last={x:e.clientX,y:e.clientY,id:e.pointerId};
        held.add(canvas);
        canvas.setPointerCapture(e.pointerId);canvas.classList.add('dragging');
        interact();
      });
      canvas.addEventListener('pointermove',e=>{
        if(last?.id!==e.pointerId)return;
        move((e.clientX-last.x)*.43,(e.clientY-last.y)*.32);
        last.x=e.clientX;last.y=e.clientY;
      });
      canvas.addEventListener('lostpointercapture',e=>{
        if(last?.id!==e.pointerId)return;
        last=null;held.delete(canvas);
        canvas.classList.remove('dragging');interact();
      });
      canvas.addEventListener('keydown',e=>{
        const delta={ArrowLeft:[-6,0],ArrowRight:[6,0],ArrowDown:[0,6],ArrowUp:[0,-6]}[e.key];
        if(Array.isArray(delta)) {e.preventDefault();move(...delta)}
        if(e.key==='Home'){e.preventDefault();reset()}
      });
      resize.observe(canvas);observer.observe(canvas);
    }
    const dialogs=new MutationObserver(wake);
    document.querySelectorAll('dialog').forEach(d=>dialogs.observe(d,{attributes:true,attributeFilter:['open']}));
    document.addEventListener('visibilitychange',wake);
    reduced.addEventListener('change',e=>setMotion(!!button && !e.matches));
    if (button) button.onclick=()=>setMotion(!enabled);
    setMotion(enabled);
    return {refresh,reset};
  }
  class Surface {
    constructor(canvas,renderRatio) {
      this.renderRatio=renderRatio;
      this.canvas=canvas; this.ctx=canvas.getContext('2d');
    }
    resize() {
      const canvas=this.canvas, ratio=this.renderRatio??clamp(window.devicePixelRatio,1.8,2.25);
      const w=Math.round(canvas.clientWidth*ratio),h=Math.round(canvas.clientHeight*ratio);
      if (!w || !h) return false;
      if(w!==this.w||h!==this.h) {
        canvas.width=this.w=w;canvas.height=this.h=h;
        this.image=this.ctx.createImageData(w,h);
        this.pixels=new Uint32Array(this.image.data.buffer);
        this.depth=new Float32Array(w*h);
      }
      this.ratio=ratio;
      return true;
    }
    project(p) {
      return [this.cx+dot(p,this.view[0])*this.scale,this.cy-dot(p,this.view[1])*this.scale,dot(p,this.view[2])];
    }
    // Keep repeated views pixel-aligned. Only the gripper overlays need to differ.
    copyTo(canvas,ctx) {
      if(canvas.width!==this.w)canvas.width=this.w;
      if(canvas.height!==this.h)canvas.height=this.h;
      ctx.putImageData(this.image,0,0);
    }
    paint(scene,yaw,pitch) {
      if(!this.resize())return false;
      const {w,h,pixels,depth}=this;
      const {n,points,colors}=scene.cloud || unpack(scene);
      this.view=basis(yaw,pitch);
      const [X,Y,Z]=this.view;
      this.cx=w*.5;this.cy=h*.5;
      let scale = Math.min(w/240,h/186)*scene.zoom;
      // Fixed framing keeps the camera steady when the top poses change.
      if (scene.poses) {
        scale=Math.min(w/680,h/445);
        this.cx+=36*scale;
      }
      this.scale=scale;
      pixels.fill(0);depth.fill(-10000);
      const r0=Math.max(1.14,scale*(scene.radius || 1.38));
      for(let i=0,j=0;i<n;++i,j+=3){
        const x=points[j],y=points[j+1],z=points[j+2];
        const sx=this.cx+scale*(X[0]*x+X[1]*y);
        const sy=this.cy-scale*(Y[0]*x+Y[1]*y+Y[2]*z);
        const sz=Z[0]*x+Z[1]*y+Z[2]*z;
        const r=r0*(.86+((i*31)%13)*.023);
        const x0=Math.max(0,Math.ceil(sx-r)),x1=Math.min(w-1,Math.floor(sx+r));
        const y0=Math.max(0,Math.ceil(sy-r)),y1=Math.min(h-1,Math.floor(sy+r));
        for(let a=y0;a<=y1;++a) {
          let ix=a*w+x0;
          const rr=r*r-(a-sy)*(a-sy);
          for(let b=x0;b<=x1;++b,++ix) {
            if(depth[ix]<sz && (b-sx)*(b-sx)<=rr) {depth[ix]=sz;pixels[ix]=colors[i]}
          }
        }
      }
      return true;
    }
    triangle(a,b,c,color) {
      const {w,h,pixels,depth}=this;
      const m=b[0]-a[0],n=b[1]-a[1],p=c[0]-a[0],q=c[1]-a[1],det=m*q-n*p;
      if (Math.abs(det)<.01) return;
      const x0=Math.max(0,Math.floor(Math.min(a[0],b[0],c[0]))),x1=Math.min(w-1,Math.ceil(Math.max(a[0],b[0],c[0])));
      const y0=Math.max(0,Math.floor(Math.min(a[1],b[1],c[1]))),y1=Math.min(h-1,Math.ceil(Math.max(a[1],b[1],c[1])));
      for(let y=y0;y<=y1;y++) for(let x=x0;x<=x1;x++) {
        const s=((x-a[0])*q-(y-a[1])*p)/det,t=((y-a[1])*m-(x-a[0])*n)/det;
        if(s<-.001 ||t<-.001 ||s+t>1.001)continue;
        const z=a[2]+s*(b[2]-a[2])+t*(c[2]-a[2]), idx=y*w+x;
        if(z>depth[idx]) {pixels[idx]=color;depth[idx]=z}
      }
    }
    compare(scene,views,yaw,pitch) {
      if (!this.paint(scene,yaw,pitch)) return;
      if (this.background?.length !== this.pixels.length) {
        this.background = new Uint32Array(this.pixels.length);
        this.z = new Float32Array(this.depth.length);
      }
      this.background.set(this.pixels);
      this.z.set(this.depth);
      views.forEach(({canvas,ctx,color},i)=>{
        const {vertices,faces} = scene.meshes[scene.poses ? 0 : i];
        if(i){ this.pixels.set(this.background); this.depth.set(this.z); }
        const points = vertices.map(v=>this.project(v));

        for(const face of faces) {
          const a=points[face[0]],b=points[face[1]],c=points[face[2]];
          const u=b.map((v,j)=>v-a[j]), v=c.map((t,j)=>t-a[j]);
          const n=u.map((_,j)=>u[(j+1)%3]*v[(j+2)%3]-v[(j+1)%3]*u[(j+2)%3]);
          const light=.76+.36*Math.abs(n[2])/(Math.hypot(...n)||1);
          this.triangle(a,b,c,rgba(...(face.colors?.[i] || color).map(x=>Math.min(255,Math.round(x*light)))));
        }
        this.copyTo(canvas,ctx);
      });
    }
  }
  return {Surface,orbit,clamp};
})();

const pairs = [...document.querySelectorAll('.case-pair')];
function registerCase(index,scene) {
  const pair=pairs[index];
  const canvases=[...pair.querySelectorAll('canvas')];
  const [button,minus,plus,reset]=pair.querySelectorAll('button');
  const views=canvases.map(canvas=>({
    canvas, ctx:canvas.getContext('2d'),
    color:getComputedStyle(canvas).getPropertyValue('--jaw').trim().split(' ').map(Number)
  }));
  const surface=new CaseView.Surface(canvases[0],1.45);
  scene.zoom=1;
  const control=CaseView.orbit(canvases,[0,0],(yaw,pitch)=>{
    surface.compare(scene,views,yaw,pitch);
  },{button,arc:14,tilt:4,period:15000,fps:20});
  function zoom(value) {
    scene.zoom=CaseView.clamp(value,.7,2.5);
    minus.disabled=scene.zoom<=.7;
    plus.disabled=scene.zoom>=2.5;
    control.refresh();
  }
  minus.onclick=()=>zoom(scene.zoom/1.25);
  plus.onclick=()=>zoom(scene.zoom*1.25);
  reset.onclick=()=>{zoom(1);control.reset()};
  pair.querySelector('.case-status').hidden=true;
}
function loadCase(i) {
  const tag=document.createElement('script');
  tag.src='assets/case-'+i+'.js';
  tag.onerror=()=>{
    const retry=document.createElement('button');
    retry.textContent='Reload point cloud';
    retry.onclick=()=>{retry.disabled=true;loadCase(i)};
    pairs[i].querySelector('.case-status').replaceChildren(retry);
  };
  document.head.appendChild(tag);
}
// Load only when the user opens the qualitative panel.
const watchCases=new IntersectionObserver(entries=>{
  for(const entry of entries) if(entry.isIntersecting) {
    watchCases.unobserve(entry.target);
    loadCase(pairs.indexOf(entry.target));
  }
},{rootMargin:'500px'});
pairs.forEach(pair=>watchCases.observe(pair));

// GraspNet-Baseline, scene 0100 / RealSense / 0000–0255. Build the geometry once,
// then shade each pose with its two independently normalized scores.
function buildGrippers(scene) {
  const vertices=[],faces=[];
  for (const [center,R,width,depth,scores] of scene.poses) {
    const colors=scores.map(v=>[26+220*v,49-26*v,246-215*v]);
    function block(x,y,length,w) {
      const start=vertices.length;
      for (let i=0;i<8;i++) {
        const a=x+(i&1?length:0), b=y+(i&2?w:0), c=i&4?2:-2;
        vertices.push(R.map(([u,v,t],j)=>center[j]+u*a+v*b+t*c));
      }
      for (const [a,b,c,d] of [[0,1,3,2],[4,5,7,6],[0,1,5,4],[2,3,7,6],[0,2,6,4],[1,3,7,5]]) {
        for(const triangle of [[a,b,c],[a,c,d]]){
          const face=triangle.map(i=>start+i);
          face.colors=colors;
          faces.push(face);
        }
      }
    }
    block(-24,-width/2-4,depth+24,4);
    block(-24,width/2,depth+24,4);
    block(-24,-width/2,4,width);
    block(-64,-2,40,4);
  }
  scene.meshes=[{vertices,faces}];
}

// Each chunk packs 16 WebP frames. RGB and quantized depth occupy the same
// bitmap so the two scores, depth samples and colors cannot drift apart.
(() => {
  const canvases=[...document.querySelectorAll('.compare-media canvas')];
  const views=canvases.map(canvas=>({canvas,ctx:canvas.getContext('2d')}));
  const surface=new CaseView.Surface(canvases[0],Math.min(1.8,Math.max(1.4,devicePixelRatio)));
  const status=document.querySelector('.overview-status');
  const counter=document.querySelector('.frame-count');
  const chunks=new Map();
  const buffer=document.createElement('canvas');
  buffer.width=852; buffer.height=600;
  const ctx=buffer.getContext('2d',{willReadFrequently:true});
  const points=new Float32Array(426*240*3), colors=new Uint32Array(426*240);
  const offsets=[];
  let poses,scene,yaw=0,pitch=0,index=0,visible=false,pending=false,timer,failed=false;
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  async function read(name) {
    const response=await fetch('assets/scene100/'+name+'.bin');
    if(!response.ok)throw new Error('Missing scene data');
    return new DataView(await response.arrayBuffer());
  }
  function chunk(id) {
    if(!chunks.has(id))chunks.set(id,read(id).then(data=>{
      const frames=[];
      for(let i=0;i<data.byteLength;){
        const n=data.getUint32(i,true);
        i+=4;
        frames.push(new Uint8Array(data.buffer,i,n));
        i+=n;
      }
      return frames;
    }).catch(error=>{ chunks.delete(id); throw error; }));
    return chunks.get(id);
  }
  function loadPoses(frame) {
    let offset=offsets[frame];
    const count=poses.getUint8(offset++);
    const next=scale=>{
      const value=poses.getInt16(offset,true)/scale;
      offset+=2;
      return value;
    };
    const row=()=>[next(30000),next(30000),next(30000)];
    return Array.from({length:count},()=>{
      const center=[next(10),next(10),next(10)];
      const [x,y,z]=[row(),row(),row()];
      return [[center[0],center[2]-470,-center[1]],[x,z,y.map(v=>-v)],next(10),next(10),[next(30000),next(30000)]];
    });
  }
  function reconstruct(bitmap,frame) {
    ctx.drawImage(bitmap,0,0);
    bitmap.close();
    const pixels=ctx.getImageData(0,0,852,600).data;
    const rgb=new Uint32Array(pixels.buffer);
    let n=0;
    for(let j=0;j<240;j++)for(let i=0;i<426;i++){
      const code=pixels[4*((480+j%120)*852+i+(j>=120?426:0))];
      if(code<5)continue;
      const z=160+3*(code-2);
      points[n*3]=(3*i+1-651.315)*z/927.17;
      points[n*3+1]=z-470;
      points[n*3+2]=(349.621-3*j-1)*z/927.367;
      colors[n++]=rgb[(2*j+1)*852+2*i+1];
    }
    const data={cloud:{points,colors,n},poses:loadPoses(frame),radius:2.3,zoom:1};
    buildGrippers(data);
    return data;
  }
  CaseView.orbit(canvases,[0,0],(a,b)=>{
    yaw=a;pitch=b;
    if(scene)surface.compare(scene,views,yaw,pitch);
  });
  const awake=()=>visible&&!document.hidden&&!document.querySelector('dialog[open]');
  // Cache one compressed loop. Limit concurrent transfers, and keep only
  // three decoded bitmaps ahead of the current synchronized pair.
  let buffered=false,deadline=0;
  const queue=new Map();
  const interval=1000/16;
  async function preload() {
    let next=1;
    async function worker(){
      while(awake()&&!reduced.matches&&next<16)await chunk(next++);
    }
    await Promise.all(Array.from({length:4},worker));
    buffered=next===16;
  }
  function decode(i){
    if(!queue.has(i)){
      const job=chunk(i>>4).then(frames=>
        createImageBitmap(new Blob([frames[i%16]],{type:'image/webp'})));
      queue.set(i,job);
      job.catch(()=>queue.delete(i));
    }
    return queue.get(i);
  }
  function show(image){
    scene=reconstruct(image,index);
    surface.compare(scene,views,yaw,pitch);
    for(const canvas of canvases)canvas.dataset.frame=index;
    counter.textContent='Scene 0100  ·  Frame '+String(index).padStart(4,'0')+' / 0255';
    counter.hidden=false;
    status.hidden=true;
    index=(index+1)%256;
  }
  async function tick() {
    if(!awake()||pending||failed||(reduced.matches&&scene))return;
    pending=true;
    try {
      if(!poses){
        const [data]=await Promise.all([read('poses'),chunk(0)]);
        poses=data;
        let at=0;
        for(let i=0;i<256;i++){
          offsets.push(at);
          at+=1+32*poses.getUint8(at);
        }
      }
      if(!awake())return;
      if(scene&&!buffered){
        counter.textContent='Scene 0100  ·  Buffering 3D sequence…';
        await preload();
        if(!buffered||!awake()||reduced.matches)return;
        deadline=0;
      }
      if(buffered){
        decode((index+1)%256);
        decode((index+2)%256);
      }
      const image=await decode(index);
      if(!awake()||(scene&&reduced.matches))return;
      queue.delete(index);
      const now=performance.now();
      if(!deadline||now-deadline>interval)deadline=now;
      show(image);
      deadline+=interval;
      schedule();
    } catch(error) {
      failed=true;
      chunks.delete(index>>4);
      const retry=document.createElement('button');
      retry.textContent='Reload 3D sequence';
      retry.onclick=()=>{failed=false;status.hidden=true;tick()};
      status.replaceChildren(retry);
      status.hidden=false;
    } finally { pending=false; }
  }
  function schedule(){
    if(!awake()||reduced.matches)return;
    timer=requestAnimationFrame(now=>{
      if(now+4>=deadline)tick();
      else schedule();
    });
  }
  function wake(){cancelAnimationFrame(timer);deadline=0;tick()}
  document.addEventListener('visibilitychange',wake);
  reduced.addEventListener('change',wake);
  const dialogs=new MutationObserver(wake);
  document.querySelectorAll('dialog').forEach(d=>dialogs.observe(d,{attributes:true,attributeFilter:['open']}));
  new IntersectionObserver(([entry])=>{
    visible=entry.isIntersecting;
    wake();
  }).observe(document.querySelector('.compare-grid'));
})();
