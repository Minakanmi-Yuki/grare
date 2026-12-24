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
    let enabled=!reduced.matches, idleAt=0, dirty=true;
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
    reduced.addEventListener('change',e=>setMotion(!e.matches));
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
      if (scene.poses) {
        let l=Infinity,r=-Infinity,b=Infinity,t=-Infinity;
        for (const vertex of scene.meshes[0].vertices) {
          const x=dot(vertex,X), y=dot(vertex,Y);
          l=Math.min(l,x); r=Math.max(r,x);
          b=Math.min(b,y); t=Math.max(t,y);
        }
        scale=Math.min(w/(r-l+42),h/(t-b+38));
        this.cx-=(l+r)*scale/2;
        this.cy+=(b+t)*scale/2;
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

// GraspNet-Baseline, scene 0100 / RealSense / 0000. Build the geometry once,
// then shade each pose with its two independently normalized scores.
function renderOverview(scene) {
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
  Object.assign(scene,{meshes:[{vertices,faces}],radius:1.85,zoom:1});
  const canvases=[...document.querySelectorAll('.compare-media canvas')];
  const views=canvases.map(canvas=>({canvas,ctx:canvas.getContext('2d')}));
  const surface=new CaseView.Surface(canvases[0],2);
  CaseView.orbit(canvases,[0,0],(yaw,pitch)=>{
    surface.compare(scene,views,yaw,pitch);
    document.querySelector('.overview-status').hidden=true;
  },{arc:16,tilt:7,period:14000,fps:24});
}
// Decode a compact RGB-D observation once. Both views use the same samples.
async function requestOverview() {
  const status=document.querySelector('.overview-status');
  try {
    if (typeof overviewData === 'undefined') throw new Error('Missing overview');
    const [poses,color,depth]=overviewData;
    const pixels=async src=>{
      const img=new Image();
      img.src=src;
      await img.decode();
      const canvas=document.createElement('canvas');
      canvas.width=640;
      canvas.height=360;
      const ctx=canvas.getContext('2d');
      ctx.drawImage(img,0,0);
      return ctx.getImageData(0,0,640,360).data;
    };
    const [rgb,z]=await Promise.all([pixels(color),pixels(depth)]);
    const packed=new Uint32Array(rgb.buffer);
    const points=new Float32Array(640*360*3);
    const colors=new Uint32Array(640*360);
    let n=0;
    for(let i=0;i<packed.length;i++){
      if(!z[4*i]) continue;
      const d=290+2*z[4*i];
      const x=(2*(i%640)+1-651.315)*d/927.17;
      const y=(2*Math.floor(i/640)+1-349.621)*d/927.367-25;
      if(Math.abs(x)>315 || Math.abs(y)>214 || Math.abs(d-530)>235)continue;
      points[n*3]=x;
      points[n*3+1]=d-530;
      points[n*3+2]=-y;
      colors[n++]=packed[i];
    }
    renderOverview({poses,cloud:{n,points,colors}});
  } catch(error) {
    const retry=document.createElement('button');
    retry.textContent='Reload 3D views';
    retry.onclick=()=>{
      if(typeof overviewData !== 'undefined')return requestOverview();
      const script=document.createElement('script');
      script.src='assets/overview-lite.js';
      script.onload=requestOverview;
      script.onerror=()=>{retry.disabled=false};
      retry.disabled=true;
      document.head.appendChild(script);
    };
    status.replaceChildren(retry);
  }
}
requestOverview();
