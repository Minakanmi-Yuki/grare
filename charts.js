// Scales and labels are in SVG viewBox units. The dialog clones the live vector plot.
(() => {
  const cameras = ['RealSense', 'Kinect'];
  const detectors = ['GN', 'SBG', 'EG', 'HGGD', 'RNGNet'];
  const ink = '#23363a', muted = '#53656a', teal = '#0f7165', grid = '#dfe7e6';
  const compact = matchMedia('(max-width: 650px)');
  const text = (x,y,value,anchor='middle',size=14,color=muted,weight=500) =>
    `<text x="${x}" y="${y}" text-anchor="${anchor}" font-size="${size}" fill="${color}" font-weight="${weight}">${value}</text>`;
  const heading = (x,y,s) => text(x,y,s,'middle',16,ink,700);
  const line = (x,y,X,Y,c=grid,w=1,dash='') =>
    `<path d="M${x} ${y}L${X} ${Y}" stroke="${c}" stroke-width="${w}" stroke-dasharray="${dash}"/>`;
  const box = (x,y,w,h,c,label='') =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="2" fill="${c}"${label?' data-mark=""':''}>${label?'<title>'+label+'</title>':''}</rect>`;
  function ranking(small) {
    const styles = [['Detector','#406eaa','3 4'],['GraRe',teal,''],['Oracle','#ad5a31','9 5']];
    let svg = '';
    styles.forEach(([name,c,d],i) => {
      const x = (small?14:222)+i*123;
      svg += line(x,18,x+30,18,c,3,d)+text(x+36,23,name,'start',15,ink,600);
    });
    cameras.forEach((camera,col) => {
      const left = 48+(small?0:410*col), top = 80+(small?430*col:0);
      svg += heading(left+160,top-23,camera);
      ['DS@K','FS@K'].forEach((metric,row) => {
        const base = top+row*181, min = row?40:25;
        const X = k => left+k*6.4, Y = v => base+132*(100-v)/(100-min);
        svg += text(left,base-9,metric+' (%)','start',14,ink,650);
        for(let v=min;v<=100;v+=row?20:25)
          svg += line(left,Y(v),X(50),Y(v))+text(left-7,Y(v)+5,v,'end',13);
        if(row) for(const k of [10,20,30,40,50])
          svg += text(X(k),base+153,k);
        for(const [name,c,dash] of styles) {
          const values = experiments[camera.toLowerCase()].curves[name];
          const points = values.map((v,i)=>X(i+1)+','+Y(v[row]).toFixed(3)).join(' ');
          svg += `<polyline points="${points}" fill="none" stroke="${c}" stroke-width="${name==='GraRe'?3.4:2.4}" stroke-dasharray="${dash}" stroke-linejoin="round"/>`;
        }
        for(let k=1;k<=50;k++){
          const label = styles.map(([name])=>name+' '+experiments[camera.toLowerCase()].curves[name][k-1][row].toFixed(2)+'%').join(' · ');
          svg += `<rect x="${X(k)-3.2}" y="${base}" width="6.4" height="132" fill="${teal}" fill-opacity="0"><title>${metric} · K = ${k} · ${label}</title><set attributeName="fill-opacity" to=".12" begin="mouseover" end="mouseout"/></rect>`;
        }
      });
      svg += text(left+160,top+362,'Top K candidates');
    });
    return [small?390:810,small?887:458,svg];
  }
  function outcomes(small) {
    const colors = ['#466fa7',teal,'#e49b36'];
    const labels = ['Collision','FC failure','Empty'];
    let svg = '';
    labels.forEach((name,i)=>{
      const x=(small?25:238)+i*124;
      svg += box(x,9,15,15,colors[i])+text(x+22,22,name,'start',15,ink);
    });
    cameras.forEach((camera,col)=>{
      const left=44+(small?0:412*col), top=78+(small?376*col:0), zero=top+186;
      svg += heading(left+166,top-25,camera);
      for(const t of [30,20,10,0,-10]){
        const y=zero-t*6.2;
        svg += line(left,y,left+336,y,t?grid:ink)+text(left-6,y+5,Math.abs(t)+'%','end',13);
      }
      svg += text(left+334,top+21,'Failure → Success','end',14,teal,600);
      detectors.forEach((name,i)=>{
        const x=left+34+67*i, counts=experiments[camera.toLowerCase()].bars[name];
        svg+=text(x,zero+96,name,'middle',14,ink,600);
        if(!counts){ svg+=text(x,zero-10,'N/A'); return; }
        counts.forEach((parts,j)=>{
          let y=zero;
          parts.forEach((n,k)=>{
            const pct=n/230.4,h=pct*6.2;
            svg+=box(x-19,j?y:y-h,38,h,colors[k],name+' · '+labels[k]+(j?' introduced':' repaired')+' · '+pct.toFixed(2)+'% ('+n+' frames)');
            y+=j?h:-h;
          });
        });
      });
      svg+=text(left+168,zero+124,'Success → Failure ↓  ·  Share of frames');
    });
    return [small?394:810,small?782:405,svg];
  }
  function fusion(small) {
    const width=small?424:842, left=small?100:151, step=small?32:68, h=small?21:19;
    const color = n => {
      const target=n<0?[180,69,38]:[6,102,92];
      const intensity=Math.min(1,Math.sqrt(Math.abs(n)/17));
      return 'rgb('+target.map((v,i)=>Math.round((i===0?248:249)*(1-intensity)+v*intensity)).join(',')+')';
    };
    let svg=heading(width/2,20,'AP gain over detector  ·  Fusion weight λ');
    cameras.forEach((camera,col)=>{
      const top=82+col*(15*h+70);
      svg+=text(6,top-15,camera,'start',16,ink,700);
      for(let i=1;i<=10;i++) svg+=text(left+step*(i-.5),top-15,(i/10).toFixed(1));
      detectors.forEach((name,i)=>{
        const y=top+3*h*i, rows=experiments[camera.toLowerCase()].heat[name];
        svg+=text(4,y+1.5*h+4,name,'start',small?11:14,ink,650);
        if(!rows){
          svg+=box(left,y,step*10-2,h*3-3,'#f5f6f6')+text(left+step*5,y+h*1.5+4,'Not available');
          return;
        }
        rows.forEach((values,j)=>{
          const label=['Seen','Similar','Novel'][j], rowY=y+h*j;
          svg+=text(left-5,rowY+h*.7,label,'end',small?11:13);
          values.forEach((n,k)=>{
            const x=left+k*step;
            svg+=box(x,rowY,step-1,h-(j===2?3:1),color(n),
              name+' · '+camera+' · '+label+' · λ = '+((k+1)/10).toFixed(1)+' · ΔAP '+n.toFixed(3));
            svg+=text(x+step/2,rowY+h*.68,n.toFixed(small?1:2),'middle',small?12:13,Math.abs(n)>7?'white':ink);
          });
        });
      });
    });
    const y=30*h+177;
    svg+=text(width/2-92,y,'AP gain','end',13,ink,600);
    [-2,0,2,6,10,17].forEach((v,i)=>{
      const x=width/2-80+i*40;
      svg+=box(x,y-14,39,20,color(v))+text(x+19,y+1,v,'middle',12,v>6?'white':ink);
    });
    return [width,y+16,svg];
  }
  function render() {
    for (const element of document.querySelectorAll('.analysis-stage .plot')) {
      const [w,h,content] = ({ranking,outcomes,fusion})[element.dataset.plot](compact.matches);
      element.setAttribute('viewBox', '0 0 '+w+' '+h);
      element.innerHTML = content;
    }
  }
  render();
  compact.addEventListener('change',render);
})();
