// NFR-DOCS-001. Coordinates are in cam0, right/down/forward, metres.
const add = (a,b) => a.map((v,i)=>v+b[i]);
const sub = (a,b) => a.map((v,i)=>v-b[i]);
const scale = (a,k) => a.map(v=>v*k);
const dot = (a,b) => a.reduce((s,v,i)=>s+v*b[i],0);
const norm = a => Math.hypot(...a);

const rotate = (R,a) => R.map(row=>dot(row,a));
const transpose = R => R[0].map((_,i)=>R.map(row=>row[i]));

const blue = "#65e0ff", gold = "#ffbd63";
const fmt = (x,n=2) => x.toFixed(n);

// KB polynomial on the monotonic part of the two bundled TUM-VI lenses.
function distort(k,t) {
  const r=t*t;
  return t*(1+r*(k[4]+r*(k[5]+r*(k[6]+r*k[7]))));
}
export function bearing(k,[u,v]) {
  const x=(u-k[2])/k[0], y=(v-k[3])/k[1], r=Math.hypot(x,y);
  if(!r) return [0,0,1];
  let low=0, high=2;
  for(let i=0;i<40;i++) {
    const mid=(low+high)/2;
    if(distort(k,mid)<r) low=mid; else high=mid;
  }
  const t=(low+high)/2;
  return [x*Math.sin(t)/r,y*Math.sin(t)/r,Math.cos(t)];
}
export function project(k,[x,y,z]) {
  const r=Math.hypot(x,y);
  const s=r ? distort(k,Math.atan2(r,z))/r : 0;
  return [k[2]+x*k[0]*s,k[3]+y*k[1]*s];
}
export function intersect(l,r,C) {
  const c=dot(l,r);
  if(1-c*c<1e-12) return null;
  const s=(dot(l,C)-c*dot(r,C))/(1-c*c), q=s*c-dot(r,C);
  if(s<=0 || q<=0) return null;
  const a=scale(l,s), b=add(C,scale(r,q));
  return {point:scale(add(a,b),.5), gap:norm(sub(a,b)),a,b};
}
export function sensitivity(data,row,pixel,yaw,baseline) {
  const [left,right]=data.cameras, C=data.center, inv=transpose(data.rotation);
  const points=[];
  let rejected=0;
  for(const i of [-1,0,1]) for(const j of [-1,0,1]) {
    const l=bearing(left,[row[0]+i*pixel,row[1]]);
    const r=rotate(inv,bearing(right,[row[2]+j*pixel,row[3]]));
    for(const k of [-1,0,1]) for(const m of [-1,0,1]) {
      const t=yaw*k*Math.PI/180, c=Math.cos(t), s=Math.sin(t);
      const d=[c*r[0]+s*r[2],r[1],-s*r[0]+c*r[2]];
      const h=intersect(l,d,scale(C,1+m*baseline/1000/norm(C)));
      if(h) points.push(h.point); else rejected++;
    }
  }
  return {points,rejected};
}

export async function mount(root) {
  const base=new URL("../assets/stereo/",import.meta.url);
  const [data,buffer,curves]=await Promise.all(["tracks.json","range-mm.bin","track-scores.bin"].map(async name=>{
    const response=await fetch(new URL(name,base));
    if(!response.ok) throw Error(name);
    return name.endsWith("bin") ? response.arrayBuffer() : response.json();
  }));
  const {points,center:C,rotation:R,cameras:[L,K]}=data;
  const inv=transpose(R);

  root.innerHTML=`
    <div class="rig-bar"><strong>TUM-VI / Room 1</strong><button data-home>Reset view</button><button data-full>Expand</button></div>
    <div class="rig-tabs">${["Match","Sweep","Noise"].map(name=>`<button>${name}</button>`).join("")}</div>
    <div class="scene-strip"><button data-facing>Rig</button><button data-profile>Room</button>
      <label><input type="checkbox" data-tracks> Tracks</label>
      <select data-layer aria-label="Dense surface display"><option value="points">Color cloud</option><option value="range">Range mesh</option><option value="photo">Photo surface</option></select></div>
    <div class="rig-stage"><canvas tabindex="0" aria-label="Orbit the measured stereo scene by dragging or using arrow keys"></canvas>
      <div class="patch-pair" hidden><span>Left<canvas width="84" height="84"></canvas></span><span>Right trial<canvas width="84" height="84"></canvas></span></div>
      <div class="range-legend" hidden>0.4 m <i></i> 5 m+</div><div class="rig-caption"></div>
      <div class="rig-zoom"><button aria-label="Zoom in">+</button><button aria-label="Zoom out">−</button></div>
    </div>
    <div class="sweep-player"><button data-play>▶ Play sweep</button><input aria-label="Sweep playback" type="range" min="0" max="145" value="0"><button data-rewind aria-label="Restart sweep">↺</button></div>
    <div class="sweep-status">Follow a pixel from the left image to the reconstructed room.</div>
    <canvas class="sweep-curve" width="800" height="70" hidden aria-label="Aggregated matching cost per candidate"></canvas>
    <div class="rig-values"></div>
    <div class="rig-pair">${[0,1].map(()=>'<div><canvas width="512" height="512"></canvas><span></span></div>').join("")}</div>
    <div class="rig-select"><button>Previous</button><select aria-label="Tracked match"></select><button>Next</button></div>
    <div class="rig-controls"></div><p class="rig-help"></p>`;
  const $=s=>root.querySelector(s);
  const buttons=[...root.querySelectorAll(".rig-tabs button")];
  const stage=$(".rig-stage canvas");
  const pair=[...root.querySelectorAll(".rig-pair canvas")], select=$(".rig-select select");
  const images=await Promise.all(["cam0","cam1"].map(async name=>{
    const im=new Image();im.src=new URL(name+".png",base);await im.decode();return im;
  }));
  const [left,right]=images;
  const {createView}=await import("./stereo-render.js");
  const depths=new Uint16Array(buffer), scores=new Float32Array(curves);
  const scene=createView(root,data,images,depths,bearing);
  let mode=0, index=4, ids, az=-.15, tilt=.27, zoom=1;
  let offset=0, range=1, pixel=.5, yaw=.1, baseline=1, result, samples, selected;
  const actual=()=>points[index].slice(4,7);
  let picks=[], playback=null, timer;
  const play=$("[data-play]"), timeline=$(".sweep-player input"), caption=$(".sweep-status");
  const curve=$(".sweep-curve"), chart=curve.getContext("2d");
  function pause() {
    clearInterval(timer);timer=null;
    play.textContent=playback ? "▶ Resume" : "▶ Play sweep";
  }
  function stop(){
    playback=null;pause();timeline.value=0;curve.hidden=true;
    caption.textContent="Follow a pixel from the left image to the reconstructed room.";
  }
  function seek(step) {
    if(mode!==1)configure(1);
    timeline.value=step;
    const row=points[index], px=row[0]+512*row[1];
    $("[data-layer]").value="points";
    const costs=scores.subarray(index*96,index*96+96);
    const best=costs.indexOf(Math.min(...costs));
    const final=depths[px]/1000;
    const k=Math.min(95,Math.max(0,step-15));
    const trial=1/(1/8+k*(1/.4-1/8)/95);
    const phase=step<15?"image":step<111?"scan":"build";
    const move=Math.min(1,Math.max(0,(step-8)/28));
    const back=Math.max(0,(step-111)/34);
    const ease=(1-Math.cos(Math.PI*move))/2*(1+Math.cos(Math.PI*back))/2;
    zoom=1-.85*ease;
    az=-.15-.33*ease;
    tilt=.27+.04*ease;
    playback={phase,reveal:Math.max(0,(step-111)/34)};
    range=phase==="image" ? .046 : phase==="scan" ? trial : final||norm(actual());
    const slider=$(".rig-controls input");
    slider.parentElement.hidden=phase==="image";
    slider.value=Math.max(.4,range);slider.nextElementSibling.textContent=fmt(range,3)+" m";
    curve.hidden=phase==="image";
    chart.clearRect(0,0,800,70);
    const peak=Math.max(1,...costs.filter(Number.isFinite));
    costs.forEach((v,i)=>{
      const height=Number.isFinite(v)?3+v/peak*62:1;
      chart.fillStyle=i===k && phase==="scan"?"#ffb951":i===best && phase==="build"?"#85ffb0":i<=k?"#59c3dc":"#314656";
      chart.fillRect(i*8.33,68-height,6,height);
    });
    if(phase==="image")caption.textContent="1 / 3   Unproject the selected left pixel onto its camera sphere.";
    if(phase==="scan")caption.textContent="2 / 3   Test "+(k+1)+" of 96 · "+fmt(trial,3)+" m · "+(Number.isFinite(costs[k])?"cost "+fmt(costs[k])+" · lower is better":"outside right view");
    if(phase==="build")caption.textContent="3 / 3   "+(final?"Filtered range "+fmt(final,3)+" m":"No dense estimate here · showing tracked point")+" · reveal accepted points near to far.";
    update();
    if(step===145){
      pause();play.textContent="▶ Replay";
      caption.textContent=final?"Dense estimate "+fmt(final,3)+" m · compare with the pink tracked point.":"No dense estimate at this pixel. The pink point is the feature track.";
    }
  }
  function begin(){
    if(timer){pause();return;}
    if(!playback || +timeline.value===145)seek(0);
    play.textContent="Ⅱ Pause";
    timer=setInterval(()=>{
      if(!root.isConnected){pause();return;}
      seek(+timeline.value+1);
    },90);
  }
  play.onclick=begin;
  timeline.oninput=()=>{const step=+timeline.value;pause();seek(step);if(step!==145)pause();};
  $("[data-rewind]").onclick=()=>{pause();seek(0);pause();};
  function render() {
    if(!selected)return;
    picks=scene.draw({mode,selected,result,samples,actual:actual(),ids,angle:az,elevation:tilt,zoom,playback});
    $(".rig-caption").textContent=Math.round(scene.count*(playback?.reveal??1)).toLocaleString("en-US")+" ranges · drag to orbit";
  }

  function drawImage(canvas,im,uv,predicted,side) {
    const g=canvas.getContext("2d");g.drawImage(im,0,0);
    const color=side ? gold : blue;
    g.fillStyle=color;
    for(const i of ids) {
      const p=points[i], j=side?2:0;
      g.fillRect(p[j]-1,p[j+1]-1,2.5,2.5);
    }
    if(side && mode===1) {
      g.strokeStyle=gold;g.lineWidth=2;g.beginPath();
      for(let i=0;i<=90;i++)g.lineTo(...project(K,rotate(R,sub(scale(bearing(L,points[index]),.4*20**(i/90)),C))));
      g.stroke();
    }
    g.beginPath();g.arc(...uv,11,0,2*Math.PI);g.lineWidth=5;g.strokeStyle="#091422";g.stroke();
    g.lineWidth=3;g.strokeStyle=color;g.stroke();
    g.fillStyle="#fff";g.fillRect(predicted[0]-3,predicted[1]-3,6,6);
    // A magnified crop makes subpixel residuals visible on an unaltered source.
    const x=uv[0]>260?10:362,y=uv[1]>260?10:362;
    canvas.dataset.inset=[x,y].join(",");
    g.fillStyle="#0b1925";g.fillRect(x-2,y-2,144,144);
    g.drawImage(im,uv[0]-6.5,uv[1]-6.5,14,14,x,y,140,140);
    g.beginPath();g.moveTo(x+56,y+70);g.lineTo(x+84,y+70);
    g.moveTo(x+70,y+56);g.lineTo(x+70,y+84);g.lineWidth=6;g.strokeStyle="#071421";g.stroke();g.strokeStyle=color;g.lineWidth=3;g.stroke();
    g.strokeStyle="white";g.beginPath();g.arc(x+70+10*(predicted[0]-uv[0]),y+70+10*(predicted[1]-uv[1]),7,0,Math.PI*2);g.strokeStyle="#071421";g.lineWidth=5;g.stroke();g.strokeStyle="white";g.lineWidth=2;g.stroke();
  }
  function update() {
    const row=points[index], uv=row.slice(0,2), target=row.slice(2,4);
    const l=bearing(L,uv), r=rotate(inv,bearing(K,[target[0]+offset,target[1]]));
    result=intersect(l,r,C);
    selected=mode===1 ? scale(l,range) : mode===0 && result ? result.point : actual();
    const observed=target;
    const predicted=project(K,rotate(R,sub(selected,C)));
    $(".patch-pair").hidden=playback?.phase!=="scan";
    if(playback?.phase==="scan"){
      $(".patch-pair").querySelectorAll("canvas").forEach((canvas,i)=>{
        const [u,v]=i?predicted:uv;
        const g=canvas.getContext("2d");
        g.clearRect(0,0,84,84);
        g.imageSmoothingEnabled=false;
        g.drawImage(i?right:left,u-3,v-3,7,7,0,0,84,84);
        g.strokeStyle=i?gold:blue;g.strokeRect(36,36,12,12);
      });
    }
    drawImage(pair[0],left,uv,project(L,selected),false);
    drawImage(pair[1],right,observed,predicted,true);
    const names=root.querySelectorAll(".rig-pair span");
    names[0].textContent="Left · "+uv.join(", ");
    names[1].textContent="Right · "+observed.map(v=>fmt(v,1)).join(", ");
    let values=[["Range",fmt(norm(selected),3)+" m"],["Forward",fmt(selected[2],3)+" m"],
      ["Ray gap",result ? fmt(result.gap*1000,1)+" mm":"No intersection"]];
    if(mode===0 && !result) {
      result={a:scale(l,3),b:add(C,scale(r,3))};
      values=[["Match","Diverging"],["Point","Original"],["Gap","Unavailable"]];
    }
    if(mode===1) values=[["Trial",fmt(range)+" m"],["Tracked",fmt(norm(actual()))+" m"],
      ["Pixel miss",fmt(norm(sub(predicted,target)))+" px"]];
    if(playback?.phase==="build")values[0]=["Dense",depths[row[0]+512*row[1]]?fmt(range,3)+" m":"Rejected"];
    if(playback?.phase==="image") values=[["Left pixel",uv.join(", ")],["Bearing","Unit ray"],["Range","Unknown"]];
    if(mode===2) {
      samples=sensitivity(data,row,pixel,yaw,baseline);
      const lengths=samples.points.map(norm);
      values=[["Shortest",fmt(Math.min(...lengths),3)+" m"],["Longest",fmt(Math.max(...lengths),3)+" m"],
        ["Rejected",samples.rejected+" / 81"]];
    }
    $(".rig-values").innerHTML=values.map(([name,value])=>`<span>${name}<strong>${value}</strong></span>`).join("");
    render();
  }
  function configure(next) {
    stop();mode=next;offset=0;
    ids=points.map((_,i)=>i);
    if(!ids.includes(index))index=ids[0];
    select.innerHTML=ids.map(i=>`<option value="${i}">Track ${i+1}</option>`).join("");
    select.value=index;
    buttons.forEach((button,i)=>button.setAttribute("aria-pressed",i===mode));
    const controls=$(".rig-controls"); controls.replaceChildren();
    function slider(name,min,max,step,value,unit,set) {
      const label=document.createElement("label");
      label.innerHTML=`<span>${name}</span><input type="range" min="${min}" max="${max}" step="${step}" value="${value}"><b></b>`;
      const input=label.querySelector("input"), out=label.querySelector("b");
      out.textContent=input.value+unit;
      input.oninput=()=>{stop();out.textContent=input.value+unit;set(+input.value);update();};
      controls.append(label);
    }
    if(mode===0) slider("Right offset",-4,4,.1,0," px",v=>offset=v);
    if(mode===1) {
      range=norm(actual());
      slider("Trial range",.4,8,.001,range," m",v=>range=v);
    }
    if(mode===2) {
      slider("Pixel ±",0,2,.05,pixel," px",v=>pixel=v);
      slider("Yaw ±",0,.5,.01,yaw,"°",v=>yaw=v);
      slider("Baseline ±",0,5,.1,baseline," mm",v=>baseline=v);
    }
    $(".rig-help").textContent=[
      "Pick a cyan landmark in the room or a dot in either image. Shift the right observation and watch the closest point between the rays move. The colored cross keeps the original match. White marks its new reprojection.",
      "Slide along the left ray. Follow the white prediction on the right image. The pink point marks the original triangulation.",
      "Pink points show 81 perturbation trials. The displayed range spans the accepted trials only. Diverging or parallel rays are rejected.",

    ][mode];
    update();
  }
  function choose(i) {index=i;configure(mode);}
  buttons.forEach((btn,i)=>btn.onclick=()=>configure(i));
  select.onchange=()=>choose(+select.value);
  root.querySelectorAll(".rig-select button").forEach((button,i)=>button.onclick=()=>choose(ids[(select.selectedIndex+(i?1:-1)+ids.length)%ids.length]));
  pair.forEach((canvas,i)=>canvas.onclick=e=>{
    const box=canvas.getBoundingClientRect(),j=i?2:0;
    const p=[(e.clientX-box.left)*512/box.width,(e.clientY-box.top)*512/box.height];
    const [x,y]=canvas.dataset.inset.split(",").map(Number);
    if(p[0]>=x && p[0]<=x+140 && p[1]>=y && p[1]<=y+140)return;
    const distance=n=>norm(sub(points[n].slice(j,j+2),p));
    choose(ids.reduce((a,b)=>distance(a)<distance(b)?a:b));
  });
  let drag,start;
  stage.onpointerdown=e=>{stage.setPointerCapture(e.pointerId);start=drag=[e.clientX,e.clientY];};
  stage.onpointerup=e=>{
    if(!start || Math.hypot(e.clientX-start[0],e.clientY-start[1])>4)return;
    let nearest=15, id;
    for(const [i,[x,y]] of picks){
      const dist=Math.hypot(x-e.offsetX,y-e.offsetY);
      if(dist<nearest){nearest=dist;id=i;}
    }
    if(id!==undefined) choose(id);
  };
  stage.onlostpointercapture=()=>{drag=null;};
  stage.onpointermove=e=>{
    if(!drag)return;
    az+=(e.clientX-drag[0])*.009;tilt+=(e.clientY-drag[1])*.009;
    drag=[e.clientX,e.clientY];render();
  };
  stage.onkeydown=e=>{
    if(!e.key.startsWith("Arrow"))return;
    e.preventDefault();az+=e.key==="ArrowLeft"?-.1:e.key==="ArrowRight"?.1:0;
    tilt+=e.key==="ArrowUp"?.1:e.key==="ArrowDown"?-.1:0;render();
  };
  root.querySelectorAll(".rig-zoom button").forEach((btn,i)=>btn.onclick=()=>{
    zoom=Math.max(.04,Math.min(1.6,zoom*(i? .8:1.25)));
    render();
  });
  $("[data-home]").onclick=()=>{configure(0);az=-.15;tilt=.27;zoom=1;render();};
  $("[data-facing]").onclick=()=>{az=-.12;tilt=.15;zoom=1.38;render();};
  $("[data-profile]").onclick=()=>{az=-.5;tilt=.32;zoom=.09;render();};
  $("[data-layer]").onchange=()=>{if(playback)configure(mode);render();};
  $("[data-full]").onclick=()=>document.fullscreenElement?document.exitFullscreen():root.requestFullscreen();
  $("[data-tracks]").onchange=render;
  new ResizeObserver(render).observe(stage);
  configure(0);
}
if(typeof document!=="undefined") document$.subscribe(()=>{
  document.querySelectorAll("[data-space]:empty").forEach(root=>mount(root).catch(e=>{
    root.textContent="Stereo data unavailable. Reload the page to retry.";console.error(e);
  }));
});
