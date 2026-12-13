// Measured experiments for NFR-DOCS-001. Heavy viewers start on demand.
const base=new URL("../assets/",import.meta.url);
const cyan="#62eddf", amber="#ffd067", pink="#ff7992", white="#f2f7fa", ink="#102333";
const data=async file=>{
  const r=await fetch(new URL(file,base));
  if(!r.ok)throw Error(file);
  return r.json();
};
async function photo(file){
  const im=new Image();
  im.src=new URL(file,base);
  await im.decode();
  return im;
}
const norm=a=>Math.hypot(...a);
const sub=(a,b)=>a.map((v,i)=>v-b[i]);
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const trans=A=>A[0].map((_,i)=>A.map(row=>row[i]));
const apply=(T,p)=>T.slice(0,3).map(row=>dot(p,row)+row[3]);
const origin=T=>T.slice(0,3).map(row=>row[3]);
const rotation=T=>T.slice(0,3).map(row=>row.slice(0,3));
const axes=[[1,0,0],[0,1,0],[0,0,1]];
function median(values){
  const a=values.slice().sort((a,b)=>a-b),n=a.length;
  return (a[Math.floor(n/2)]+a[Math.floor((n-1)/2)])/2;
}
function line(g,points,color,width=2){
  g.beginPath();points.forEach(p=>g.lineTo(...p));g.strokeStyle=color;g.lineWidth=width;g.stroke();
}
function circle(g,p,color,r=5,solid=true){
  g.beginPath();g.arc(...p,r,0,2*Math.PI);
  g.fillStyle=g.strokeStyle=color;g.lineWidth=2;
  if(solid)g.fill();else g.stroke();
}
function text(g,p,s,color=white,size=22){
  g.font="600 "+size+"px system-ui";g.textAlign="center";g.lineWidth=4;
  g.strokeStyle=ink;g.strokeText(s,...p);g.fillStyle=color;g.fillText(s,...p);
}
function setup(root,controls,scene,caption){
  root.innerHTML='<div class="field-tools">'+controls+'</div>'+scene+
    '<output aria-live="polite"></output><div class="field-note">'+caption+'</div>';
  return {
    select:root.querySelector("select"),slider:root.querySelector("input"),
    ctx:[...root.querySelectorAll("canvas")].map(c=>c.getContext("2d")),
    report:(...rows)=>root.querySelector("output").innerHTML=rows.map(([label,v])=>
      '<div>'+label+'<strong>'+v+'</strong></div>').join("")
  };
}
const menu=(name,items)=>'<label>'+name+' <select>'+items.map(n=>'<option>'+n+'</option>').join("")+'</select></label>';
const range=(label,max,v)=>'<label>'+label+' <input type="range" min="0" max="'+max+'" value="'+v+'"></label>';
const canvas=(label,w=800,h=410)=>'<canvas width="'+w+'" height="'+h+'" aria-label="'+label+'"></canvas>';
const pair='<div class="field-pair">'+canvas("First photograph",512,512)+canvas("Second photograph",512,512)+'</div>';
const credit=' <a href="https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset">TUM-VI · Schubert et al.</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>';
// Orthographic inspection. Only the observer moves. Units are metres.
function orbit(g,draw,azimuth=-.58,elevation=.38,height=245){
  const el=g.canvas;
  el.tabIndex=0;
  let a=azimuth,b=elevation,drag;
  el.onpointerdown=e=>{el.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY];};
  el.onlostpointercapture=()=>{drag=null;};
  const turn=(u,v)=>{a+=u;b=Math.max(-1.4,Math.min(1.4,b+v));draw();};
  el.onpointermove=e=>{
    if(!drag)return;
    turn((e.clientX-drag[0])*.01,(e.clientY-drag[1])*.01);
    drag=[e.clientX,e.clientY];
  };
  el.onkeydown=e=>{
    if(!e.key.startsWith("Arrow"))return;
    e.preventDefault();turn(e.key==="ArrowLeft"?-.12:e.key==="ArrowRight"?.12:0,
      e.key==="ArrowUp"?-.12:e.key==="ArrowDown"?.12:0);
  };
  return (points,step)=>{
    const u=[Math.cos(a),0,Math.sin(a)],v=[Math.sin(a)*Math.sin(b),Math.cos(b),-Math.cos(a)*Math.sin(b)];
    const bounds=[u,v].map(d=>points.map(p=>dot(p,d)));
    const centers=bounds.map(xs=>(Math.min(...xs)+Math.max(...xs))/2);
    const widths=bounds.map(xs=>Math.max(...xs)-Math.min(...xs));
    const k=Math.min(610/Math.max(.25,widths[0]),height/Math.max(.25,widths[1]));
    const screen=p=>[400+k*(dot(p,u)-centers[0]),210+k*(dot(p,v)-centers[1])];
    g.fillStyle=ink;g.fillRect(0,0,800,410);
    for(let j=-8;j<=8;j++)for(const axis of [0,2]){
      const ends=[-8,8].map(i=>screen(axis?[j*step,0,i*step]:[i*step,0,j*step]));
      line(g,ends,"#233a4d",1);
    }
    function frame(p,B=axes){
      const s=screen(p);
      B.forEach((dir,i)=>{
        const dx=dot(dir,u),dy=dot(dir,v),color=["#ff8185","#88ea99","#70baff"][i];
        line(g,[s,[s[0]+50*dx,s[1]+50*dy]],color,4);
        text(g,[s[0]+65*dx,s[1]+65*dy+6],"XYZ"[i],color);
      });
      circle(g,s,white);
    }
    text(g,[400,30],"Drag or use arrows   ·   grid "+step+" m",white,18);
    return {screen,frame};
  };
}

async function grid(root,kind){
  const {frames,corners,transform}=await data("field/grid.json");
  const {select,slider,ctx,report}=setup(root,menu("Pair",frames.map(x=>x.frame))+
    menu("Detections",["Combined 1×, 2×, 3×","Native only"])+range("Tag ID",35,12),
    pair+canvas("Calibrated pair and AprilGrid in left camera coordinates"),
    "Left and right · teal tags found at native scale · gold recovered by scaling · pink selected tag. The 3D board uses the combined left fit throughout. The right center uses the published transform. "+credit);
  const scale=root.querySelectorAll("select")[1];
  if(kind==="detect")scale.selectedIndex=1;
  if(kind==="extrinsics")select.selectedIndex=1;
  const images=await Promise.all(frames.flatMap(f=>[0,1].map(i=>photo("field/"+f.frame+"-cam"+i+".png"))));
  const right=trans(rotation(transform)).map(row=>-dot(row,origin(transform)));
  const project=orbit(ctx[2],draw);
  function draw(){
    const j=select.selectedIndex,f=frames[j],id=+slider.value;
    const visible=f.views.map(view=>scale.selectedIndex?view.native:view.ids);
    f.views.forEach((view,i)=>{
      const g=ctx[i];g.drawImage(images[2*j+i],0,0);
      for(const tag of visible[i]){
        const k=4*view.ids.indexOf(tag),ps=view.uv.slice(k,k+4);
        line(g,[...ps,ps[0]],tag===id?pink:view.native.includes(tag)?cyan:amber,tag===id?4:2);
        if(tag===id)text(g,[ps[0][0],ps[0][1]+23],id,pink);
      }
      text(g,[256,490],(i?"Right":"Left")+"   "+visible[i].length+" / 36");
      g.canvas.onclick=e=>{
        const rect=g.canvas.getBoundingClientRect();
        const dist=view.uv.map(([x,y])=>Math.hypot(x-512*e.offsetX/rect.width,y-512*e.offsetY/rect.height));
        slider.value=view.ids[Math.floor(dist.indexOf(Math.min(...dist))/4)];draw();
      };
    });
    const P=f.views[0].pose,board=corners.map(tag=>tag.map(p=>apply(P,p)));
    const O=[0,0,0],g=ctx[2],{screen,frame}=project([...board.flat(),O,right],.2);
    board.forEach((tag,t)=>{
      const ps=tag.map(screen);
      g.beginPath();ps.forEach(p=>g.lineTo(...p));g.closePath();
      g.fillStyle=t===id?pink:visible[0].includes(t)?(f.views[0].native.includes(t)?cyan:amber):"#375167";g.fill();
    });
    line(g,[screen(O),screen(right)],white,4);
    for(const [i,c] of [O,right].entries())if(visible[i].includes(id))
      line(g,[screen(c),screen(board[id][0])],i?amber:cyan,2);
    frame(O);frame(origin(P),trans(rotation(P)));circle(g,screen(right),amber,6);
    const view=f.views[0], errors=view.uv.map((p,k)=>norm(sub(p,view.predicted[k])));
    const d=norm(sub(apply(transform,origin(P)),origin(f.views[1].pose)));
    report(["Shared tags",visible[0].filter(t=>visible[1].includes(t)).length],
      ["Tag "+id,visible.map((list,i)=>list.includes(id)?(i?"R":"L"):"–").join(" / ")],
      ["Left fit · median",median(errors).toFixed(3)+" px"],["Origin mismatch",(1000*d).toFixed(1)+" mm"]);
  }
  root.oninput=draw;draw();
}

async function trajectory(root){
  const {select,slider,ctx,report}=setup(root,
    menu("Motion",["Out and back","Turn and cross"])+menu("View",["3D","From above","From the side"])+
    '<div class="vo-time"><button type="button">Play</button><input type="range" aria-label="Frame" min="0" max="80" value="40"><span></span></div>',
    canvas("Reference camera path in metres. Drag or use arrow keys to orbit.",1000,500)+
    '<div class="vo-key"><span>Start</span><span>Traveled</span><span>Camera now</span><span>Remaining</span></div>'+
    '<div class="vo-images"><span>First frame</span><span>Current frame</span></div>'+pair,
    "Room 1 · Left camera at 20 Hz. The grid follows the reference world axes with Z up. Drag the plot to orbit. The gold outline shows camera orientation. The dashed line measures displacement. Matching colors mark surviving tracks. White tails show the last half second. "+credit);
  const [plot,first,now]=ctx,el=plot.canvas,view=root.querySelectorAll("select")[1];
  const play=root.querySelector("button"),clock=root.querySelector(".vo-time span");
  const cache=new Map();
  let frames,sheet,centers,rotations,lengths,times,az,elev,drag,raf,preview,request=0;
  const vec=(M,v)=>M.map(row=>dot(row,v));
  const add=(a,b)=>a.map((x,i)=>x+b[i]);
  const timesBy=(a,s)=>a.map(x=>x*s);
  function stop(){
    cancelAnimationFrame(raf);raf=0;play.textContent="Play";
  }
  function reset(){
    az=view.selectedIndex===0?-.27:0;
    elev=[.58,Math.PI/2,0][view.selectedIndex];
    render();
  }
  async function load(){
    stop();
    const id=++request,n=select.selectedIndex?380:160;
    play.disabled=slider.disabled=true;
    if(!cache.has(n))cache.set(n,Promise.all([data("field/clip-"+n+".json"),photo("field/clip-"+n+".jpg")]));
    const [clip,image]=await cache.get(n);
    if(request!==id)return;
    frames=clip.frames;sheet=image;
    times=frames.map(f=>Number(BigInt(f.stamp)-BigInt(frames[0].stamp))/1e9);
    centers=frames.map(f=>vec(clip.basis,origin(f.pose)));
    rotations=frames.map(f=>trans(rotation(f.pose)).map(axis=>vec(clip.basis,axis)));
    lengths=[0];
    for(let j=1;j<centers.length;j++)lengths.push(lengths[j-1]+norm(sub(centers[j],centers[j-1])));
    preview=true;slider.value=40;play.disabled=slider.disabled=false;reset();
  }
  function scene(i){
    const g=plot,c=centers[i],basis=rotations[i];
    const u=[Math.cos(az),Math.sin(az),0],v=[-Math.sin(az)*Math.sin(elev),Math.cos(az)*Math.sin(elev),Math.cos(elev)];
    const project=p=>[dot(p,u),-dot(p,v)];
    const bounds=trans(centers.map(project)).map(a=>[Math.min(...a),Math.max(...a)]);
    const scale=Math.min(...bounds.map(([a,b],j)=>(j?398:812)/(b-a+.62)));
    const mid=bounds.map(([a,b])=>(a+b)/2);
    const screen=p=>sub(project(p),mid).map((x,j)=>(j?250:500)+scale*x);
    g.fillStyle="#0a1b29";g.fillRect(0,0,1000,500);
    g.lineCap=g.lineJoin="round";
    const segment=(a,b,color,w)=>line(g,[screen(a),screen(b)],color,w);
    for(let k=-16;k<=16;k++){
      const z=-.25;
      const color=k%4?"#193446":"#295065";
      segment([k/4,-4,z],[k/4,4,z],color,1.6);
      segment([-4,k/4,z],[4,k/4,z],color,1.6);
    }
    const path=centers.map(screen);
    line(g,path,"#081523",13);
    line(g,path,"#63788b",6);
    line(g,path.slice(0,i+1),cyan,7);
    for(const j of [20,40,60,80])circle(g,path[j],j<=i?cyan:"#94a8b6",6);
    circle(g,path[0],white,12,false);
    const label=add(path[0],[path[0][0]>500?67:-67,-76]);
    line(g,[path[0],add(label,[0,14])],"#b1c3cf",2);
    text(g,label,"Start",white,29);
    if(norm(sub(path[0],path[i]))>55){
      g.setLineDash([7,10]);
      line(g,[path[0],path[i]],"#e2edf8aa",3);
      g.setLineDash([]);
    }
    const at=(k,s)=>add(c,timesBy(basis[k],s));
    const rim=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([a,b])=>
      add(add(at(2,.22),timesBy(basis[0],.095*a)),timesBy(basis[1],.065*b)));
    g.beginPath();rim.forEach(p=>g.lineTo(...screen(p)));g.closePath();
    g.fillStyle="#ffc45355";g.fill();
    line(g,[...rim,rim[0]].map(screen),amber,3);
    rim.forEach(p=>segment(c,p,amber,2.5));
    const colors=["#ff838c","#8ce6ab","#79baff"];
    basis.forEach((_,j)=>segment(c,at(j,j===2?.32:.135),colors[j],5));
    circle(g,path[i],ink,14);circle(g,path[i],amber,10);
    // World axis compass. A projected axis normal to the screen becomes a dot.
    const center=[95,100];
    axes.forEach((a,j)=>{
      const d=project(a),b=norm(d)<.05?[-.85,.85]:timesBy(d,1/norm(d));
      const q=add(center,timesBy(d,47));
      line(g,[center,q],colors[j],4);circle(g,q,colors[j],5);
      text(g,add(q,timesBy(b,20)),"XYZ"[j],colors[j],26);
    });
    const width=scale*.25;
    line(g,[[40,448],[40,458],[40+width,458],[40+width,448]],white,3);
    text(g,[40+width/2,490],"25 cm",white,24);
    text(g,[848,41],"TUM-VI  /  ROOM 1","#abc4d1",24);
    text(g,[849,480],"Reference pose","#abc4d1",24);
  }
  function render(){
    if(!frames)return;
    const i=+slider.value,tracks=frames[i].tracks,ids=Object.keys(tracks);
    scene(i);
    clock.textContent=times[i].toFixed(2)+" s";
    for(const [g,j] of [[first,0],[now,i]]){
      g.drawImage(sheet,j%9*320,Math.floor(j/9)*320,320,320,0,0,512,512);
      for(const id of ids){
        const color="hsl("+Number(id)*137+" 98% 65%)";
        const p=frames[j].tracks[id];
        if(j){
          const tail=frames.slice(Math.max(0,j-10),j+1).map(f=>f.tracks[id]);
          line(g,tail,"#092133",5);line(g,tail,white,2);
        }
        circle(g,p,ink,8);circle(g,p,color,5);
      }
    }
    report(["Traveled",lengths[i].toFixed(2)+" m"],["From start",norm(centers[i]).toFixed(2)+" m"],
      ["Frame",i+" / 80"],["Tracks left",ids.length+" / "+Object.keys(frames[0].tracks).length]);
  }
  play.onclick=()=>{
    if(raf){stop();return;}
    if(preview||+slider.value===80)slider.value=0;
    preview=false;
    const start=performance.now()-times[+slider.value]*1000;
    play.textContent="Pause";
    function tick(t){
      if(!root.isConnected||!root.closest("details").open){stop();return;}
      let j=+slider.value;
      while(j<80 && times[j+1]*1000<=t-start)j++;
      slider.value=j;render();
      if(j===80)stop();else raf=requestAnimationFrame(tick);
    }
    raf=requestAnimationFrame(tick);
  };
  slider.oninput=()=>{preview=false;stop();render();};
  view.onchange=reset;
  select.onchange=()=>load().catch(()=>{stop();clock.textContent="Load failed";});
  el.tabIndex=0;
  const turn=(x,y)=>{if(!frames)return;az+=x;elev=Math.max(-1.56,Math.min(Math.PI/2,elev+y));scene(+slider.value);};
  el.onpointerdown=e=>{el.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY];};
  el.onlostpointercapture=()=>{drag=null;};
  el.onpointermove=e=>{
    if(!drag)return;
    turn((e.clientX-drag[0])*.009,(e.clientY-drag[1])*.009);
    drag=[e.clientX,e.clientY];
  };
  el.onkeydown=e=>{
    if(!e.key.startsWith("Arrow"))return;
    e.preventDefault();turn(e.key==="ArrowLeft"?-.1:e.key==="ArrowRight"?.1:0,
      e.key==="ArrowUp"?.1:e.key==="ArrowDown"?-.1:0);
  };
  await load();
}

async function motion(root,loop){
  const frames=await data("field/room.json");
  const {slider,ctx,report,select}=setup(root,range("Sample",frames.length-1,loop?28:8)+
    menu("Show",["Top 20 matches","Distance ≤ 25 bits","Distance ≤ 15 bits"]),
    pair+canvas("Reference camera trajectory and selected camera axes"),
    "Room 1 · first and selected left-camera images. Colors pair tentative ORB matches. The path uses the nearest reference IMU pose within 6 ms and the camera extrinsics. Lines connect 32 samples. Descriptor matches alone cannot confirm a revisit."+credit);
  const images=new Map();
  async function get(i){
    if(!images.has(i))images.set(i,photo("field/room-"+i+".jpg"));
    return images.get(i);
  }
  const first=await get(0),poses=frames.map(f=>origin(f.pose)),project=orbit(ctx[2],draw);
  let serial=0;
  async function draw(){
    const k=++serial,i=+slider.value,f=frames[i],image=await get(i);
    if(k!==serial)return;
    ctx[0].drawImage(first,0,0);ctx[1].drawImage(image,0,0);
    const pairs=f.matches.slice(0,20).filter(p=>p[4]<=[256,25,15][select.selectedIndex]);
    pairs.forEach((p,n)=>{
      for(const j of [0,1]){
        const pos=p.slice(2*j,2*j+2);
        circle(ctx[j],pos,ink,8);circle(ctx[j],pos,"hsl("+n*137+" 90% 68%)",5);
      }
    });
    const g=ctx[2],{screen,frame}=project(poses,.5);
    line(g,poses.map(screen),"#48657d",3);
    line(g,poses.slice(0,i+1).map(screen),cyan,4);
    poses.map(screen).forEach(p=>circle(g,p,white,3));
    circle(g,screen(poses[0]),cyan,8);circle(g,screen(poses[i]),amber,9);
    frame(poses[i],trans(rotation(f.pose)));
    text(g,[400,396],"First · teal     Current · gold",white,17);
    report(["Sample",i+" / 31"],["Elapsed",((BigInt(f.stamp)-BigInt(frames[0].stamp))/1000000n).toString()+" ms"],
      ["From start",norm(poses[i]).toFixed(2)+" m"],["Matches shown",pairs.length+" / 20"]);
  }
  root.oninput=draw;await draw();
}

async function loss(root){
  const [image,meta,trials]=await Promise.all([photo("test_image.jpg"),data("optics.json"),data("field/loss.json")]);
  const {slider,ctx,report,select}=setup(root,menu("Loss",["Least squares","Huber","Cauchy"])+
    range("Shift corner 1",trials.length-1,4),canvas("Measured and predicted board corners",900,580),
    "Frame 01 · gold observations, teal projections, pink injected shift. The pose is refitted at fixed intrinsics with a 1 px robust scale per coordinate. White vectors magnify misses on the 29 unmodified observations by 10×.");
  function draw(){
    const g=ctx[0],trial=trials[+slider.value],pred=trial[["linear","huber","cauchy"][select.selectedIndex]];
    const coords=meta.photos[0].keypoints_2d, pos=([x,y])=>[x-340,y-250];
    g.drawImage(image,-340,-250);
    const errors=pred.map((q,i)=>{
      const p=coords[i].slice();if(i===0)p[0]+=trial.offset;
      const diff=sub(q,p);
      line(g,[pos(p),pos(p.map((x,j)=>x+diff[j]*(i?10:1)))],white,2);
      circle(g,pos(p),i?amber:pink,5);circle(g,pos(q),cyan,9,false);
      return norm(diff);
    });
    report(["Injected",trial.offset+" px"],["Corner 1",errors[0].toFixed(2)+" px"],
      ["Other 29 · median",median(errors.slice(1)).toFixed(3)+" px"]);
  }
  root.oninput=draw;draw();
}

function links(root){
  const {select,ctx,report}=setup(root,menu("Recorded run",["Full capture","12 frames removed","One restored","Disconnected"]),
    canvas("Shared frames between five cameras",850,260),
    "Scenario 2 · recorded synthetic tutorial runs. Edge labels count synchronized views. The gate tests camera 4 relative to the reference. Pair uncertainty is a different quantity.");
  function draw(){
    const i=select.selectedIndex,g=ctx[0],n=[15,3,4,0][i];
    const x=[425,605,785,245,65];
    g.fillStyle=ink;g.fillRect(0,0,850,260);
    for(const [a,b,count] of [[0,1,15],[0,3,14],[1,2,15],[3,4,n]]){
      const c=count===0?pink:count<10?amber:cyan;
      g.setLineDash(count?[]:[7,6]);line(g,[[x[a],118],[x[b],118]],c,count?Math.sqrt(count)*2:2);
      g.setLineDash([]);text(g,[(x[a]+x[b])/2,97],count,c,24);
    }
    x.forEach((u,j)=>{circle(g,[u,118],j===0?cyan:white,32);text(g,[u,127],j,white,26);});
    text(g,[425,52],"Reference",cyan,22);
    text(g,[425,215],["All cameras connected","Camera 4 exceeds the pose limit","Camera 4 passes after recapture","Camera 4 has no path to camera 0"][i],white,23);
    report(["Pair 3–4",n+" shared"],["Pair σ",["0.0322°","0.0424°","0.0336°","Unknown"][i]],
      ["Decision",["Proceed","Caution","Proceed","Do not use"][i]]);
  }
  root.oninput=draw;draw();
}

async function lensTest(root,mesh){
  const [{lens,photos},image,{sourcePixel}]=await Promise.all([data("optics.json"),photo("test_image_96.jpg"),import("./board-lab.js")]);
  const {slider,ctx,select,report}=setup(root,mesh?
    menu("Grid step",["8 px","16 px","32 px","64 px","128 px"])+range("Output column",511,424):
    menu("Change",["Both focal scales","Axial shift","Blend weight","Horizontal principal point"])+range("Adjustment",20,15),
    canvas("Source sampling positions on the second photograph",960,540),mesh?
    "A 512-square virtual pinhole samples the photo at row 185. Gold is the exact source address. Teal is bilinear interpolation of the four surrounding map nodes. This isolates grid sampling before device quantization.":
    "Frame 02 · calibrated bearings held fixed. Gold marks measured pixels. Teal shows the simulated calibration. Move the slider to the middle to undo the change.");
  const g=ctx[0],frame=photos[1];
  const pos=p=>p.map(x=>(x+.5)/2);
  if(mesh) select.selectedIndex=3;
  function draw(){
    g.drawImage(image,0,0,960,540);
    if(mesh){
      const step=8*2**select.selectedIndex,u=+slider.value,v=185;
      const at=(x,y)=>sourcePixel(lens,[(x-255.5)/190,(y-255.5)/190,1]);
      for(let x=0;x<=512;x+=step)for(let y=0;y<=512;y+=step){
        const p=pos(at(x,y));
        if(y<512)line(g,[p,pos(at(x,y+step))],"#78d9ec88",1);
        if(x<512)line(g,[p,pos(at(x+step,y))],"#78d9ec88",1);
      }
      const a=u%step,b=v%step,exact=at(u,v),interp=[0,0];
      for(const i of [0,step])for(const j of [0,step]){
        const node=at(u-a+i,v-b+j);
        const w=(i?a:step-a)*(j?b:step-b)/step**2;
        node.forEach((n,k)=>interp[k]+=w*n);
        circle(g,pos(node),white,4);
      }
      circle(g,pos(exact),amber,5);circle(g,pos(interp),cyan,11,false);
      report(["Output pixel",u+", "+v],["Grid nodes",(512/step+1)**2],["Map error",norm(sub(exact,interp)).toFixed(3)+" px"]);
    }else{
      const delta=slider.value-10,temp={...lens};
      if(select.selectedIndex===0){temp.fx*=1+delta/100;temp.fy*=1+delta/100;}
      if(select.selectedIndex===1)temp.xi+=delta*.01;
      if(select.selectedIndex===2)temp.alpha+=delta*.01;
      if(select.selectedIndex===3)temp.cx+=delta*3;
      const gaps=frame.rays.map((d,i)=>{
        const p=frame.keypoints_2d[i],q=sourcePixel(temp,d);
        line(g,[pos(p),pos(q)],white,2);circle(g,pos(p),amber,4);circle(g,pos(q),cyan,7,false);
        return norm(sub(p,q));
      });
      const max=Math.max(...gaps);
      report(["Change",[delta+"%",(delta*.01).toFixed(2),(delta*.01).toFixed(2),3*delta+" px"][select.selectedIndex]],
        ["Median shift",median(gaps).toFixed(2)+" px"],["Largest shift",max.toFixed(2)+" px"]);
    }
  }
  root.oninput=draw;draw();
}

async function memory(root){
  const {slider,select,report}=setup(root,range("Live frames",63,7)+menu("Representation",["Grayscale · uint8","RGB · uint8","Two remap planes · float32"]),
    '<div class="field-memory"></div>',"Exact array payload for 1920 × 1080 pixels. Excludes Python objects, allocator overhead and temporary buffers. A heap release cannot reclaim arrays you still hold.");
  const draw=()=>{
    const n=1+Number(slider.value),bytes=1920*1080*[1,3,8][select.selectedIndex];
    root.querySelector(".field-memory").innerHTML=Array.from({length:64},(_,i)=>'<i style="opacity:'+(i<n?1:.12)+'"></i>').join("");
    report(["Live frames",n],["Bytes per frame",bytes.toLocaleString("en-US")],["Payload",(bytes*n/2**20).toFixed(2)+" MiB"]);
  };
  root.oninput=draw;draw();
}

async function fisheyeTrial(root){
  const [v,image]=await Promise.all([data("fisheye/view.json"),photo("fisheye/view.png")]);
  const fits=v.models.slice(1,4);
  const panel=(title,label)=>'<section><h4>'+title+'</h4>'+canvas(label,600,500)+'<p></p></section>';
  root.innerHTML='<div class="cv-controls"><button>Corner 27</button><button>Corner 43</button><button>Corner 0</button>'+
    range("All corners",v.uv.length-1,27)+'</div><div class="cv-proof">'+
    panel("Failed start","Left board detail with the direct fit boundary")+
    panel("Pass 1 · one term","Board after estimating one distortion coefficient")+
    panel("Pass 2 · four terms","Same board detail with the recovered boundary")+
    '</div><output aria-live="polite"></output>'+
    '<details><summary>Locate the corner in the full photograph and in 3D</summary>'+
    '<div class="field-pair cv-pair">'+canvas("Full TUM-VI photograph, tap a corner",512,512)+
    canvas("Board at its fitted pose in the left camera frame",800,410)+'</div>'+
    '<p>Drag to orbit the fitted board. The gold segment connects the camera to the selected board point. The grid spacing is 10 cm. '+credit+'</p></details>';
  const [left,first,right,im,space]=Array.from(root.querySelectorAll("canvas"),c=>c.getContext("2d"));
  const slider=root.querySelector("input"),buttons=root.querySelectorAll("button");
  const zero=[0,0,0],board=v.points.map(p=>apply(v.pose,p));
  const project=orbit(space,draw,.30,.23,195);
  const pick=(context,map)=>{
    context.canvas.onclick=e=>{
      const box=context.canvas.getBoundingClientRect();
      const x=(e.clientX-box.left)*context.canvas.width/box.width;
      const y=(e.clientY-box.top)*context.canvas.height/box.height;
      const errors=v.uv.map(p=>{const q=map(p);return Math.hypot(q[0]-x,q[1]-y);});
      slider.value=errors.indexOf(Math.min(...errors));draw();
    };
  };
  pick(im,p=>p);
  buttons.forEach((b,j)=>b.onclick=()=>{slider.value=[27,43,0][j];draw();});
  slider.oninput=draw;
  function draw(){
    const i=+slider.value,p=v.uv[i];
    slider.setAttribute("aria-valuetext","Corner "+i);
    buttons.forEach((b,j)=>b.setAttribute("aria-pressed",i===[27,43,0][j]));
    // Identical crop and scale for both fits. K has zero skew in each.
    const x=Math.max(0,p[0]-75),y=Math.max(0,p[1]-62.5);
    const map=q=>[4*(q[0]-x),4*(q[1]-y)];
    [left,first,right].forEach((g,j)=>{
      const m=fits[j],K=m.K,c=[K[0][2],K[1][2]],r=m.radius[i];
      const edge=map(c),outside=m.bad.includes(i);
      const gap=norm(sub(p,c))*Math.abs(1-m.peak/r);
      g.drawImage(image,x,y,150,125,0,0,600,500);
      g.beginPath();g.rect(0,0,600,500);
      g.ellipse(...edge,4*K[0][0]*m.peak,4*K[1][1]*m.peak,0,0,Math.PI*2);
      g.fillStyle="rgba(157,32,58,.52)";g.fill("evenodd");
      g.beginPath();g.ellipse(...edge,4*K[0][0]*m.peak,4*K[1][1]*m.peak,0,0,Math.PI*2);
      g.strokeStyle=white;g.lineWidth=4;g.stroke();
      v.uv.forEach((q,n)=>{
        if(m.bad.includes(n)){circle(g,map(q),ink,10);circle(g,map(q),pink,7);}
      });
      const point=map(p);
      circle(g,point,ink,19,false);g.lineWidth=5;g.strokeStyle=amber;g.stroke();
      circle(g,point,amber,4);
      const label=[Math.min(535,point[0]+100),Math.min(464,point[1]+60)];
      line(g,[[point[0]+17,point[1]+10],label],amber,3);
      text(g,label,"#"+i,amber,31);
      const info=g.canvas.nextElementSibling;
      info.innerHTML='<b>'+gap.toFixed(1)+' px '+(outside?'outside':'inside')+'</b><br>'+
        (128-m.bad.length)+' of 128 rays found<br>'+
        ['Fit stopped','Test RMS 0.5728 px','Test RMS 0.5679 px'][j];
      info.classList.toggle("cv-miss",outside);
      pick(g,map);
    });
    root.querySelector("output").textContent=fits[0].bad.includes(i)?
      "Corner "+i+" stays at the same pixel. Pass 1 recovers its direction. Pass 2 keeps it and improves the overall test error.":
      "All three estimates recover corner "+i+". Select 27 or 43 to see where the direct fit breaks down.";
    im.drawImage(image,0,0);im.strokeStyle=amber;im.lineWidth=3;im.strokeRect(x,y,150,125);
    circle(im,p,amber,8,false);
    const {screen,frame}=project([zero,...board],.1);
    for(let j=0;j<board.length;j+=4){
      space.beginPath();board.slice(j,j+4).forEach(q=>space.lineTo(...screen(q)));space.closePath();
      space.fillStyle=j===i-i%4?"#577887":"#26475a";space.fill();
      space.strokeStyle="#93b7c3";space.lineWidth=1;space.stroke();
    }
    frame(zero);
    line(space,[screen(zero),screen(board[i])],amber,3);
    circle(space,screen(board[i]),amber,6);
    text(space,[400,389],"Corner "+i+"  ·  "+norm(board[i]).toFixed(3)+" m",white,25);
  }
  draw();
}

// Horizontal section of the fitted TUM-VI left Mei camera. Only the angle is simulated.
async function meiSection(root){
  if(!root || root.dataset.ready)return;
  root.dataset.ready="loading";
  const image=await photo("fisheye/view.png");
  const model=JSON.parse(root.dataset.mei);
  const {xi,K,D}=model;
  root.innerHTML='<div class="mei-tools"><label>Simulated angle <input type="range" min="0" max="105" value="60" step="1"></label>'+
    [60,85,90,95].map(a=>'<button type="button">'+a+'°</button>').join("")+'</div>'+
    '<div class="mei-pair">'+canvas("Top view. Physical ray and shifted depth in sphere radii",540,500)+
    canvas("Fitted omnidirectional projection onto the TUM-VI left photograph",540,500)+'</div>'+
    '<output aria-live="polite"></output>';
  const [g,im]=Array.from(root.querySelectorAll("canvas"),c=>c.getContext("2d"));
  const slider=root.querySelector("input");
  const buttons=root.querySelectorAll("button");
  function draw(){
    const deg=Number(slider.value),a=deg*Math.PI/180;
    const x=Math.sin(a),z=deg===90?0:Math.cos(a),den=z+xi;
    const q=x/den, q2=q*q;
    const [k1,k2,p1,p2]=D;
    const xd=q*(1+k1*q2+k2*q2*q2)+3*p2*q2,yd=p1*q2;
    const u=K[0][0]*xd+K[0][1]*yd+K[0][2],v=K[1][1]*yd+K[1][2];
    buttons.forEach(b=>b.setAttribute("aria-pressed",b.textContent===deg+"°"));
    slider.setAttribute("aria-valuetext",deg+" degrees");
    const C=[202,223],R=151,S=[C[0],C[1]+xi*R],P=[C[0]+R*x,C[1]-R*z];
    g.fillStyle=ink;g.fillRect(0,0,540,500);
    text(g,[270,33],"Top view  ·  "+deg+"° to the right",white,25);
    circle(g,C,"#638396",R,false);
    line(g,[[202,412],[202,54]],"#70baff",2);
    line(g,[[29,223],[399,223]],"#ff8185",2);
    text(g,[126,65],"+Z forward","#96cbff",21);
    text(g,[415,256],"+X right","#ff9b99",21);
    g.setLineDash([5,6]);
    line(g,[P,[487,P[1]]],"#adc1ce");
    line(g,[S,[487,S[1]]],"#adc1ce");
    g.setLineDash([]);
    line(g,[S,P],cyan,3);
    line(g,[C,P],amber,5);
    line(g,[[475,P[1]],[487,P[1]],[487,S[1]],[475,S[1]]],cyan,4);
    circle(g,C,white,6);circle(g,P,amber,9);circle(g,S,cyan,7);
    text(g,[120,204],"Camera",white,22);
    text(g,[110,423],"Shifted center",cyan,21);
    text(g,[420,366],den.toFixed(3),cyan,24);
    text(g,[270,473],"Forward depth "+z.toFixed(3)+"   +   shift "+xi.toFixed(3),white,22);
    im.fillStyle=ink;im.fillRect(0,0,540,500);
    text(im,[270,33],"Predicted pixel  ·  left camera",white,25);
    const pos=(x,y)=>[16+x*.79,52+y*.79];
    im.drawImage(image,16,52,512*.79,512*.79);
    const p=pos(u,v);
    line(im,[pos(K[0][2],K[1][2]),p],amber,3);
    circle(im,pos(K[0][2],K[1][2]),white,5);
    circle(im,p,amber,10,false);circle(im,p,amber,4);
    text(im,[270,485],"Column "+u.toFixed(1)+"   ·   row "+v.toFixed(1),amber,23);
    const result=deg===90?"At 90° the ordinary division is undefined.":z<0?
      "The ray points right, but dividing by negative depth gives a leftward coordinate.":
      "The ray is in front of the camera.";
    root.querySelector("output").textContent=result+" The shifted depth is "+den.toFixed(3)+
      ". Column "+u.toFixed(1)+(u>=512?" is beyond the right edge of the 512-pixel photograph.":" lies inside the photograph.");
  }
  buttons.forEach(b=>b.onclick=()=>{slider.value=parseInt(b.textContent,10);draw();});
  slider.oninput=draw;draw();root.dataset.ready="true";
}

async function run(node){
  const kind=node.dataset.field;
  if(kind==="trajectory")return trajectory(node);
  if(kind==="fisheye-trial")return fisheyeTrial(node);
  if(kind==="links")return links(node);
  if(kind==="memory")return memory(node);
  if(kind==="grid"||kind==="detect"||kind==="extrinsics")return grid(node,kind);
  if(kind==="loss")return loss(node);
  if(kind==="mesh"||kind==="lens")return lensTest(node,kind==="mesh");
  if(kind==="loop"||kind==="motion")return motion(node,kind==="loop");
  if(["match","noise","sweep"].includes(kind)){
    const {mount}=await import("./stereo-space.js");
    node.dataset.space="";
    await mount(node);
    node.querySelectorAll(".rig-tabs button")[["match","sweep","noise"].indexOf(kind)].click();
    return;
  }
  if(kind==="overlap"){
    const {stereoLesson}=await import("./stereo-lab.js");
    node.dataset.sweep="";
    return stereoLesson(node);
  }
  const source=document.createElement("div");
  source.dataset.optics="ray";
  source.hidden=true;
  node.before(source);
  node.dataset.boardLab=kind==="mask"?"crop":kind==="pose"?"sphere":kind;
  await window.mountOptics(source);
  if(kind==="pose")node.querySelector(".pose-experiment").open=true;
  if(kind==="mask"){
    const select=node.querySelector(".crop-options select");
    select.selectedIndex=3;select.dispatchEvent(new Event("input"));
  }
}
document$.subscribe(()=>document.querySelectorAll("[data-field]").forEach(node=>{
  const parent=node.closest("details");
  function open(){
    if(!parent.open || node.dataset.ready)return;
    node.dataset.ready="loading";
    node.textContent="Loading the example…";
    run(node).then(()=>node.dataset.ready="true").catch(e=>{
      node.dataset.ready="error";
      node.textContent="Unable to load the example. The procedure and recorded results remain available.";
      console.warn(e);
    });
  }
  parent.addEventListener("toggle",open);
  open();
}));

document$.subscribe(()=>meiSection(document.querySelector("[data-mei]")));
