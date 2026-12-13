// Camera coordinates are right, down, forward. Only the orbit viewer changes basis.
const dot = (a,b) => a.reduce((sum,x,i) => sum + x*b[i], 0);
const mul = (a,k) => a.map(x => x*k);
const unit = a => mul(a, 1/Math.hypot(...a));
const cross = ([x,y,z],[u,v,w]) => [y*w-z*v,z*u-x*w,x*v-y*u];
const rotate = (R,p) => R.map(row => dot(row,p));
const transpose = R => R[0].map((_,i) => R.map(row => row[i]));

// Double Sphere inverse on the calibrated domain (ds_math.ds_unproject).
export function bearing(lens,[u,v]) {
  const {fx,fy,cx,cy,xi,alpha:a}=lens;
  const x=(u-cx)/fx,y=(v-cy)/fy,r2=x*x+y*y;
  const d=a*Math.sqrt(1-(2*a-1)*r2)+1-a;
  const z=(1-a*a*r2)/d;
  const k=(z*xi+Math.sqrt(z*z+(1-xi*xi)*r2))/(z*z+r2);
  if (!(d>1e-9 && Number.isFinite(k))) throw new RangeError("Outside calibrated domain");
  return unit([k*x,k*y,k*z-xi]);
}

// Only a source box and lens are needed. No pose or metric inputs.
export function virtualCamera(lens,box,margin,policy='angular') {
  const [l,t,r,b]=box;
  const z=bearing(lens,[(l+r)/2,(t+b)/2]);
  const right=cross([0,1,0],z);
  if (!(l<r && t<b && margin>=0 && margin<1 && Math.hypot(...right)>1e-8))
    throw new RangeError("Invalid box, margin or roll reference");
  const x=unit(right),R=[x,cross(z,x),z];
  const midpoints=[[(l+r)/2,t],[r,(t+b)/2],[(l+r)/2,b],[l,(t+b)/2]].map(p=>bearing(lens,p));
  if(midpoints.some(d=>dot(d,z)<=0))throw new RangeError("Midpoint behind virtual camera");
  const theta=Math.max(...midpoints.map(ray=>Math.acos(Math.max(-1,Math.min(1,dot(ray,z))))));
  const angularF=256/(1.2*Math.tan(Math.min(theta/1.1,75*Math.PI/180)));
  if(policy==="angular")return {R,f:angularF,box,theta,midpoints};
  let extent=0;
  if(policy==="edges")for(let side=0;side<4;side++) for(let i=0;i<64;i++){
    const k=i/64;
    const p=[[l+k*(r-l),t],[r,t+k*(b-t)],[r-k*(r-l),b],[l,b-k*(b-t)]][side];
    const [a,h,c]=rotate(R,bearing(lens,p));
    if(c<=0) throw new RangeError("Box crosses the virtual horizon");
    extent=Math.max(extent,Math.abs(a/c),Math.abs(h/c));
  }
  const projected=midpoints.map(d=>{
    const [u,v,w]=rotate(R,d);
    return [u/w,v/w];
  });
  const span=(i,j)=>Math.hypot(...projected[i].map((x,k)=>x-projected[j][k]));
  const spanF=512/Math.max(span(0,2),span(1,3));
  const f={angular:angularF,span:spanF,edges:255.5*(1-margin)/extent}[policy];
  return {R,f,extent,box,theta,midpoints};
}

export function observationBox(photo,index=-1) {
  const pixels=photo.keypoints_2d.filter((_,i)=>index<0 ||
    (Math.abs(i%6-index%6)<=1 && Math.abs(Math.floor(i/6)-Math.floor(index/6))<=1));
  const xs=pixels.map(p=>p[0]),ys=pixels.map(p=>p[1]);
  return [Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)];
}

export function lift(view,pixel,value,kind) {
  const q=[(pixel[0]-view.cx)/view.f,(pixel[1]-view.cy)/view.f,1];
  return rotate(view.inverse,mul(kind==="range"?unit(q):q,value));
}

export function representation(mode, lens, photo, balance, margin, index=-1, policy='angular', box=null) {
  const crop = mode === "crop";
  const width = crop ? 512 : 1920, height = crop ? 512 : 1080;
  const cx = crop ? 255.5 : 960, cy = crop ? 255.5 : 540;
  const camera = crop ? virtualCamera(lens,box||observationBox(photo,index),margin,policy) : {
    R:[[1,0,0],[0,1,0],[0,0,1]], f:(lens.fx+lens.fy)*.5*(.4+.4*balance)
  };
  const {R,f}=camera;
  const inverse = transpose(R);
  const flat = crop || mode === "plane";
  // The experimental ellipsoid has semi-axes 1, 0.72, 1.25.
  const [ax,ay,az] = mode === "ellipsoid" ? [1,.72,1.25] : [1,1,1];
  const angular = width / Math.PI;
  function surface(u,v) {
    if (flat) return rotate(inverse,[(u-cx)/f,(v-cy)/f,1]);
    const lon = (u-cx)/angular, lat = (v-cy)/angular;
    const cylinder = mode === "cylinder";
    const radius = cylinder ? 1 : Math.cos(lat);
    return [ax*radius*Math.sin(lon),ay*(cylinder ? lat : Math.sin(lat)),az*radius*Math.cos(lon)];
  }
  function pixel(ray) {
    const [x,y,z] = rotate(R,ray);
    if (flat) return [cx+f*x/z,cy+f*y/z];
    const h = Math.hypot(x/ax,z/az);
    return [cx+angular*Math.atan2(x/ax,z/az),
      cy+angular*(mode==="cylinder" ? y/h : Math.atan2(y/ay,h))];
  }
  return {...camera,surface,pixel,inverse,width,height,flat,cx,cy};
}

// A rotated crop can reach behind the source camera. Use the ds_math.py domain.
export function sourcePixel(lens,[x,y,z]) {
  const d1 = Math.hypot(x,y,z);
  const w1 = lens.alpha > .5 ? (1-lens.alpha)/lens.alpha : lens.alpha/(1-lens.alpha);
  const w2 = (w1+lens.xi)/Math.sqrt(2*w1*lens.xi+lens.xi*lens.xi+1);
  const z1 = z + lens.xi*d1;
  const d = lens.alpha*Math.hypot(x,y,z1)+(1-lens.alpha)*z1;
  if (z <= -w2*d1 || d <= 1e-8) return [-1,-1];
  return [lens.cx+lens.fx*x/d,lens.cy+lens.fy*y/d];
}

// The offset is a comparison pose, never an iteration of the solver.
export function poseTrial(photo,board,stage) {
  const {rotation,translation} = stage==="fit" ? photo : photo.pnp;
  const t = translation.slice();
  if (stage==="offset") t[0] += .15;
  const points = photo.rays.map((_,i) => rotation.map((row,k) => t[k]+board.square_size*
    (row[0]*(i%board.cols)+row[1]*Math.floor(i/board.cols))));
  return {rotation,translation:t,points};
}

function showResiduals(panel,source,photo,pose,lens,index,select) {
  const observed = photo.keypoints_2d;
  const predicted = pose.points.map(p=>sourcePixel(lens,p));
  const errors = predicted.map(([x,y],i)=>Math.hypot(x-observed[i][0],y-observed[i][1]));
  const [patch,detail] = panel.querySelectorAll("canvas");
  const xs = observed.map(p=>p[0]), ys = observed.map(p=>p[1]);
  const mid = a => (Math.min(...a)+Math.max(...a))/2;
  const span = Math.max(Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys))+280;
  function paint(canvas,cx,cy,width,all) {
    const g=canvas.getContext("2d"), scale=canvas.width/width;
    const screen=([x,y])=>[(x-cx)*scale+canvas.width/2,(y-cy)*scale+canvas.height/2];
    g.clearRect(0,0,canvas.width,canvas.height);
    g.drawImage(source,...screen([-.5,-.5]),source.width*scale,source.height*scale);
    for (const [i,p] of observed.entries()) {
      if (!all && i!==index) continue;
      const [x,y]=screen(p), [u,v]=screen(predicted[i]);
      const r=i===index?16:8;
      g.lineWidth=3;
      g.strokeStyle="#ff6e77";
      g.beginPath();g.moveTo(x,y);g.lineTo(u,v);g.stroke();
      g.strokeStyle="#46fff0";
      g.beginPath();g.arc(u,v,r,0,2*Math.PI);g.stroke();
      g.strokeStyle="#ffbf44";
      g.beginPath();g.moveTo(x-r,y);g.lineTo(x+r,y);g.moveTo(x,y-r);g.lineTo(x,y+r);g.stroke();
    }
    if (all) canvas.onclick = e => {
      const rect=canvas.getBoundingClientRect();
      const distances=observed.map(p=>{
        const [x,y]=screen(p);
        return Math.hypot(x-e.offsetX*canvas.width/rect.width,y-e.offsetY*canvas.height/rect.height);
      });
      select.selectedIndex=distances.indexOf(Math.min(...distances));
      select.dispatchEvent(new Event("change",{bubbles:true}));
    };
  }
  paint(patch,mid(xs),mid(ys),span,true);
  const p=observed[index], q=predicted[index];
  const width=Math.max(8,Math.ceil(errors[index]*1.6));
  paint(detail,(p[0]+q[0])/2,(p[1]+q[1])/2,width,false);
  const pair=a=>a.map(x=>x.toFixed(2)).join(", ");
  panel.querySelector(".pose-readout").textContent=[
    "Corner "+(index+1)+" · "+width+" px detail",
    "Measured (px)\n"+pair(p), "Projected (px)\n"+pair(q),
    "Miss       "+errors[index].toFixed(3)+" px",
    "All 30 RMS "+(Math.hypot(...errors)/Math.sqrt(errors.length)).toFixed(3)+" px",
    "Corner in camera (m)",pose.points[index].map(x=>x.toFixed(3)).join(", ")
  ].join("\n");
}

function remap(canvas, image, lens, view) {
  // Render a preview of the full raster. Retain the 512-square crop at native size.
  const w = canvas.width = view.width===512 ? 512 : 768;
  const h = canvas.height = w*view.height/view.width;
  const ctx = canvas.getContext("2d");
  const pixels = ctx.createImageData(w,h);
  for (let y=0,i=0;y<h;y++) {
    for (let x=0;x<w;x++,i+=4) {
      const ray = view.surface((x+.5)*view.width/w-.5,(y+.5)*view.height/h-.5);
      const [u,v] = sourcePixel(lens,ray);
      if (u<0 || v<0 || u>=lens.width-1 || v>=lens.height-1) continue;
      const a = Math.floor(u), b = Math.floor(v);
      const dx = u-a, dy = v-b;
      const j = 4*(a+b*lens.width), k = j+4*lens.width;
      for (let c=0;c<3;c++) {
        pixels.data[i+c] = (1-dy)*((1-dx)*image[j+c]+dx*image[j+c+4])
          +dy*((1-dx)*image[k+c]+dx*image[k+c+4]);
      }
      pixels.data[i+3] = 255;
    }
  }
  ctx.putImageData(pixels,0,0);
}

async function createScene(host) {
  const T = await import("https://cdn.jsdelivr.net/npm/three@0.169.0/build/three.module.min.js");
  const renderer = new T.WebGLRenderer({antialias:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio,2));
  renderer.setClearColor(0x101e2a);
  host.append(renderer.domElement);
  const scene = new T.Scene();
  const orbit = new T.OrthographicCamera(-1,1,1,-1,.01,20);
  const world = p => new T.Vector3(p[0],-p[1],-p[2]);
  const {axesLayer} = await import("./coordinate-axes.js");
  const axes = axesLayer(renderer.domElement,world);
  let frames=[];
  const focus = new T.Vector3(-.21,0,-.58);
  let yaw = -1.15, elevation = .44, zoom = 1;
  function render() {
    const aspect = host.clientWidth/host.clientHeight;
    const size = Math.max(1.05,1.38/aspect)/zoom;
    Object.assign(orbit,{left:-size*aspect,right:size*aspect,top:size,bottom:-size});
    orbit.updateProjectionMatrix();
    orbit.position.setFromSphericalCoords(5,Math.PI/2-elevation,yaw).add(focus);
    orbit.lookAt(focus);
    renderer.setSize(host.clientWidth,host.clientHeight,false);
    renderer.render(scene,orbit);
    axes(orbit,frames);
  }
  const grid = new T.GridHelper(5,25,0x476070,0x283c4c);
  grid.position.y = -.67;
  scene.add(grid);
  const group = new T.Group();
  scene.add(group);
  function line(points,color,opacity=1) {
    const geometry = new T.BufferGeometry().setFromPoints(points.map(world));
    group.add(new T.Line(geometry,new T.LineBasicMaterial({color,transparent:true,opacity})));
  }
  function marker(p,color) {
    const ball = new T.Mesh(new T.SphereGeometry(.016),new T.MeshBasicMaterial({color}));
    ball.position.copy(world(p));
    group.add(ball);
  }
  const origin = [0,0,0];
  function update(photo, selected, view, texture, board, original, lens, pose, probe) {
    for (const obj of group.children) {
      obj.geometry.dispose();
      obj.material.map?.dispose();
      obj.material.dispose();
    }
    group.clear();
    const positions = [], uv = [], indices = [];
    const scale = view.flat ? Math.min(.4,1.65*view.f/view.width) : .67;
    const point = (u,v) => mul(view.surface(u,v),scale);
    for (let j=0;j<=36;j++) for (let i=0;i<=64;i++) {
      const a = i/64,b = j/36;
      positions.push(...world(point(a*view.width-.5,b*view.height-.5)).toArray());
      uv.push(a,1-b);
      const k = j*65+i;
      if (i && j) indices.push(k-66,k-65,k,k-66,k,k-1);
    }
    const mesh = new T.BufferGeometry();
    mesh.setAttribute("position",new T.Float32BufferAttribute(positions,3));
    mesh.setAttribute("uv",new T.Float32BufferAttribute(uv,2));
    mesh.setIndex(indices);
    const map = new T.CanvasTexture(texture);
    map.colorSpace = T.SRGBColorSpace;
    const material = new T.MeshBasicMaterial({map,side:T.DoubleSide,transparent:true,opacity:.8,depthWrite:false});
    group.add(new T.Mesh(mesh,material));
    if(view.box){
      // Overlay the actual source patch on its ray sphere, behind the pinhole plane.
      const [left,top,right,bottom]=view.box;
      const xyz=[],uvs=[],triangles=[],vertices=[];
      for(let j=0;j<=24;j++) for(let i=0;i<=24;i++){
        const u=left+(right-left)*i/24,v=top+(bottom-top)*j/24;
        let vertex;
        try {vertex=mul(bearing(lens,[u,v]),.67);} catch {vertex=null;}
        vertices.push(vertex);
        xyz.push(...world(vertex||origin).toArray());
        uvs.push((u+.5)/lens.width,1-(v+.5)/lens.height);
        const n=j*25+i;
        if(i && j && [n-26,n-25,n,n-1].every(k=>vertices[k]))triangles.push(n-26,n-25,n,n-26,n,n-1);
      }
      const patch=new T.BufferGeometry();
      patch.setAttribute("position",new T.Float32BufferAttribute(xyz,3));
      patch.setAttribute("uv",new T.Float32BufferAttribute(uvs,2));
      patch.setIndex(triangles);
      const patchMap=new T.CanvasTexture(original);
      patchMap.colorSpace=T.SRGBColorSpace;
      group.add(new T.Mesh(patch,new T.MeshBasicMaterial({
        map:patchMap,side:T.DoubleSide,transparent:true,opacity:.58,depthWrite:false
      })));
      for(let i=0;i<24;i++) for(const [a,b] of [[i,i+1],[600+i,601+i],[25*i,25*i+25],[25*i+24,25*i+49]]){
        if(vertices[a] && vertices[b])line([vertices[a],vertices[b]],0x6ae8ff);
      }
      for(const ray of view.midpoints){
        line([origin,mul(ray,.67)],0x6ae8ff,.65);
        marker(mul(ray,.67),0x6ae8ff);
      }
      const corners=[[0,0],[511,0],[511,511],[0,511]].map(q=>point(...q));
      line([...corners,corners[0]],0xffbf56);
      corners.forEach(p=>line([origin,p],0xffbf56,.6));
      line([origin,mul(view.R[2],.78)],0x96baff);
    }
    // Measured lattice only. Do not infer the board's outer margin.
    const {cols,rows} = board;
    const points = pose.points;
    frames=[
      {name:"Camera",origin},
      {name:"Board",origin:pose.translation,directions:transpose(pose.rotation)}
    ];
    if(view.width===512) frames.push({name:"Crop",origin,directions:view.R,inset:true});
    // Texture the metric lattice by sampling the original calibrated photograph.
    const boardXYZ = [], boardUV = [], faces = [];
    for (let j=0;j<=24;j++) for (let i=0;i<=30;i++) {
      const at = model => model.rotation.map((row,k) => model.translation[k]+board.square_size*
        (row[0]*i*(cols-1)/30+row[1]*j*(rows-1)/24));
      const [u,v] = sourcePixel(lens,at(photo));
      boardXYZ.push(...world(at(pose)).toArray());
      boardUV.push((u+.5)/lens.width,1-(v+.5)/lens.height);
      const k = j*31+i;
      if (i && j) faces.push(k-32,k-31,k,k-32,k,k-1);
    }
    const lattice = new T.BufferGeometry();
    lattice.setAttribute("position",new T.Float32BufferAttribute(boardXYZ,3));
    lattice.setAttribute("uv",new T.Float32BufferAttribute(boardUV,2));
    lattice.setIndex(faces);
    const boardMap = new T.CanvasTexture(original);
    boardMap.colorSpace = T.SRGBColorSpace;
    group.add(new T.Mesh(lattice,new T.MeshBasicMaterial({
      map:boardMap,side:T.DoubleSide,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1
    })));
    for (let j=0;j<rows;j++) line(points.slice(j*cols,(j+1)*cols),0x6ff2ea);
    for (let i=0;i<cols;i++) line(points.filter((_,k)=>k%cols===i),0x6ff2ea);
    // End each observation at the closest point on its fixed bearing.
    photo.rays.forEach((ray,i)=>{
      const foot=mul(ray,dot(points[i],ray));
      if (i!==selected) line([origin,foot],0xffc14d,.15);
      line([foot,points[i]],0xff6e77,i===selected?1:.48);
    });
    marker(origin,0xffffff);
    const ray = photo.rays[selected];
    const q = view.pixel(ray);
    const onSurface = view.flat && dot(view.R[2],ray)<=0 ? origin : point(...q);
    const end = mul(ray,Math.max(Math.hypot(...points[selected]),onSurface===origin?0:Math.min(2,Math.hypot(...onSurface))));
    line([origin,end],0xffc14d);
    marker(points[selected],0x66fff0);
    if(probe){
      line([origin,probe],0xffc14d,.85);
      marker(probe,0xff65ac);
    }
    if (onSurface!==origin && q.every((a,i)=>a>=0 && a<[view.width,view.height][i])) marker(onSurface,0xffc14d);
    render();
  }
  let drag;
  host.onpointerdown = e => { host.setPointerCapture(e.pointerId); drag=[e.clientX,e.clientY]; };
  host.onlostpointercapture = () => { drag=null; };
  host.onpointermove = e => {
    if (!drag) return;
    yaw -= (e.clientX-drag[0])*.01;
    elevation = Math.max(-1.45,Math.min(1.45,elevation+(e.clientY-drag[1])*.01));
    drag = [e.clientX,e.clientY];
    render();
  };
  host.onkeydown = e => {
    if (!["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(e.key)) return;
    e.preventDefault();
    yaw += e.key==="ArrowLeft" ? -.12 : e.key==="ArrowRight" ? .12 : 0;
    elevation = Math.min(1.45,Math.max(-1.45,elevation+(e.key==="ArrowUp"?.1:e.key==="ArrowDown"?-.1:0)));
    render();
  };
  const resize = new ResizeObserver(render);
  resize.observe(host);
  return {update, reset() {yaw=-1.15;elevation=.44;zoom=1;render();},
    face() {yaw=.36;elevation=.34;render();},
    magnify(value) {zoom=value; render();}};
}

export async function mountBoard(root, data, assets) {
  const lab = document.querySelector("[data-board-lab]");
  if (!lab) return;
  const {lens,photos,board} = data;
  const [frame,corner] = root.querySelectorAll("select");
  lab.innerHTML = `
    <div class="lab-tools">
      <label>Representation <select>
        <option value="sphere">Sphere</option><option value="plane">Pinhole plane</option>
        <option value="cylinder">Cylinder</option><option value="ellipsoid">Ellipsoid</option>
        <option value="crop">Virtual crop</option></select></label>
      <label hidden>Balance <input type="range" min="0" max="1" step=".01" value=".5"><b></b></label>
      <label hidden>Margin <input type="range" min=".02" max=".45" step=".01" value=".15"><b></b></label>
    </div>
    <div class="lab-tools lab-picks"></div>
    <div class="orbit" role="group" tabindex="0" aria-label="Orbit the camera and fitted board with arrow keys or drag"></div>
    <div class="lab-tools"><span>Drag to orbit</span><label>Zoom <input type="range" min=".6" max="2.2" step=".05" value="1"></label><button>Reset view</button><button data-face>Front view</button></div>
    <div class="lab-tools ray-distance"><label>Simulated range <input type="range" min=".25" max="2" step=".01" value=".85"><b></b></label></div>
    <div class="lab-tools crop-options" hidden>
      <label>Source box <select><option>All corners</option><option>Selected neighborhood</option><option>Movable square</option><option>Invalid corner</option></select></label>
      <label>Framing <select><option value="angular">Angular size</option><option value="span">Midpoint spans</option><option value="edges">Edge coverage</option></select></label>
      <label>Lift using <select><option value="depth">Forward depth</option><option value="range">Range</option><option value="wrong">Mistake · depth as range</option></select></label>
    </div>
    <div class="lab-tools movable" hidden><label>Box width (px) <input type="range" min="80" max="500" value="240" step="10"><b></b></label><span>Drag on the source or focus it and use arrow keys</span></div>
    <div class="ray-numbers"></div>
    <div class="lab-pair">
      <figure><figcaption>Source · Double Sphere</figcaption><canvas width="960" height="540" aria-label="Source frame and selected corner"></canvas></figure>
      <figure><figcaption>Output</figcaption><div class="lab-raster"><canvas></canvas><i hidden></i></div></figure>
    </div>
    <div class="lab-output"><output></output></div>
    <div class="lab-tools" hidden data-resume><button>Return to the explanation ↑</button></div>
    <div class="lab-tools lab-save" hidden><button>Save crop PNG</button><button data-mask>Save validity mask</button><button>Save camera JSON</button></div>
    <details><summary>Inspect the camera transforms</summary><pre></pre></details>
    <details class="pose-experiment"><summary>Fit the board with PnP</summary>
    <section class="pose-panel">
      <div class="pose-controls" role="group" aria-label="Board pose in 3D">
        <button data-stage="offset">Offset +15 cm</button>
        <button data-stage="seed">Initial PnP</button>
        <button data-stage="fit" aria-pressed="true">Refined pose</button>
      </div>
      <div class="pose-patches">
        <canvas width="640" height="640" aria-label="Select a measured board corner"></canvas>
        <canvas width="320" height="320" aria-label="Selected corner reprojection detail"></canvas>
        <div class="pose-readout" aria-live="polite"></div>
      </div>
      <div class="pose-key">Select a corner in the photo · <span>＋ Measured</span> · <strong>○ Projected</strong></div>
    </section></details>`;
  const mode = lab.querySelector("select");
  mode.value=lab.dataset.boardLab || "sphere";
  const [balance,margin,zoom] = lab.querySelectorAll("input");
  const picks = lab.querySelector(".lab-picks");
  for (const original of [frame,corner]) {
    const label = original.parentElement.cloneNode(true);
    picks.append(label);
    const duplicate = label.querySelector("select");
    duplicate.onchange = () => {
      original.selectedIndex = duplicate.selectedIndex;
      original.dispatchEvent(new Event("change",{bubbles:true}));
    };
  }
  const range=lab.querySelector(".ray-distance input");
  const options=lab.querySelector(".crop-options");
  const [region,policy,liftMode]=options.querySelectorAll("select");
  const preview=lab.querySelector(".lab-pair canvas");
  const move=lab.querySelector(".movable"), size=move.querySelector("input");
  const center=[800,540];
  function moveTo(x,y){
    const half=+size.value/2;
    // Stay inside the calibrated disk for these two captures.
    center[0]=Math.min(1650-half,Math.max(240+half,x));
    center[1]=Math.min(1029-half,Math.max(50+half,y));
  }
  const movable=()=>mode.value==="crop" && region.selectedIndex===2;
  function reposition(e){
    if (!movable())return;
    const rect=preview.getBoundingClientRect();
    moveTo((e.clientX-rect.left)*lens.width/rect.width-.5,(e.clientY-rect.top)*lens.height/rect.height-.5);
    refresh();
  }
  preview.onpointerdown=e=>{
    if(movable()){preview.setPointerCapture(e.pointerId);reposition(e);}
  };
  preview.onpointermove=e=>{if(preview.hasPointerCapture(e.pointerId))reposition(e);};
  preview.onkeydown=e=>{
    if(!movable() || !e.key.startsWith("Arrow"))return;
    e.preventDefault();
    moveTo(center[0]+(e.key==="ArrowRight"?10:e.key==="ArrowLeft"?-10:0),
      center[1]+(e.key==="ArrowDown"?10:e.key==="ArrowUp"?-10:0));
    refresh();
  };
  const experiment=lab.querySelector(".pose-experiment");
  const save = lab.querySelector(".lab-save");
  const download = (name,url) => {
    const link = document.createElement("a");
    link.href=url;
    link.download=name;
    link.click();
  };
  const canvas = lab.querySelector(".lab-raster canvas");
  const panel = lab.querySelector(".pose-panel");
  let stage="fit";
  for (const button of panel.querySelectorAll("button")) button.onclick=()=>{
    stage=button.dataset.stage;
    for (const b of panel.querySelectorAll("button")) b.setAttribute("aria-pressed",String(b===button));
    refresh();
  };
  const host = lab.querySelector(".orbit");
  const source = document.createElement("canvas");
  source.width=lens.width;source.height=lens.height;
  const ctx = source.getContext("2d",{willReadFrequently:true});
  let scene, active, image, version=0, lastKey;
  const format = a => a.map(x=>x.toFixed(4)).join("   ");
  async function draw() {
    const serial = ++version;
    const photo = photos[frame.selectedIndex], index = corner.selectedIndex;
    if (active !== photo) {
      const img = new Image();
      img.src = new URL(photo.file,assets);
      await img.decode();
      if (serial!==version) return;
      ctx.drawImage(img,0,0);
      image=ctx.getImageData(0,0,lens.width,lens.height).data;
      active=photo;
    }
    const selectors = picks.querySelectorAll("select");
    selectors[0].selectedIndex = frame.selectedIndex;
    selectors[1].selectedIndex = corner.selectedIndex;
    balance.parentNode.hidden = mode.value!=="plane";
    for (const slider of [balance,margin]) slider.nextElementSibling.textContent=slider.value;
    const crop=mode.value==="crop";
    const boxIndex=crop && region.selectedIndex ? index : -1;
    options.hidden=!crop;
    range.closest("div").hidden=crop || experiment.open;
    range.nextElementSibling.textContent=(+range.value).toFixed(2)+" m";
    move.hidden=!movable();
    size.nextElementSibling.textContent=size.value;
    preview.tabIndex=movable()?0:-1;
    preview.style.touchAction=movable()?"none":"auto";
    moveTo(...center);
    const half=+size.value/2, [x,y]=center;
    const peripheral=crop && region.selectedIndex===3;
    policy.options[2].disabled=peripheral;
    if(peripheral && policy.value==="edges")policy.value="angular";
    margin.parentNode.hidden=!crop || policy.value!=="edges";
    const box=peripheral?[100,120,500,520]:movable()?[x-half,y-half,x+half,y+half]:null;
    const view = representation(mode.value,lens,photo,+balance.value,+margin.value,boxIndex,policy.value,box);
    const key = [photo.file,mode.value,balance.value,margin.value,boxIndex,policy.value,box].join("/");
    if (key!==lastKey) {remap(canvas,image,lens,view);lastKey=key;}
    save.hidden = mode.value!=="crop";
    if (!save.hidden) {
      const name = photo.file.replace(".jpg","-virtual");
      save.firstElementChild.onclick = () => download(name+".png",canvas.toDataURL());
      save.querySelector("[data-mask]").onclick=()=>{
        const mask=document.createElement("canvas");
        mask.width=mask.height=512;
        const g=mask.getContext("2d");
        const bytes=canvas.getContext("2d").getImageData(0,0,512,512);
        for(let i=0;i<bytes.data.length;i+=4){
          bytes.data.fill(bytes.data[i+3],i,i+3);
          bytes.data[i+3]=255;
        }
        g.putImageData(bytes,0,0);
        download(name+"-valid.png",mask.toDataURL());
      };
      const metadata = {
        source:photo.file, source_model:"double_sphere", source_box_ltrb:view.box, framing:policy.value, margin:policy.value==="edges"?+margin.value:null, source_intrinsics:lens, size:[512,512], model:"pinhole",
        K:[[view.f,0,view.cx],[0,view.f,view.cy],[0,0,1]],
        R_virtual_from_source:view.R, R_source_from_virtual:view.inverse,
        translation_m:[0,0,0], axes:"right, down, forward", pixel_centers:"integer",
        missing_samples:"transparent"
      };
      save.lastElementChild.onclick = () => download(name+".json",
        "data:application/json,"+encodeURIComponent(JSON.stringify(metadata,null,2)));
    }
    const [u,v] = view.pixel(photo.rays[index]);
    const visible = (!view.flat || dot(view.R[2],photo.rays[index])>0) && u>=0 && u<view.width && v>=0 && v<view.height;
    const marker = lab.querySelector("i");
    marker.hidden = !visible;
    marker.style.left = (u+.5)*100/view.width+"%";
    marker.style.top = (v+.5)*100/view.height+"%";
    const canonical = rotate(view.R,photo.points[index]);
    const fittedPixel = view.pixel(photo.points[index]);
    const fromPixel = view.surface(...fittedPixel);
    const distance=Math.hypot(...canonical);
    const value=liftMode.value==="range"?distance:canonical[2];
    const recovered = crop ? lift(view,fittedPixel,value,liftMode.value==="depth"?"depth":"range")
      : mul(fromPixel,canonical[2]/rotate(view.R,fromPixel)[2]);
    const delta = Math.hypot(...recovered.map((x,i)=>x-photo.points[index][i]));
    const row = (key,value)=>`<div>${key}<b>${value}</b></div>`;
    const inside=canonical[2]>0 && fittedPixel.every(v=>v>=0 && v<=511);
    const probe=crop?(inside?recovered:null):mul(photo.rays[index],+range.value);
    const pair=p=>p.map(x=>x.toFixed(2)).join(", ");
    const g=preview.getContext("2d");
    g.drawImage(source,0,0,960,540);
    const xy=([a,b])=>[(a+.5)/2,(b+.5)/2];
    if(crop){
      const [l,t,r,b]=view.box;
      g.strokeStyle="#6ae8ff";g.lineWidth=4;g.strokeRect(...xy([l,t]),(r-l)/2,(b-t)/2);
      for(const p of [[(l+r)/2,t],[r,(t+b)/2],[(l+r)/2,b],[l,(t+b)/2]]){
        g.beginPath();g.arc(...xy(p),6,0,2*Math.PI);g.fillStyle="#6ae8ff";g.fill();
      }
      g.beginPath();g.arc(...xy([(l+r)/2,(t+b)/2]),6,0,2*Math.PI);g.fillStyle="white";g.fill();
      if(peripheral){
        g.strokeStyle="#ff6588";g.beginPath();
        g.moveTo(40,50);g.lineTo(60,70);g.moveTo(40,70);g.lineTo(60,50);g.stroke();
      }
      let start=true;
      g.beginPath();
      for(let side=0;side<4;side++) for(let i=0;i<=100;i++){
        const k=511*i/100;
        const uv=[[k,0],[511,k],[511-k,511],[0,511-k]][side];
        const p=sourcePixel(lens,view.surface(...uv));
        if(p[0]===-1&&p[1]===-1){start=true;continue;}
        if(start)g.moveTo(...xy(p));else g.lineTo(...xy(p));
        start=false;
      }
      g.strokeStyle="#ffc34a";g.stroke();
    }
    g.beginPath();g.arc(...xy(photo.keypoints_2d[index]),11,0,2*Math.PI);
    g.strokeStyle="#ffc34a";g.lineWidth=4;g.stroke();
    preview.onclick=e=>{
      if(movable())return;
      const rect=preview.getBoundingClientRect();
      const gaps=photo.keypoints_2d.map(([x,y])=>Math.hypot(
        x+.5-e.offsetX*lens.width/rect.width,y+.5-e.offsetY*lens.height/rect.height));
      corner.selectedIndex=gaps.indexOf(Math.min(...gaps));
      corner.dispatchEvent(new Event("change",{bubbles:true}));
    };
    lab.querySelector(".lab-pair figure:last-child figcaption").textContent=
      mode.selectedOptions[0].text+" · "+view.width+" × "+view.height;
    lab.querySelector(".ray-numbers").innerHTML=crop?
      row("Virtual Z",canonical[2].toFixed(4)+" m")+row("Range",distance.toFixed(4)+" m")
      +row("Return error",delta<1e-9?"&lt; 10⁻⁹ m":(1000*delta).toFixed(2)+" mm"):
      row("Measured pixel",pair(photo.keypoints_2d[index]))+row("Pink point → pixel",pair(sourcePixel(lens,probe)));
    if(crop && !inside)lab.querySelector(".ray-numbers").textContent="Fitted corner outside crop · choose another corner or move the box";
    if(peripheral)lab.querySelector(".ray-numbers").innerHTML=
      row("Upper left","Invalid pixel")+row("Center + sides","5 valid rays")+row("Left ray · source Z",view.midpoints[3][2].toFixed(3));
    if(experiment.open) lab.querySelector(".ray-numbers").textContent="Board pose comparison · output mapping stays fixed";
    lab.querySelector("output").innerHTML =
      row("Measured → output (px)",visible ? pair([u,v]) : "Outside view")
      +(view.flat ? row("Focal length",view.f.toFixed(2)+" px") : "")
      +(crop ? row("Fitted → crop (px)",inside?pair(fittedPixel):"Outside")+row("Largest midpoint angle",(view.theta*180/Math.PI).toFixed(2)+"°")
        +row("Fitted in source (m)",format(photo.points[index]))+row("Returned in source (m)",inside?format(recovered):"Outside")
        :row("Simulated XYZ (m)",format(probe)));
    if(experiment.open && !crop) lab.querySelector("output").lastElementChild.remove();
    if(crop){
      const kept=photo.rays.filter(d=>dot(view.R[2],d)>0 &&
        view.pixel(d).every(v=>v>=0 && v<=511)).length;
      lab.querySelector("output").innerHTML+=row("Measured corners in crop",kept+" / "+photo.rays.length);
    }
    lab.querySelector("pre").textContent = [
      "Board to source camera · rotation",...photo.rotation.map(format),
      "Translation (m)",format(photo.translation),
      "Source to virtual · rotation",...view.R.map(format),
      ...(view.flat ? ["Output intrinsics (px)",format([view.f,0,view.cx]),format([0,view.f,view.cy]),format([0,0,1])] : []),
      "Fitted corner in source (m)",format(photo.points[index]),
      "Fitted pixel",format(fittedPixel),"In virtual camera (m)",format(canonical),"Returned to source (m)",format(recovered)
    ].join("\n");
    const pose=poseTrial(photo,board,experiment.open?stage:"fit");
    showResiduals(panel,source,photo,pose,lens,index,corner);
    scene?.update(photo,index,view,canvas,board,source,lens,pose,experiment.open?null:probe);
  }
  lab.querySelector("button").onclick = () => {zoom.value=1;scene?.reset();};
  lab.querySelector("[data-face]").onclick=()=>scene?.face();
  zoom.oninput = () => scene?.magnify(+zoom.value);
  let pending;
  const refresh = () => {cancelAnimationFrame(pending);pending=requestAnimationFrame(draw);};
  experiment.ontoggle=refresh;
  for(const button of document.querySelectorAll("[data-view-mode]")) button.onclick=()=>{
    const resume=lab.querySelector("[data-resume]");
    resume.hidden=false;
    resume.firstElementChild.onclick=()=>{
      button.scrollIntoView({block:"center"});
      button.focus({preventScroll:true});
    };
    mode.value=button.dataset.viewMode;
    if(mode.value==="crop"){
      policy.value=button.dataset.policy||"angular";
      region.selectedIndex=button.hasAttribute("data-edge")?3:button.hasAttribute("data-move")?2:0;
      margin.value=".15";
      liftMode.value="depth";
      if(button.hasAttribute("data-policy")){
        frame.selectedIndex=corner.selectedIndex=0;
        frame.dispatchEvent(new Event("change",{bubbles:true}));
      }
    }
    experiment.open=button.hasAttribute("data-pose");
    refresh();
    lab.scrollIntoView({block:"start"});
  };
  for (const el of [mode,balance,margin,range,region,policy,size,liftMode]) el.addEventListener("input",refresh);
  root.addEventListener("change",refresh);
  root.querySelector(".photo-field svg").addEventListener("click",refresh);
  await draw();
  try {scene = await createScene(host);await draw();}
  catch (e) {host.textContent="3D requires WebGL 2 and access to the Three.js module. The image remap is still available.";console.warn(e);}
}
