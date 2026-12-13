// One metric scene. Camera shells, sweep spheres and cloud share cam0 coordinates.
import {axesLayer} from "./coordinate-axes.js";
import * as T from "https://cdn.jsdelivr.net/npm/three@0.169.0/build/three.module.min.js";

const xyz = ([x,y,z]) => new T.Vector3(x,-y,-z);
const blue=0x5be6ff, amber=0xffb951, pink=0xff769c;
const colors=[blue,amber,pink];

function viewport(canvas, center) {
  const renderer = new T.WebGLRenderer({canvas,antialias:true,alpha:true});
  renderer.setPixelRatio(Math.min(2,devicePixelRatio));
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(82,1,.002,60);
  const ink = new T.Group();
  scene.add(ink);
  function view(angle, elevation, zoom) {
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w || !h) return;
    if(renderer.getSize(new T.Vector2()).x!==w || canvas.height!==Math.floor(h*renderer.getPixelRatio()))
      renderer.setSize(w,h,false);
    camera.aspect=w/h;
    const distance=.19/zoom;
    camera.position.setFromSphericalCoords(distance,Math.PI/2-elevation,angle).add(center);
    camera.lookAt(center);
    camera.updateProjectionMatrix();
    // Lower the baseline in the frame to leave room for the reconstructed scene.
    camera.projectionMatrix.elements[9]=.46*Math.min(1,zoom);
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    camera.updateMatrixWorld();
  }
  function render(){renderer.render(scene,camera);}
  function clear(){
    for(const item of ink.children){item.geometry.dispose();item.material.dispose();}
    ink.clear();
  }
  function line(points,color,opacity=1){
    const shape=new T.BufferGeometry().setFromPoints(points);
    const item=new T.Line(shape,new T.LineBasicMaterial({color,transparent:true,opacity,depthTest:false}));
    item.renderOrder=3;
    ink.add(item);
  }
  function dots(points,color,size,opacity=1){
    const shape=new T.BufferGeometry().setFromPoints(points);
    const item=new T.Points(shape,new T.PointsMaterial({color,size,sizeAttenuation:false,
      transparent:true,opacity,depthTest:false}));
    item.renderOrder=4;
    ink.add(item);
  }
  function screen(p) {
    const q=xyz(p).project(camera);
    if(q.z>1 || q.z< -1)return [Infinity,Infinity];
    return [(q.x+1)*canvas.clientWidth/2,(1-q.y)*canvas.clientHeight/2];
  }
  return {camera,scene,view,render,clear,line,dots,screen};
}

// A radial lookup avoids running KB inversion a quarter million times per load.
function direction(k,bearing){
  const lookup=Array.from({length:2201},(_,i)=>bearing(k,[k[2]+k[0]*i/1000,k[3]]));
  return (u,v)=>{
    const x=(u-k[2])/k[0], y=(v-k[3])/k[1],r=Math.hypot(x,y);
    const i=Math.floor(r*1000), t=r*1000-i;
    const a=lookup[i], b=lookup[i+1];
    const s=(a[0]*(1-t)+b[0]*t)/(r||1);
    return [x*s,y*s,a[2]*(1-t)+b[2]*t];
  };
}

function gridMesh(n,step,ray,map,depth) {
  const coords=new Float32Array(n*n*3),uv=new Float32Array(n*n*2);
  const indices=[],keep=[];
  const triangle=(i,j,k)=>{
    if(depth) {
      const near=Math.min(depth[i],depth[j],depth[k]);
      if(!near || Math.max(depth[i],depth[j],depth[k])>near*1.105)return;
    }
    indices.push(i,j,k);
  };
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    const i=y*n+x,u=x*step,v=y*step;
    const d=depth ? depth[i]/1000 : .046;
    if(d)keep.push(i);
    const [a,b,c]=ray(u,v);
    coords.set([a*d,-b*d,-c*d],3*i);
    uv.set([(u+.5)/512,1-(v+.5)/512],2*i);
    if(x && y){triangle(i,i-1,i-n);triangle(i-1,i-n-1,i-n);}
  }
  const shape=new T.BufferGeometry();
  shape.setAttribute("position",new T.BufferAttribute(coords,3));
  shape.setAttribute("uv",new T.BufferAttribute(uv,2));
  shape.setIndex(indices);
  const mesh=new T.Mesh(shape,new T.MeshBasicMaterial({map,side:T.DoubleSide}));
  if(depth) {
    const cloud=new T.BufferGeometry();
    cloud.setAttribute("position",shape.attributes.position);
    keep.sort((a,b)=>depth[a]-depth[b]);
    cloud.setIndex(keep);
    const ramp=new Float32Array(n*n*3);
    const pixels=map.image;
    const scratch=document.createElement("canvas");
    scratch.width=scratch.height=512;
    const ctx=scratch.getContext("2d");
    ctx.drawImage(pixels,0,0);
    const rgb=ctx.getImageData(0,0,512,512).data;

    for(const i of keep) {
      const value=(rgb[4*i]/255)**2.2;

      const t=Math.min(1,Math.max(0,(depth[i]-400)/4600));
      const tint=new T.Color().setHSL(.04+.58*t,.71,.48,T.SRGBColorSpace);
      tint.multiplyScalar(.19+Math.sqrt(value)*1.42).toArray(ramp,i*3);
    }
    cloud.setAttribute("color",new T.BufferAttribute(ramp,3));
    const dots=new T.Points(cloud,new T.PointsMaterial({vertexColors:true,size:1.65,sizeAttenuation:false}));
    shape.setAttribute("color",new T.BufferAttribute(ramp,3));
    const heat=new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide});
    return {mesh,dots,count:keep.length,heat,photo:mesh.material};
  }
  return mesh;
}

export function createView(root,data,images,depth,bearing) {
  const roomCanvas=root.querySelector(".rig-stage canvas");
  const room=viewport(roomCanvas,xyz(data.center).multiplyScalar(.5));
  const drawAxes=axesLayer(roomCanvas,xyz);
  // The rows of the left-to-right rotation are right axes in left coordinates.
  const frames=[{name:"Left",origin:[0,0,0]},{name:"Right",origin:data.center,directions:data.rotation}];
  const maps=images.map(im=>{
    const map=new T.Texture(im);
    map.colorSpace=T.SRGBColorSpace;map.needsUpdate=true;return map;
  });
  const rays=data.cameras.map(k=>direction(k,bearing));
  const dense=gridMesh(512,1,rays[0],maps[0],depth);
  room.scene.add(dense.mesh,dense.dots);
  const {center,rotation}=data;
  function basis(R) {
    return new T.Matrix4().makeBasis(xyz(R[0]),xyz(R[1]).negate(),xyz(R[2]).negate());
  }
  const centers=[[0,0,0],center].map(xyz);
  const axes=[new T.Matrix4(),basis(rotation)];
  maps.forEach((map,i)=>{
    const group=new T.Group();
    const shell=gridMesh(81,511/80,rays[i],map);
    group.add(shell);
    const ring=new T.Mesh(new T.TorusGeometry(.046,.00034,6,112),
      new T.MeshBasicMaterial({color:colors[i]}));
    group.add(ring);
    group.applyMatrix4(axes[i]);group.position.copy(centers[i]);room.scene.add(group);
  });
  const floor=new T.GridHelper(12,24,0x446278,0x223b4c);
  floor.position.y=-1.45;room.scene.add(floor);
  // Each vertex is a calibrated left bearing. Scaling tests a common range.
  const shell=gridMesh(81,511/80,rays[0],maps[0]);
  shell.material.transparent=true;
  shell.material.opacity=.44;
  shell.material.depthWrite=false;
  const lattice=new T.LineSegments(new T.WireframeGeometry(gridMesh(21,511/20,rays[0],maps[0]).geometry),
    new T.LineBasicMaterial({color:blue,transparent:true,opacity:.24}));
  shell.add(lattice);
  room.scene.add(shell);
  const layer=root.querySelector("[data-layer]");
  function draw({mode,selected,result,samples,actual,ids,angle,elevation,zoom,playback}) {
    const target=xyz(selected);
    room.clear();
    const testing=playback && playback.phase==="scan";
    shell.visible=!!testing;
    if(testing)shell.scale.setScalar(target.length()/.046);
    dense.mesh.visible=!playback && layer.value!=="points";
    dense.mesh.material=layer.value==="range"?dense.heat:dense.photo;
    dense.dots.visible=!!playback || layer.value==="points";
    const reveal=playback ? playback.reveal : 1;
    dense.dots.geometry.setDrawRange(0,Math.round(reveal*dense.count));
    root.querySelector(".range-legend").hidden=(!playback && layer.value==="photo") || reveal===0;
    room.view(angle,elevation,zoom);
    const scene=room;
    {
      scene.line(centers.slice(0,2),0xffffff);
      for(let i=0;i<(playback?.phase==="image"?1:2);i++){
        const p=mode===0?xyz(i?result.b:result.a):target;
        const center=centers[i];
        const direction=p.clone().sub(center).normalize();
        scene.line([center,p],colors[i]);
        scene.dots([center],colors[i],6);
        scene.dots([center.clone().addScaledVector(direction,.046)],colors[i],8);
      }
    }
    if((!playback || playback.reveal===1) && root.querySelector("[data-tracks]").checked)
      room.dots(ids.map(i=>xyz(data.points[i].slice(4,7))),blue,2,.64);
    if(mode===2)room.dots(samples.points.map(xyz),pink,5,.7);
    if(mode===1 && playback?.phase!=="image")room.dots([xyz(actual)],pink,8);
    room.dots([target],0xffffff,8);
    room.render();
    const [a,b]=frames.map(f=>xyz(f.origin).project(room.camera));
    const separation=Math.hypot((a.x-b.x)*roomCanvas.clientWidth,(a.y-b.y)*roomCanvas.clientHeight)/2;
    drawAxes(room.camera,separation<Math.min(130,roomCanvas.clientWidth*.27)
      ? [frames[0],{...frames[1],inset:true}] : frames);
    if((playback && playback.reveal!==1) || !root.querySelector("[data-tracks]").checked)return [];
    return ids.map(i=>[i,room.screen(data.points[i].slice(4,7))]);
  }
  return {draw,count:dense.count};
}
