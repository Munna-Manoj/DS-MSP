// Draw frame directions through the same viewer as the 3D geometry. Keep
// labels legible through surfaces. Arrow length is a display choice.
const identity = [[1,0,0],[0,1,0],[0,0,1]];
const colors = ["#ff7474","#82ee91","#63adff"];

// Differentiate perspective division at the origin of the local frame.
// Orthographic views and orientation insets have no perspective term.
export function projectedDirection(a,origin) {
  const k=origin ? a.z/origin.z : 0;
  return [a.x-k*(origin?.x??0),-a.y+k*(origin?.y??0)];
}

export function axesLayer(canvas,world) {
  const layer=document.createElement("canvas");
  layer.className="coordinate-axes";
  layer.setAttribute("role","img");
  canvas.after(layer);
  const g=layer.getContext("2d");
  return (camera,frames)=>{
    const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(devicePixelRatio,2);
    if (!w || !h) return;
    if(layer.width!==Math.round(w*dpr)||layer.height!==Math.round(h*dpr)){
      layer.width=Math.round(w*dpr);layer.height=Math.round(h*dpr);
    }
    g.setTransform(dpr,0,0,dpr,0,0);
    g.clearRect(0,0,w,h);
    g.lineCap="round";
    g.textAlign="center";g.textBaseline="middle";
    g.font="bold 12px system-ui";
    const ink="#071421";
    function label(text,x,y,color) {
      g.strokeStyle=ink;g.lineWidth=4;g.strokeText(text,x,y);
      g.fillStyle=color;g.fillText(text,x,y);
    }
    layer.setAttribute("aria-label",frames.map(f=>f.name).join(", ")+" · X red, Y green, Z blue");
    for(const [i,{origin,name,directions=identity,inset=false}] of frames.entries()){
      const p=world(origin).project(camera);
      let x=(1+p.x)*w/2,y=(1-p.y)*h/2;
      const pin=inset||p.z>1||p.z< -1||x<28||x>w-28||y<28||y>h-28;
      if(pin){
        x=i===0?54:w-54;y=i===2?h-58:camera.isPerspectiveCamera?100:58;
        g.fillStyle="#071421cc";g.beginPath();g.arc(x,y,49,0,2*Math.PI);g.fill();
      }
      const scale=pin?30:Math.min(66,Math.max(38,w*.102));
      const local=!pin && camera.isPerspectiveCamera ? world(origin).applyMatrix4(camera.matrixWorldInverse) : null;
      const vectors=directions.map((dir,j)=>{
        const a=world(dir).transformDirection(camera.matrixWorldInverse);
        const [u,v]=projectedDirection(a,local);
        return {dx:u*scale,dy:v*scale,z:a.z,j};
      }).sort((a,b)=>a.z-b.z);
      const occupied=[];
      for(const {dx,dy,j} of vectors){
        const angle=Math.atan2(dy,dx),len=Math.hypot(dx,dy);
        g.save();g.translate(x,y);g.rotate(angle);
        g.beginPath();g.moveTo(0,0);g.lineTo(len,0);
        g.strokeStyle=ink;g.lineWidth=4;g.stroke();
        g.strokeStyle=colors[j];g.lineWidth=2;g.stroke();
        g.beginPath();g.moveTo(len+2,0);g.lineTo(len-6,4);g.lineTo(len-6,-4);g.closePath();
        g.fillStyle=colors[j];g.fill();
        g.restore();
        let lx=x+(len+11)*Math.cos(angle),ly=y+(len+11)*Math.sin(angle);
        if(occupied.some(([u,v])=>Math.hypot(lx-u,ly-v)<16)){
          lx-=16*Math.sin(angle);ly+=16*Math.cos(angle);
        }
        occupied.push([lx,ly]);
        label("XYZ"[j],lx,ly,colors[j]);
      }
      g.fillStyle="white";g.beginPath();g.arc(x,y,2.6,0,2*Math.PI);g.fill();
      // Pick the clearest quadrant near the origin for the frame name.
      const choices=[[-1,-1],[1,-1],[-1,1],[1,1]];
      const score=([a,b])=>Math.max(...vectors.map(v=>(v.dx*a+v.dy*b)/Math.max(1,Math.hypot(v.dx,v.dy))));
      const [a,b]=choices.sort((u,v)=>score(u)-score(v))[0];
      label(name,x+22*a,y+16*b,"white");
    }
  };
}
