import * as T from "./three-r169.js";
import { navigation } from "./navigation.js";
if (window.frameElement) {
  document.documentElement.classList.add("embedded");
  new ResizeObserver(() => {
    window.frameElement.style.height = Math.ceil(document.querySelector("main").getBoundingClientRect().height) + "px";
  }).observe(document.querySelector("main"));
}
const data = await (await fetch("./views.json")).json();
const $ = (id) => document.getElementById(id), fmt = (n, d = 3) => Math.abs(n) > 1e5 ? n.toExponential(3) : n.toFixed(d), vec = (v2, d = 3) => "(" + v2.map((n) => fmt(n, d)).join(", ") + ")", deg = (x) => x * 180 / Math.PI, v = (p) => new T.Vector3(...p), norm = (p) => Math.hypot(...p), gold = "#ffd36b", teal = "#64ead6", red = "#ff9291";
const pics = data.map((a2) => {
  let im2 = new Image();
  im2.src = a2.pic;
  return im2;
});
let ci = 0, a, row, im, wrap = true, screenMap, simAngle, measured = true;
function ctx(id, h) {
  let c = $(id), W = c.clientWidth, H = h || c.clientHeight;
  if (h) c.style.height = h + "px";
  c.width = W * 2;
  c.height = H * 2;
  let g = c.getContext("2d");
  g.scale(2, 2);
  return [g, W, H];
}
function dot(g, x, y, r, c, ring = false) {
  g.beginPath();
  g.arc(x, y, r, 0, 7);
  g.strokeStyle = "#112535";
  g.lineWidth = ring ? 4 : 2;
  g.stroke();
  g.fillStyle = c;
  if (ring) {
    g.strokeStyle = c;
    g.lineWidth = 2;
    g.stroke();
  } else g.fill();
}
function text(g, x, y, msg, color, size = 14) {
  g.fillStyle = color;
  g.font = "600 " + size + "px system-ui";
  g.textAlign = "center";
  g.fillText(msg, x, y);
}
function line(g, p, q, c, w = 2) {
  g.beginPath();
  g.moveTo(...p);
  g.lineTo(...q);
  g.strokeStyle = c;
  g.lineWidth = w;
  g.stroke();
}
function photos() {
  const [x, y, w, h] = a.crop, [g, W, H] = ctx("image"), s = Math.min(W / w, H / h), dx = (W - w * s) / 2, dy = (H - h * s) / 2;
  screenMap = ([u2, v2]) => [dx + (u2 + 0.5 - x) * s, dy + (v2 + 0.5 - y) * s];
  g.drawImage(im, dx, dy, w * s, h * s);
  // The 90-degree locus under the fitted KB model is an ellipse on the sensor.
  const [fx,fy,cx,cy] = a.params;
  const radius90 = (kb(v([1,0,0]))[0]-cx)/fx;
  g.save();
  g.beginPath();
  g.rect(dx,dy,w*s,h*s);
  g.clip();
  g.beginPath();
  g.ellipse(...screenMap([cx,cy]),s*fx*radius90,s*fy*radius90,0,0,2*Math.PI);
  g.strokeStyle = "#091621";
  g.lineWidth = 3;
  g.stroke();
  g.setLineDash([6,4]);
  g.lineWidth = 2;
  g.strokeStyle = "#fff";
  g.stroke();
  g.restore();
  a.rows.forEach((r) => dot(g, ...screenMap(r.uv), 3.7, r.front ? teal : red));
  const [u, t] = screenMap(row.uv);
  dot(g, u, t, 11, gold, true);
  dot(g, u, t, 3, gold);
  let bx = u > W / 2 ? u - 44 : u + 44, by = t > H / 2 ? t - 27 : t + 27;
  line(g, [u, t], [bx, by], gold, 1);
  g.fillStyle = "#102331";
  g.fillRect(bx - 19, by - 16, 38, 23);
  text(g, bx, by, "#" + row.id, gold);
  const [m, mw, mh] = ctx("detail"), scale = 13;
  m.fillStyle = "#102331";
  m.fillRect(0, 0, mw, mh);
  m.imageSmoothingEnabled = false;
  m.drawImage(im, mw / 2 - (row.uv[0] - x + 0.5) * scale, mh / 2 - (row.uv[1] - y + 0.5) * scale, w * scale, h * scale);
  const end = row.pred.map((z, i) => (z - row.uv[i]) * scale + [mw, mh][i] / 2);
  line(m, [mw / 2, mh / 2], end, gold);
  dot(m, mw / 2, mh / 2, 10, gold, true);
  dot(m, ...end, 4, teal);
}
$("image").onclick = (e) => {
  let box = e.target.getBoundingClientRect();
  let dist = a.rows.map((r) => {
    let [x, y] = screenMap(r.uv);
    return Math.hypot(x - e.clientX + box.left, y - e.clientY + box.top);
  });
  select(dist.indexOf(Math.min(...dist)));
};
function section() {
  const [g, w, h] = ctx("cut", wsmall() ? 280 : 315), c = "#162f40", s = Math.min(w * 0.31, h * 0.33), x = 0.29 * w, y = h * 0.66, angle = simAngle * Math.PI / 180, point = (z, b) => [x + z * s, y - b * s];
  const q = point(Math.cos(angle), Math.sin(angle)), origin = point(0, 0);
  g.fillStyle = "#102331";
  g.fillRect(0, 0, w, h);
  g.strokeStyle = "#6b8794";
  g.lineWidth = 1;
  g.beginPath();
  g.arc(x, y, s, Math.PI, 2 * Math.PI);
  g.stroke();
  line(g, [15, y], [w - 15, y], "#83bbff");
  line(g, [x, 18], [x, h - 22], "#6b8794", 1);
  line(g, [x + s, 13], [x + s, h - 13], red, 2);
  const max = angle >= Math.PI / 2 ? 1 : 1 / Math.cos(angle);
  const end = Math.min(max, (y - 11) / Math.max(1e-9, Math.sin(angle)));
  g.setLineDash([4, 4]);
  line(g, origin, point(end * Math.cos(angle), end * Math.sin(angle)), gold);
  g.setLineDash([]);
  line(g, origin, q, gold, 3);
  dot(g, ...q, 6, gold);
  dot(g, ...origin, 4, "white");
  const py = y - s * Math.tan(angle);
  if (simAngle < 90 && py > 12) dot(g, x + s, py, 6, red);
  else if (simAngle < 90) {
    line(g, [x + s - 6, 22], [x + s, 12], red);
    line(g, [x + s + 6, 22], [x + s, 12], red);
  }
  text(g, x, y + 23, "Camera", "white", 13);
  text(g, x + s + 6, h - 8, "Z = 1 plane", red, 13);
  text(g, Math.min(w - 46, x + 1.65 * s), y + 22, "+Z forward", "#83bbff", 12);
  text(g, x - 35, 22, "+ radial", "#b9d4dd", 12);
  text(g, w * 0.805, 46, "Plane radius", red, 12);
  text(g, w * 0.805, 69, simAngle >= 90 ? "no hit" : fmt(Math.tan(angle), 2), red, 17);
  text(g, w * 0.805, 110, "Forward part", teal, 12);
  text(g, w * 0.805, 134, fmt(Math.cos(angle), 4), teal, 17);
  $("deg").textContent = fmt(simAngle, 3) + "\xB0";
  $("sim").textContent = (measured ? "OpenCV trial. " : "Simulation. ") + (simAngle === 90
    ? "The ray runs parallel to the grid. Its forward component is zero, so there is no intersection."
    : simAngle > 90 ? "The ray points away from the grid. The gold dot still marks a direction on the sphere."
    : "The ray meets the grid " + fmt(Math.tan(angle), 2) + " squares from the center. As the angle approaches 90°, that distance grows without limit.");
}
const wsmall = () => innerWidth < 650;
$("theta").oninput = (e) => {
  simAngle = +e.target.value;
  measured = false;
  section();
};
document.querySelectorAll("[data-angle]").forEach(button => {
  button.onclick = () => {
    $("theta").value = button.dataset.angle;
    $("theta").dispatchEvent(new Event("input"));
  };
});
$("reset").onclick = () => {
  measured = true;
  simAngle = deg(row.trial);
  $("theta").value = simAngle;
  section();
};
let scene, camera, renderer, controls, graph, labels = [], photoShell;
const orbit = $("orbit"), O = new T.Vector3();
function init() {
  scene = new T.Scene();
  camera = new T.PerspectiveCamera(39, 1, 0.01, 600);
  renderer = new T.WebGLRenderer({ alpha: true, antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  orbit.appendChild(renderer.domElement);
  renderer.domElement.tabIndex = 0;
  renderer.domElement.setAttribute("aria-label", "3D view. Arrow keys rotate, Shift and arrows pan, plus and minus zoom.");
  controls = navigation(orbit, camera, render);
}
function path(points, color, opacity = 1, parent = graph, dash = false) {
  const mat = { color, transparent: opacity < 1, opacity };
  const ln = new T.Line(new T.BufferGeometry().setFromPoints(points), dash ? new T.LineDashedMaterial({ ...mat, dashSize: 0.018, gapSize: 0.012 }) : new T.LineBasicMaterial(mat));
  ln.computeLineDistances();
  parent.add(ln);
  return ln;
}
function ball(p, r, color, parent = graph) {
  const obj = new T.Mesh(new T.SphereGeometry(r, 15, 10), new T.MeshBasicMaterial({ color }));
  obj.position.copy(p);
  parent.add(obj);
  return obj;
}
function label(p, name, color) {
  let e = document.createElement("span");
  e.textContent = name;
  e.style.color = color;
  $("labels").appendChild(e);
  labels.push([p, e]);
}
function axes(o, dirs, len, prefix) {
  dirs.forEach((d, i) => {
    let col = ["#ff736e", "#70df8b", "#64aeff"][i];
    const arrow = new T.ArrowHelper(d, o, len, col, len * 0.16, len * 0.072);
    graph.add(arrow);
    for (const part of [arrow.line, arrow.cone]) {
      part.material.depthTest = false;
      part.renderOrder = 8;
    }
    label(o.clone().addScaledVector(d, len * 1.18), prefix + "XYZ"[i], col);
  });
}
function kb(q) {
  let [fx, fy, cx, cy, k1, k2, k3, k4] = a.params;
  const r = Math.hypot(q.x, q.y), t = Math.atan2(r, q.z), z = t * t, f = t * (1 + z * (k1 + z * (k2 + z * (k3 + z * k4)))) / (r || 1);
  return [cx + fx * q.x * f, cy + fy * q.y * f];
}
// One normalized plane unit is drawn as 70 cm. Keep this scale fixed across corners.
const unit = 0.70, violet = "#ba9bff";
let following = false, showPlane = true, hit;
let fittedPlane = true;
function planePoint(r) {
  const b = fittedPlane ? r.ray : r.same;
  if (b[2] <= 0) return null;
  return fittedPlane ? [b[0]/b[2], b[1]/b[2]] : r.plane;
}
function chooseLens(fitted) {
  fittedPlane = fitted;
  $("fitLens").setAttribute("aria-pressed", fitted);
  $("trialLens").setAttribute("aria-pressed", !fitted);
  showPlane = true;
  $("grid").setAttribute("aria-pressed",true);
  select(+$("corner").value);
}
$("trialLens").onclick = () => chooseLens(false);
$("fitLens").onclick = () => chooseLens(true);
function intersection() {
  const xy = planePoint(row);
  hit = xy ? v([...xy, 1]).multiplyScalar(unit) : null;
  const rear = a.rows.filter(r=>r.xyz[2]<0).length;
  $("depth").textContent = "Corner " + row.id + "  ·  " +
    row.xyz.map((n,i)=>"XYZ"[i]+" "+(n>=0?"+":"")+fmt(n,3)).join("   ") + " m";
  $("hemisphere").textContent = (row.xyz[2] < 0 ? "Behind" : "In front of") +
    " the zero-depth plane. " + rear + " of " + a.rows.length +
    " fitted corners have negative Z.";
  const angle = fittedPlane ? row.angle : deg(row.trial);
  const tilt = deg(Math.acos(Math.min(1, Math.abs(a.R[2][2]))));
  const difference = deg(v(row.same).angleTo(v(row.ray)));
  $("alignment").textContent = "The fitted board is tilted " + fmt(tilt,2) +
    "° relative to the grid. " + (fittedPlane ?
      "The gold and dashed rays now use the same fitted lens. Any gap to the teal point is the remaining fit error." :
      "The two lenses give this pixel directions " + fmt(difference,2) +
      "° apart. Choose DS-MSP fit to use the gold ray for the plane too.");
  $("hit").textContent = (fittedPlane ? "DS-MSP fit" : "OpenCV trial") + " · " + fmt(angle,3) + "° · " +
    (hit ? "plane radius " + fmt(norm(xy),2) : "no forward intersection");
  $("reason").textContent = hit
    ? "Normalized point " + vec(xy,2) + ". " + (norm(xy)>4 ? "The ray travels beyond the central grid." : "The pink dot marks the intersection.")
    : (fittedPlane ? "The fitted bearing points backward. It remains valid in 3D." :
       "The ray points backward. OpenCV clips the angle to 90°. Its numerical output is not a hit.");
  $("follow").disabled = !renderer || !hit;
  if (!hit) following = false;
  $("follow").setAttribute("aria-pressed", following);
  $("follow").textContent = following ? "Back to board" : "Follow hit";
}
// Inverse warp from normalized plane coordinates into the zero-distortion
// trial fisheye. Interpolating the source pixels instead would bridge the horizon.
const limit = 96;
let planeView = false, projected = [], printBoard = true;
function boardOnPlane(tex) {
  const [x,y,w,h] = a.crop;
  const [fx,fy,cx,cy,...coefficients] = fittedPlane ? a.params :
    [a.K[0][0],a.K[1][1],a.K[0][2],a.K[1][2],0,0,0,0];
  const geometry = new T.BufferGeometry();
  const xy = [0,0, limit,0, limit,limit, 0,limit];
  geometry.setAttribute("position", new T.Float32BufferAttribute(
    [0,2,4,6].flatMap(i => [unit*xy[i],unit*xy[i+1],unit]), 3));
  geometry.setAttribute("uv", new T.Float32BufferAttribute(xy,2));
  geometry.setIndex([0,1,2,0,2,3]);
  const material = new T.MeshBasicMaterial({
    map:tex, side:T.DoubleSide, transparent:true, opacity:planeView ? 1 : .85,
    depthWrite:false, depthTest:!planeView, alphaTest:.45
  });
  material.onBeforeCompile = shader => {
    shader.uniforms.kbCoeffs = {value:coefficients};
    shader.uniforms.scale = {value:[fx/w,-fy/h]};
    shader.uniforms.offsetUV = {value:[(cx-x+.5)/w,1-(cy-y+.5)/h]};
    shader.uniforms.radiusLimit = {value:limit};
    shader.fragmentShader = `
      uniform vec4 kbCoeffs;
      uniform vec2 scale, offsetUV;
      uniform float radiusLimit;
    ` + shader.fragmentShader.replace("#include <map_fragment>", `
      float radius = length(vMapUv);
      if (radius > radiusLimit) discard;
      float theta = atan(radius);
      float t = theta*theta;
      vec4 k = kbCoeffs;
      float distorted = theta*(1.+t*(k.x+t*(k.y+t*(k.z+t*k.w))));
      vec2 source = offsetUV + scale * vMapUv * (distorted / max(radius, 1e-8));
      if (any(lessThan(source,vec2(0.))) || any(greaterThan(source,vec2(1.)))) discard;
      diffuseColor *= texture2D(map, source);
    `);
  };
  const mesh = new T.Mesh(geometry,material);
  mesh.renderOrder = 2;
  graph.add(mesh);
  // This arc is a display boundary. The mathematical plane continues.
  path(Array.from({length:101},(_,i)=>{
    const angle=i*Math.PI/200;
    return v([Math.cos(angle)*limit,Math.sin(angle)*limit,1]).multiplyScalar(unit);
  }),violet,.65);
}
function planeMarkers() {
  projected = [];
  a.rows.forEach((r,i)=>{
    const xy = planePoint(r);
    if (!xy) return;
    const dot = document.createElement("button");
    dot.className = "plane-dot";
    dot.title = "Corner " + r.id + " · radius " + fmt(norm(xy),2);
    dot.setAttribute("aria-label",dot.title);
    dot.setAttribute("aria-current",String(r === row));
    dot.onclick = () => select(i);
    $("labels").appendChild(dot);
    projected.push([v([...xy,1]).multiplyScalar(unit),dot]);
  });
}
function framePlane() {
  // Align the long axis of the projected patch with the width of the viewport.
  const angle = ci ? .81 : .42;
  const span = Math.exp(+$("span").value);
  const center = v([Math.cos(angle)*span/2,Math.sin(angle)*span/2,1]).multiplyScalar(unit);
  camera.up.set(Math.sin(angle),-Math.cos(angle),0);
  controls.target.copy(center);
  camera.position.copy(center);
  camera.position.z -= unit * span * 1.72 / Math.min(1.7,camera.aspect);
  $("extent").textContent = fmt(span,1) + " units";
  controls.update();
  render();
}
function setPlaneView(active) {
  planeView = active;
  $("stretch").setAttribute("aria-pressed",active);
  $("framing").hidden = !active;
}
$("stretch").onclick = () => {
  if (planeView) return overview();
  $("span").value = "1.792";
  following = false;
  setPlaneView(true);
  showPlane = printBoard = true;
  $("grid").setAttribute("aria-pressed",true);
  $("print").setAttribute("aria-pressed",true);
  intersection();
  build();
  framePlane();
};
$("span").oninput = framePlane;
$("print").onclick = () => {
  if (!showPlane) showPlane = printBoard = true;
  else printBoard = !printBoard;
  $("grid").setAttribute("aria-pressed",true);
  $("print").setAttribute("aria-pressed",printBoard);
  build();
};

function drawPlane() {
  const at = (x, y) => v([x * unit, y * unit, unit]);
  const center = at(0, 0);
  if (showPlane) {
    for (let i = 0; i <= 4; i++) {
      const opacity = i === 0 || i === 4 ? 0.7 : 0.26;
      path([at(i,0),at(i,4)], violet, opacity);
      path([at(0,i),at(4,i)], violet, opacity);
    }
    // Continue camera +Z to the center of the normalized grid.
    path([O,center], "#64aeff", .8);
    ball(center, .012, violet);
    label(at(0, 0), "Normalized Z = 1", violet);
    for (const radius of [8,16,32,64]) {
      path([at(radius,0),at(radius,radius),at(0,radius)],violet,.22);
    }
    if (hit) {
      // Extend the grid along the radial line without clamping the intersection.
      path([center, hit], violet);
      const tangent = v([-hit.y, hit.x, 0]).normalize();
      for (let i = 1; i < hit.distanceTo(center) / unit; i++) {
        const tick = center.clone().lerp(hit, i * unit / hit.distanceTo(center));
        const scale = following ? Math.max(1, hit.length() / 2) : 1;
        const len = (i % 5 ? .009 : .032) * scale;
        if (following && i % 20 === 0 && i + 10 < hit.distanceTo(center) / unit) {
          label(tick.clone().addScaledVector(v([0,0,1]), scale * .16), String(i), violet);
        }
        path([tick.clone().addScaledVector(tangent,-len),tick.addScaledVector(tangent,len)], violet);
      }
      const marker = Math.max(.014, following ? hit.length() * .008 : 0);
      const point = ball(hit, marker, red);
      point.material.depthTest = false;
      point.renderOrder = 10;
      label(hit, "Hit", red);
    }
  }
  const bearing = fittedPlane ? row.ray : row.same;
  const end = showPlane && hit ? hit : v(bearing).multiplyScalar(row.range);
  // With a shared lens draw the common segment once, then continue to the plane.
  const start = fittedPlane && hit && end.length()>row.range
    ? v(row.ray).multiplyScalar(row.range) : O;
  const ray = path([start, end], red, .98, graph, true);
  ray.visible = !fittedPlane || !!hit;
  ray.material.depthTest = false;
  ray.renderOrder = 7;
  ray.material.dashSize = following || planeView ? Math.max(.018, end.length()/55) : .025;
  ray.material.gapSize = ray.material.dashSize * .55;
  if (showPlane && !hit) {
    const arrow = new T.ArrowHelper(v(bearing),end,.09,red,.05,.028);
    for (const part of [arrow.line, arrow.cone]) {
      part.material.depthTest = false;
      part.renderOrder = 8;
    }
    graph.add(arrow);
    label(end.clone().multiplyScalar(1.18), "No hit", red);
  }
}
function followHit() {
  // Rotate only the observer. The fitted board and normalized plane stay fixed.
  const distance = Math.max(1.3, hit.length());
  controls.target.copy(hit).multiplyScalar(.5);
  camera.up.set(0, 0, 1);
  const normal = v([hit.y, -hit.x, .22 * hit.length()]).normalize();
  camera.position.copy(controls.target).addScaledVector(normal, distance * 1.9 / Math.min(1,camera.aspect));
  controls.update();
  render();
}
function build() {
  if (graph) {
    scene.remove(graph);
    graph.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      if (o.material) {
        o.material.map?.dispose();
        o.material.dispose();
      }
    });
  }
  graph = new T.Group();
  scene.add(graph);
  $("labels").replaceChildren();
  labels = [];
  const cols = [0, 1, 2].map((i) => v(a.R.map((r) => r[i]))), A = v(a.t), p = (x, y) => A.clone().addScaledVector(cols[0], x).addScaledVector(cols[1], y);
  if (!planeView && !following) label(p(.6,-.1), "Fitted board", teal);
  const tex = new T.Texture(im);
  tex.colorSpace = T.SRGBColorSpace;
  tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  tex.needsUpdate = true;
  const [u0, v0, W, H] = a.crop;
  function surface(fn, n, m, parent) {
    const points = [], uv = [], indices = [];
    for (let i = 0; i <= n; i++) for (let j = 0; j <= m; j++) {
      const q = fn(i / n, j / m), [u, w] = kb(q), id = points.length;
      points.push(q);
      uv.push((u - u0 + 0.5) / W, 1 - (w - v0 + 0.5) / H);
      if (i && j) for (const tri of [[id, id - 1, id - m - 2], [id, id - m - 2, id - m - 1]]) {
        if (tri.every((t) => uv[2 * t] >= 0 && uv[2 * t] <= 1 && uv[2 * t + 1] >= 0 && uv[2 * t + 1] <= 1)) indices.push(...tri);
      }
    }
    let geo = new T.BufferGeometry().setFromPoints(points);
    geo.setAttribute("uv", new T.Float32BufferAttribute(uv, 2));
    geo.setIndex(indices);
    parent.add(new T.Mesh(geo, new T.MeshBasicMaterial({ map: tex, alphaTest: 0.5, side: T.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 })));
  }
  surface((x, y) => p(x * 0.7 - 0.1, y * 0.7 - 0.1), 90, 90, graph);
  for (let j = 0; j <= 7; j++) {
    let i = j * 0.1 - 0.1;
    path([p(i, -0.1), p(i, 0.6)], "#7995a5", 0.52);
    path([p(-0.1, i), p(0.6, i)], "#7995a5", 0.52);
  }
  path([p(-0.1, -0.1), p(0.6, -0.1), p(0.6, 0.6), p(-0.1, 0.6), p(-0.1, -0.1)], teal);
  // Clip the camera Z=0 section to the four physical board edges.
  const corners = [p(-.1,-.1),p(.6,-.1),p(.6,.6),p(-.1,.6)];
  const sectionPoints = [];
  corners.forEach((from,i)=>{
    const to=corners[(i+1)%4];
    if ((from.z<0)!==(to.z<0)) {
      sectionPoints.push(from.clone().lerp(to,from.z/(from.z-to.z)));
    }
  });
  if (sectionPoints.length===2 && !following && !planeView) {
    const cut = path(sectionPoints,"#ffffff",.98,graph,true);
    cut.material.depthTest = false;
    cut.renderOrder = 9;
    label(sectionPoints[1],"Z = 0","#ffffff");
  }
  photoShell = new T.Group();
  graph.add(photoShell);
  photoShell.visible = wrap;
  const sphere = (t, f) => new T.Vector3(Math.cos(f) * Math.sin(t), Math.sin(f) * Math.sin(t), Math.cos(t)).multiplyScalar(0.25);
  surface((x, y) => sphere(x * 2.05, y * 1.6), 115, 100, photoShell);
  const seq = (f) => Array.from({ length: 101 }, (_, i) => f(i / 100));
  for (let j = 1; j < 12; j++) path(seq((q) => sphere(Math.PI * j / 12, q * 2 * Math.PI)), "#668e9d", 0.33, photoShell);
  for (let j = 0; j < 16; j++) path(seq((q) => sphere(Math.PI * q, j * Math.PI / 8)), "#668e9d", 0.33, photoShell);
  path(seq((q) => sphere(Math.PI / 2, q * 2 * Math.PI)), "#d2e3ee", 0.85);
  axes(O, [v([1, 0, 0]), v([0, 1, 0]), v([0, 0, 1])], 0.32, "");
  axes(A, cols, 0.14, "B");
  ball(O, 0.017, "white");
  a.rows.forEach((r) => {
    const b = v(r.ray);
    ball(v(r.xyz), r === row ? 0.013 : 5e-3, r === row ? teal : r.front ? "#408b91" : red);
    ball(b.clone().multiplyScalar(0.254), 4e-3, r.front ? teal : red, photoShell);
  });
  const dest = v(row.ray).multiplyScalar(row.range);
  const measuredRay = path([O, dest], gold, .99);
  measuredRay.material.depthTest = false;
  measuredRay.renderOrder = 6;
  ball(dest, 7e-3, gold);
  ball(v(row.ray).multiplyScalar(0.255), 9e-3, gold);
  path([dest, v(row.xyz)], "white");
  projected = [];
  if (showPlane) {
    if (printBoard) boardOnPlane(tex);
    planeMarkers();
  } else $("count").textContent = "Plane hidden.";
  drawPlane();
  if (following) followHit();
  render();
}
function render() {
  if (!renderer || !a) return;
  renderer.render(scene, camera);
  let visible = 0;
  for (const [point,dot] of projected) {
    const q = point.clone().project(camera);
    dot.hidden = Math.max(Math.abs(q.x),Math.abs(q.y),Math.abs(q.z))>1;
    if (!dot.hidden) visible++;
    dot.style.left = (q.x+1)*50+"%";
    dot.style.top = (1-q.y)*50+"%";
  }
  if (showPlane && a) {
    const outside = projected.length - visible;
    const summary = projected.length + " of " + a.rows.length + " reach the plane." +
      (projected.length < a.rows.length ? (a.rows.length - projected.length === 1 ? " One points away." : " " + (a.rows.length-projected.length) + " point away.") : "") +
      (outside ? " " + outside + " outside view." : "");
    if ($("count").textContent !== summary) $("count").textContent = summary;
  }
  const occupied = [];
  for (const [p, e] of labels) {
    const q = p.clone().project(camera), w = orbit.clientWidth, h = orbit.clientHeight;
    e.hidden = Math.abs(q.x)>1 || Math.abs(q.y)>1 || Math.abs(q.z)>1;
    if (e.hidden) continue;
    const margin = e.offsetWidth / 2 + 3;
    const x = Math.max(margin, Math.min(w - margin, (q.x + 1) * w / 2));
    const y = Math.max(12, Math.min(h - 12, (1 - q.y) * h / 2 + (e.textContent === "Hit" ? -28 : e.textContent === "Fitted board" ? 26 : 0)));
    const shift = [0, -22, 22, -44, 44, -66, 66, -88, 88].find((d) => y + d >= 10 && y + d <= h - 10 && occupied.every(([u, t]) => Math.abs(x - u) > 32 || Math.abs(y + d - t) > 20)) || 0;
    // Keep labels connected to their actual 3D anchors in the distant overview.
    const dx = (q.x + 1) * w / 2 - x, dy = (1 - q.y) * h / 2 - y - shift;
    const leader = Math.hypot(dx, dy);
    e.style.setProperty("--leader", (leader > 15 ? leader : 0) + "px");
    e.style.setProperty("--angle", Math.atan2(dy, dx) + "rad");
    occupied.push([x, y + shift]);
    e.style.left = x + "px";
    e.style.top = y + shift + "px";
  }
}
function resize() {
  if (!a) return;
  if (!renderer) {
    photos();
    section();
    return;
  }
  camera.aspect = orbit.clientWidth / orbit.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(orbit.clientWidth, orbit.clientHeight);
  if (planeView) framePlane();
  photos();
  section();
  if (following) followHit();
  render();
}
function view(side = false) {
  if (!renderer) return;
  camera.up.set(0, 0, 1);
  const azimuth = ci ? .93 : .73;
  const radial = v([Math.cos(azimuth), Math.sin(azimuth), 0]);
  const tangent = v([radial.y, -radial.x, 0]);
  const center = radial.clone().multiplyScalar(ci ? .81 : .60);
  center.z = .29;
  controls.target.copy(center);
  const direction = tangent.addScaledVector(radial, side ? -.35 : -.95);
  direction.z = side ? 0 : .52;
  const distance = Math.max(2.58, (ci ? 3.15 : 2.68) / camera.aspect);
  camera.position.copy(center).addScaledVector(direction.normalize(), distance);
  controls.update();
  render();
}
function overview(side = false) {
  setPlaneView(false);
  following = false;
  intersection();
  build();
  view(side);
}
$("home").onclick = () => overview();
$("side").onclick = () => overview(true);
$("grid").onclick = () => {
  showPlane = !showPlane;
  $("grid").setAttribute("aria-pressed", showPlane);
  if (following || planeView) overview();
  else build();
};
$("follow").onclick = () => {
  if (following) return overview();
  setPlaneView(false);
  following = showPlane = true;
  $("grid").setAttribute("aria-pressed", true);
  intersection();
  build();
};
$("wrap").onclick = () => {
  wrap = !wrap;
  photoShell.visible = wrap;
  $("wrap").setAttribute("aria-pressed", wrap);
  render();
};
function select(i) {
  row = a.rows[i];
  $("corner").value = i;
  const d = deg(row.trial), c = a.params;
  $("metrics").innerHTML = [["Measured (u, v) px", vec(row.uv, 2)], ["DS-MSP angle", fmt(row.angle, 2) + "\xB0"], ["Board point Z", fmt(row.xyz[2], 4) + " m"], ["Reprojection error", fmt(row.err, 3) + " px"]].map(([k, z]) => "<div><small>" + k + "</small><strong>" + z + "</strong></div>").join("");
  $("explain").textContent = "Corner " + row.id + (row.front ? " helped DS-MSP estimate the initial board position and orientation." : " pointed behind the camera with the initial lens. DS-MSP left it out of the first board pose estimate.") + " That estimate used " + a.n + " of " + a.rows.length + " corners. The final lens and pose fit included all " + a.rows.length + ".";
  $("plane").textContent = "q = " + vec(row.q, 5) + "\nr = " + fmt(row.trial, 6) + "  \u2192  " + fmt(d, 3) + "\xB0\np = " + vec(row.plane, 3);
  $("why").textContent = (d >= 90 ? "Clipped at 90\xB0. The tangent becomes enormous. This finite computer value has no useful geometric meaning." : d >= 88 ? "Just below 90\xB0. A tiny change in normalized radius is magnified by a factor of " + Math.round(1 / Math.cos(row.trial) ** 2).toLocaleString("en-US") + " in the plane radius." : "This corner has a finite forward-plane intersection. Compare it with the outermost corner.") + " OpenCV checks how sensitive the board pose is to small changes in the data. Its measure of sensitivity, the condition number for the entire view, reached " + Math.round(a.cond).toLocaleString("en-US") + " against a limit of 1,000,000.";
  $("same").textContent = "b = " + vec(row.same, 5) + "\nLength = " + fmt(norm(row.same), 6) + "\nAngle = " + fmt(d, 3) + "\xB0";
  $("fitted").textContent = "Fitted normalized radius = " + fmt(Math.hypot((row.uv[0] - c[2]) / c[0], (row.uv[1] - c[3]) / c[1]), 5) + "\nAngle = " + fmt(row.angle, 3) + "\xB0\nUnit bearing = " + vec(row.ray, 5);
  $("seed").textContent = "Before refinement, the forward component of the initial ray was " + fmt(row.seed[2], 5) + ". For the first board pose estimate, DS-MSP divided by that component only if it exceeded 0.000001 and the ray was valid. It then refined the lens and board pose together by comparing predicted pixels with all detected corners.";
  $("point").textContent = "Board B (m)  " + vec(row.local, 2) + "\nCamera P (m) " + vec(row.xyz, 5) + "\nRange " + fmt(row.range, 4) + " m\nPredicted " + vec(row.pred, 3) + " px\nMeasured  " + vec(row.uv, 3) + " px";
  $("raw").textContent = "OpenCV update 2 matrix\n" + a.K.map((l) => vec(l, 7)).join("\n") + "\nOpenCV coefficients all zero\nKB order fx fy cx cy k1 k2 k3 k4\nSeed " + vec(a.init, 8) + "\nFinal " + vec(a.params, 8) + "\nR (board to camera)\n" + a.R.map((l) => vec(l, 8)).join("\n") + "\nt (m) " + vec(a.t, 8) + "\nView RMS " + fmt(a.rms, 5) + " px";
  $("rows").innerHTML = data.map((f, j) => f.rows.slice(0, j + 1).map((r, k) => '<tr class="' + (row === r ? "active" : "") + '"><td>' + f.idx + '</td><td><button data-j="' + j + '" data-k="' + k + '">#' + r.id + "</button></td><td>" + fmt(deg(r.trial), 2) + "\xB0</td><td>" + vec(r.plane, 2) + "</td><td>" + fmt(r.angle, 2) + "\xB0</td><td>" + fmt(r.xyz[2], 4) + " m</td><td>" + fmt(r.err, 3) + " px</td></tr>").join("")).join("");
  $("rows").querySelectorAll("button").forEach((btn) => btn.onclick = () => {
    load(+btn.dataset.j, +btn.dataset.k);
    $("frame").scrollIntoView({ block: "center" });
  });
  photos();
  $("reset").onclick();
  const wasFollowing = following;
  intersection();
  if (renderer) build();
  if (wasFollowing && !following) view();
}
function load(i, k = 0) {
  a = data[ci = i];
  im = pics[i];
  $("frame").textContent = "View " + a.idx;
  $("corner").innerHTML = a.rows.map((r, j) => '<option value="' + j + '">#' + r.id + "</option>").join("");
  [0, 1].forEach((j) => $("cam" + j).setAttribute("aria-pressed", i === j));
  following = false;
  select(k);
  resize();
  if (!planeView) view();
}
$("corner").onchange = (e) => select(+e.target.value);
$("cam0").onclick = () => load(0);
$("cam1").onclick = () => load(1);
$("worst").onclick = () => select(0);
$("inner").onclick = () => select(a.rows.length - 1);
Promise.all(pics.map((p) => p.decode())).then(() => {
  if (document.createElement("canvas").getContext("webgl2")) init();
  else {
    orbit.textContent = "Enable WebGL 2 to orbit the board. The image, measurements and angle simulation still work.";
    for (const id of ["home", "side", "wrap", "grid", "print", "stretch", "trialLens", "fitLens"]) $(id).disabled = true;
  }
  load(0, data[0].rows.length - 1);
  new ResizeObserver(resize).observe(orbit);
});
