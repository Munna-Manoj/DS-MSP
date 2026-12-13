// Rotate the observer and its up vector together. A fixed world up would
// clamp vertical motion at the poles and reverse the drag after crossing one.
import { Vector3 } from "./three-r169.js";

export function navigation(element, camera, render) {
  const target = new Vector3();
  const pointers = new Map();
  let dragged = false;

  function update() {
    camera.lookAt(target);
    render();
  }

  function move(dx, dy, scale = 1, pan = false) {
    const offset = camera.position.clone().sub(target);
    const distance = Math.max(.05, Math.min(350, offset.length() * scale));
    const right = new Vector3(1, 0, 0).applyQuaternion(camera.quaternion);
    const up = new Vector3(0, 1, 0).applyQuaternion(camera.quaternion);
    if (pan) {
      const units = 2 * distance * Math.tan(camera.fov * Math.PI / 360) / element.clientHeight;
      target.addScaledVector(right, -dx * units).addScaledVector(up, dy * units);
    } else if (dx || dy) {
      const axis = right.multiplyScalar(-dy).addScaledVector(up, -dx).normalize();
      const angle = Math.PI * Math.hypot(dx, dy) / element.clientHeight;
      offset.applyAxisAngle(axis, angle);
      camera.up.copy(up).applyAxisAngle(axis, angle).normalize();
    }
    camera.position.copy(target).add(offset.setLength(distance));
    update();
  }

  function gesture() {
    const [a,b] = pointers.values();
    if (!b) return a;
    return { x:(a.x+b.x)/2, y:(a.y+b.y)/2, span:Math.max(1, Math.hypot(a.x-b.x,a.y-b.y)) };
  }

  element.addEventListener("pointerdown", e => {
    if (e.button !== 0 && e.button !== 2) return;
    dragged = pointers.size > 0;
    pointers.set(e.pointerId, {x:e.clientX,y:e.clientY});
    // Capture on the original button so a stationary tap still selects it.
    e.target.setPointerCapture(e.pointerId);
    element.classList.add("dragging");
  });
  element.addEventListener("pointermove", e => {
    const point = pointers.get(e.pointerId);
    if (!point) return;
    const before = gesture();
    if (!dragged && Math.hypot(point.x-e.clientX,point.y-e.clientY) < 4) return;
    dragged = true;
    pointers.set(e.pointerId, {x:e.clientX,y:e.clientY});
    const after = gesture();
    move(after.x-before.x, after.y-before.y, before.span ? before.span/after.span : 1,
      pointers.size > 1 || e.shiftKey || (e.buttons & 2));
  });
  function release(e) {
    pointers.delete(e.pointerId);
    if (!pointers.size) element.classList.remove("dragging");
  }
  for (const type of ["pointerup","pointercancel","lostpointercapture"]) {
    element.addEventListener(type, release);
  }
  element.addEventListener("click", e => {
    if (dragged && e.detail) e.stopPropagation();
  }, true);
  element.addEventListener("contextmenu", e => e.preventDefault());
  element.addEventListener("wheel", e => {
    e.preventDefault();
    const delta = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? element.clientHeight : 1);
    move(0,0,Math.exp(Math.max(-1, Math.min(1, delta * (e.ctrlKey ? .009 : .0015)))));
  }, {passive:false});
  element.querySelector("canvas").addEventListener("keydown", e => {
    const step = {ArrowLeft:[-16,0], ArrowRight:[16,0], ArrowUp:[0,-16], ArrowDown:[0,16],
      "+":[0,0,.9], "=":[0,0,.9], "-":[0,0,1/.9]}[e.key];
    if (!step) return;
    e.preventDefault();
    move(step[0],step[1],step[2],e.shiftKey);
  });
  return {target,update};
}
