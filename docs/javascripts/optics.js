// NFR-DOCS-001. Show original photo coordinates from tools/build_optics_examples.py.
const opticsAssets = new URL("../assets/", document.currentScript.src);

async function mountOptics(root) {
  const mode = root.dataset.optics;
  const errors = mode === "error";
  const data = await fetch(new URL("optics.json", opticsAssets));
  if (!data.ok) throw new Error(data.statusText);
  const example = await data.json();
  const { photos, lens } = example;
  root.innerHTML = `
    <div class="photo-tools">
      <label>Frame <select><option value="0">01</option><option value="1">02</option></select></label>
      <label>Corner <select>${photos[0].keypoints_2d.map((_,i) =>
        `<option value="${i}">${i+1}</option>`).join("")}</select></label>
      ${errors ? '<button type="button">Largest error</button>' : ""}
    </div>
    <div class="photo-field">
      <img alt="Fisheye photograph of a checkerboard in an office">
      <svg viewBox="0 0 ${lens.width} ${lens.height}" aria-hidden="true"></svg>
    </div>
    <div class="photo-inspection">
      <svg viewBox="-9 -9 18 18" aria-hidden="true"></svg>
      <output aria-live="polite"></output>
    </div>`;
  const [frame, corner] = root.querySelectorAll("select");
  const image = root.querySelector("img");
  const [overlay, crop] = root.querySelectorAll("svg");
  const output = root.querySelector("output");
  const photo = () => photos[Number(frame.value)];
  const gaps = () => photo().predicted.map(([x,y],i) => {
    const [u,v] = photo().keypoints_2d[i];
    return Math.hypot(x-u, y-v);
  });
  function inspect() {
    const { file, keypoints_2d: pixels, rays, predicted } = photo();
    const selected = Number(corner.value);
    const [u,v] = pixels[selected];
    const src = new URL(file, opticsAssets).href;
    if (image.src !== src) image.src = src;
    overlay.innerHTML = pixels.map(([x,y],i) =>
      `<circle cx="${x+.5}" cy="${y+.5}" r="${i===selected?26:6}" fill="${i===selected?"none":"#71f2ff"}" stroke="${i===selected?"#ffbd44":"#17304a"}" stroke-width="${i===selected?6:2}"/>`).join("");
    const [x,y] = predicted[selected];
    // Pixel centers have integer coordinates in the fixture, half-integers in SVG.
    crop.innerHTML = `
      <image href="${src}" x="${-u-.5}" y="${-v-.5}" width="${lens.width}" height="${lens.height}"/>
      <path d="M-2 0H2M0 -2V2" stroke="#00ecff" stroke-width=".2"/>
      ${errors ? `<circle cx="${x-u}" cy="${y-v}" r=".46" fill="none" stroke="#ffbc33" stroke-width=".19"/>` : ""}`;
    const ray = rays[selected];
    const row = (key, value) => `<div><span>${key}</span><b>${value}</b></div>`;
    const pair = (a,b) => a.toFixed(2) + ", " + b.toFixed(2);
    let lines = row("Recorded pixel", pair(u,v));
    if (errors) {
      const distances = gaps();
      const sorted = [...distances].sort((a,b) => a-b);
      lines += row("Predicted pixel", pair(x,y))
        + row("Corner error", distances[selected].toFixed(3)+" px")
        + row("Frame median", ((sorted[14]+sorted[15])/2).toFixed(3)+" px");
    } else if (mode === "ray") {
      lines += row("Angle from axis", (Math.acos(ray[2])*180/Math.PI).toFixed(2)+"°")
        + row("Right", ray[0].toFixed(4)) + row("Down", ray[1].toFixed(4)) + row("Forward", ray[2].toFixed(4));
    } else {
      lines += ["Right", "Down", "Forward"].map((name,i) =>
        row(name, (ray[i]*2.3).toFixed(4)+" m")).join("");
    }
    output.innerHTML = lines;
  }
  overlay.onclick = event => {
    const bounds = overlay.getBoundingClientRect();
    const x = (event.clientX-bounds.left)*lens.width/bounds.width-.5;
    const y = (event.clientY-bounds.top)*lens.height/bounds.height-.5;
    const distances = photo().keypoints_2d.map(([u,v]) => Math.hypot(u-x,v-y));
    corner.selectedIndex = distances.indexOf(Math.min(...distances));
    inspect();
  };
  if (errors) root.querySelector("button").onclick = () => {
    const distances = gaps();
    corner.selectedIndex = distances.indexOf(Math.max(...distances));
    inspect();
  };
  frame.onchange = corner.onchange = inspect;
  inspect();
  if (mode === "ray") {
    try {
      const lab = await import("./board-lab.js");
      await lab.mountBoard(root, example, opticsAssets);
    } catch (error) {
      document.querySelector("[data-board-lab]").textContent = "Remap unavailable. Reload to retry.";
      console.warn(error);
    }
  }
}

document$.subscribe(() => {
  document.querySelectorAll("[data-optics]:empty").forEach(root => {
    mountOptics(root).catch(() => { root.textContent = "Photo unavailable. Reload to retry."; });
  });
});
