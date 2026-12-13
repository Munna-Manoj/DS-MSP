// Costs and candidate locations are computed by tools/build_stereo_lesson.py.
export async function stereoLesson(root) {
  const base = new URL("../assets/stereo/", import.meta.url);
  const data = await (await fetch(new URL("sweep.json",base))).json();
  root.innerHTML = `
    <div class="lab-tools">
      <label>Right image <select><option>Original fisheye</option><option>Pinhole · 190 px</option><option>Tight crop · 380 px</option></select></label>
      <label>Left pixel <select>${data.views[0].samples.map(s=>`<option>${s.pixel.join(", ")}</option>`).join("")}</select></label>
    </div>
    <div class="sweep-pair">
      <div><div class="lab-raster"><img alt="Left TUM-VI reference frame"><i></i></div><small>Left · fixed observation</small></div>
      <div><div class="lab-raster"><img alt="Right TUM-VI source frame"><i></i></div><small>Right · candidate projection</small></div>
    </div>
    <div class="lab-tools">Far <input aria-label="Inverse range candidate" type="range" min="0" max="47" value="9"> Near <button>Lowest cost</button></div>
    <svg role="img" aria-label="Cost by candidate, lower is better" viewBox="0 0 480 76"></svg>
    <output aria-live="polite"></output>
    <div class="lab-output">
      <div class="lab-raster"><img alt="Winning ranges in the left camera, black where no sample is supported"><i></i></div>
      <div><b>Usable reference pixels</b><p></p>Black · no overlap<br>Blue · far<br>Red · near</div>
    </div>`;
  const [camera,probe] = root.querySelectorAll("select");
  const slider = root.querySelector("input");
  const [left,right,map] = root.querySelectorAll("img");
  const [ref,target,location] = root.querySelectorAll("i");
  left.src = new URL("cam0.png",base);
  const mark = (node,[x,y]) => {
    node.style.left = 100*(x+.5)/512+"%";
    node.style.top = 100*(y+.5)/512+"%";
  };
  function draw(best=false) {
    const view = data.views[camera.selectedIndex];
    const sample = view.samples[probe.selectedIndex];
    const costs = sample.costs;
    const valid = costs.filter(c=>c!==null);
    const minimum = Math.min(...valid);
    if (best && valid.length) slider.value = costs.indexOf(minimum);
    const k = Number(slider.value);
    const src = new URL(view.name+".png",base).href;
    if (right.src!==src) {
      right.src = src;
      map.src = new URL(view.name+"-range.png",base);
    }
    mark(ref,sample.pixel);
    mark(location,sample.pixel);
    target.hidden = costs[k]===null;
    if (!target.hidden) mark(target,sample.locations[k]);
    root.querySelector("button").disabled = !valid.length;
    const peak = Math.max(1,...valid);
    root.querySelector("svg").innerHTML = costs.map((c,i)=>{
      const h = c===null ? 2 : 3+c*64/peak;
      return `<rect x="${i*10}" y="${71-h}" width="8" height="${h}" fill="${i===k?"#d47520":c===null?"#99a6ae":"#348684"}"/>`;
    }).join("")+`<path d="M${k*10+4} 0v75" stroke="#d47520" stroke-width="2"/>`;
    root.querySelector("output").textContent = data.ranges[k].toFixed(3)+" m · "+
      (costs[k]===null ? "Outside right image" : "Cost "+costs[k].toFixed(3))+
      " · "+valid.length+" of 48 candidates visible";
    root.querySelector("p").textContent = view.count.toLocaleString("en-US")+" / 262,144";
  }
  for (const el of [slider,camera,probe]) el.oninput = () => draw();
  root.querySelector("button").onclick = () => draw(true);
  draw(true);
}

document$.subscribe(() => document.querySelectorAll("[data-sweep]:empty").forEach(root =>
  stereoLesson(root).catch(() => {root.textContent="Could not load the stereo sample. Reload to retry.";})));
