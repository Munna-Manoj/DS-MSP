// Ruler readings are in millimetres. Images are previews of the linked A4 PDFs.
(() => {
  const boards = [
    ["ChArUco A", "charuco-a", 5, 7, 30, "24 inner corners · IDs 0–16"],
    ["ChArUco B", "charuco-b", 5, 7, 30, "24 inner corners · IDs 17–33"],
    ["Checkerboard", "checkerboard", 6, 9, 20, "5 × 8 inner corners"],
    ["AprilGrid", "aprilgrid", 4, 6, 30, "IDs 0–23 · include the small outer squares"],
  ];

  function mount(box) {
    if (box.querySelector("select")) return;
    const template = document.createElement("template");
    template.innerHTML = `
      <div class="print-board">
        <div class="print-preview"></div>
        <div>
          <label>Target<select>${boards.map(([name]) => `<option>${name}</option>`).join("")}</select></label>
          <p class="print-dims"></p>
          <div class="print-readings">
            <label>Across (mm)<input type="number" step="any" min="0" required></label>
            <label>Down (mm)<input type="number" step="any" min="0" required></label>
          </div>
          <div class="print-presets"><button type="button">Design size</button><button type="button">Simulate 95%</button></div>
          <output aria-live="polite"></output>
        </div>
      </div>`;
    const root = template.content.firstElementChild;
    const select = root.querySelector("select");
    const [across, down] = root.querySelectorAll("input");
    const output = root.querySelector("output");
    const [reset, shrink] = root.querySelectorAll("button");

    function show() {
      const [, file, cols, rows, side, caption] = boards[select.selectedIndex];
      const tags = file === "aprilgrid";
      const gap = tags ? 9 : 0;
      const w = cols * side + (cols + 1) * gap;
      const h = rows * side + (rows + 1) * gap;
      const x = (210 - w) / 2;
      const y = (297 - h) / 2;
      const image = box.dataset.assets + file + ".png";
      root.querySelector(".print-preview").innerHTML = `
        <svg viewBox="0 0 210 297" role="img" aria-label="A4 preview. Measure the pattern ${w} millimetres across and ${h} down, excluding margins.">
          <image href="${image}" width="210" height="297" preserveAspectRatio="none"/>
          <rect x="${x}" y="${y}" width="${w}" height="${h}" fill="none" stroke="#00756e" stroke-width="1" stroke-dasharray="3 2" visibility="hidden"/>
          <path stroke="#00756e" fill="none" d="M${x} ${y-6}v-10m0 5h${w}m0 -5v10 M${x-6} ${y}h-10m5 0v${h}m-5 0h10"/>
          <g text-anchor="middle" fill="#00615c" font-size="10" font-weight="bold">
            <text x="105" y="${y-16}">${w} mm</text>
            <text transform="translate(${x-15} 148.5) rotate(-90)">${h} mm</text>
          </g>
          <text x="105" y="285" text-anchor="middle" fill="#495a72" font-size="8">A4 preview · print the PDF</text>
        </svg>`;
      root.querySelector(".print-dims").textContent = `${cols} × ${rows} ${tags ? "tags" : "squares"} · ${caption}`;
      const fmt = n => Number(n.toFixed(4));
      function calculate() {
        const a = across.valueAsNumber / w;
        const b = down.valueAsNumber / h;
        const preview = root.querySelector("image");
        const outline = root.querySelector("rect");
        preview.removeAttribute("transform");
        outline.setAttribute("visibility", "hidden");
        if (!(a > 0 && b > 0 && a*w <= 210 && b*h <= 297)) {
          output.textContent = "Enter two positive spans that fit on an A4 sheet in millimetres.";
          return;
        }
        if (a !== 1 || b !== 1) {
          preview.setAttribute("transform", `translate(105 148.5) scale(${a} ${b}) translate(-105 -148.5)`);
          outline.setAttribute("visibility", "visible");
        }
        const comparison = `Across ${fmt(100*a)}% · Down ${fmt(100*b)}% of design.`;
        const result = Math.abs(a-b) > 1e-10
          ? "The two scales differ. Check again against ruler precision before using one size."
          : tags
            ? `For a uniform print, expect tags ${fmt(a*side)} mm wide and gaps ${fmt(a*gap)} mm wide.`
            : `One square measures ${fmt(a*side)} mm (${fmt(a*side/1000)} m).`;
        output.textContent = comparison + " " + result;
      }
      function preset(factor) {
        across.value = fmt(w*factor);
        down.value = fmt(h*factor);
        calculate();
      }
      across.oninput = down.oninput = calculate;
      reset.onclick = () => preset(1);
      shrink.onclick = () => preset(0.95);
      preset(1);
    }
    select.onchange = show;
    show();
    box.replaceChildren(root);
  }
  const init = () => document.querySelectorAll("[data-board-check]").forEach(mount);
  if (typeof document$ !== "undefined") document$.subscribe(init);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
