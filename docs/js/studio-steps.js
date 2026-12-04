// Step-through viewer for the Studio tutorials. Turns every
//   <div class="studio-steps" data-autoplay="4000"> <figure><img ...><figcaption>...</figcaption></figure> ... </div>
// into one-step-at-a-time slides with previous/next buttons, step dots, a "Step N of M"
// counter, arrow-key navigation and optional autoplay (data-autoplay = milliseconds per step;
// it pauses while the pointer or keyboard focus is inside, and stops after any manual action).
// Without JavaScript the block stays a plain vertical list of figures (see studio-steps.css).
(function () {
  "use strict";

  function el(tag, cls, attrs) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (attrs) Object.keys(attrs).forEach(function (k) { n.setAttribute(k, attrs[k]); });
    return n;
  }

  function setup(root) {
    if (root.getAttribute("data-ready")) return; // already wired (instant navigation re-runs)
    var figs = Array.prototype.slice.call(root.querySelectorAll(":scope > figure"));
    if (figs.length < 2) return;
    root.setAttribute("data-ready", "1");
    root.classList.add("studio-steps--on");
    root.setAttribute("role", "region");
    root.setAttribute("aria-roledescription", "step viewer");
    root.setAttribute("aria-label", root.getAttribute("data-label") || "Studio walkthrough");
    root.tabIndex = 0;

    var stage = el("div", "studio-steps__stage");
    var live = el("div", "studio-steps__live", { "aria-live": "off" });
    figs.forEach(function (f, i) {
      f.classList.add("studio-steps__slide");
      f.setAttribute("aria-hidden", i ? "true" : "false");
      stage.appendChild(f);
    });

    var bar = el("div", "studio-steps__bar");
    var prev = el("button", "studio-steps__btn", { type: "button", "aria-label": "Previous step" });
    prev.textContent = "Previous";
    var next = el("button", "studio-steps__btn studio-steps__btn--next", { type: "button", "aria-label": "Next step" });
    next.textContent = "Next";
    var count = el("span", "studio-steps__count");
    var dots = el("div", "studio-steps__dots", { role: "tablist" });
    var dotEls = figs.map(function (_, i) {
      var d = el("button", "studio-steps__dot", { type: "button", role: "tab", "aria-label": "Go to step " + (i + 1) });
      d.addEventListener("click", function () { userGo(i); });
      dots.appendChild(d);
      return d;
    });
    bar.appendChild(prev);
    bar.appendChild(count);
    bar.appendChild(next);

    root.appendChild(stage);
    root.appendChild(bar);
    root.appendChild(dots);
    root.appendChild(live);

    var cur = 0, timer = null, autoplay = parseInt(root.getAttribute("data-autoplay"), 10) || 0;
    var reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced) autoplay = 0;
    var hovering = false, visible = true, stopped = false;

    function show(i) {
      cur = (i + figs.length) % figs.length;
      figs.forEach(function (f, k) {
        var on = k === cur;
        f.classList.toggle("is-active", on);
        f.setAttribute("aria-hidden", on ? "false" : "true");
        dotEls[k].classList.toggle("is-active", on);
        dotEls[k].setAttribute("aria-selected", on ? "true" : "false");
      });
      count.textContent = "Step " + (cur + 1) + " of " + figs.length;
      prev.disabled = cur === 0;
      next.disabled = cur === figs.length - 1;
      var cap = figs[cur].querySelector("figcaption");
      live.textContent = autoplay && !stopped ? "" : "Step " + (cur + 1) + " of " + figs.length + ". " + (cap ? cap.textContent : "");
    }

    function stopTimer() { if (timer) { clearInterval(timer); timer = null; } }
    function startTimer() {
      stopTimer();
      if (!autoplay || stopped || hovering || !visible) return;
      timer = setInterval(function () { show(cur + 1 >= figs.length ? 0 : cur + 1); }, autoplay);
    }
    function userGo(i) {
      stopped = true; stopTimer(); live.setAttribute("aria-live", "polite");
      show(Math.max(0, Math.min(figs.length - 1, i)));
    }

    prev.addEventListener("click", function () { userGo(cur - 1); });
    next.addEventListener("click", function () { userGo(cur + 1); });
    root.addEventListener("keydown", function (e) {
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      if (e.key === "ArrowRight") { userGo(cur + 1); e.preventDefault(); }
      else if (e.key === "ArrowLeft") { userGo(cur - 1); e.preventDefault(); }
      else if (e.key === "Home") { userGo(0); e.preventDefault(); }
      else if (e.key === "End") { userGo(figs.length - 1); e.preventDefault(); }
    });
    root.addEventListener("mouseenter", function () { hovering = true; stopTimer(); });
    root.addEventListener("mouseleave", function () { hovering = false; startTimer(); });
    root.addEventListener("focusin", function () { hovering = true; stopTimer(); });
    root.addEventListener("focusout", function () { hovering = false; startTimer(); });
    if (autoplay && "IntersectionObserver" in window) {
      new IntersectionObserver(function (entries) {
        visible = entries[0].isIntersecting; if (visible) startTimer(); else stopTimer();
      }, { threshold: 0.4 }).observe(root);
    }
    // A click on a screenshot opens it at full size in a new tab (the column is narrower than the image).
    figs.forEach(function (f) {
      var im = f.querySelector("img");
      if (!im || im.closest("a")) return;
      im.title = "Open at full size";
      im.addEventListener("click", function () { window.open(im.currentSrc || im.src, "_blank", "noopener"); });
    });
    // Pre-load the other images so a step change never shows an empty frame.
    figs.forEach(function (f) { var im = f.querySelector("img"); if (im) im.loading = "eager"; });

    show(0);
    startTimer();
  }

  function init() {
    Array.prototype.forEach.call(document.querySelectorAll(".studio-steps"), setup);
  }

  // Material's instant navigation replaces the page without a reload; document$ fires on
  // every page view. Fall back to DOMContentLoaded for a plain build.
  if (typeof document$ !== "undefined" && document$.subscribe) {
    document$.subscribe(init);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
