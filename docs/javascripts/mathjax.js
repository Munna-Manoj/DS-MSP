// MathJax config for pymdownx.arithmatex (generic mode) under Material for MkDocs.
// Re-typesets on SPA-style page swaps so math renders after instant navigation.
window.MathJax = {
  output: { font: "mathjax-stix2" },
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
  },
  options: {
    ignoreHtmlClass: ".*",
    processHtmlClass: "arithmatex",
  },
};

// The initial render belongs to MathJax. Only reprocess subsequent page swaps.
let initialPage = true;
document$.subscribe(() => {
  if (initialPage) {
    initialPage = false;
    return;
  }
  MathJax.startup.promise.then(() => {
    MathJax.typesetClear();
    MathJax.texReset();
    return MathJax.typesetPromise();
  });
});
