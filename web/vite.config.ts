import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Two builds of one app:
// - `npm run build` (mode "production"): the public demo on GitHub Pages under
//   "/DS-MSP/studio/". There is no server there, so only the Learn page works.
// - `npm run build:studio` (mode "studio"): the interface `ds-msp studio` serves, written into
//   the Python package (ds_msp/studio/static) with relative asset paths.
// Dev (`npm run dev`) proxies /api to a local `ds-msp studio --no-browser` on port 8765.

// The public page needs a title and text that search engines and link previews can read
// without running the app. React replaces the contents of #root when it starts. The local
// Studio build keeps the plain page from index.html.
const PAGE = {
  url: "https://munna-manoj.github.io/DS-MSP/studio/",
  title: "Interactive fisheye lens model demo | DS-MSP",
  description:
    "See how fisheye camera models project a 3D scene, in your browser. Compare Double Sphere, Kannala-Brandt, EUCM, UCM and RadTan, and convert a calibration between them.",
  image: "https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/docs/assets/readme/social-preview.png",
};
const publicPage = (): Plugin => ({
  name: "public-page-metadata",
  transformIndexHtml: (html) => ({
    html: html
      .replace(/<title>.*?<\/title>/s, `<title>${PAGE.title}</title>`)
      .replace(/<meta\s+name="description"[^>]*>/s, `<meta name="description" content="${PAGE.description}" />`)
      .replace(
        '<div id="root"></div>',
        `<div id="root"><main style="max-width:40rem;margin:4rem auto;padding:0 1.5rem;font:1rem/1.6 sans-serif"><h1>Interactive fisheye lens models</h1><p>${PAGE.description}</p><p><a href="/DS-MSP/">DS-MSP camera calibration documentation</a></p></main></div>`,
      ),
    tags: [
      { tag: "link", attrs: { rel: "canonical", href: PAGE.url }, injectTo: "head" },
      ...Object.entries({ type: "website", ...PAGE }).map(([k, content]) => ({
        tag: "meta",
        attrs: { property: `og:${k}`, content },
        injectTo: "head" as const,
      })),
      { tag: "meta", attrs: { name: "twitter:card", content: "summary_large_image" }, injectTo: "head" },
    ],
  }),
});

export default defineConfig(({ command, mode }) => {
  const studio = mode === "studio";
  return {
    base: studio ? "./" : command === "build" ? "/DS-MSP/studio/" : "/",
    plugins: [react(), tailwindcss(), ...(command === "build" && !studio ? [publicPage()] : [])],
    define: { __HAS_SERVER__: JSON.stringify(studio || command === "serve") },
    build: studio
      ? { outDir: "../ds_msp/studio/static", emptyOutDir: false, chunkSizeWarningLimit: 1500 }
      : { chunkSizeWarningLimit: 1500 },
    server: { proxy: { "/api": "http://127.0.0.1:8765" } },
  };
});
