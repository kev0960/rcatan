import { defineConfig } from "vite";
import { cloudflare } from "@cloudflare/vite-plugin";
import react from "@vitejs/plugin-react";

// The site and, in cloudflare.config.ts, the Worker for online games.
// `base: "./"` lets the site alone be served from any path.
export default defineConfig({
  base: "./",
  plugins: [react(), cloudflare()],
  worker: { format: "es" },
  // Both load their own .wasm by URL; pre-bundling would break those URLs.
  optimizeDeps: { exclude: ["onnxruntime-web", "@rcatan/engine-wasm"] },
  server: { port: 5175, host: true, allowedHosts: [".ts.net"] },
});
