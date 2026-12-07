import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// A fully static site: no API, no proxy. `base: "./"` lets the built dist/
// be served from any path.
export default defineConfig({
  base: "./",
  plugins: [react()],
  worker: { format: "es" },
  // Both load their own .wasm by URL; pre-bundling would break those URLs.
  optimizeDeps: { exclude: ["onnxruntime-web", "@rcatan/engine-wasm"] },
  server: { port: 5175, host: true, allowedHosts: [".ts.net"] },
});
