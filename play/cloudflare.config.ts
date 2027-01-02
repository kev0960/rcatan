import { defineConfig, exports } from "cf/config";
import * as entrypoint from "./worker/index.ts" with { type: "cf-worker" };

// The site (vite build's output) and the online rooms, as one Worker.
export default defineConfig({
  worker: {
    name: "rcatan-play",
    entrypoint,
    compatibilityDate: "2026-12-15",
    domains: ["catan.jaebumstuff.com"],
    exports: {
      Room: exports.durableObject({ storage: "sqlite" }),
    },
    observability: { enabled: true, traces: { enabled: true } },
  },
});
