import { cloudflareTest } from "@cloudflare/vitest-plugin";
import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    projects: [
      // The online rooms, in the Workers runtime.
      {
        plugins: [cloudflareTest({ config: true })],
        test: { name: "worker", include: ["worker/**/*.test.ts"] },
      },
      { test: { name: "page", include: ["src/**/*.test.ts"] } },
    ],
  },
});
