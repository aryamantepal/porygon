import { defineConfig } from "@playwright/test";

// Set PLAYWRIGHT_CHROME_PATH to use an installed Chrome instead of Playwright's bundled Chromium.
const chromePath = process.env.PLAYWRIGHT_CHROME_PATH;

export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  retries: 0,
  use: {
    baseURL: "http://127.0.0.1:4173",
    headless: true,
    launchOptions: chromePath ? { executablePath: chromePath } : undefined,
    viewport: { width: 1120, height: 860 },
  },
  webServer: {
    command: "npm run preview -- --host 127.0.0.1 --port 4173",
    url: "http://127.0.0.1:4173/",
    reuseExistingServer: !process.env.CI,
    timeout: 15_000,
  },
});
