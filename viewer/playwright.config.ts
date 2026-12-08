import fs from "node:fs";
import { defineConfig } from "@playwright/test";

const systemChrome = "/usr/local/bin/google-chrome";
const useSystemChrome = fs.existsSync(systemChrome);

export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  retries: 0,
  use: {
    baseURL: "http://127.0.0.1:4173",
    headless: true,
    launchOptions: useSystemChrome ? { executablePath: systemChrome } : undefined,
    viewport: { width: 1120, height: 860 },
  },
  webServer: {
    command: "npm run preview -- --host 127.0.0.1 --port 4173",
    url: "http://127.0.0.1:4173/",
    reuseExistingServer: !process.env.CI,
    timeout: 15_000,
  },
});
