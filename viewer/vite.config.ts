import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { Connect, Plugin } from "vite";
import { defineConfig } from "vite";

const ROOT_DIR = path.dirname(fileURLToPath(import.meta.url));

function staticReplays404Plugin(): Plugin {
  const makeMiddleware = (baseDir: string): Connect.NextHandleFunction => {
    return (req, res, next) => {
      const urlPath = (req.url || "").split("?")[0];
      if (!urlPath.startsWith("/replays/")) {
        next();
        return;
      }
      const relative = decodeURIComponent(urlPath.slice(1));
      const fullPath = path.resolve(baseDir, relative);
      const rootDir = path.resolve(baseDir, "replays");
      if (!fullPath.startsWith(rootDir + path.sep) || !fs.existsSync(fullPath) || fs.statSync(fullPath).isDirectory()) {
        res.statusCode = 404;
        res.setHeader("Content-Type", "text/plain; charset=utf-8");
        res.end("Not Found");
        return;
      }
      next();
    };
  };

  return {
    name: "static-replays-404",
    configureServer(server) {
      server.middlewares.use(makeMiddleware(path.resolve(ROOT_DIR, "public")));
    },
    configurePreviewServer(server) {
      server.middlewares.use(makeMiddleware(path.resolve(ROOT_DIR, "dist")));
    },
  };
}

export default defineConfig({
  plugins: [staticReplays404Plugin()],
  build: {
    outDir: "dist",
    sourcemap: false,
  },
});
