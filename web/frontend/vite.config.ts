import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// npm run dev serves the page on :5173 and passes API calls to the running Python server.
// The Host header stays as the browser sent it, because the server checks that it matches Origin.
export default defineConfig({
  plugins: [react()],
  base: "/",
  server: { proxy: { "/api": { target: "http://127.0.0.1:8600", changeOrigin: false } } },
  build: { chunkSizeWarningLimit: 900 },
});
