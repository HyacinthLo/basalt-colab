import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";
import { viteSingleFile } from "vite-plugin-singlefile";

export default defineConfig({
  plugins: [
    vue({
      template: {
        compilerOptions: {
          isCustomElement: (tag) => tag === "selectedcontent",
        },
      },
    }),
    viteSingleFile({
      removeViteModuleLoader: true,
      outputFileName: "console.html",
    }),
  ],
  build: {
    target: "es2022",
    outDir: "../basalt_colab/web",
    emptyOutDir: false,
    cssMinify: true,
    minify: "esbuild",
    rollupOptions: {
      output: {
        manualChunks: undefined,
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      "/_control": "http://127.0.0.1:18080",
      "/v1": "http://127.0.0.1:18080",
    },
  },
});
