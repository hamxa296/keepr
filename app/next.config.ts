import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
  // Cross-origin isolation lets onnxruntime-web use multi-threaded wasm (SharedArrayBuffer),
  // which is what a real deployment would ship, so the speed test measures that.
  async headers() {
    // Models and wasm runtimes are ~48 MB: let phones keep them for a week instead of revalidating
    // every visit (D47). A changed model ships under the same name, so a week is the most it can lag.
    const cache = { key: "Cache-Control", value: "public, max-age=604800, stale-while-revalidate=2592000" };
    return [
      { source: "/models/:path*", headers: [cache] },
      { source: "/ort/:path*", headers: [cache] },
      { source: "/mediapipe/:path*", headers: [cache] },
      {
        source: "/:path*",
        headers: [
          { key: "Cross-Origin-Opener-Policy", value: "same-origin" },
          { key: "Cross-Origin-Embedder-Policy", value: "require-corp" },
        ],
      },
    ];
  },
};

export default nextConfig;
