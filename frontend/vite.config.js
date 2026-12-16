import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// set by docker compose
const apiHost = process.env.API_HOST || '127.0.0.1:8000';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: `http://${apiHost}`,
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
      '/ws': {
        target: `ws://${apiHost}`,
        ws: true,
      },
    },
  },
});
