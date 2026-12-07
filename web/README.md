# CareMind web

Angular 21 front end of CareMind, with an interactive 3D garment (Three.js). It talks to the
FastAPI backend (`/ask`, `/meta`) through the dev-server proxy (`proxy.conf.json`, `/api` →
`http://localhost:8000`), so the API needs no CORS setup.

```bash
# backend (from the repo root): Postgres, Ollama, then the API
docker compose up -d
uvicorn caremind.api.main:app --port 8000

# front end
cd web
npm install
npm start          # http://localhost:4200
npm test           # unit + component tests (Vitest)
npm run build      # production build in dist/web
```

## Structure

| Path | Role |
|---|---|
| `src/app/core/` | API client and models, conversation store (signals), answer parsing (citations, lists), FR/EN texts, materials and garment zones |
| `src/app/scene/` | `garment-scene.ts`: Three.js scene (procedural sweater, fabric material per textile, care label, "threads" while answering); `garment-viewer.ts`: Angular host with HTML hotspots |
| `src/app/chat/` | Chat panel, answer rendering (clickable citations, source cards, label reading, fictional providers, technical trace), progress steps |

Notes:

- Three.js is lazy-loaded (separate chunk, ~130 kB gzipped); the initial bundle is ~65 kB.
- Hotspots are real buttons positioned over the canvas: keyboard and screen-reader friendly.
  Without WebGL they fall back to a list of buttons.
- `prefers-reduced-motion` stops the auto-rotation and animations; light and dark themes follow
  the system.
- Progress steps during `/ask` are time-based estimates (the API is not streamed); the real
  per-step latencies are shown afterwards in expert mode.
