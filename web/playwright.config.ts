import path from "node:path";
import { defineConfig, devices } from "@playwright/test";

const BACKEND = path.resolve(process.cwd(), "..", "backend");
const API_URL = "http://localhost:8000";
const WEB_URL = "http://localhost:3000";

// A dedicated, disposable database for the end-to-end run — never the dev database.
const E2E_DATABASE_URL =
  "postgresql+psycopg://paperpilot:paperpilot@localhost:5433/paperpilot_e2e";

// Boots the whole stack and runs one end-to-end flow. The API uses the deterministic `stub`
// LLM provider, so the run needs neither Ollama nor an API key. Postgres must be up
// (`docker compose up -d db`), and browsers installed once (`npx playwright install chromium`).
export default defineConfig({
  testDir: "./e2e",
  timeout: 120_000,
  expect: { timeout: 15_000 },
  fullyParallel: false,
  workers: 1,
  reporter: "list",
  use: { baseURL: WEB_URL, trace: "on-first-retry" },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: [
    {
      // Create a fresh e2e database, migrate it, then serve the API. Playwright runs this
      // through a shell, so `&&` works on Windows and POSIX alike.
      command:
        "uv run python scripts/create_db.py && uv run alembic upgrade head && " +
        "uv run uvicorn app.main:app --host 127.0.0.1 --port 8000",
      cwd: BACKEND,
      url: `${API_URL}/health`,
      timeout: 180_000, // first start loads the embedding model
      reuseExistingServer: !process.env.CI,
      env: {
        LLM_PROVIDER: "stub",
        DATABASE_URL: E2E_DATABASE_URL,
        HF_HUB_OFFLINE: "1",
      },
    },
    {
      command: "npm run dev",
      url: WEB_URL,
      timeout: 120_000,
      reuseExistingServer: !process.env.CI,
      env: { NEXT_PUBLIC_API_URL: API_URL },
    },
  ],
});
