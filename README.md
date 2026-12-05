# hermes-core

A domain-pluggable multi-agent platform built on [Agno](https://github.com/agno-agi/agno). The core provides chat, agent teams, per-message tool selection, web "scouts", background jobs, storage and bring-your-own Gemini sign-in. Everything specific to a product lives in a **domain pack** under `src/domains/` that the core loads by name.

The repository ships with [`example`](src/domains/example/), the smallest complete pack, as a template. See [docs/adding-a-domain.md](docs/adding-a-domain.md) to build your own.

---

## How it fits together

```mermaid
flowchart LR
    subgraph Core["Core (domain-neutral)"]
        App["create_app()<br/>src/api/main.py"]
        Chat["POST /api/chat<br/>hooks → team → NDJSON stream"]
        Team["Team builder<br/>src/core/team.py"]
        Tools["Tool selector<br/>LLM router + embeddings + rules"]
        Scout["Scout engine<br/>Hermes agent adapter"]
        Jobs["Scheduler"]
        Store["SQLite repositories"]
        BYOM["Gemini BYOM<br/>/auth/google/*"]
    end
    subgraph Packs["Domain packs (src/domains/*)"]
        EX["example"]
        YOURS["your pack<br/>agents · routers · pages · jobs · tool registry · hooks"]
    end
    Env["HERMES_DOMAINS"] --> App
    App -- "loads manifests" --> EX & YOURS
    App --> Chat --> Team --> Tools
    YOURS -. "uses" .-> Scout & Store & Jobs
    Team -- "LLM calls" --> TZ["TensorZero gateway"]
```

A request to `/api/chat`:

1. **Chat hooks** of the active domains run first; one can answer directly (e.g. from a cache).
2. Otherwise each domain's **tool selector** picks the tools relevant to the message (LLM router + embedding similarity, then the domain's rules), and the **team** is built from the domains' agents with those tools.
3. The team's answer is **streamed as NDJSON** events (`processing`, `tool_call`, `tool_result`, `streaming`, `success`, `error`) and saved to the session history.

The model is the user's own Gemini (connected via Google sign-in). If the user has not connected and `GEMINI_API_KEY` is set, the server's key is used for everyone; otherwise chat returns an error asking to connect.

## Project layout

```
src/
├── api/                  HTTP layer: create_app(), core routes (chat, sessions, health), generic chat page
├── core/                 domain-neutral engine
│   ├── domain.py         Domain manifest contract + loader
│   ├── team.py           team assembled from manifests
│   ├── agents/           agent registry
│   ├── tools/            tool selector (strategies, embedding index, rules)
│   ├── scout/            scout engine, repository, Hermes adapter
│   ├── storage/          SQLite database + session repository
│   ├── mcp/              MCPRegistry (reads a domain's mcp.json)
│   ├── scheduler.py      background jobs
│   ├── settings.py       shared settings
│   ├── tensorzero_config.py  gateway config = root file + domain fragments
│   └── paths.py          repo root / logs dir
├── services/             gemini_byom (bring-your-own Gemini), memory
├── utils/                model_builder (TensorZero routing, key rotation), streaming, logger
└── domains/
    └── example/          template pack (incl. its tensorzero.toml)
tests/                    offline test suite + snapshots
scripts/                  embeddings refresh, TensorZero config builder
docs/                     adding-a-domain.md
tensorzero.toml           LLM gateway and models (functions come from each pack)
```

## Quick start

```bash
cp .env.example .env          # fill in the keys you need
pip install -e ".[dev]"
uvicorn src.api.main:app --reload --port 8000
```

Open http://localhost:8000 for the chat page. Serve other packs with `HERMES_DOMAINS`:

```bash
HERMES_DOMAINS=travel uvicorn src.api.main:app --reload
HERMES_DOMAINS=travel,example uvicorn src.api.main:app --reload   # the first one names the app and team
```

With Docker (backend + TensorZero gateway + UI + ClickHouse):

```bash
python scripts/build_tensorzero_config.py      # root config + your packs' functions
TENSORZERO_CONFIG=./tensorzero.generated.toml docker compose up --build
```

| Container | Port | Role |
|---|---|---|
| `backend` | 8000 | FastAPI app and pages |
| `tensorzero` | 3000 | LLM gateway |
| `tensorzero-ui` | 4000 | Gateway dashboard |
| `clickhouse` | 8123 | Observability store |

## Configuration

All settings are environment variables (see `.env.example`).

| Variable | Purpose |
|---|---|
| `HERMES_DOMAINS` | Comma-separated domain packs to serve (default `example`) |
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | Default LLM. If `LLM_BASE_URL` points at TensorZero, each caller's function name is used as the model. Several comma-separated keys rotate on rate limits |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REDIRECT_URI`, `GEMINI_MODEL` | Bring-your-own Gemini sign-in |
| `GEMINI_API_KEY` | Optional shared Gemini key used when a user has not connected their own |
| `BYOM_ENCRYPTION_KEY` | Key for encrypting stored Gemini tokens (otherwise one is generated into `BYOM_KEY_FILE`) |
| `ROUTER_LLM_API_KEY`, `ROUTER_LLM_BASE_URL`, `ROUTER_LLM_MODEL` | Tool-selection router LLM (falls back to `TOOL_LLM_*`, then `LLM_*`) |
| `EMBEDDING_API_KEY`, `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL` | Embeddings for tool selection |
| `TAVILY_API_KEY` | Web search for scouts |
| `CHAT_DB_PATH` | SQLite file for sessions, scouts and domain tables (default `<repo>/chat_sessions.db`) |
| `BYOM_DB_FILE`, `BYOM_KEY_FILE` | Encrypted Gemini token store |
| `HERMES_LOGS_DIR` | Logs/progress directory (default `<repo>/logs`) |
| `CORS_ORIGINS` | Allowed origins (default `*`) |
| `TENSORZERO_CONFIG` | Gateway config mounted by `docker compose` (build it with `scripts/build_tensorzero_config.py`) |
| `DATA_VOLUME` | VM deployments: full name of the Docker volume for `/app/data` (default `hermes_core_data`) |

Domain packs read their own variables in addition.

## Core features

- **Domain packs** — a `Domain` manifest declares agents (with routing instructions), routers, static files, background jobs, tool selection and chat hooks. Startup rejects duplicate domain/agent/job names and colliding routes.
- **Tool selection** (`src/core/tools/`) — two strategies propose tools for each message: an LLM router (with the domain's routing rules in its prompt) and embedding similarity over the domain's tool registry. Their union goes through declarative rules (`ReplaceRule`, `GroupRule`, `RequiresRule`) applied until stable. Registry and embeddings are read once per process; embeddings are rebuilt offline with `scripts/refresh_tool_embeddings.py`, which records the embedding model so vectors from different models are never mixed. Selection never breaks a turn: on any failure agents simply get all their tools.
- **Scouts** (`src/core/scout/`) — register a subject, run NousResearch's Hermes agent (web search through Tavily) for it, extract items with an LLM and store new ones. Domains supply the subject resolver, prompts, wording and, if needed, their own table names.
- **Chat hooks** — a domain can answer a message before the team runs.
- **Background jobs** — declared by domains, started and stopped with the app.
- **Gemini BYOM** — users connect their own Gemini via Google OAuth; tokens are stored encrypted.
- **TensorZero** — every LLM caller has its own function, named `<domain>_<role>` (e.g. `example_team`, `example_assistant`). The root `tensorzero.toml` holds the gateway and models; each pack defines its functions in `src/domains/<name>/tensorzero.toml`, and `scripts/build_tensorzero_config.py` merges the root with the active packs' fragments (a fragment may only define its own functions).

## Core API

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Generic chat page (only when no domain serves `/`) |
| `POST` | `/api/chat` | Chat turn, streamed as NDJSON |
| `GET` | `/api/sessions`, `/api/sessions/{id}/messages` | Chat history |
| `DELETE` | `/api/sessions/{id}`, `/api/sessions/{id}/messages/last` | Delete a session / drop the last answer |
| `GET` | `/api/session/{id}` | In-memory session summary (legacy) |
| `GET` | `/api/health` | Health check |
| `GET/POST` | `/auth/google/login`, `/callback`, `/status/{id}`, `/disconnect/{id}` | Gemini sign-in |

Domain endpoints are documented with each pack; the live list is at `/docs`.

## Tests

```bash
pytest
```

The suite runs offline: `tests/conftest.py` ignores your `.env`, pins every core setting, blocks all outbound network and uses temporary databases. Snapshots (`snapshots/` folders next to the tests) pin routes, prompts, TensorZero function names and table names; after an intentional change, regenerate with `UPDATE_SNAPSHOTS=1 pytest` and review the diff. A pack can keep its own tests in `tests/domains/<name>/`. Architecture rules are tests too: the core never imports a domain, every TensorZero function exists, no source file is git-ignored, and an `example`-only process imports no other pack.

## Scripts

Run from any directory:

| Script | Purpose |
|---|---|
| `scripts/build_tensorzero_config.py` | Merge the root TensorZero config with the active packs' functions (`--domains`, `-o`) |
| `scripts/refresh_tool_embeddings.py` | Rebuild a pack's tool embeddings (`--domain`, `--all`, `--trust-existing`) |

## Deploy to a VM

```bash
GCP_USER=<ssh-user> ./deploy.sh <VM_EXTERNAL_IP>
```

Builds the `hermes-core` image locally, copies it with `.env` and `docker-compose.gcp.yml` to the VM, loads it and starts it. The VM setup calls the LLM provider directly (no TensorZero gateway). Optional: `IMAGE_NAME`, `REMOTE_DIR` (relative to the remote home, default `hermes_core`), `SSH_KEY`.

Data lives in the Docker volume named by `DATA_VOLUME` (in `.env`, default `hermes_core_data`). To keep an existing deployment's data, set it to that volume's exact name as shown by `docker volume ls` on the VM (compose prefixes project-scoped volumes with the project directory name), and deploy into the same `REMOTE_DIR` so the old containers are replaced rather than left holding the port. Logs on the VM: `cd hermes_core && docker compose logs -f backend`.
