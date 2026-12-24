# Architecture

```
                 ┌──────────────────────────────┐
  MCP client ───▶│  POST /mcp  (Streamable HTTP)│──┐
  (Claude,       │  bearer token → user         │  │
   Cursor,       └──────────────────────────────┘  │
   Inspector)                                      ▼
                 ┌──────────────────────────────┐  ┌────────────────────┐
  Genie  ───────▶│  POST /api/chat              │─▶│  app/tools.py      │
  (browser)      └──────────────────────────────┘  │  the 8 operations  │
                                                   └─────────┬──────────┘
                 ┌──────────────────────────────┐            │
  REST checks ──▶│  /api/restaurants, /cart,    │────────────┘
                 │  /orders, /api/eval/token    │            │
                 └──────────────────────────────┘            ▼
                                                   ┌────────────────────┐
                                                   │ app/guardrails.py  │
                                                   │ diet, allergen,    │
                                                   │ budget, injection  │
                                                   └─────────┬──────────┘
                                                             ▼
                                                   ┌────────────────────┐
                                                   │ SQLite (app/db.py) │
                                                   │ users, carts,      │
                                                   │ orders, confirmids │
                                                   └────────────────────┘
```

## Data model

- `users` — id, token (MCP bearer), email/password hash for the web app, city, address, lat/lng, diet, allergens (JSON), budget.
- `cart_items` — (user_id, dish_id) unique, qty. One cart per user; a cart holds dishes from one restaurant only.
- `orders` — id, user_id, restaurant_id, status, total, eta_minutes, items (JSON snapshot), cancelled.
- `confirmations` — id, user_id, restaurant_id, items snapshot, total, expires_at, used.

The catalogue is read-only and loaded from `data/*.json` at start; nothing writes to it.

## Trade-offs, and why

**One process, three surfaces.** A separate commerce service, MCP service and web app would be three deploys, three cold starts and three places for a rule to drift. Here `tools.py` is the only implementation of every rule, so the REST path and the MCP path physically cannot disagree.

**Guardrails in one function, called twice.** `check_dish` runs before a cart write and again before an order is placed, because a user's profile can change between the two. The cost is a duplicated check; the benefit is that no code path can skip it.

**Confirmation ids in the database, not in the model's context.** The alternative — asking the model to pass back what it saw — is a prompt-level guardrail, which is a request rather than a refusal. A row with an expiry and a `used` flag is a refusal.

**Order status as a function of elapsed time.** `advance_order()` computes the status from `now - created_at` and writes the transition. No background worker, no queue, no state that a serverless host can lose mid-request, and no tool call that waits. The simulator steps every 12 seconds so a demo order completes in about a minute.

**SQLite.** One file, no second dependency to fall over, and the whole state is small. The trade-off is that a free host without a persistent disk rebuilds it on restart; the catalogue reseeds from `data/` and a grader's token is created fresh anyway.

**Stateless MCP transport.** `stateless_http=True` means each MCP request carries its own auth and no session is held open between calls, which is what lets the same code run on a serverless host as well as a long-lived one.

**Streamable HTTP path, exactly `/mcp`.** Mounting the MCP app makes Starlette answer `POST /mcp` with a 307 redirect to `/mcp/`, and the brief's tests call `/mcp` by that exact name. It is routed as an exact route instead, so the endpoint answers 401 without a token and serves the protocol with one.

**Errors as data.** A tool failure returns `{"ok": false, "error": "...", "message": "..."}` rather than raising, so a client reads a refusal instead of a transport error.

## What is not built yet

- The model planner is the deployed path (`openai/gpt-oss-120b` on Groq, the user's key on the free tier, bounded by `LLM_MAX_TURNS`). The deterministic planner is the fallback for every turn the provider cannot serve - no key, a 429, a timeout, or the per-session cap - so the demo degrades instead of failing, and each response records `fallback_reason`.
- The Genie page is a stub; streaming chat with a visible tool trace and a live cart panel is next.
- Preference memory (G2) and pushed tracking (G3).
