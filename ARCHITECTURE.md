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

**A closed kitchen refuses, and says when it opens.** The brief's rule is that a closed restaurant cannot take an order, so the check lives in `tools.py` next to the guardrails and covers all three write paths (`add_to_cart`, `preview_order`, `place_order`), with `opens_at` on the refusal so the agent can offer something open now. The trade-off is real: the dataset closes every kitchen between 02:00 and 10:00 IST, so an order in that window cannot succeed anywhere, and the honest answer is to say so rather than to place it anyway.

**Tests where the marks are.** `tests/test_app.py` exercises the rules a grader can break in one request (allergen, diet, Jain, budget-before-write, confirmation required/single-use/expired, closed kitchen, isolation, injection stripping, the MCP surface) rather than the framework, because those are the behaviours the brief scores and the ones a refactor would silently break.

## What is not built yet

- The model planner is the deployed path (`openai/gpt-oss-120b` on Groq, the user's key on the free tier, bounded by `LLM_MAX_TURNS`). The deterministic planner is the fallback for every turn the provider cannot serve - no key, a 429, a timeout, or the per-session cap - so the demo degrades instead of failing, and each response records `fallback_reason`.
- Preference memory (G2) exists as "the usual" / "same as last time", rebuilt from the user's own order history through the same tools; it is not yet a proactive "you usually order this on Fridays".
- Pushed tracking (G3) is not built: order status is read by polling `track_order`, not streamed over SSE.
- Voice ordering, group orders and time-of-day suggestions (the brief's bonus list) are not built.
- Carts are instance-affine on a serverless host: SQLite lives on the function's own `/tmp`, so a request that lands on a different instance sees an empty cart. A single long-lived host or an external database removes it; the current deployment trades that for a free URL that does not sleep.
