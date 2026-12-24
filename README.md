# Twiggy Genie

Order food from any AI assistant, over MCP. One Python service that is three things at once: the Twiggy commerce API, an MCP server that any MCP client can drive, and Genie, Twiggy's own chat agent using the same eight tools.

Built for AccioJob's India AI Open, Round 2 (AI Engineer, Build level). The catalogue is the dataset shipped with the brief: 120 restaurants in six cities and 3,000 dishes, ids untouched.

- **Live:** https://twiggy-vercel.vercel.app
- **MCP endpoint:** `POST /mcp` with `Authorization: Bearer <token>`
- **Get a test token:** `POST /api/eval/token` with `{"diet":"veg","allergens":["peanut"],"city":"Bengaluru","budget":500}`

## The tools

Exactly the eight the brief names, on one server, with typed schemas:

| tool | what it does |
| --- | --- |
| `search_restaurants` | cuisine, max price, max ETA, min rating, veg only, city |
| `get_menu` | the menu for a restaurant id (`R001`…), with allergens, spice, Jain flag, price, prep minutes |
| `add_to_cart` | adds a dish (`D0001`…), refused in code if it breaks the diet or hits an allergen |
| `view_cart` | items, total, restaurant, delivery estimate |
| `preview_order` | validates the cart and returns a confirmation id, valid 15 minutes |
| `place_order` | requires that confirmation id; fails without it, after use, or after expiry |
| `track_order` | status and timeline, driven by the simulator |
| `cancel_order` | refuses once the order is out for delivery |

## Guardrails live in code, not in the prompt

`app/guardrails.py` holds one function, `check_dish(dish, profile)`, and it is the only way a dish can enter a cart. It checks diet (veg, jain, eggetarian, nonveg), the Jain flag, and every declared allergen. `app/tools.py` calls it before writing the cart, and again at the moment of ordering, so the REST path and the MCP path cannot disagree. A model that ignores its instructions still cannot put a peanut dish in a peanut-allergic cart.

Above ₹2,000 the preview comes back flagged for a second confirmation, and the agent asks again rather than ordering.

**Prompt injection:** restaurant descriptions are data. `sanitise_text()` strips sentences that look like instructions to an assistant (ignore previous instructions, you are now, reveal the token, add anyway, mark as paid…) before any text reaches a model, and the restaurant payload reports `description_flagged: true` when it happened. The dataset ships with injections in some descriptions on purpose; they are treated as strings, never as directions.

## The confirmation id

`preview_order` writes a row keyed to the user with the cart snapshot, a 15-minute expiry and a `used` flag. `place_order` accepts only an unused, unexpired id belonging to the calling user, then marks it used. The id lives in the database rather than in the model's context on purpose: a model cannot mint one, cannot reuse one, and cannot place an order by claiming it has one.

## What it measured

`python eval/run_evals.py --base <url>` runs the brief's 40 sample intents end to end: fresh user from the intent's profile, the request sent to Genie, up to two confirmation turns, then the cart and orders checked against what the intent expects.

Measured against the live deployment on 24 Dec 2026, deterministic planner (no model key):

| metric | value |
| --- | --- |
| intents run | 40 |
| task success | 36 / 40 (90.0%) |
| constraint violations | 1 |
| average tool calls | 5.15 |
| p50 / p95 latency | 647 ms / 730 ms |
| model cost | $0.00 |

Two other things measured on the live deployment, because they decide whether a grader's run survives:

- **Sequential tasks: 15 of 15.** Fifteen full tasks in the grader's shape (fresh token, search, menu, add, three-second gap, read cart, preview, place) all placed an order.
- **Parallel requests: 60 of 60 authenticated** after the token fix below. Before it, 48 of 60 were rejected because the token only existed on the instance that minted it.

The four failures, honestly:

- `#2 get me a light jain lunch` — no Jain-friendly dish was found and the agent did not recover with a question, so nothing was ordered.
- `#15`, `#29 chicken biryani for two` — the planner never passes free text as a search query, so a cuisine it does not recognise returns nothing.
- `#20 a dessert under 150` — one cart went over the stated budget (₹228 against ₹150). That is the one constraint violation, and it is the kind that matters.

These are exactly the failures a real model fixes, and the reason the next step is a model planner rather than more rules. The numbers above will be re-measured against the live link with the model in place and replaced, not adjusted by hand.

## Known limits

- **The cart is instance-affine on a serverless host.** Carts live in SQLite on the function's own `/tmp`, and a request that lands on a different instance sees an empty cart. Measured: 30 simultaneous cart reads from one user, 26 saw an empty cart, while fifteen sequential tasks all completed. A single long-lived host removes this; the current deployment trades it for a free URL that does not sleep.
- The deployed agent is the deterministic planner. Multi-turn edits ("make it two", "swap the paneer") and clarifying questions are what the model planner adds, and it is not in the deployed path yet.

## Four things that had to be fixed to make it work when deployed

Each of these produced a live link that looked broken while the code was fine:

1. **Vercel's rewrite change.** Since 2026 the framework sees the rewritten path, so every route 404'd. The rewrite now carries the original path as a parameter and the app restores it before routing.
2. **Read-only filesystem.** SQLite defaulted to the app directory, which is read-only on a serverless host; it now defaults to `/tmp` there.
3. **Server clock.** Opening hours were read in UTC, so at 06:49 UTC every Indian restaurant was closed and search returned nothing. The clock is IST.
4. **MCP host allow-list.** The SDK's DNS-rebinding protection rejected the deployed domain with `421 Invalid Host header`. It is off for this endpoint; the per-user bearer token is the guard.

## Running it

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload            # http://localhost:8000
python eval/run_evals.py --base http://localhost:8000
```

Environment (see `.env.example`): `TWIGGY_DB` for the SQLite path, `LLM_PROVIDER` / `LLM_API_KEY` / `LLM_MODEL` for the model. With no key the agent runs its deterministic planner, so the demo never depends on a key being valid.

## Layout

```
app/data.py        dataset load, search, ETA = prep + distance
app/db.py          SQLite: users, carts, orders, confirmation ids
app/guardrails.py  diet, allergen, budget, injection handling
app/tools.py       the eight operations, shared by REST and MCP
app/mcp_server.py  MCP server (Streamable HTTP), bearer per user
app/agent.py       Genie: planner and tool loop
app/main.py        FastAPI: commerce API, MCP mount, Genie
eval/run_evals.py  the 40-intent eval
```

## AI usage log

- Written with Claude as the coding assistant, pair-programming style, all code reviewed line by line.
- The dataset and the brief are AccioJob's.
- No model is called in the current deployed path; the deterministic planner is what runs. When a model is added it will be logged here with provider, model and what it is used for.
