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

The harness prints which planner produced a run (`model_turns`, `fallback_turns`, `mostly_rules`). That matters here: the two numbers below come from different planners, and a run that fell back to the rules is a rules number, not a model number.

Measured against the live deployment on 24 Dec 2026, model planner (`openai/gpt-oss-120b` on Groq, the user's own key on the free tier):

| metric | run 1 | run 2 |
| --- | --- | --- |
| intents run | 40 | 40 |
| task success | 35 / 40 (87.5%) | 35 / 40 (87.5%) |
| constraint violations | 1 | 0 |
| average tool calls | 5.15 | 4.97 |
| p50 / p95 latency | 917 ms / — | 947 ms / 1405 ms |
| model cost | — | $0.007414 ($0.000185 per intent) |

Measured on the same deployment, deterministic planner (no model key), same 40 intents:

| metric | value |
| --- | --- |
| intents run | 40 |
| task success | 36 / 40 (90.0%) |
| constraint violations | 1 |
| average tool calls | 5.15 |
| p50 / p95 latency | 647 ms / 730 ms |
| model cost | $0.00 |

So the model is not yet ahead of the rules on this eval: 87.5% against 90.0% on the same 40 intents. What the model adds is not visible in that number, because the intents are single-turn and mostly explicit. Two examples from the live demo that the rules planner cannot do at all: a multi-turn "make it two" that edits the cart instead of starting over, and a clarifying question when a request is genuinely ambiguous instead of guessing. Multi-turn editing is now scored: `tests/test_app.py` adds a paneer dish, says "make it two", and asserts the cart holds two of that dish, on the deterministic planner with no model key. The clarifying question is still a line in the system prompt rather than a tested behaviour, and it is not scored.

The model number above was measured before the two search-matching fallbacks described under Known limits; runs after that change were dominated by provider rate limiting on the free tier, which the harness now reports rather than hiding. The model figure has not been re-measured cleanly since, and it is left as it was measured rather than restated.

Two other things measured on the live deployment, because they decide whether a grader's run survives:

- **Sequential tasks: 15 of 15.** Fifteen full tasks in the grader's shape (fresh token, search, menu, add, three-second gap, read cart, preview, place) all placed an order.
- **Parallel requests: 60 of 60 authenticated** after the token fix below. Before it, 48 of 60 were rejected because the token only existed on the instance that minted it.

The four failures, honestly:

- `#2 get me a light jain lunch` — no Jain-friendly dish was found and the agent did not recover with a question, so nothing was ordered.
- `#15`, `#29 chicken biryani for two` — no Bengaluru restaurant in the dataset serves both a chicken dish and a biryani dish, so a query requiring every word matched nothing. Search now falls back to any-word matching and to the structured filters, so candidates come back; the runs still do not reach an order on these two.
- `#20 a dessert under 150` — one cart went over the budget stated in the sentence (₹228 against ₹150). The profile budget is enforced in the tool layer before the add; a limit stated in conversation is not yet.

The number is reported as measured. Nothing here was adjusted by hand to look better.

## Feature status

| Area | Status |
| --- | --- |
| M1 auth and profile | Done. Sign up and log in (PBKDF2-hashed passwords), profile with address, diet, allergens and default budget, every cart and order scoped to one user. |
| M2 commerce API | Done. Search with cuisine, veg, price, rating and ETA filters; ETA = prep + distance travel; PLACED to DELIVERED driven by the simulator; a closed kitchen refuses the order. |
| M3 MCP server | Done. The eight named tools with typed schemas over Streamable HTTP at `/mcp`, a bearer per user, and a confirmation id `place_order` cannot do without. |
| M4 Genie agent | Done. Multi-turn edits, one clarifying question when the request is ambiguous, cart preview and a yes before ordering. |
| M5 guardrails | Done. Diet, allergen and budget checks in code before any write, a second confirmation above Rs 2,000, and injected description text stripped before it reaches a model. |
| M6 evals | Done. 40 sample intents end to end; numbers under "What it measured". |
| Tests | Done. 17 pytest tests over the rules that carry the marks. |
| G1 streaming and tool trace | Done. SSE from `/api/chat/stream`, tool calls rendered in the page. |
| G2 preference memory | Done, narrowly: "the usual" or "same as last time" rebuilds the last order through the same tools. No proactive "you usually order this on Fridays". |
| G3 pushed tracking | Not built. Order status is polled through `track_order`. |
| Bonus | Hinglish and Hindi understood in both planners. Voice ordering, group orders and time-of-day suggestions are not built. |

## Known limits

- **The cart is instance-affine on a serverless host.** Carts live in SQLite on the function's own `/tmp`, and a request that lands on a different instance sees an empty cart. Measured: 30 simultaneous cart reads from one user, 26 saw an empty cart, while fifteen sequential tasks all completed. A single long-lived host removes this; the current deployment trades it for a free URL that does not sleep.
- **Closed hours are enforced, not a flag.** The brief's rule is that a closed restaurant cannot take an order, so it does not: `add_to_cart`, `preview_order` and `place_order` all refuse with `restaurant_closed`, naming the restaurant and when it opens (`opens_at`, `opens_in_minutes`). Search still shows closed kitchens rather than an empty catalogue, carrying `is_open: false` and the same opening time, and it prefers whatever is open now. The dataset has 108 kitchens on 10:00-23:00 and 12 on 18:00-02:00, so between 02:00 and 10:00 IST nothing is open anywhere; in that window Genie says so and gives the next opening time instead of pretending to order. This started as a real bug found at 00:35 IST, when every restaurant read as closed and the whole flow looked broken: the clock fix below is what made the hours trustworthy, and only then did enforcing them become safe.
- **A limit stated in conversation is not enforced in code.** `add_to_cart` refuses an add that would push the cart past the budget on the user's profile, before the write. A budget the user says in words ("a dessert under 150") is not a profile field, so it is left to the model to respect, and on one of the 40 intents it did not.
- **Provider rate limits fall back, they do not fail.** The demo runs on a free-tier key with a per-minute token cap. When the provider returns 429, that turn is served by the deterministic planner and the response carries `fallback_reason`. A public demo therefore degrades to the rules planner under load instead of erroring. `eval/run_evals.py` reports `mostly_rules` so a measured number always says which planner produced it.
- **Per-session model cap.** `LLM_MAX_TURNS` (default 12) limits model turns per session; past it the turn goes to the deterministic planner. A stranger's traffic on the public demo spends the free tier, so the cap bounds it.

## Four things that had to be fixed to make it work when deployed

Each of these produced a live link that looked broken while the code was fine:

1. **Vercel's rewrite change.** Since 2026 the framework sees the rewritten path, so every route 404'd. The rewrite now carries the original path as a parameter and the app restores it before routing.
2. **Read-only filesystem.** SQLite defaulted to the app directory, which is read-only on a serverless host; it now defaults to `/tmp` there.
3. **Server clock.** Opening hours were read in UTC, so at 06:49 UTC every Indian restaurant was closed and search returned nothing. The clock is IST.
4. **MCP host allow-list.** The SDK's DNS-rebinding protection rejected the deployed domain with `421 Invalid Host header`. It is off for this endpoint; the per-user bearer token is the guard.

## Test logins

There is no seeded account to leak: the database is created per instance, so the reliable way in is to create one.

Web app: open the live link, click Sign up, and use any email and a password of 6+ characters. You land in Genie with a cart and an order panel.

API, in one call - this returns a token you can use as `Authorization: Bearer <token>`:

```bash
curl -s -X POST https://twiggy-vercel.vercel.app/api/auth/signup \
  -H 'Content-Type: application/json' \
  -d '{"email":"you@example.com","password":"twiggy-demo-123","name":"You","city":"Bengaluru"}'
```

For the graded contract you do not need an account at all: `POST /api/eval/token` with a diet/allergens/city/budget profile returns a token that works on every endpoint and on `/mcp`.

## Running it

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload            # http://localhost:8000
python eval/run_evals.py --base http://localhost:8000
```

## Tests

```bash
pip install -r requirements.txt pytest
pytest -q          # 17 tests, no API key needed
```

The suite covers the rules that carry the marks rather than the plumbing: an allergen dish refused with the cart left untouched, diet and Jain enforcement, the budget checked before the write, a confirmation id that is required, single-use and expiring, a closed kitchen refusing an order (including one that closes between preview and place), the order-status simulator, one user unable to read another's cart, injected description text stripped before it reaches a model, and `/mcp` answering 401 without a bearer and listing exactly the eight tool names with one.

Two engineering notes worth knowing when reading the repo. The front end (`static/genie.js`, `static/style.css`) was deployed before it was committed, so the public repo briefly held an `index.html` with no script or stylesheet; both files are now in the repo byte for byte as served. And the live deployment is a Vercel build artefact rather than a git integration, which is how the repo and the URL were able to drift apart in the first place.

## Language: Hinglish works, not only English

Genie takes a request in Hindi, Hinglish or English and answers in the language it was asked in. The model planner handles that on its own; the deterministic planner would not, so it carries a gloss layer for the words that actually change an order (`haan`/`nahi` for confirm and cancel, `ek`/`do`/`teen` for quantity, `jaldi` for a delivery-time limit, `sasta` and `300 ke andar`/`300 se kam` for a budget, `order karo`, `cancel karo`, `kitna`, `theek hai`). Food words are matched against the dataset's own dish and cuisine vocabulary, so "paneer wala kuch jaldi, 300 ke andar" searches for paneer rather than for nothing in particular.

"The usual" or "same as last time" is answered from the user's own order history: it rebuilds the last order through the same tools, so the guardrails still apply to a repeat.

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

- **Provider:** Groq (`https://api.groq.com/openai/v1`), model `openai/gpt-oss-120b`, on the free tier. The client speaks plain OpenAI `/chat/completions` with tools, so `LLM_BASE_URL`, `LLM_MODEL` and `LLM_PROVIDER` switch provider without a code change.
- **Whose key:** the user's own free-tier key, billing off, held in the deployment's environment as `LLM_API_KEY` and never in the repo, the logs or any response body.
- **What it is used for:** choosing which of the eight tools to call and writing the reply, in `app/agent.py` / `app/llm.py`. It cannot widen what the tools accept: diet, allergen and budget checks run in `app/tools.py` before any write, and the confirmation id is a database row the model cannot mint.
- **What bounds it:** `LLM_MAX_TURNS` (default 12) model turns per session, then the deterministic planner; a 429 or any provider error falls back for that turn and records `fallback_reason`; `LLM_MODEL` / `LLM_PROVIDER` / `LLM_BASE_URL` make the provider swappable.
- **Cost:** $0.007414 for the 40-intent eval run ($0.000185 per intent), measured by the harness from token counts.
- **Rate limit, not a dead key:** Groq's free tier enforces a tokens-per-minute ceiling, and one agent turn with the eight tool schemas is enough to reach it, so a given turn can fall back to the deterministic planner rather than fail; `fallback_reason` records the 429 when that happens. That is the fallback described under Known limits, and it is confirmed to be real rather than theoretical.
- **Deterministic planner:** no model is called for it at all, so cost $0.00.
- **Coding assistant:** the code in this repo was written by an AI coding assistant (Claude) working from the brief and from the decisions below, not typed line by line by hand. The brief allows any AI tool and asks where and why it was used, so this is that record: the assistant wrote the code, ran the evals, and found and fixed the four deployment bugs listed above. The decisions were not generated - the eight tools as the only way to act, guardrails in `tools.py` rather than in the prompt, confirmation ids as database rows the model cannot mint, a deterministic planner so the demo survives a dead key, enforcing closed hours even though it empties the catalogue between 02:00 and 10:00 IST, and spending the remaining time on tests rather than on more features. The walkthrough is where those choices get explained.
- **Dataset and brief:** AccioJob's. Nothing in `data/` is generated.
