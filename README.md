# MedTriage Agent

**Clinical Literature & Market Research Triage Agent** — a minimal, production-style AI agent built
to show how agents work *under the hood*: one explicit ReAct `while` loop, hand-rolled tool routing,
manual conversation history, and a visible trace of every step.

No LangChain. No CrewAI. No AutoGen. No LlamaIndex.

```
Browser (static/index.html — vanilla JS, dark mode)
   │  POST /api/research { query, mode }
   ▼
FastAPI (main.py)
   │  run_in_threadpool
   ▼
agent.run_agent(query, mode)                     ── trace[] ──► terminal / UI
   │
   │  ┌───────────────────── manual ReAct loop (max 5 steps) ─────────────────────┐
   │  │  client.models.generate_content(                                        │
   │  │      model="gemini-2.5-flash",                                          │
   │  │      contents=contents,          # history we build by hand              │
   │  │      config=... automatic_function_calling=disable=True)                │
   │  │                                                                         │
   │  │  response.function_calls ──► TOOL_IMPL[name](**args) ──► FunctionResponse│
   │  │  response.text (no calls) ──► final brief                               │
   │  └─────────────────────────────────────────────────────────────────────────┘
   │
   ├── search_pubmed()     ──► NCBI esearch.fcgi + efetch.fcgi (XML, no API key)
   ├── verify_citations()  ──► heuristic self-check of draft vs. abstracts
   ├── save_feedback()     ──► memory.json
   └── load_preferences()  ──► injected into the next run's system prompt
```

## Why this exists

Most "agent" tutorials hide the loop behind a framework. This project deliberately keeps it in
plain sight so you can see the three things every tool-using agent actually needs:

1. **A schema** the model can call (`types.FunctionDeclaration`).
2. **A router** that maps `response.function_calls` to real Python (`TOOL_IMPL`).
3. **A history** that carries tool results back to the model (`types.FunctionResponse` appended as a
   `user` turn).

## Features

| Piece | What it does |
| --- | --- |
| `search_pubmed` | Free NCBI E-utilities (esearch → efetch XML). Returns PMID, title, date, journal, abstract truncated to 1,500 chars. Handles zero results, HTTP 429/503 with backoff, and malformed XML. |
| `verify_citations` | Self-reflection pass: every number in the draft must appear in the abstracts and share vocabulary with the source sentence. Returns `verified`, `needs_review` or `unchecked` plus flagged sentences. |
| `save_feedback` / `load_preferences` | Append-only local `memory.json` (last 200 entries) that is summarised into the system prompt on the next run. |
| Two modes | `business` = one-page executive market brief; `clinical` = phase, sample size, endpoints, efficacy, adverse events. |
| Full trace | `thought`, `tool_call`, `tool_output`, `token_usage`, `final` — each with `latency_ms`. |

## Setup

Requires **Python 3.11+**.

```bash
git clone https://github.com/yusufalsultani/medtriage-ai-agent.git
cd medtriage-ai-agent
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                 # then paste your key
# GEMINI_API_KEY=...
```

Get a free key at <https://aistudio.google.com/apikey>. PubMed needs no key.

Run the web app:

```bash
uvicorn main:app --reload
# open http://127.0.0.1:8000
```

Run the agent headless (prints brief + full trace):

```bash
python agent.py "GLP-1 cardiovascular outcomes"
```

## API

`POST /api/research`

```json
{ "query": "tirzepatide heart failure", "mode": "business" }
```

```json
{
  "brief": "## Bottom line\n...",
  "trace": [{ "step": 1, "type": "token_usage", "prompt_tokens": 812, "output_tokens": 44, "latency_ms": 1900 }],
  "tokens": 4310,
  "latency_ms": 14320
}
```

`POST /api/feedback` — `{ "query": "...", "rating": "accurate" | "flag_issue", "note": "..." }`

`GET /api/health` — model, step budget, whether the key is configured, memory size.

## Project layout

```
AGENTS.md            Rules + architecture notes for future coding sessions
agent.py             Manual ReAct loop, tool schemas, mode prompts, trace
tools.py             PubMed, citation verification, feedback memory
main.py              FastAPI app + Pydantic request/response models
static/index.html    Single-file dark-mode UI (no build step)
requirements.txt     fastapi uvicorn google-genai httpx pydantic python-dotenv
DEVLOG.md            Edge-case log: what broke and how it was handled
```

## Design decisions worth defending in an interview

- **Why disable automatic function calling?** The SDK *can* execute Python for you, but then the
  control flow is invisible. Disabling it makes `while step < MAX_STEPS` the only source of truth,
  which is what allows the UI trace and the step-budget enforcement.
- **Why a step cap?** A ReAct loop can ping-pong tools forever. At `max_steps = 5` the agent gets one
  final forced answer pass with tools removed, so it always returns something usable.
- **Why is `verify_citations` not an LLM call?** Grounding checks should be cheap, deterministic and
  auditable. It is a guardrail *around* the model, not another model.
- **Why content truncation at 1,500 chars?** Three abstracts ≈ 4.5k chars; truncating keeps the
  context predictable and prevents one 10k-char review from crowding out the system prompt.

## Limitations

- `verify_citations` is heuristic: it checks numbers and vocabulary overlap, not semantic entailment.
- PubMed abstracts are often incomplete (no full AE tables); the agent is prompted to say so.
- NCBI allows ~3 requests/second without a key; tools are throttled to stay under it.
- Not medical advice. Clinical decisions require the full texts.

## License

MIT — portfolio / educational project.
