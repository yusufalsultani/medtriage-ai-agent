# AGENTS.md - MedTriage Agent

Instructions for anyone (or any AI coding session) touching this repo.

## Non-negotiable architecture rules

1. **No agent frameworks.** Do not add LangChain, LlamaIndex, CrewAI, AutoGen, PydanticAI,
   the OpenAI Agents SDK, smolagents or similar. The agent is the while loop in `agent.py`.
2. **The loop stays explicit.** `run_agent()` must keep `MAX_STEPS = 5`, a hand-built
   `contents: list[types.Content]` history, explicit inspection of `response.function_calls`,
   manual dispatch through `TOOL_IMPL`, and `FunctionResponse` parts appended as a user turn.
3. **Automatic function calling stays disabled.** Build the config the way `agent.py` does:
   pass the `automatic_function_calling` option with `disable=True`. Never let the SDK execute
   tools; the loop must own execution so the trace and step cap stay truthful.
4. **Model:** `gemini-2.5-flash` through the official `google-genai` SDK. The name comes from
   `GEMINI_MODEL` with that default - do not silently swap providers.
5. **Stack stays light:** FastAPI, Pydantic, httpx and python-dotenv, plus one static
   `static/index.html`. No React or Node build step, no bundler, no CSS framework, no CDN
   dependencies.
6. **Public schema stability.** `POST /api/research` returns `brief`, `trace`, `tokens` and
   `latency_ms`. `POST /api/feedback` returns `ok` and `message`. The frontend depends on these.

## Tool contracts (tools.py)

- `search_pubmed(query, max_results=3)` returns a list of dicts with `pmid`, `title`,
  `pub_date`, `journal`, `abstract` (truncated to 1,500 characters), `abstract_truncated`
  and `url`. It returns an empty list when nothing matches and raises `PubMedError` when
  PubMed is unreachable or rate limiting persists.
- `verify_citations(draft_brief, source_abstracts)` returns a dict with `status` (`verified`,
  `needs_review` or `unchecked`), `summary`, `checked_numbers`, `unsupported_numbers` and
  `flagged_sentences`.
- `save_feedback(query, rating, note)` returns a status string. The rating must be `accurate`
  or `flag_issue`. It appends to `memory.json` (last 200 entries, atomic replace).
- `load_preferences()` returns the stored entries, newest last, and never raises when the file
  is missing or corrupt.

Tool return values must stay JSON-serialisable: they travel back to Gemini inside a
`FunctionResponse` and are rendered in the UI.

## Trace contract

Each entry has `step` (int), `type` and `latency_ms`:

- `thought` with `text`
- `tool_call` with `tool` and `args`
- `tool_output` with `tool`, `output` and `ok`
- `token_usage` with `prompt_tokens` and `output_tokens`
- `final` with `text`

## Failure policy

- A tool exception is caught inside the loop, returned to the model as an error object, and the
  run continues.
- PubMed 429 and 503 responses are retried with backoff; persistent failure surfaces as
  `PubMedError`.
- An exhausted step budget triggers one final tool-free generation pass, then a safe fallback
  message.
- If the model key is absent the run fails fast with `AgentError`, which the API reports as
  HTTP 502.
- Search that finds nothing returns an empty result set, and the agent must say the evidence
  could not be retrieved rather than inventing studies.

## Conventions

- Python 3.11+, type hints everywhere; avoid `Any` in public signatures unless unavoidable.
- Local data and virtual environments stay out of git (the ignore file covers them).
- If you change behaviour, add an entry to `DEVLOG.md`.
- Run a compile check and an import check before committing.
