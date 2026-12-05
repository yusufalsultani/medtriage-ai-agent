# DEVLOG — MedTriage Agent

A running log of LLM/agent edge cases, model quirks and fixes. Append a new entry per finding:
**Date · symptom · root cause · fix · takeaway**.

---

## Entry template

### YYYY-MM-DD — Short title

- **Symptom:** what the user or the trace showed.
- **Root cause:** what was actually happening.
- **Fix:** code change (file + function).
- **Takeaway:** the general lesson for agents.

---

### 2026-12-05 — SDK auto-executed tools (silent trace gaps)

- **Symptom:** the trace skipped `tool_output` entries while the answer clearly used PubMed data.
- **Root cause:** `google-genai` enables automatic function calling by default when callables are
  passed as tools; the SDK ran them internally and the loop never saw `function_calls`.
- **Fix:** declare tools with explicit `types.FunctionDeclaration` objects and set
  `automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)` in `agent.py`.
- **Takeaway:** if the UI trace is the product, tool execution must be owned by your loop.

### 2026-12-05 — `response.text` is empty on tool turns

- **Symptom:** first iteration produced no `thought` text.
- **Root cause:** Gemini returns a tool-call turn whose only content is a `function_call` part;
  `response.text` raises or is `None` for that shape.
- **Fix:** `_response_text()` joins non-thought `part.text` values defensively and ignores the rest.
- **Takeaway:** never index `candidates[0].content` without None checks; tool turns have no prose.

### 2026-12-05 — PubMed abstracts blowing up the context window

- **Symptom:** long systematic reviews pushed the prompt past a comfortable size and the model
  started dropping earlier abstracts.
- **Root cause:** `AbstractText` can hold 8k–12k characters per record.
- **Fix:** truncate to 1,500 chars at a word boundary (`tools.search_pubmed`) and record
  `abstract_truncated: true`.
- **Takeaway:** truncate at the ingestion boundary, not in the prompt, so the truncation is visible.

### 2026-12-05 — NCBI rate limiting during rapid demos

- **Symptom:** intermittent HTTP 429 and empty `idlist` during repeated runs.
- **Root cause:** unauthenticated E-utilities allow ~3 requests/second.
- **Fix:** process-wide throttle (`_throttle_ncbi`, 0.34 s) plus retry/backoff in `_get_with_retry`.
- **Takeaway:** free APIs belong behind a throttle and retry policy, not raw in the tool body.

### 2026-12-05 — Agent invented a percentage in a draft

- **Symptom:** business brief cited an ARR reduction not present in any abstract.
- **Root cause:** the model generalized from an adjacent trial; no grounding check existed.
- **Fix:** added `verify_citations` and forced the prompt to call it before answering; flagged
  numbers are re-checked in the trace.
- **Takeaway:** "self-reflection" works best as a deterministic tool with a numeric contract, not
  as another LLM prompt.

### 2026-12-05 — Empty-result queries produced fabricated evidence

- **Symptom:** a niche query returned 0 PMIDs but the brief still cited studies.
- **Root cause:** the prompt allowed the model to "fill gaps".
- **Fix:** explicit rule — if `search_pubmed` returns `[]`, state that no evidence was retrieved.
- **Takeaway:** specify the empty case in the tool description *and* the system prompt.

### Template for new entries

```markdown
### YYYY-MM-DD — Title

- **Symptom:**
- **Root cause:**
- **Fix:** (`file.py::function`)
- **Takeaway:**
```
