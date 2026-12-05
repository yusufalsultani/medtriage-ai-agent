"""MedTriage Agent -- a transparent, framework-free ReAct agent.

The loop below is the whole "agent": Gemini proposes tool calls, this file
executes them in plain Python, feeds the results back, and repeats until the
model answers or `MAX_STEPS` is reached. No LangChain / CrewAI / AutoGen.

Flow
----
user query -> [LLM call -> model content -> function calls? -> run tools ->
function responses -> LLM call] x max_steps -> final brief

Every LLM call, tool call, tool output, token count and latency is appended to
`trace` so the terminal and the web UI can show exactly what happened.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools import (
    PubMedError,
    load_preferences,
    save_feedback,
    search_pubmed,
    verify_citations,
)

load_dotenv()

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MAX_STEPS = 5
MAX_OUTPUT_TOKENS = 1_600

Mode = Literal["business", "clinical"]

BASE_SYSTEM_PROMPT = """You are MedTriage Agent, a clinical literature and market research
triage assistant used by a healthcare / life-sciences commercial team (M3 USA context).

You work in a strict evidence loop:
1. Call `search_pubmed` with a focused query (drug or mechanism + indication +
   endpoint, e.g. "tirzepatide heart failure preserved ejection fraction").
   You may run a second, narrower search if the first is off-target. Never more
   than three searches.
2. Read ONLY the returned abstracts. Treat them as the sole source of truth.
3. Draft the requested brief from those abstracts.
4. Call `verify_citations` with your draft and the concatenated abstracts, then
   fix or soften every claim it flags. Call it at most twice.
5. Reply with the final brief and nothing else. No preamble, no "here is".

Hard rules:
- Never invent PMIDs, journal names, dates, sample sizes, phases, endpoints,
  adverse-event rates or percentages.
- If a search returns zero results, say so explicitly and state what could not
  be assessed instead of guessing.
- If a tool errors, report the tool failure and continue with whatever evidence
  you already have.
- Attribute findings inline with PMIDs, e.g. "(PMID 39212345)".
- Keep the final brief between 220 and 350 words.
"""

MODE_PROMPTS: dict[str, str] = {
    "business": """OUTPUT MODE: BUSINESS BRIEF (one-page executive market research summary).
Write for a commercial strategy reader who is short on time. Use these markdown
headings exactly:
## Bottom line
One or two sentences on what the evidence means commercially.
## Market signal
Where the science is heading (mechanism, indications, competitive read-across).
## Evidence highlights
3-5 bullets, each with a concrete finding and its PMID.
## Risks and watchouts
2-3 bullets on trial limitations, safety signals or evidence gaps.
## So what for M3
2 bullets on how a healthcare tech / physician-network business could act on this.
Avoid dense statistical jargon; translate effect sizes into plain language.""",
    "clinical": """OUTPUT MODE: CLINICAL SUMMARY (technical, physician-facing).
Use these markdown headings exactly:
## Study snapshot
- Phase and design (e.g. Phase 3, multicentre, double-blind, placebo-controlled)
- Sample size (n per arm if reported)
- Population and key inclusion criteria
- Primary endpoint(s)
## Efficacy
Bullets with effect sizes, confidence intervals and p-values exactly as reported.
## Safety and adverse events
Bullets on AE rates, serious AEs, discontinuations. Write "not reported in the
retrieved abstracts" when the data is absent -- do not estimate.
## Clinical takeaway
2-3 bullets for a practicing physician, including what would change practice.
## Limitations
1-2 bullets on what these abstracts cannot tell us (e.g. open-label extension,
short follow-up).""",
}


class AgentError(RuntimeError):
    """Raised when the agent cannot complete a run (config, API or model error)."""


# --------------------------------------------------------------------------- #
# Tool declarations (explicit JSON schema -- automatic calling stays disabled)
# --------------------------------------------------------------------------- #
def _build_tools() -> types.Tool:
    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="search_pubmed",
                description=(
                    "Search NCBI PubMed for biomedical literature and return PMID, title, "
                    "publication date, journal and a truncated abstract for each hit."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "query": types.Schema(
                            type=types.Type.STRING,
                            description="PubMed query, e.g. 'semaglutide obesity cardiovascular outcomes'.",
                        ),
                        "max_results": types.Schema(
                            type=types.Type.INTEGER,
                            description="Number of articles to return (1-10, default 3).",
                        ),
                    },
                    required=["query"],
                ),
            ),
            types.FunctionDeclaration(
                name="verify_citations",
                description=(
                    "Self-reflection check: compare a draft brief against the retrieved "
                    "abstracts and return unsupported numbers and flagged sentences."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "draft_brief": types.Schema(
                            type=types.Type.STRING,
                            description="The draft brief text to verify.",
                        ),
                        "source_abstracts": types.Schema(
                            type=types.Type.STRING,
                            description="Concatenated abstracts used to write the draft.",
                        ),
                    },
                    required=["draft_brief", "source_abstracts"],
                ),
            ),
            types.FunctionDeclaration(
                name="save_feedback",
                description=(
                    "Save explicit user feedback about accuracy or formatting to local memory "
                    "so future runs can adapt."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "query": types.Schema(type=types.Type.STRING, description="Topic the feedback is about."),
                        "rating": types.Schema(
                            type=types.Type.STRING,
                            description="Either 'accurate' or 'flag_issue'.",
                        ),
                        "note": types.Schema(type=types.Type.STRING, description="Short free-text note."),
                    },
                    required=["query", "rating", "note"],
                ),
            ),
        ]
    )


TOOL_IMPL: dict[str, Callable[..., Any]] = {
    "search_pubmed": search_pubmed,
    "verify_citations": verify_citations,
    "save_feedback": save_feedback,
}


# --------------------------------------------------------------------------- #
# Prompt assembly + memory injection
# --------------------------------------------------------------------------- #
def _preference_block() -> str:
    """Turn past feedback into short system-prompt guidance."""
    entries = load_preferences()
    if not entries:
        return ""

    lines: list[str] = []
    for entry in entries[-8:]:
        rating = entry.get("rating", "unknown")
        query = entry.get("query", "")[:80]
        note = (entry.get("note") or "").strip()
        if rating == "flag_issue" and note:
            lines.append(f"- On '{query}' the user flagged an issue: {note}. Avoid repeating it.")
        elif rating == "accurate" and note:
            lines.append(f"- On '{query}' the user liked: {note}. Keep doing this.")
        elif rating == "flag_issue":
            lines.append(f"- On '{query}' the user flagged accuracy concerns. Be extra conservative.")

    if not lines:
        return ""
    return "\n\nUSER PREFERENCES LEARNED FROM PAST RUNS (from memory.json):\n" + "\n".join(lines)


def build_system_prompt(mode: Mode) -> str:
    mode_prompt = MODE_PROMPTS.get(mode, MODE_PROMPTS["business"])
    return f"{BASE_SYSTEM_PROMPT}\n{mode_prompt}{_preference_block()}\n"


def build_user_prompt(query: str, mode: Mode) -> str:
    return (
        f"Research topic: {query}\n"
        f"Requested output mode: {mode}\n\n"
        "Search PubMed, then produce the brief in that mode. Ground every claim in the "
        "retrieved abstracts and verify your numbers before answering."
    )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _to_jsonable(value: Any) -> Any:
    """Tool results must be JSON-serialisable for FunctionResponse + the UI."""
    if isinstance(value, (dict, list, str, int, float, bool)) or value is None:
        return value
    return str(value)


def _response_text(response: types.GenerateContentResponse) -> str:
    """Join non-thought text parts of a model response."""
    candidates = response.candidates or []
    if not candidates or not candidates[0].content or not candidates[0].content.parts:
        return ""
    chunks: list[str] = []
    for part in candidates[0].content.parts:
        if getattr(part, "thought", False):
            continue
        if part.text:
            chunks.append(part.text)
    return "".join(chunks).strip()


def _tool_response_payload(result: Any) -> dict[str, Any]:
    """FunctionResponse.response must be an object (Protobuf Struct)."""
    if isinstance(result, dict):
        return result
    if isinstance(result, list):
        return {"results": result, "count": len(result)}
    return {"result": result}


def _preview(value: Any, limit: int = 400) -> str:
    text = value if isinstance(value, str) else repr(value)
    return text if len(text) <= limit else text[:limit] + " ..."


# --------------------------------------------------------------------------- #
# Core agent loop
# --------------------------------------------------------------------------- #
def run_agent(query: str, mode: str = "business") -> dict[str, Any]:
    """Run the manual ReAct loop and return {brief, trace, tokens, latency_ms}."""
    query = (query or "").strip()
    if not query:
        raise AgentError("A research topic is required.")
    if mode not in MODE_PROMPTS:
        mode = "business"

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        raise AgentError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key "
            "from https://aistudio.google.com/apikey."
        )

    started = time.monotonic()
    trace: list[dict[str, Any]] = []
    total_tokens = 0

    try:
        client = genai.Client(api_key=api_key)
    except Exception as exc:  # noqa: BLE001 - surface any SDK init failure cleanly
        raise AgentError(f"Could not initialise the Gemini client: {exc}") from exc

    config = types.GenerateContentConfig(
        system_instruction=build_system_prompt(mode),  # type: ignore[arg-type]
        temperature=0.2,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        tools=[_build_tools()],
        # We execute tools ourselves; the SDK must never auto-run them.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part(text=build_user_prompt(query, mode))],  # type: ignore[arg-type]
        )
    ]

    collected_abstracts: list[str] = []
    final_text = ""
    step = 0

    try:
        while step < MAX_STEPS:
            step += 1
            llm_started = time.monotonic()
            response = client.models.generate_content(
                model=MODEL_NAME, contents=contents, config=config
            )
            llm_latency = int((time.monotonic() - llm_started) * 1000)

            usage = response.usage_metadata
            prompt_tokens = (getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
            output_tokens = (getattr(usage, "candidates_token_count", 0) or 0) if usage else 0
            total_tokens += (getattr(usage, "total_token_count", 0) or 0) if usage else 0

            trace.append(
                {
                    "step": step,
                    "type": "token_usage",
                    "prompt_tokens": prompt_tokens,
                    "output_tokens": output_tokens,
                    "latency_ms": llm_latency,
                }
            )

            function_calls = list(response.function_calls or [])
            text = _response_text(response)

            if text:
                trace.append(
                    {
                        "step": step,
                        "type": "thought",
                        "text": text,
                        "latency_ms": llm_latency,
                    }
                )

            # Final answer: model replied without asking for tools.
            if not function_calls:
                final_text = text
                break

            candidates = response.candidates or []
            if candidates and candidates[0].content:
                contents.append(candidates[0].content)

            response_parts: list[types.Part] = []
            for call in function_calls:
                name = call.name or ""
                args = dict(call.args or {})
                tool = TOOL_IMPL.get(name)

                trace.append(
                    {
                        "step": step,
                        "type": "tool_call",
                        "tool": name,
                        "args": {key: _preview(value, 300) for key, value in args.items()},
                        "latency_ms": 0,
                    }
                )

                tool_started = time.monotonic()
                if tool is None:
                    result: Any = {"error": f"Unknown tool '{name}'."}
                else:
                    try:
                        result = tool(**args)
                    except TypeError as exc:
                        result = {"error": f"Bad arguments for {name}: {exc}"}
                    except PubMedError as exc:
                        result = {"error": str(exc), "results": []}
                    except Exception as exc:  # noqa: BLE001 - a tool must never kill the loop
                        result = {"error": f"{type(exc).__name__}: {exc}"}
                tool_latency = int((time.monotonic() - tool_started) * 1000)
                result = _to_jsonable(result)

                if name == "search_pubmed" and isinstance(result, list):
                    for article in result:
                        if isinstance(article, dict):
                            collected_abstracts.append(
                                f"PMID {article.get('pmid')} | {article.get('title')} | "
                                f"{article.get('pub_date')} | {article.get('journal')}\n"
                                f"{article.get('abstract')}"
                            )

                trace.append(
                    {
                        "step": step,
                        "type": "tool_output",
                        "tool": name,
                        "output": _preview(result, 900),
                        "latency_ms": tool_latency,
                        "ok": not (isinstance(result, dict) and "error" in result),
                    }
                )

                response_parts.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            name=name,
                            response=_tool_response_payload(result),
                            id=getattr(call, "id", None),
                        )
                    )
                )

            contents.append(types.Content(role="user", parts=response_parts))

        # Loop exhausted its budget while still calling tools -> one tool-free pass.
        if not final_text:
            trace.append(
                {
                    "step": step,
                    "type": "thought",
                    "text": f"Step budget ({MAX_STEPS}) reached. Forcing a final answer from gathered evidence.",
                    "latency_ms": 0,
                }
            )
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            text=(
                                "Stop using tools now. Write the final brief in the requested "
                                "mode using only the evidence already gathered. If no evidence "
                                "was retrieved, say so explicitly."
                            )
                        )
                    ],
                )
            )
            no_tools_config = config.model_copy(update={"tools": None})
            llm_started = time.monotonic()
            response = client.models.generate_content(
                model=MODEL_NAME, contents=contents, config=no_tools_config
            )
            llm_latency = int((time.monotonic() - llm_started) * 1000)
            usage = response.usage_metadata
            total_tokens += (getattr(usage, "total_token_count", 0) or 0) if usage else 0
            final_text = _response_text(response)
            trace.append(
                {
                    "step": step,
                    "type": "token_usage",
                    "prompt_tokens": getattr(usage, "prompt_token_count", 0) or 0,
                    "output_tokens": getattr(usage, "candidates_token_count", 0) or 0,
                    "latency_ms": llm_latency,
                }
            )

    except AgentError:
        raise
    except Exception as exc:  # noqa: BLE001 - translate SDK/network errors for the API layer
        raise AgentError(f"Agent run failed: {type(exc).__name__}: {exc}") from exc

    if not final_text:
        final_text = (
            "The agent could not produce a brief within its step budget. "
            "No verified conclusion is available for this topic."
        )

    total_latency = int((time.monotonic() - started) * 1000)
    trace.append(
        {
            "step": step,
            "type": "final",
            "text": f"Run complete in {MAX_STEPS}-step budget with {len(collected_abstracts)} abstract(s) retrieved.",
            "latency_ms": total_latency,
        }
    )

    return {
        "brief": final_text,
        "trace": trace,
        "tokens": total_tokens,
        "latency_ms": total_latency,
    }


if __name__ == "__main__":
    import json
    import sys

    topic = " ".join(sys.argv[1:]) or "GLP-1 cardiovascular outcomes"
    outcome = run_agent(topic, "business")
    print(outcome["brief"])
    print("\n--- TRACE ---")
    print(json.dumps(outcome["trace"], indent=2, ensure_ascii=False))
