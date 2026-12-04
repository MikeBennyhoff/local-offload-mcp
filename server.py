"""Local Offload MCP server -- a generic bridge from Claude to local Ollama models.

Claude delegates token-heavy, low-judgment work (summaries, extraction, first-draft code,
a second-opinion review, email polish) to a local model and receives only the short result.
Files are read by this server, so the raw material never enters Claude's context.
It never sends email or runs code, and writes a file only when asked (out_path).

    python server.py            MCP over stdio (what Claude Code starts)
    python server.py selftest   offline checks, no Ollama needed
"""
from __future__ import annotations

import sys

import core


def _safe(fn, *a, **kw) -> dict:
    try:
        return fn(*a, **kw)
    except core.PolishError as e:
        return {"error": str(e)}


def build_server():
    from mcp.server.mcpserver import MCPServer

    server = MCPServer(
        name="local-offload",
        instructions=(
            "Local Offload: local Ollama models behind one tool. Use ask_local to offload work that is "
            "high in tokens but low in judgment: summarize logs/files, classify, extract fields, draft "
            "boilerplate or tests, get a second-opinion code review. Pass file `paths` so the server "
            "reads them and the raw text never costs Claude tokens; ask for a short result. "
            "model='writing' (Gemma, prose) or 'coding' (Qwen coder) or a raw Ollama model name. "
            "Local output is a DRAFT: you (Claude) check it, especially code, before it is used or shown "
            "as final. Keep planning, multi-file edits, customer-tenant work and correctness-critical "
            "decisions with Claude. polish_text rewrites or reviews emails, tickets, chat messages and general text; "
            "rewrites return warnings when numbers, links or IDs were dropped or invented. Pass out_path to have the local "
            "model's result written to a file (new files only unless overwrite=true; limited folders); then "
            "READ and test the file yourself before relying on it. Nothing here sends email or runs code. The first call loads the model into the GPU and can take a minute."
        ),
    )

    @server.tool()
    def ask_local(instruction: str, paths: list[str] | None = None, text: str = "", model: str = "",
                  system: str = "", url: str = "", temperature: float = -1, num_ctx: int = 0,
                  out_path: str = "", overwrite: bool = False) -> dict:
        """Run one task on a local Ollama model. `paths`: files the server reads itself (2 MB total); prefer these over `text`. `model`: profile 'writing' or 'coding', or a raw Ollama name (see list_local_models). `system`: optional override of the profile's system prompt. `num_ctx`: context window (default 16384, max 32768; longer input is cut in the middle with a warning). `url`: another allow-listed Ollama host. `out_path`: write the result to this file instead of returning it (so large generated code never enters Claude's context). Allowed only under this server's own out folder (add more with config.json "output_roots" or LOCALLLM_OUTPUT_ROOTS); never inside .git/.claude/.venv, never .exe/.dll etc. Refuses an existing file unless `overwrite` is true (then a .bak copy is kept). If the answer has exactly one fenced code block, only its contents are written. Returns the path, size and a 400-char preview, not the full text. Returns answer (or the written file details), token counts, seconds, warnings."""
        return _safe(core.ask, instruction, text, paths, model, system, url, temperature, num_ctx, out_path, overwrite)

    @server.tool()
    def chat_local(message: str, session: str = "default", model: str = "", paths: list[str] | None = None,
                   system: str = "", reset: bool = False, url: str = "", temperature: float = -1,
                   num_ctx: int = 0) -> dict:
        """Multi-turn conversation with a local model. Each `session` name keeps its own saved history (so a follow-up "make it shorter" works); `reset` starts it over. `paths` attach files for this turn only. Oldest turns are dropped, with a warning, when the history outgrows the window. `model`, `system`, `url`, `num_ctx` as in ask_local. Returns the reply, turn number, token counts, warnings. Use for brainstorming, iterating on a draft, or talking a problem through without spending Claude tokens."""
        return _safe(core.chat, message, session, model, system, paths, url, temperature, num_ctx, reset)

    @server.tool()
    def polish_text(draft: str, kind: str = "email", mode: str = "rewrite", context: str = "", model: str = "", url: str = "") -> dict:
        """Rewrite or review a piece of text with a local model. `kind`: email, ticket, message (chat) or general. `mode`: 'rewrite' returns original + rewrite + warnings (numbers/links/IDs dropped or invented); 'review' returns only concrete findings (unclear ask, missing repro steps or acceptance criteria, tone...) and no rewrite. `context`: optional note on who it is for and why. For emails built from fixed blocks (greeting, signature, footer), pass ONLY the body. Does not send, save or post anything."""
        return _safe(core.polish, draft, context, model, 0.7, url, kind, mode)

    @server.tool()
    def list_local_models(url: str = "") -> dict:
        """List models installed in Ollama (or an allow-listed `url`) and the profile names (writing, coding) with the model each maps to."""
        return _safe(core.list_models, url)

    return server


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        sys.exit(core._selftest())
    build_server().run()
