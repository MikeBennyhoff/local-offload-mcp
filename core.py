"""Local Offload core: a thin, generic bridge from Claude to local Ollama models.

Claude hands a task (plus files to read) to a local model and gets back only the short
result, so raw material never costs Claude tokens. Presets ("profiles") pick the model and
system prompt for a kind of work: writing (email polish etc.), coding, general.

Used by server.py (MCP) and by the CLI:
    python core.py --ask "Summarize" file1 [file2 ...] [--model coding]
    python core.py --polish draft.txt
    python core.py --selftest
Nothing here sends email or runs code. It writes a file only when you give out_path, and only in allowed folders.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLLAMA_URL = os.environ.get("LOCALLLM_OLLAMA_URL", "http://localhost:11434")
# A per-call url is only honoured for these hosts, so a prompt can't point text at an arbitrary server.
ALLOWED_HOSTS = {"localhost", "127.0.0.1", "::1"} | {
    h.strip().lower() for h in os.environ.get("LOCALLLM_ALLOWED_HOSTS", "").split(",") if h.strip()
}
# Where the model's output may be written (out_path). Extra roots: config.json {"output_roots": [...]}
# or LOCALLLM_OUTPUT_ROOTS (semicolon separated). New files only unless overwrite=true (then a .bak is kept).
OUTPUT_ROOTS = [
    HERE / "out",
]
BLOCKED_DIRS = {".git", ".claude", ".venv", "venv", "node_modules", "startup", "__pycache__"}
BLOCKED_EXT = {".exe", ".dll", ".msi", ".lnk", ".reg", ".sys", ".scr", ".com"}
MAX_TOTAL_BYTES = 2_000_000
MAX_CTX = 32768          # hard ceiling a caller can request
DEFAULT_CTX = 16384      # used unless num_ctx is given
CHARS_PER_TOKEN = 3.5

GENERAL_SYSTEM = (
    "You do one task on the supplied material. Be concise and accurate. Use only what is in the "
    "material; if it does not contain the answer, say so. Output only the result."
)
CODING_SYSTEM = (
    "You are a careful senior engineer. Use only the code and facts supplied; do not invent APIs, "
    "files or behaviour, and say so when something is unknown. Prefer minimal changes. Put code in "
    "fenced blocks, name the file each block belongs to, and keep explanation to a few lines."
)
REVIEW_SYSTEM = (
    "You review code another engineer wrote. You are given the intent and a diff or files. Report only "
    "concrete problems you can point to: bugs, unhandled errors or edge cases, security issues (injection, "
    "path handling, secrets), and places the code does not do what the stated intent says. For each: "
    "file, line, severity (high/medium/low), one sentence on the problem. Do not praise, restyle or "
    "suggest rewrites. If you find nothing concrete, reply exactly: No concrete issues found."
)
EMAIL_SYSTEM = """You rewrite email drafts so they read like a busy, capable person wrote them.

Rules:
- Keep every fact, name, date, number, amount, link and commitment exactly as given. Add none.
- Keep the same meaning, intent and level of formality unless told otherwise.
- Plain, direct sentences. Vary sentence length. Use contractions where natural.
- Cut filler and stock phrases ("I hope this email finds you well", "I wanted to reach out",
  "please don't hesitate", "circle back", "touch base", "leverage", "delve").
- No em dashes. No exclamation marks unless the draft has them. No emoji.
- Do not make it longer than the draft. Shorter is fine.
- Keep the greeting and sign-off style of the draft.
- Output ONLY the rewritten email text. No preamble, no notes, no quotes around it."""

# Presets. Override or add in config.json next to this file: {"profiles": {"name": {...}}}.
PROFILES: dict[str, dict] = {
    "writing": {"model": "gemma3:27b", "system": GENERAL_SYSTEM, "temperature": 0.5},
    "coding": {"model": "qwen2.5-coder:32b", "system": CODING_SYSTEM, "temperature": 0.2},
    "review": {"model": "qwen2.5-coder:32b", "system": REVIEW_SYSTEM, "temperature": 0.1},
}
DEFAULT_PROFILE = "writing"


def _load_config() -> None:
    f = HERE / "config.json"
    if f.exists():
        try:
            cfg = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise PolishError(f"config.json is not valid JSON: {e}")
        for r in cfg.get("output_roots") or []:
            if Path(r) not in OUTPUT_ROOTS:
                OUTPUT_ROOTS.append(Path(r))
        for name, p in (cfg.get("profiles") or {}).items():
            PROFILES[name] = {**PROFILES.get(name, {"system": GENERAL_SYSTEM, "temperature": 0.3}), **p}


class PolishError(Exception):
    pass


def resolve_model(model: str) -> tuple[str, dict]:
    """`model` may be a profile name, a raw Ollama model name, or empty (default profile)."""
    _load_config()
    name = (model or DEFAULT_PROFILE).strip()
    if name in PROFILES:
        p = PROFILES[name]
        return p["model"], p
    return name, {"system": GENERAL_SYSTEM, "temperature": 0.3}


# ------------------------------------------------------------------------- Ollama transport

def check_url(url: str) -> str:
    """Return a safe base url: the default, or an allow-listed host."""
    if not url:
        return OLLAMA_URL
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise PolishError(
            f"Host '{host}' is not allowed. Add it to LOCALLLM_ALLOWED_HOSTS (comma separated) to use it."
        )
    return url.rstrip("/")


def _post(path: str, payload: dict, timeout: int, base: str) -> dict:
    req = urllib.request.Request(
        base + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        if e.code == 404:
            raise PolishError(f"Model not found in Ollama. Pull it first: ollama pull {payload.get('model')}. ({body})")
        raise PolishError(f"Ollama error {e.code}: {body}")
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        raise PolishError(f"Cannot reach Ollama at {base} (is it running?): {e}")


def list_models(url: str = "") -> dict:
    _load_config()
    base = check_url(url)
    try:
        with urllib.request.urlopen(urllib.request.Request(base + "/api/tags"), timeout=10) as r:
            names = [m["name"] for m in json.loads(r.read()).get("models", [])]
    except Exception as e:  # noqa: BLE001
        raise PolishError(f"Cannot reach Ollama at {base}: {e}")
    return {"models": names, "profiles": {k: v["model"] for k, v in PROFILES.items()}}


# ------------------------------------------------------------------------- generic task

def read_sources(text: str, paths: list[str] | None) -> tuple[str, str]:
    """Return (content, label). Files are read here, never echoed back to the caller."""
    paths = [p for p in (paths or []) if p]
    parts, labels, total = [], [], 0
    for p in paths:
        f = Path(p)
        if not f.is_file():
            raise PolishError(f"File not found: {p}")
        total += f.stat().st_size
        if total > MAX_TOTAL_BYTES:
            raise PolishError(f"Files exceed {MAX_TOTAL_BYTES:,} bytes in total.")
        parts.append(f"=== file: {f.name} ===\n{f.read_text(encoding='utf-8', errors='replace')}")
        labels.append(f.name)
    if text.strip():
        parts.append(text if not parts else f"=== pasted text ===\n{text}")
        labels.append("pasted text")
    if not parts:
        return "", "no input material"
    return "\n\n".join(parts), f"{', '.join(labels)} ({total:,} bytes from files)"


def fit_context(content: str, instruction: str, num_ctx: int) -> tuple[str, int, bool]:
    """Pick num_ctx for the input, truncating (keeping head and tail) if it exceeds the budget."""
    ctx = min(MAX_CTX, num_ctx or DEFAULT_CTX)
    overhead = len(instruction) / CHARS_PER_TOKEN
    budget_chars = int((ctx - 1536 - overhead) * CHARS_PER_TOKEN)
    truncated = len(content) > budget_chars
    if truncated:
        half = budget_chars // 2
        content = content[:half] + "\n\n[... middle omitted ...]\n\n" + content[-half:]
    need = int(len(content) / CHARS_PER_TOKEN + overhead) + 1536
    return content, min(ctx, max(4096, need)), truncated


_FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)


def extract_code(answer: str) -> str:
    """If the answer holds exactly one fenced code block, return its contents; else the answer."""
    blocks = _FENCE.findall(answer)
    return blocks[0].rstrip("\n") + "\n" if len(blocks) == 1 else answer


def check_out_path(out_path: str) -> Path:
    """Resolve out_path and refuse anything outside the allowed roots or in a blocked place."""
    _load_config()
    for extra in os.environ.get("LOCALLLM_OUTPUT_ROOTS", "").split(";"):
        if extra.strip() and Path(extra.strip()) not in OUTPUT_ROOTS:
            OUTPUT_ROOTS.append(Path(extra.strip()))
    target = Path(out_path).expanduser().resolve()
    norm = os.path.normcase(str(target))
    roots = [os.path.normcase(str(r.resolve())) for r in OUTPUT_ROOTS]
    if not any(norm == r or norm.startswith(r + os.sep) for r in roots):
        raise PolishError(
            f"out_path is outside the allowed folders: {[str(r) for r in OUTPUT_ROOTS]}. "
            "Add one in config.json (\"output_roots\") if that is intended."
        )
    if any(part.lower() in BLOCKED_DIRS for part in target.parts):
        raise PolishError(f"Refusing to write inside a protected folder ({sorted(BLOCKED_DIRS)}).")
    if target.suffix.lower() in BLOCKED_EXT:
        raise PolishError(f"Refusing to write a {target.suffix} file.")
    if target.is_dir():
        raise PolishError("out_path is a folder; give a file name.")
    return target


def write_output(target: Path, content: str, overwrite: bool) -> str:
    """Write content to target. Returns the backup path ('' if none). Never overwrites unless asked."""
    backup = ""
    if target.exists():
        if not overwrite:
            raise PolishError(f"{target} already exists. Pass overwrite=true to replace it (a .bak copy is kept).")
        backup = f"{target}.bak-{time.strftime('%Y%m%d-%H%M%S')}"
        target.replace(backup)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8", newline="\n")
    return backup


def ask(instruction: str, text: str = "", paths: list[str] | None = None, model: str = "",
        system: str = "", url: str = "", temperature: float = -1, num_ctx: int = 0,
        out_path: str = "", overwrite: bool = False) -> dict:
    """Apply `instruction` to files (read locally) and/or pasted text with a local model.
    With out_path the result is written there (confined, see check_out_path) instead of returned."""
    if not instruction.strip():
        raise PolishError("Empty instruction.")
    base = check_url(url)
    target = check_out_path(out_path) if out_path else None
    if target is not None and target.exists() and not overwrite:
        raise PolishError(f"{target} already exists. Pass overwrite=true to replace it (a .bak copy is kept).")
    name, prof = resolve_model(model)
    content, label = read_sources(text, paths)
    content, ctx, truncated = fit_context(content, instruction, num_ctx)
    started = time.time()
    data = _post(
        "/api/chat",
        {
            "model": name,
            "stream": False,
            "keep_alive": "10m",
            "options": {"temperature": prof["temperature"] if temperature < 0 else temperature, "num_ctx": ctx},
            "messages": [
                {"role": "system", "content": system.strip() or prof["system"]},
                {"role": "user", "content": f"Task: {instruction.strip()}" + (f"\n\nMaterial:\n{content}" if content else "")},
            ],
        },
        timeout=900,
        base=base,
    )
    answer = (data.get("message", {}).get("content") or "").strip()
    if not answer:
        raise PolishError("Model returned nothing.")
    warnings = ["Draft from a local model; check anything that matters. Code is untested."]
    if truncated:
        warnings.append(f"Input exceeded the {ctx}-token window; the middle was omitted, so the answer covers the start and end only.")
    result = {
        "model": name, "source": label,
        "tokens_in": data.get("prompt_eval_count"), "tokens_out": data.get("eval_count"),
        "seconds": round(time.time() - started, 1), "warnings": warnings,
    }
    if target is None:
        result["answer"] = answer
        return result
    body = extract_code(answer)
    backup = write_output(target, body, overwrite)
    result.update({
        "written_to": str(target), "bytes": len(body.encode("utf-8")), "lines": body.count("\n"),
        "backup": backup, "preview": body[:400],
    })
    warnings.append("File written by a local model and NOT reviewed or run. Read it before using it.")
    return result


# ------------------------------------------------------------------------- multi-turn chat

SESSIONS_DIR = HERE / "sessions"
_SESSION_NAME = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def trim_history(messages: list[dict], budget_chars: int) -> tuple[list[dict], int]:
    """Drop the oldest messages (in pairs) until the rest fits; always keep the last message."""
    dropped = 0
    msgs = list(messages)
    while len(msgs) > 1 and sum(len(m["content"]) for m in msgs) > budget_chars:
        msgs = msgs[2:] if len(msgs) > 2 else msgs[1:]
        dropped += 1
    return msgs, dropped


def _session_file(session: str) -> Path:
    if not _SESSION_NAME.match(session):
        raise PolishError("Session names use letters, digits, - and _ only (max 40).")
    return SESSIONS_DIR / f"{session}.json"


def chat(message: str, session: str = "default", model: str = "", system: str = "",
         paths: list[str] | None = None, url: str = "", temperature: float = -1,
         num_ctx: int = 0, reset: bool = False) -> dict:
    """One turn of a saved conversation with a local model. History lives in sessions/<name>.json."""
    if not message.strip():
        raise PolishError("Empty message.")
    base = check_url(url)
    f = _session_file(session)
    history: list[dict] = []
    if f.exists() and not reset:
        try:
            history = json.loads(f.read_text(encoding="utf-8")).get("messages", [])
        except (OSError, ValueError):
            history = []
    name, prof = resolve_model(model)
    content, label = read_sources("", paths)
    turn = message.strip() + (f"\n\nMaterial:\n{content}" if content else "")
    ctx = min(MAX_CTX, num_ctx or DEFAULT_CTX)
    sys_prompt = system.strip() or prof["system"]
    budget = int((ctx - 1536) * CHARS_PER_TOKEN) - len(sys_prompt)
    if len(turn) > budget:
        raise PolishError(f"This message is too large for a {ctx}-token window; send fewer or smaller files.")
    msgs, dropped = trim_history(history + [{"role": "user", "content": turn}], budget)
    started = time.time()
    data = _post(
        "/api/chat",
        {
            "model": name, "stream": False, "keep_alive": "10m",
            "options": {"temperature": prof["temperature"] if temperature < 0 else temperature, "num_ctx": ctx},
            "messages": [{"role": "system", "content": sys_prompt}] + msgs,
        },
        timeout=900,
        base=base,
    )
    reply = (data.get("message", {}).get("content") or "").strip()
    if not reply:
        raise PolishError("Model returned nothing.")
    msgs.append({"role": "assistant", "content": reply})
    SESSIONS_DIR.mkdir(exist_ok=True)
    f.write_text(json.dumps({"model": name, "messages": msgs}, ensure_ascii=False, indent=1), encoding="utf-8")
    warnings = ["Draft from a local model; check anything that matters."]
    if dropped:
        warnings.append(f"Earlier turns were dropped to fit the window ({dropped} exchanges); the model no longer sees them.")
    return {
        "session": session, "model": name, "reply": reply, "turns": len(msgs) // 2,
        "tokens_in": data.get("prompt_eval_count"), "tokens_out": data.get("eval_count"),
        "seconds": round(time.time() - started, 1), "warnings": warnings,
    }


# ------------------------------------------------------------------------- email preset

_FACT_PATTERNS = [
    re.compile(r"https?://\S+"),
    re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?"),
]
_PREAMBLE = re.compile(r"^(here(?:'s| is)[^\n]*:|sure[^\n]*:|okay[^\n]*:)\s*\n+", re.I)


def extract_facts(text: str) -> set[str]:
    found: set[str] = set()
    for pat in _FACT_PATTERNS:
        for m in pat.findall(text):
            found.add(m.rstrip(".,;:)").lower())
    return found


def fact_check(original: str, rewrite: str) -> dict:
    """Numbers, links and addresses in the draft that vanished, and ones the model invented."""
    a, b = extract_facts(original), extract_facts(rewrite)
    return {"missing": sorted(a - b), "added": sorted(b - a)}


def clean_output(text: str) -> str:
    text = _PREAMBLE.sub("", text.strip())
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return re.sub(r"\s*\u2014\s*", ", ", text).replace("\u2013", "-")


TICKET_SYSTEM = """You rewrite work tickets (bugs, tasks, user stories) so a busy developer can act on them.

Rules:
- Keep every fact, ID, name, date, number, version and link exactly as given. Add none.
- Format: a short specific title starting with a verb on the first line, then a blank line, then the description.
- Description order: what and why; for bugs, steps to reproduce and expected vs actual; then acceptance criteria as a short bullet list.
- If something needed is missing, write "TBD: <what is missing>" instead of guessing.
- Plain words. No filler, no em dashes, no emoji. Do not make it longer than needed.
- Output ONLY the rewritten ticket."""
MESSAGE_SYSTEM = """You rewrite short chat messages (Teams, Slack, text) so they read like a capable person wrote them.

Rules:
- Keep every fact, name, date, number and link exactly as given. Add none.
- Short, direct, friendly. Contractions are fine. No greeting or sign-off unless the draft has one.
- No filler, no em dashes, no emoji unless the draft has them. Not longer than the draft.
- Output ONLY the rewritten message."""
GENERAL_REWRITE_SYSTEM = """You rewrite text so it is clearer and reads like a capable person wrote it.

Rules:
- Keep every fact, name, date, number and link exactly as given. Add none. Keep the meaning and format.
- Plain, direct sentences. Cut filler and stock phrases. No em dashes. Not longer than the original.
- Output ONLY the rewritten text."""
REWRITE_SYSTEMS = {"email": EMAIL_SYSTEM, "ticket": TICKET_SYSTEM, "message": MESSAGE_SYSTEM, "general": GENERAL_REWRITE_SYSTEM}
REVIEW_CHECKLISTS = {
    "email": "unclear ask or next step, wrong or inconsistent tone, missing context the reader needs, filler, anything that could be misread",
    "ticket": "vague or non-specific title, missing steps to reproduce or expected vs actual, no acceptance criteria, ambiguous scope, missing who/when/where, unstated dependencies, things that look contradictory",
    "message": "unclear ask, missing context, tone that may land badly, ambiguity about who does what by when",
    "general": "unclear or ambiguous statements, missing information, contradictions, unsupported claims, tone problems",
}


def polish(draft: str, context: str = "", model: str = "", temperature: float = 0.7, url: str = "",
           kind: str = "email", mode: str = "rewrite") -> dict:
    """Rewrite (mode='rewrite') or critique (mode='review') a piece of text of a given kind.
    Rewrites are fact-checked: numbers, links and addresses dropped or invented come back as warnings."""
    if not draft.strip():
        raise PolishError("Empty draft.")
    if kind not in REWRITE_SYSTEMS:
        raise PolishError(f"Unknown kind '{kind}'. Use one of {sorted(REWRITE_SYSTEMS)}.")
    if mode not in ("rewrite", "review"):
        raise PolishError("mode must be 'rewrite' or 'review'.")
    base = check_url(url)
    name, _ = resolve_model(model or "writing")
    ctx_line = f"Context: {context.strip()}\n\n" if context.strip() else ""
    if mode == "review":
        system = (
            f"You review a {kind}. Report only concrete problems you can point to, most important first, "
            f"one line each, quoting the words involved. Look for: {REVIEW_CHECKLISTS[kind]}. "
            "Do not rewrite it, praise it or restyle it. If you find nothing concrete, reply exactly: No concrete issues found."
        )
        user = ctx_line + "Text to review:\n\n" + draft.strip()
        temperature = min(temperature, 0.2)
    else:
        system = REWRITE_SYSTEMS[kind]
        user = ctx_line + "Draft to rewrite:\n\n" + draft.strip()
    data = _post(
        "/api/chat",
        {
            "model": name, "stream": False, "keep_alive": "10m",
            "options": {"temperature": temperature, "num_ctx": 8192},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        },
        timeout=600,
        base=base,
    )
    out = clean_output(data.get("message", {}).get("content", ""))
    if not out:
        raise PolishError("Model returned nothing.")
    tok = {"tokens_in": data.get("prompt_eval_count"), "tokens_out": data.get("eval_count")}
    if mode == "review":
        return {"model": name, "kind": kind, "mode": mode, "findings": out, **tok,
                "warnings": ["Review by a local model; each finding is a suggestion to check, not a fact."]}
    rewrite = out
    check = fact_check(draft, rewrite)
    warnings = []
    if check["missing"]:
        warnings.append(f"Rewrite dropped numbers/links from the draft: {check['missing']}")
    if check["added"]:
        warnings.append(f"Rewrite introduced numbers/links not in the draft: {check['added']}")
    if kind != "ticket" and len(rewrite) > len(draft) * 1.3:
        warnings.append("Rewrite is much longer than the draft.")
    return {"model": name, "kind": kind, "mode": mode, "original": draft.strip(), "rewrite": rewrite, "warnings": warnings, **tok}


# ------------------------------------------------------------------------- checks and CLI

def _selftest() -> int:
    ok = True
    d = "Hi Sam, the invoice for $1,250.00 is due 11/15. See https://x.com/a. Thanks, Alex"
    ok &= fact_check(d, "Hi Sam, invoice $1,250.00 due 11/15, https://x.com/a. Alex") == {"missing": [], "added": []}
    bad = fact_check(d, "Hi Sam, invoice $1,520.00 is due soon.")
    ok &= "$1,250.00" in bad["missing"] and "$1,520.00" in bad["added"]
    ok &= clean_output('Here is the email:\n\n"Hi Sam \u2014 thanks"') == "Hi Sam, thanks"
    try:
        check_url("http://evil.example.com:11434")
        ok = False
    except PolishError:
        pass
    ok &= check_url("http://localhost:11434/") == "http://localhost:11434" and check_url("") == OLLAMA_URL
    big, ctx, tr = fit_context("x" * 200_000, "summarize", 0)
    ok &= tr and ctx == DEFAULT_CTX and len(big) < 60_000
    _, ctx, tr = fit_context("x" * 200_000, "summarize", 99999)
    ok &= ctx == MAX_CTX
    _, ctx, tr = fit_context("short", "summarize", 0)
    ok &= (not tr) and ctx == 4096
    ok &= resolve_model("coding")[0] == "qwen2.5-coder:32b" and resolve_model("")[0] == "gemma3:27b"
    ok &= resolve_model("llama3.1:8b")[0] == "llama3.1:8b"
    try:
        read_sources("", [str(HERE / "no-such-file.txt")])
        ok = False
    except PolishError:
        pass
    here = str(Path(__file__).resolve())
    content, label = read_sources("", [here, here])
    ok &= content.startswith("=== file: core.py ===\n") and content.count("\n\n=== file: core.py ===\n") == 1
    h = [{"role": r, "content": "x" * 100} for r in ("user", "assistant", "user", "assistant", "user")]
    kept, dr = trim_history(h, 250)
    ok &= len(kept) == 1 and dr == 2 and kept[0]["role"] == "user"
    ok &= trim_history(h, 10_000) == (h, 0)
    for bad_name in ("../x", "a b", ""):
        try:
            _session_file(bad_name)
            ok = False
        except PolishError:
            pass
    ok &= extract_code("Here:\n```python\nprint(1)\n```\nDone") == "print(1)\n"
    ok &= extract_code("a ```x\n1\n``` b ```y\n2\n```") == "a ```x\n1\n``` b ```y\n2\n```"
    for bad_path in (str(HERE.parent / "x.txt"), str(HERE / "out" / ".git" / "config"), str(HERE / "out" / "a.exe"), str(HERE / "out" / ".." / ".." / "x.txt")):
        try:
            check_out_path(bad_path)
            ok = False
            print("not refused:", bad_path)
        except PolishError:
            pass
    t = check_out_path(str(HERE / "out" / "_selftest.txt"))
    try:
        write_output(t, "one\n", False)
        ok &= t.read_text(encoding="utf-8") == "one\n"
        try:
            write_output(t, "two\n", False)
            ok = False
        except PolishError:
            pass
        bak = write_output(t, "two\n", True)
        ok &= bool(bak) and Path(bak).read_text(encoding="utf-8") == "one\n" and t.read_text(encoding="utf-8") == "two\n"
        Path(bak).unlink()
    finally:
        t.unlink(missing_ok=True)
    print("selftest", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--ask", default="", help="instruction to apply to FILES")
    ap.add_argument("--polish", default="", help="text file to rewrite or review")
    ap.add_argument("--kind", default="email", help="email, ticket, message or general")
    ap.add_argument("--mode", default="rewrite", help="rewrite or review")
    ap.add_argument("--model", default="", help="profile (writing, coding) or raw Ollama model name")
    ap.add_argument("--chat", default="", help="send this message in a saved conversation")
    ap.add_argument("--session", default="default")
    ap.add_argument("--out", default="", help="write the result to this file (allowed folders only)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.selftest:
        sys.exit(_selftest())
    try:
        if a.polish:
            r = polish(Path(a.polish).read_text(encoding="utf-8"), model=a.model, kind=a.kind, mode=a.mode)
            print(r.get("rewrite") or r["findings"])
        elif a.chat:
            r = chat(a.chat, a.session, a.model, paths=a.files)
            print(r["reply"])
            print(f"\n[{r['model']} | turn {r['turns']} | {r['tokens_in']} in / {r['tokens_out']} out | {r['seconds']}s]", file=sys.stderr)
        elif a.ask:
            r = ask(a.ask, paths=a.files, model=a.model, out_path=a.out, overwrite=a.overwrite)
            print(r["answer"] if "answer" in r else f"wrote {r['written_to']} ({r['lines']} lines)")
            print(f"\n[{r['model']} | {r['tokens_in']} in / {r['tokens_out']} out | {r['seconds']}s]", file=sys.stderr)
        else:
            ap.error("give --ask or --polish")
    except PolishError as e:
        sys.exit(f"ERROR: {e}")
    for w in r.get("warnings", []):
        print(f"[WARNING] {w}", file=sys.stderr)
