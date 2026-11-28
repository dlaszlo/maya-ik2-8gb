"""maya-ik2's second source for verified copying (IK2_SUFFIX_ALT).

The engine proposes a repeated stretch of the request's own tokens (verified copying: the last 12 tokens repeat).  A
file the model read sits in the prompt as its tool result, raw - real line breaks and quotes - while the model writes
the same lines into an edit or a write call JSON-escaped (\\n, \\"), and the other way round a call's strings show
up raw in a later tool result.  The two spellings are different tokens, so a 12-token match breaks at every line end.
With IK2_SUFFIX_ALT=1 the engine says copy_src=1 in its INFO line and the server gives each request, as GEN's
copy_src, the other spelling of what the conversation holds: every tool result JSON-escaped (as json.dumps writes a
string in the model's calls, chat_template.jinja's tojson) and every string in the model's tool calls raw, the
pieces apart by -1.  The engine looks there when the request's own tokens have no match.
"""
import json


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else p if isinstance(p, str) else ""
                       for p in content)
    return ""


def _strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from _strings(x)
    elif isinstance(v, list):
        for x in v:
            yield from _strings(x)


def pieces(messages: list[dict]) -> list[str]:
    """The other spelling of each tool result and each tool call string, in the conversation's order."""
    out = []
    for m in messages:
        if m.get("role") == "tool":
            t = _text(m.get("content"))
            if t:
                out.append(json.dumps(t, ensure_ascii=False)[1:-1])
        elif m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                args = (tc.get("function") or {}).get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        continue
                out.extend(s for s in _strings(args) if s)
    return out


class CopySource:
    """The ids of pieces(messages) for a request, each piece encoded once while the conversation keeps it (the memo
    holds the pieces of the last request only)."""

    def __init__(self):
        self.memo: dict[str, list[int]] = {}

    def ids(self, tok, messages: list[dict]) -> list[int]:
        memo, out = {}, []
        for p in pieces(messages):
            e = memo.get(p) or self.memo.get(p)
            if e is None:
                e = tok.encode(p)
            memo[p] = e
            out.extend(e)
            out.append(-1)
        self.memo = memo
        return out
