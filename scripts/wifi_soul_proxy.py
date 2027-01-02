"""Lightweight streaming reverse-proxy for llama-server (0.0.0.0:8080 -> 127.0.0.1:8081).

Why this exists:
  1. Guarantees the tested Natural-Yangon system prompt is injected automatically when
     the iPhone Safari Web UI sends no system message (zero manual Settings tweaking!).
  2. Forces reasoning/thinking OFF + clean sampling (temp=0.45, top_p=0.85) so Safari
     never accidentally triggers English <thought> translationese.
  3. Logs every local test turn to dist/wifi_chat_turns.jsonl (gitignored) so we can
     inspect exact Burmese replies immediately without screenshots.
"""

from __future__ import annotations

import http.client
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

UPSTREAM_HOST = "127.0.0.1"
UPSTREAM_PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8081
LISTEN_PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8080

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = REPO_ROOT / "dist" / "wifi_chat_turns.jsonl"

YANGON_SOUL_SYSTEM = (
    "You are texting in natural, everyday spoken Yangon Burmese like a real local friend. "
    "Match the user's tone and pronouns naturally (casual buddy with casual users, warm older/younger "
    "kinship without ever writing weird slashes like ညီ/မ). "
    "Never use stiff literary Burmese prose, never use '။', never use markdown bullet lists or bold headers, "
    "never invent fake shop/street names or made-up Burmese words, and keep replies concise, natural, and "
    "coherent (1-3 short everyday sentences). When suggesting food at night or in the rain, suggest realistic "
    "Yangon night/comfort foods (e.g. ကြေးအိုး, ရှမ်းခေါက်ဆွဲ, ခေါက်ဆွဲပြုတ်, မာလာရှမ်းကော, ဟင်းချို, အကင်)."
)


def _append_log(entry: dict[str, Any]) -> None:
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


class SoulProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _proxy(self, method: str) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length > 0 else b""
        is_chat = method == "POST" and self.path.split("?")[0] in ("/v1/chat/completions", "/chat/completions")

        user_last = ""
        is_stream = False
        if is_chat and body:
            try:
                payload = json.loads(body.decode("utf-8"))
                msgs = payload.get("messages", [])
                if isinstance(msgs, list):
                    if not any(isinstance(m, dict) and m.get("role") == "system" for m in msgs):
                        msgs.insert(0, {"role": "system", "content": YANGON_SOUL_SYSTEM})
                    for m in reversed(msgs):
                        if isinstance(m, dict) and m.get("role") == "user":
                            content = m.get("content", "")
                            user_last = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                            break
                    payload["messages"] = msgs
                # Clamp high default Web UI temperature (0.8) down to crisp Burmese sweet spot
                if float(payload.get("temperature", 0.8)) > 0.55:
                    payload["temperature"] = 0.45
                payload.setdefault("top_p", 0.85)
                payload.setdefault("repeat_penalty", 1.05)
                payload["chat_template_kwargs"] = {"enable_thinking": False}
                payload["reasoning_budget"] = 0
                is_stream = bool(payload.get("stream", False))
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                print(f"[soul-proxy] payload parse skipped: {exc}", flush=True)

        fwd_headers: dict[str, str] = {}
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in ("host", "content-length", "connection", "accept-encoding"):
                continue
            fwd_headers[k] = v
        fwd_headers["Host"] = f"{UPSTREAM_HOST}:{UPSTREAM_PORT}"
        fwd_headers["Connection"] = "close"
        if body:
            fwd_headers["Content-Length"] = str(len(body))

        conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=300)
        try:
            conn.request(method, self.path, body=body if body else None, headers=fwd_headers)
            resp = conn.getresponse()

            self.send_response(resp.status, resp.reason)
            content_type = resp.getheader("Content-Type", "")
            is_sse = "text/event-stream" in content_type.lower() or is_stream
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in ("transfer-encoding", "connection", "keep-alive"):
                    continue
                if is_sse and kl == "content-length":
                    continue
                self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()

            if is_sse:
                chunks: list[str] = []
                reasoning_chunks: list[str] = []
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    self.wfile.write(line)
                    self.wfile.flush()
                    if is_chat and line.startswith(b"data: "):
                        raw = line[6:].strip()
                        if raw and raw != b"[DONE]":
                            try:
                                ev = json.loads(raw.decode("utf-8"))
                                delta = ev.get("choices", [{}])[0].get("delta", {})
                                if delta.get("content"):
                                    chunks.append(delta["content"])
                                if delta.get("reasoning_content"):
                                    reasoning_chunks.append(delta["reasoning_content"])
                            except (json.JSONDecodeError, ValueError, KeyError, IndexError, TypeError):
                                continue
                if is_chat:
                    _append_log(
                        {
                            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            "client": self.client_address[0],
                            "user": user_last,
                            "assistant": "".join(chunks),
                            "reasoning_len": len("".join(reasoning_chunks)),
                        }
                    )
            else:
                data = resp.read()
                self.wfile.write(data)
                self.wfile.flush()
                if is_chat:
                    try:
                        j = json.loads(data.decode("utf-8"))
                        msg = j.get("choices", [{}])[0].get("message", {})
                        _append_log(
                            {
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                "client": self.client_address[0],
                                "user": user_last,
                                "assistant": msg.get("content", ""),
                                "reasoning_len": len(msg.get("reasoning_content") or ""),
                            }
                        )
                    except (json.JSONDecodeError, ValueError, KeyError, IndexError, TypeError) as exc:
                        print(f"[soul-proxy] resp log skipped: {exc}", flush=True)
        finally:
            conn.close()

    def do_GET(self) -> None:
        self._proxy("GET")

    def do_POST(self) -> None:
        self._proxy("POST")

    def do_OPTIONS(self) -> None:
        self._proxy("OPTIONS")

    def do_DELETE(self) -> None:
        self._proxy("DELETE")


def main() -> None:
    server = ThreadingHTTPServer(("0.0.0.0", LISTEN_PORT), SoulProxyHandler)
    print(f"[soul-proxy] Listening on http://0.0.0.0:{LISTEN_PORT} -> http://{UPSTREAM_HOST}:{UPSTREAM_PORT}", flush=True)
    print(f"[soul-proxy] Logging turns to: {LOG_PATH}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
