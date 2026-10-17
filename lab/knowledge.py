"""阿里云百炼知识问答。凭证来自 knowledge_v2.env，不写进代码。"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

_LOADED = False


def _parse_env_file(path: Path) -> None:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def load_knowledge_env() -> None:
    """把 knowledge_v2.env 补进当前进程。已有环境变量不覆盖。"""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    candidates = []
    explicit = os.environ.get("KNOWLEDGE_ENV", "").strip()
    if explicit:
        candidates.append(Path(explicit))
    candidates.append(Path.home() / ".config" / "alohamini" / "knowledge_v2.env")
    candidates.append(Path(__file__).resolve().parents[1] / "knowledge_v2.env")
    for path in candidates:
        if path.is_file():
            _parse_env_file(path)
            return


def knowledge_configured() -> bool:
    load_knowledge_env()
    return bool(
        os.environ.get("DASHSCOPE_API_KEY", "").strip()
        and os.environ.get("BAILIAN_WORKSPACE_ID", "").strip()
        and os.environ.get("BAILIAN_AGENT_ID", "").strip()
    )


def _sse_answer(body: bytes) -> str:
    """累加 step=generating 的增量正文。"""
    answer: list[str] = []
    fallback: list[str] = []
    for raw in body.decode("utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            continue
        if event.get("code") not in (None, "200", 200, "Success"):
            message = event.get("message") or event.get("code")
            if message and not answer:
                raise RuntimeError(str(message))
        choices = ((event.get("output") or {}).get("choices") or [])
        if not choices:
            continue
        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        if isinstance(content, list):
            content = "".join(
                str(part.get("text") or "") for part in content if isinstance(part, dict)
            )
        content = str(content)
        extra = message.get("extra") or {}
        step = str(extra.get("step") or "")
        if step == "generating" and content:
            answer.append(content)
        elif content and message.get("role") == "assistant":
            fallback.append(content)
    text = "".join(answer).strip() or "".join(fallback).strip()
    return text


def query_knowledge(question: str, *, timeout_s: float | None = None) -> str:
    """问知识库。未配置或失败时返回空串，由调用方继续对话。"""
    question = str(question or "").strip()
    if not question or not knowledge_configured():
        return ""
    workspace = os.environ["BAILIAN_WORKSPACE_ID"].strip()
    agent_id = os.environ["BAILIAN_AGENT_ID"].strip()
    key = os.environ["DASHSCOPE_API_KEY"].strip()
    if timeout_s is None:
        timeout_s = float(os.environ.get("LAB_QA_KB_TIMEOUT", "45"))
    url = f"https://{workspace}.cn-beijing.maas.aliyuncs.com/api/v2/apps/knowledge/chat"
    payload = {
        "input": {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": question}]}
            ]
        },
        "parameters": {"agent_options": {"agent_id": agent_id}},
        "stream": True,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            text = _sse_answer(response.read())
    except (urllib.error.URLError, TimeoutError, RuntimeError, json.JSONDecodeError) as exc:
        raise RuntimeError(str(exc)) from exc
    limit = int(os.environ.get("LAB_QA_KB_MAX_CHARS", "1500"))
    if len(text) > limit:
        text = text[:limit].rstrip() + "…"
    return text
