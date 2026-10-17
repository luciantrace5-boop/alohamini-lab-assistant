"""Live cloud test using only extracted chat functions: never import robot hardware."""
import argparse
import ast
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aliyun_rag_v2.rag_context import KnowledgeTurn, isolate_knowledge, knowledge_messages, knowledge_policy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--question", default="光电效应实验如何测量遏止电压？")
    args = p.parse_args()
    tree = ast.parse((args.project / "lab_qa_agent.py").read_text(encoding="utf-8"))
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"_json_object", "_chat", "_scheduler_model"}]
    assert {"_json_object", "_chat"}.issubset({n.name for n in selected})
    prompt = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "SYSTEM_PROMPT" for t in n.targets))
    scope = dict(globals())
    # Execute only two network/JSON functions, never module imports or __main__.
    exec(compile(ast.Module(body=selected, type_ignores=[]), "<chat-functions-only>", "exec"), scope)
    messages = [{"role": "system", "content": prompt + knowledge_policy() +
        "\n本次为无硬件教学问答测试，没有现场照片。只允许 knowledge 与 done；不假定看到现场。"},
        {"role": "user", "content": args.question}]
    state = KnowledgeTurn()
    started = time.monotonic()
    for _ in range(4):
        try:
            envelope = isolate_knowledge(scope["_chat"](knowledge_messages(messages, state)))
        except (ValueError, json.JSONDecodeError):
            print('{"stage":"retry","reason":"invalid_model_json"}', flush=True)
            messages.append({"role": "user", "content": "上一轮 JSON 不合法。请输出完整 JSON，公式用普通文字，不要反斜线或 Markdown。"})
            continue
        skills = envelope.get("skills") or []
        if any(s.get("name") not in {"knowledge", "done"} for s in skills):
            raise SystemExit("TEST BLOCKED: model requested non-knowledge skill; nothing executed")
        messages.append({"role": "assistant", "content": json.dumps(envelope, ensure_ascii=False)})
        if skills and skills[0].get("name") == "knowledge":
            result = state.retrieve(skills[0].get("query"))
            print(json.dumps({"stage": "retrieval", "ok": result.get("ok"), "status": result.get("status"),
                "sources": [{"id": s["id"], "document": s["document"], "pages": s["pages"]}
                            for s in result.get("sources", [])], "images": result.get("reference_images")}, ensure_ascii=False), flush=True)
            messages.append({"role": "user", "content": "knowledge 技能结果：" + json.dumps(result, ensure_ascii=False)})
            continue
        answer = str(envelope.get("say") or "")
        if state.calls == 0 or not answer:
            raise SystemExit("TEST FAILED: no retrieval or no answer")
        print(json.dumps({"stage": "answer", "question": args.question, "answer": answer,
            "has_current_citation": any(s["id"] in answer for s in state.report.get("sources", [])),
            "seconds": round(time.monotonic() - started, 2), "hardware_used": False}, ensure_ascii=False), flush=True)
        return
    raise SystemExit("TEST FAILED: exceeded turn limit")


if __name__ == "__main__":
    main()
