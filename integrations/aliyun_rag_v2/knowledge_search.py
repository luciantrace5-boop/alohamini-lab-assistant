"""Bailian published knowledge-search service; standard library only, no robot I/O."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import urllib.error
import urllib.request

REQUIRED = ("DASHSCOPE_API_KEY", "BAILIAN_WORKSPACE_ID", "BAILIAN_AGENT_ID")


class SearchError(RuntimeError):
    pass


def load_config(path):
    config = {key: os.environ.get(key, "") for key in REQUIRED}
    if path.exists():
        for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            key, sep, value = line.partition("=")
            if not sep or key.strip() not in REQUIRED:
                raise SearchError(f"配置第 {i} 行的变量不受支持")
            try:
                words = shlex.split(value, comments=True)
            except ValueError:
                raise SearchError(f"配置第 {i} 行引号不匹配") from None
            if len(words) > 1:
                raise SearchError(f"配置第 {i} 行需要给值加引号")
            config[key.strip()] = words[0] if words else ""
    return config


def status(config):
    missing = [key for key in REQUIRED if not config.get(key)]
    valid_workspace = bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]{0,62}", config.get("BAILIAN_WORKSPACE_ID", "")))
    return {"configured": not missing and valid_workspace, "missing": missing,
            "workspace_format_valid": valid_workspace}


def make_request(config, query):
    if not status(config)["configured"]:
        raise SearchError("配置未完成，请先使用 --check")
    if not query.strip() or len(query) > 4000:
        raise SearchError("检索问题需要 1 至 4000 个字符")
    workspace = config["BAILIAN_WORKSPACE_ID"]
    url = f"https://{workspace}.cn-beijing.maas.aliyuncs.com/api/v1/indices/knowledge/search"
    # TopK/reranking belong to the published service configuration, not this request.
    payload = {"agent_id": config["BAILIAN_AGENT_ID"], "query": query}
    return urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + config["DASHSCOPE_API_KEY"]},
        method="POST")


def normalize(body):
    if not isinstance(body, dict) or body.get("success") is not True:
        raise SearchError("知识检索服务未成功：检查服务是否已发布、API Key 权限及业务空间")
    data = body.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("nodes"), list):
        raise SearchError("响应缺少 data.nodes，不按无命中处理")
    chunks = []
    for node in data["nodes"]:
        if not isinstance(node, dict):
            continue
        meta = node.get("metadata") or {}
        if not isinstance(meta, dict):
            meta = {}
        text = str(meta.get("content") or node.get("text") or "").strip()
        if not text and not meta.get("image_url"):
            continue
        chunks.append({"citation": f"KB{len(chunks) + 1}", "text": text[:6000],
            "document": str(meta.get("doc_name") or meta.get("title") or "未提供来源名"),
            "pages": meta.get("page_number"), "score": node.get("score"),
            "image_urls": meta.get("image_url") or []})
        if len(chunks) == 20:
            break
    return {"ok": True, "matches": len(chunks), "chunks": chunks,
            "request_id": body.get("request_id"), "cost_time_ms": data.get("cost_time")}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise SearchError("检索接口出现重定向，请核对服务渠道地址")


def search(config, query):
    request = make_request(config, query)
    try:
        opener = urllib.request.build_opener(NoRedirect())
        with opener.open(request, timeout=25) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise SearchError("检索响应超过本工具的 2 MB 限制")
        body = json.loads(raw)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            error_body = json.loads(exc.read(16000))
            if isinstance(error_body, dict):
                detail = json.dumps({key: error_body[key] for key in
                    ("code", "message", "request_id") if key in error_body}, ensure_ascii=False)
                detail = detail.replace(config["DASHSCOPE_API_KEY"], "[REDACTED]")[:1500]
        except (ValueError, OSError):
            pass
        raise SearchError(f"知识检索 HTTP {exc.code}；{detail or '检查凭据、空间、服务发布状态或限流'}") from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise SearchError("知识检索网络失败或超时，尚未获取资料") from None
    except (ValueError, UnicodeError):
        raise SearchError("知识检索返回非 JSON 数据") from None
    return normalize(body)


def main():
    parser = argparse.ArgumentParser(description="新版百炼知识检索服务测试；不启动机器人")
    parser.add_argument("--config", type=Path, default=Path.home() / ".config/alohamini/knowledge_v2.env")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--query")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.check:
            report = status(config)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["configured"] else 2
        if not args.query:
            parser.error("需要 --query 或 --check")
        result = search(config, args.query)
        for chunk in result["chunks"]:
            chunk["image_count"] = len(chunk.pop("image_urls", []))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (SearchError, OSError) as exc:
        print(str(exc) if isinstance(exc, SearchError) else "无法读取配置文件")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
