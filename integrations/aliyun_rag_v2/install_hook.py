"""Install only the knowledge hook with exact anchors, backup and concurrent-edit guard."""
import argparse
import ast
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from datetime import datetime

IMPORT = '''from integrations.aliyun_rag_v2.rag_context import (
    KnowledgeTurn, isolate_knowledge, knowledge_messages, knowledge_policy,
)

'''


def transform(source):
    if "from integrations.aliyun_rag_v2.rag_context import" in source:
        raise ValueError("Knowledge hook already exists; inspect before updating")
    replacements = [
        ('PROJECT_DIR = Path(__file__).resolve().parent', IMPORT + 'PROJECT_DIR = Path(__file__).resolve().parent'),
        ('def _json_object(value: str)', 'SYSTEM_PROMPT += knowledge_policy()\n\n\ndef _json_object(value: str)'),
        ('        name = str(skill.get("name", "")).strip()\n',
         '        name = str(skill.get("name", "")).strip()\n'
         '        if name == "knowledge":\n'
         '            if not hasattr(self, "knowledge_state"):\n'
         '                self.knowledge_state = KnowledgeTurn()\n'
         '            return self.knowledge_state.retrieve(skill.get("query", ""))\n'),
        ('    agent.begin_user_turn(text, keep_context=keep_context)\n',
         '    agent.begin_user_turn(text, keep_context=keep_context)\n'
         '    agent.knowledge_state = KnowledgeTurn()\n'),
        ('            envelope = _chat(messages)\n',
         '            envelope = isolate_knowledge(_chat(knowledge_messages(messages, agent.knowledge_state)))\n'),
    ]
    for before, after in replacements:
        if source.count(before) != 1:
            raise ValueError("Hook anchor mismatch; refusing to overwrite current project")
        source = source.replace(before, after, 1)
    ast.parse(source)
    return source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--expect-sha256")
    args = parser.parse_args()
    original = args.target.read_bytes()
    sha = hashlib.sha256(original).hexdigest()
    if args.expect_sha256 and sha != args.expect_sha256:
        raise SystemExit("File changed since inspection. Reinspect before installing.")
    modified = transform(original.decode("utf-8"))
    if not args.apply:
        print("Anchors and Python syntax OK; source sha256=" + sha)
        return
    if args.target.read_bytes() != original:
        raise SystemExit("Concurrent edit detected")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup = args.target.parent / "backups" / ("before_bailian_rag_" + stamp)
    backup.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.target, backup / args.target.name)
    fd, temp = tempfile.mkstemp(prefix=".rag-hook-", dir=args.target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(modified)
        shutil.copymode(args.target, temp)
        if args.target.read_bytes() != original:
            raise SystemExit("Concurrent edit detected before replacement; backup preserved")
        os.replace(temp, args.target)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    print("Installed; backup=" + str(backup / args.target.name))


if __name__ == "__main__":
    main()
