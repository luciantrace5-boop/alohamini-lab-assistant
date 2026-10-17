#!/usr/bin/env python3
import json
from lab.verbs import run_verb

r = run_verb("press", target="光纤光源开关", dry_run=True)
print(json.dumps(r, ensure_ascii=False, indent=2))
