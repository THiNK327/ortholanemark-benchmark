"""Plain-text run list of the paper's runs (configs/run_list.txt), read by `lock.py`.

One step per line, in order; '#' starts a comment.

  train <name> <method> <seed> [args...]       one training run (100 epochs unless --epochs N)
  train <name> <method> <seed> [args...] optional
                                               optional run: never waited for by the lock
  trad <method>                                traditional validation search
  lock                                         selection lock (needs every non-optional run)
  evaluate                                     test evaluation of the locked selections
  latency | sensitivity                        latency and the selection-sensitivity table
"""
from __future__ import annotations

import shlex
from pathlib import Path

KINDS = {"train", "trad", "lock", "evaluate", "latency", "sensitivity"}


def parse_run_list(path: Path) -> list[dict]:
    steps = []
    for ln, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        tok = shlex.split(line)
        kind = tok[0]
        if kind not in KINDS:
            raise ValueError(f"{path}:{ln}: unknown step {kind!r}")
        st = {"kind": kind, "line": ln, "optional": False, "name": kind}
        if tok[-1] == "optional":
            st["optional"] = True
            tok = tok[:-1]
        if kind == "train":
            st.update(name=tok[1], method=tok[2], seed=int(tok[3]), args=tok[4:])
            st["epochs"] = int(tok[tok.index("--epochs") + 1]) if "--epochs" in tok else 100
        elif kind == "trad":
            st.update(name=tok[1], args=tok[2:])
        else:
            st["args"] = tok[1:]
        steps.append(st)
    names = [s["name"] for s in steps if s["kind"] in ("train", "trad")]
    if len(names) != len(set(names)):
        raise ValueError("duplicate run names in the run list")
    return steps
