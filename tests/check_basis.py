#!/usr/bin/env python3
"""Basis-label check: every numeric/null leaf must sit in a dict that carries a
"basis" key, either directly or in an ancestor dict. Exits 1 and lists offenders."""
import json, sys
VALID = {"measured", "estimate", "derived", "interpretation", "setting", "not produced"}  # must match basis_legend ("derived" since v1.5)
def walk(node, path, has_basis, bad):
    if isinstance(node, dict):
        hb = has_basis
        if "basis" in node:
            if node["basis"] not in VALID:
                bad.append(f"{path}.basis invalid: {node['basis']!r}")
            hb = True
            if node["basis"] == "estimate" and "method" not in node and not has_basis:
                bad.append(f"{path}: estimate without method")
        for k, v in node.items():
            if path.endswith("basis_legend"): continue
            walk(v, f"{path}.{k}", hb, bad)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            walk(v, f"{path}[{i}]", has_basis, bad)
    elif isinstance(node, (int, float)) and not isinstance(node, bool) or node is None:
        if not has_basis:
            bad.append(f"{path} = {node!r} (no basis)")
rc = 0
for f in sys.argv[1:]:
    bad = []
    walk(json.load(open(f)), "$", False, bad)
    print(f"{f}: {'OK' if not bad else str(len(bad)) + ' unlabeled'}")
    for b in bad: print("   ", b)
    rc |= bool(bad)
sys.exit(rc)
