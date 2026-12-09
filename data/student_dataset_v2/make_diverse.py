"""1000 GELU and 1000 softmax designs: 40 % random, 30 % matched error, 30 % neighbourhoods.

Run from the repo root with an interpreter that has hyper_approx and torch:
    OMP_NUM_THREADS=1 python student_dataset_v2/make_diverse.py [--count 1000] [--seed 0]

Pools and stored errors come from experiments 023/024 (see ``student_dataset/make_dataset.py``).
Every exported torch file is checked against ``hyper_unit`` while it is written. ``sig:*`` columns
describe each function on a fixed probe (GELU: a grid on [-8, 8]; softmax: synthetic Gaussian rows).
Areas are the ``combinational`` proxy (unvalidated, ordinal only).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import tomllib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import erf, softmax as exact_softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "student_dataset"))
import make_dataset as v1  # noqa: E402  (pools, flatten, sys.path for the experiment modules)

import run_gelu  # noqa: E402
from hyper_unit import SoftmaxUnit, Unit  # noqa: E402
from to_python import generate  # noqa: E402

from hyper_approx.search.export import export_design  # noqa: E402
from hyper_approx.search.objective import evaluate_config  # noqa: E402
from hyper_approx.search.softmax import SoftmaxConfig, evaluate_softmax_config  # noqa: E402
from hyper_approx.search.softmax_export import export_softmax_design  # noqa: E402
from hyper_approx.search.space import search_config_from_dict  # noqa: E402

CFG = tomllib.loads((v1.EXP / "023_model_zoo/config.toml").read_text())
X = np.sort(np.random.default_rng(1).normal(0.0, 2.0, 4096))  # only feeds discarded metrics
ROWS = np.random.default_rng(1).normal(0.0, 2.0, (8, 128))
GRID = np.linspace(-8.0, 8.0, 4097)
EXACT = GRID * 0.5 * (1 + erf(GRID / np.sqrt(2)))
_r = np.random.default_rng(2)
PROBE = np.concatenate([_r.normal(0.0, s, (16, 128)) for s in (0.5, 1.0, 2.0, 4.0)])
PROBE_P = exact_softmax(PROBE, axis=-1)
MATCH_BINS, MATCH_HALF_WIDTH, MATCH_CANDIDATES = 15, 0.05, 50
PRIMARY = {"gelu": "mean:bert-base-uncased", "softmax": "tv_mean"}


def build(kind: str, pick: dict[str, Any]) -> dict[str, Any]:
    raw = pick["config"] | {"architecture": "combinational", "architecture_parameters": []}
    if kind == "gelu":
        metrics = run_gelu.single_view_metrics(CFG, X.size)
        doc = export_design(evaluate_config(search_config_from_dict(raw), x=X, metrics=metrics))
        doc["raw_metrics"], doc["normalized_metrics"] = {}, {}
    else:
        doc = export_softmax_design(evaluate_softmax_config(SoftmaxConfig.from_dict(raw), x=ROWS))
        doc["scores"] = pick["errors"]
    return doc


def describe(kind: str, doc: dict[str, Any]) -> tuple[dict[str, float], np.ndarray]:
    """``sig:*`` features and the error-shape vector used to pick dissimilar designs."""
    if kind == "gelu":
        y = Unit(doc)(GRID)
        e = y - EXACT
        a = np.abs(GRID)
        step, true_step = np.diff(y), np.diff(EXACT)
        feats = {
            "bias": e.mean(),
            "mean_abs": np.abs(e).mean(),
            "max_abs": np.abs(e).max(),
            "mean_abs_near0": np.abs(e[a < 1]).mean(),
            "mean_abs_mid": np.abs(e[(a >= 1) & (a < 4)]).mean(),
            "mean_abs_tail": np.abs(e[a >= 4]).mean(),
            "max_jump_excess": np.abs(step - true_step).max(),
            "wrong_slope_fraction": np.mean(step * true_step < 0),
            "flat_step_fraction": np.mean(step == 0),
            "error_sign_changes": float(np.count_nonzero(np.diff(np.signbit(e)))),
        }
        feats |= {f"err_at_{x:+.2f}": v for x, v in zip(GRID[::64], e[::64], strict=True)}
        shape = e[::8]
    else:
        p = SoftmaxUnit(doc)(PROBE)
        e = p - PROBE_P
        order = np.argsort(PROBE_P, axis=-1)
        ranked = np.take_along_axis(e, order, axis=-1).mean(axis=0)
        top = PROBE_P.argmax(axis=-1)
        feats = {
            "bias": e.mean(),
            "tv_mean": 0.5 * np.abs(e).sum(axis=-1).mean(),
            "max_abs": np.abs(e).max(),
            "row_sum_bias": p.sum(axis=-1).mean() - 1,
            "top1_error": e[np.arange(len(p)), top].mean(),
            "top1_kept_fraction": np.mean(p[np.arange(len(p)), top] == p.max(axis=-1)),
            "zero_fraction": np.mean(p == 0),
            "bias_p_small": e[PROBE_P < 1e-3].mean(),
            "bias_p_mid": e[(PROBE_P >= 1e-3) & (PROBE_P < 0.1)].mean(),
            "bias_p_large": e[PROBE_P >= 0.1].mean(),
        }
        feats |= {f"rank_err_{i:03d}": ranked[i] for i in range(0, 128, 4)}
        shape = ranked
    norm = np.abs(shape).mean()
    return {k: float(v) for k, v in feats.items()}, shape / norm if norm > 0 else shape


def shape_of(task: tuple[str, dict[str, Any]]) -> np.ndarray:
    return describe(task[0], build(*task))[1]


def pmap(func: Any, tasks: list[Any]) -> list[Any]:
    """Process map in task order. A 20-bit GELU build needs up to 3 GB, so those get 3 workers.

    A killed worker raises ``BrokenProcessPool`` instead of hanging the run.
    """
    heavy = [t[0] == "gelu" and t[-1]["bits"] == 20 for t in tasks]
    results: list[Any] = [None] * len(tasks)
    for flag, n in ((True, 3), (False, 10)):
        index = [i for i, h in enumerate(heavy) if h == flag]
        if not index:
            continue
        # A fresh pool per chunk returns the workers' memory. (``max_tasks_per_child`` deadlocked.)
        chunk = n * 20
        for start in range(0, len(index), chunk):
            part = index[start : start + chunk]
            with ProcessPoolExecutor(n) as ex:
                for i, result in zip(part, ex.map(func, [tasks[i] for i in part]), strict=True):
                    results[i] = result
            print(f"  {func.__name__} {'20-bit ' if flag else ''}{start + len(part)} / {len(index)}",
                  flush=True)
    return results


def effective(kind: str, config: dict[str, Any]) -> dict[str, str]:
    c = v1.flatten({k: v for k, v in config.items()
                    if k not in ("architecture", "architecture_parameters")})
    if kind == "softmax" and c.get("exp_variant") != "octave":
        c.pop("exp_octaves", None)
    return {k: json.dumps(v) for k, v in c.items() if v is not None}


def match_groups(kind: str, pool: list[dict[str, Any]], taken: set[int], count: int,
                 rng: np.random.Generator) -> list[tuple[int, str]]:
    logs = np.log10([max(p["score"], 1e-12) for p in pool])
    centres = np.quantile(logs, np.linspace(0.04, 0.80, MATCH_BINS))
    used = set(taken)
    out: list[tuple[int, str]] = []
    for b, centre in enumerate(centres):
        quota = count // MATCH_BINS + (b < count % MATCH_BINS)
        near = [i for i in np.flatnonzero(np.abs(logs - centre) <= MATCH_HALF_WIDTH) if i not in used]
        near = [int(i) for i in rng.permutation(near)[: max(MATCH_CANDIDATES, quota)]]
        shapes = np.stack(pmap(shape_of, [(kind, pool[i]) for i in near]))
        chosen = [0]  # farthest-point selection on the normalised error shape
        dist = np.abs(shapes - shapes[0]).mean(axis=1)
        while len(chosen) < min(quota, len(near)):
            dist[chosen] = -1
            j = int(dist.argmax())
            chosen.append(j)
            dist = np.minimum(dist, np.abs(shapes - shapes[j]).mean(axis=1))
        for j in chosen:
            out.append((near[j], f"match_{b:02d}"))
            used.add(near[j])
        print(f"{kind} bin {b}: 1e{centre:.2f}, {len(near)} candidates, {len(chosen)} picked", flush=True)
    return out


def neighbourhoods(kind: str, pool: list[dict[str, Any]], taken: set[int], count: int,
                   rng: np.random.Generator) -> tuple[dict[int, tuple[str, str]], set[int]]:
    """Base designs with pool designs differing in exactly one parameter, until ``count`` new ones."""
    cfgs = [effective(kind, p["config"]) for p in pool]
    keys = sorted({k for c in cfgs for k in c})
    buckets: dict[tuple[str, str], list[int]] = defaultdict(list)

    def rest(i: int, k: str) -> tuple[str, str]:
        return k, json.dumps({a: b for a, b in cfgs[i].items() if a != k}, sort_keys=True)

    for i in range(len(pool)):
        for k in keys:
            buckets[rest(i, k)].append(i)
    member: dict[int, tuple[str, str]] = {}
    new: set[int] = set()
    group = 0
    for base in map(int, rng.permutation(len(pool))):
        if len(new) >= count:
            break
        if base in member:
            continue
        by_key = {k: [j for j in buckets[rest(base, k)] if j != base and j not in member]
                  for k in keys}
        queues = [[(j, k) for j in rng.permutation(v).tolist()] for k, v in by_key.items() if v]
        if len(queues) < 4 or sum(map(len, queues)) < 8:
            continue
        name = f"nbr_{group:03d}"
        chosen = [(base, "base")]
        while len(chosen) < 16 and any(queues):
            for q in queues:
                if q and len(chosen) < 16:
                    j, k = q.pop()
                    if j not in {c for c, _ in chosen}:
                        chosen.append((j, k))
        for j, k in chosen:
            if j not in taken and j not in new:
                if len(new) >= count:
                    continue
                new.add(j)
            member[j] = (name, k)
        group += 1
    print(f"{kind}: {group} neighbourhoods, {len(member)} members, {len(new)} new", flush=True)
    return member, new


def write(task: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
    """Export one design, check its torch file, return its CSV row."""
    kind, ident, pick = task
    doc = build(kind, pick)
    doc["dataset"] = {"id": ident, "errors": pick["errors"], "errors_note": v1.ERROR_NOTE}
    (HERE / kind / "json" / f"{ident}.json").write_text(json.dumps(doc, indent=1))
    text = generate(doc, f"{ident}.json")
    (HERE / kind / "torch" / f"{ident}.py").write_text(text)
    ns: dict[str, Any] = {"__name__": "generated"}
    exec(compile(text, ident, "exec"), ns)  # noqa: S102
    rng = np.random.default_rng(1)
    row: dict[str, Any] = {"id": ident, "source_experiment": pick["source"]}
    if kind == "gelu":
        row |= {"family": pick["family"], "folded": pick["folded"]}
        x = np.concatenate([rng.uniform(-8, 8, 20000), rng.normal(0, 3, 1000), [-1e4, 1e4, 0.0]])
        got = ns["gelu"](torch.from_numpy(x)).numpy()
        want = Unit(doc)(x)
        u = x[:20000]
        mean = np.abs(got[:20000] - u * 0.5 * (1 + erf(u / np.sqrt(2)))).mean()
        row["_ratio"] = float(mean / pick["errors"]["mean:uniform_random"])
    else:
        x = rng.normal(0, 2, (8, 128))
        got = ns["softmax"](torch.from_numpy(x)).numpy()
        want = SoftmaxUnit(doc)(x)
    row["_mismatch"] = int(np.sum(got != want))
    row |= {f"cfg:{k}": v for k, v in v1.flatten(pick["config"]).items()
            if k not in ("architecture", "architecture_parameters")}
    if kind == "gelu":
        for role, fmt in doc["design"]["spec"].items():
            if isinstance(fmt, dict) and "qformat" in fmt:
                row[f"fmt:{role}_int"] = fmt["qformat"]["integer_bits"]
                row[f"fmt:{role}_frac"] = fmt["qformat"]["frac_bits"]
    row |= {f"err:{k}": v for k, v in pick["errors"].items()}
    row |= {f"cost_proxy:{k}": v for k, v in doc["cost_items"].items()}
    row |= {f"sig:{k}": v for k, v in describe(kind, doc)[0].items()}
    return row


def make(kind: str, pool: list[dict[str, Any]], count: int, rng: np.random.Generator) -> None:
    n_random, n_match = round(0.4 * count), round(0.3 * count)
    randoms = [int(i) for i in rng.choice(len(pool), n_random, replace=False)]
    matched = match_groups(kind, pool, set(randoms), n_match, rng)
    part = {i: "random" for i in randoms} | {i: "matched" for i, _ in matched}
    bins = dict(matched)
    member, new = neighbourhoods(kind, pool, set(part), count - len(part), rng)
    part |= {i: "neighbourhood" for i in new}
    assert len(part) == count, (len(part), count)
    for sub in ("json", "torch"):
        (HERE / kind / sub).mkdir(parents=True, exist_ok=True)
    order = sorted(part)
    tasks = []
    for i in order:
        digest = hashlib.sha1(v1.arithmetic_key(pool[i]["config"]).encode()).hexdigest()[:10]
        tasks.append((kind, f"{kind}_{pool[i]['bits']}b_{digest}", pool[i]))
    rows = []
    for i, row in zip(order, pmap(write, tasks), strict=True):
        group, changed = member.get(i, ("", ""))
        head = {"id": row["id"], "part": part[i], "match_group": bins.get(i, ""),
                "neighbour_group": group, "neighbour_changed": changed}
        rows.append(head | row)
    bad = [r["id"] for r in rows if r.pop("_mismatch")]
    ratios = [r.pop("_ratio") for r in rows if "_ratio" in r]
    print(f"{kind}: {len(rows)} rows, {len({r['id'] for r in rows})} ids, mismatching files {bad}")
    if ratios:
        print(f"{kind}: measured/stored uniform error {min(ratios):.3f}..{max(ratios):.3f}")
    print(kind, Counter(r["part"] for r in rows))
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with (HERE / f"{kind}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if isinstance(v, float) and math.isnan(v) else v)
                             for k, v in r.items()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    for kind, pool in (("gelu", v1.gelu_pool()), ("softmax", v1.softmax_pool())):
        for p in pool:
            p["score"] = p["errors"][PRIMARY[kind]]
        print(f"{kind} pool {len(pool)}", flush=True)
        make(kind, pool, args.count, rng)


if __name__ == "__main__":
    main()
