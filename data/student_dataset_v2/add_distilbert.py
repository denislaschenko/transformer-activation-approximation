"""Add DistilBERT SST-2 error columns to both CSVs, and re-measure the stored softmax errors.

    OMP_NUM_THREADS=1 python student_dataset_v2/add_distilbert.py --data <dir>

``<dir>`` holds, from the archive tarballs (see docs/archive/README.md): ``distilbert-sst2.npz``
(GELU inputs), ``distilbert-sst2_L{12,20,28,36,44,52}.npz`` (attention scores) and
``bert-base-uncased_L128.npz``.

Softmax: DistilBERT rows (300, drawn from the six length files in proportion to their row counts)
are padded to 128 with ``-LOGIT_RANGE``; errors are taken on the real positions against the exact
softmax of the unpadded row. The six files are six exact lengths, not every SST-2 sentence length.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import erf, softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments/023_model_zoo/student"))
from hyper_unit import SoftmaxUnit, Unit  # noqa: E402

from hyper_approx.eval.empirical import EmpiricalDistribution  # noqa: E402
from hyper_approx.eval.metrics_nd import total_variation  # noqa: E402

LENGTHS = (12, 20, 28, 36, 44, 52)
DATA: dict[str, np.ndarray] = {}


def load(data: Path) -> None:
    DATA["gelu"] = np.load(data / "distilbert-sst2.npz")["values"].astype(np.float64).ravel()
    files = [np.load(data / f"distilbert-sst2_L{n}.npz")["logits"] for n in LENGTHS]
    total = sum(len(f) for f in files)
    rng = np.random.default_rng(1)
    for n, f in zip(LENGTHS, files, strict=True):
        take = rng.choice(len(f), round(300 * len(f) / total), replace=False)
        DATA[f"L{n}"] = f[np.sort(take)].astype(np.float64)
    # The same rows the searches scored (experiment 023: 300 rows, row seed 1).
    DATA["bert"] = EmpiricalDistribution(data / "bert-base-uncased_L128.npz", 300, 1).sample()


def gelu(ident: str) -> dict[str, float]:
    unit = Unit.from_file(HERE / "gelu/json" / f"{ident}.json")
    x = DATA["gelu"]
    e = np.abs(unit(x) - x * 0.5 * (1 + erf(x / np.sqrt(2))))
    return {"err:mean:distilbert-sst2": float(e.mean()), "err:max:distilbert-sst2": float(e.max())}


def softmax_errors(ident: str) -> dict[str, float]:
    doc = json.loads((HERE / "softmax/json" / f"{ident}.json").read_text())
    unit = SoftmaxUnit(doc)
    pad = -float(doc["config"]["logit_range"])
    tv, abs_sum, count, worst, kept, rows = 0.0, 0.0, 0, 0.0, 0, 0
    norm_tv, sum_err = 0.0, 0.0
    for n in LENGTHS:
        x = DATA[f"L{n}"]
        padded = np.full((len(x), unit.length), pad)
        padded[:, :n] = x
        p, q = unit(padded)[:, :n], softmax(x, axis=-1)
        e = np.abs(p - q)
        norm_tv += float(total_variation(q, np.clip(p, 0, None)).sum())  # as err:tv_mean
        sum_err += float(np.abs(p.sum(axis=-1) - 1).sum())
        tv += 0.5 * e.sum()
        abs_sum += e.sum()
        count += e.size
        worst = max(worst, float(e.max()))
        kept += int(np.sum(p[np.arange(len(x)), q.argmax(axis=-1)] == p.max(axis=-1)))
        rows += len(x)
    bert = DATA["bert"]
    pb, qb = unit(bert), softmax(bert, axis=-1)
    again = float(np.abs(pb - qb).mean())
    again_tv = float(total_variation(qb, np.clip(pb, 0, None)).mean())
    return {
        "err:distilbert-sst2:tv_mean": norm_tv / rows,
        "err:distilbert-sst2:tv_mean_unnormalised": tv / rows,
        "err:distilbert-sst2:row_sum_error_mean": sum_err / rows,
        "err:distilbert-sst2:mean_abs": abs_sum / count,
        "err:distilbert-sst2:max_abs": worst,
        "err:distilbert-sst2:top1_kept_fraction": kept / rows,
        "_again": again,
        "_again_tv": again_tv,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    args = ap.parse_args()
    for kind, func in (("gelu", gelu), ("softmax", softmax_errors)):
        path = HERE / f"{kind}.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        with ProcessPoolExecutor(8, initializer=load, initargs=(args.data,)) as ex:
            added = list(ex.map(func, [r["id"] for r in rows]))
        if kind == "softmax":
            ratio = np.array([a.pop("_again") / float(r["err:mean_abs_error"])
                              for r, a in zip(rows, added, strict=True)])
            print(f"softmax re-measured / stored mean_abs_error: {ratio.min():.4f}..{ratio.max():.4f}, "
                  f"{np.sum(np.abs(ratio - 1) > 0.01)} off by more than 1 %")
        if kind == "softmax":
            gap = np.array([abs(a.pop("_again_tv") - float(r["err:tv_mean"]))
                            for r, a in zip(rows, added, strict=True)])
            print(f"softmax re-measured vs stored tv_mean: largest absolute gap {gap.max():.2e}")
        for r, a in zip(rows, added, strict=True):
            r.update(a)
        for key in added[0]:
            values = np.array([a[key] for a in added])
            print(f"{kind} {key}: min {values.min():.3g} median {np.median(values):.3g} max {values.max():.3g}")
        old = "err:mean:bert-base-uncased" if kind == "gelu" else "err:mean_abs_error"
        new = "err:mean:distilbert-sst2" if kind == "gelu" else "err:distilbert-sst2:mean_abs"
        ranks = [np.argsort(np.argsort([float(r[k]) for r in rows])) for k in (old, new)]
        print(f"{kind} rank correlation {old} vs {new}: {np.corrcoef(*ranks)[0, 1]:.3f}")
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
