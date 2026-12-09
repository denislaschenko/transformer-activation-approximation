# Approximate GELU / softmax designs for finetuning experiments (1,000 each)

| Path | Content |
|---|---|
| `gelu.csv`, `softmax.csv` | one row per design |
| `gelu/torch/<id>.py`, `softmax/torch/<id>.py` | self-contained PyTorch function (needs only `torch`) |
| `gelu/json/<id>.json`, `softmax/json/<id>.json` | full design: coefficients, integer codes, every format |

## Parts (`part` column)

| Part | GELU / softmax | How picked | Use it for |
|---|---|---|---|
| `random` | 400 / 400 | uniform from the pool (21,325 GELU, 11,238 softmax) | unbiased test set |
| `matched` | 300 / 292 | 15 narrow error bins (`match_group`); inside a bin, the most different error shapes among up to 50 candidates | what matters besides error size |
| `neighbourhood` | 300 / 308 | pool designs that differ from a base design in one parameter | effect of single choices |

- `neighbour_group` / `neighbour_changed`: group and the parameter that differs from the group's `base` row.
  Some members belong to the `random` or `matched` part, so select groups by `neighbour_group`, not by
  `part`. GELU: 20 groups (306 rows), softmax: 32 groups (332 rows). Siblings in a group can differ from
  each other in two parameters. There are no deliberate two-parameter grids.
- Matched bins are about a factor 1.25 wide in the matching metric (GELU `err:mean:bert-base-uncased`,
  softmax `err:tv_mean`, BERT rows). On DistilBERT the spread inside a bin is wider: median factor 1.6
  (GELU), 2.0 (softmax), worst 2.8. For "same DistilBERT error" comparisons, re-bin on the DistilBERT column.
- The pools come from searches and grids; "random" means random within them. 8-bit designs are rarer
  (about 12 %).

## Columns

- `cfg:*` design choices, `fmt:*` GELU number formats. Empty = the choice does not exist for that design.
- `err:*distilbert-sst2*`: **DistilBERT SST-2** errors, from inputs recorded on
  `distilbert-base-uncased-finetuned-sst-2-english` (not a model your finetuning starts or ends with
  necessarily). GELU: 6 x 65,536 recorded inputs. Softmax: 300 attention rows of 12, 20, 28, 36, 44 and
  52 tokens (not every sentence length), padded to 128 with `-LOGIT_RANGE`; errors on real positions only.
- Other `err:*`: stored search results on other models' recorded inputs. `kl_*` can be `inf`.
- `err:*tv_mean`: outputs clipped at 0 and renormalised first; `tv_mean_unnormalised` and
  `row_sum_error_mean` show what that hides. A network sees the raw outputs.
- `sig:*`: shape of the function. GELU: on a grid on [-8, 8] (bias, errors near zero / in the tails,
  jumps, slope, `err_at_*`). Softmax: on **synthetic** Gaussian rows (`rank_err_*` = mean signed error by
  rank of the exact probability). Descriptions of behaviour, not accuracy on real data.
- `cost_proxy:*`: unvalidated analytic proxy; ranks designs, is not an area.

Bad designs are included on purpose (errors far above anything usable, some outputs far outside [0, 1]).

## Use

```python
import importlib.util, torch

def load(path):
    spec = importlib.util.spec_from_file_location("unit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

g = load("gelu/torch/<id>.py")          # g.gelu(tensor), g.GELU()
s = load("softmax/torch/<id>.py")       # s.softmax(tensor), s.LENGTH, s.LOGIT_RANGE
```

Softmax: rows must have `LENGTH` = 128 entries; pad and mask with `-LOGIT_RANGE` (= -32), not `-inf`.
Scores beyond +-32 saturate (recorded DistilBERT scores reach about 36).

**Finetuning needs a gradient.** The units are inference only. One option is a straight-through wrapper
(untried here; it affects the measured gain, so report it):

```python
def ste(approx, exact):
    def f(x):
        y = exact(x)
        with torch.no_grad():
            delta = approx(x) - y
        return y + delta
    return f
```

## Evaluating a predictor

Keep whole neighbourhoods (and ideally whole families) on one side of the train/test split. Repeat some
finetunes with several seeds to know the noise floor.

## Checked, and not checked

- All 2,000 torch files match the `hyper_approx` emulation bit for bit on random inputs (CPU).
- GELU: every file reproduces its stored uniform-input mean error within 5 % on fresh samples.
- Softmax: all 1,000 stored `mean_abs_error` and `tv_mean` values reproduced on the same BERT rows.
- Not tested: GPU, speed, any network run.

## Regenerate

From the repo root, with `hyper_approx` and `torch`:

    OMP_NUM_THREADS=1 python student_dataset_v2/make_diverse.py        # about 1 h, up to 9 GB RAM
    OMP_NUM_THREADS=1 python student_dataset_v2/add_distilbert.py --data <dir with the recorded .npz files>

`make_diverse.py` imports `../student_dataset/make_dataset.py` (pools).
