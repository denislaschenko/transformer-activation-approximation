"""GELU unit as a PyTorch function, generated from gelu_20b_e2dd22a263.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.16, round_nearest, saturate); the output is a multiple of
2**-16. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
"""

import torch

I64 = torch.int64
_TABLE_CACHE = {}


def _tab(values, device):
    """A stored table (list of integer codes) as an int64 tensor on `device` (cached)."""
    key = (id(values), str(device))
    if key not in _TABLE_CACHE:
        _TABLE_CACHE[key] = torch.tensor(values, dtype=I64, device=device)
    return _TABLE_CACHE[key]


def _i(v, like=None):
    """Python int or tensor -> int64 tensor."""
    if isinstance(v, torch.Tensor):
        return v
    return torch.as_tensor(v, dtype=I64, device=None if like is None else like.device)


def _overflow(code, lo, hi, mode):
    if mode == "saturate":
        return code.clamp(lo, hi)
    return torch.remainder(code - lo, hi - lo + 1) + lo  # "wrap": two's complement


def _round_shift(code, s, mode):
    """Drop the low s > 0 bits (s: int, or an int64 tensor of per-element shifts)."""
    if mode == "truncate":
        return code >> s
    half = (1 << (s - 1)) if isinstance(s, int) else (torch.ones_like(code) << (s - 1))
    if mode == "round_nearest":  # ties toward +inf
        return (code + half) >> s
    if mode == "round_half_to_zero":  # ties toward zero
        m = (code.abs() + half - 1) >> s
        return torch.where(code >= 0, m, -m)
    if mode == "round_half_even":
        q = code >> s
        r = code - (q << s)
        return q + ((r > half) | ((r == half) & ((q & 1) == 1))).to(I64)
    raise ValueError(mode)


def _requant(code, src_frac, dst_frac, lo, hi, rounding, overflow):
    """Re-express a code with src_frac fraction bits on a grid of dst_frac bits."""
    code = _i(code)
    s = src_frac - dst_frac
    c = code << -s if s <= 0 else _round_shift(code, s, rounding)
    return _overflow(c, lo, hi, overflow)


def _encode(x, frac, lo, hi, rounding, overflow):
    """Float tensor -> int64 codes, exactly as the library encodes (float64 arithmetic)."""
    s = x.to(torch.float64) * float(1 << frac)
    if bool(torch.isnan(s).any()):
        raise ValueError("NaN has no fixed-point representation")
    if rounding == "truncate":
        c = torch.floor(s)
    elif rounding == "round_nearest":
        f = torch.floor(s)
        c = f + (s - f >= 0.5).to(torch.float64)
    elif rounding == "round_half_to_zero":
        c = torch.sign(s) * torch.ceil(s.abs() - 0.5)
    elif rounding == "round_half_even":
        c = torch.round(s)
    else:
        raise ValueError(rounding)
    if overflow == "saturate":
        c = c.clamp(float(lo), float(hi))
    else:
        c = torch.remainder(c - lo, float(hi - lo + 1)) + lo
    return c.to(I64)


def _add(a, a_frac, b, b_frac):
    n = max(a_frac, b_frac)
    return (_i(a) << (n - a_frac)) + (_i(b) << (n - b_frac))


def _sub(a, a_frac, b, b_frac):
    n = max(a_frac, b_frac)
    return (_i(a) << (n - a_frac)) - (_i(b) << (n - b_frac))


def _sel(mask, on_true, on_false):
    return torch.where(mask, _i(on_true, mask), _i(on_false, mask))


def _like(v, x):
    """Broadcast a stage result (a scalar for a degree-0 stage) to the input's shape."""
    return torch.broadcast_to(_i(v, x), x.shape)

SEG_START64 = [-262144, -201022, -172796, -151863, -133681, -115747, -87727, -69833, -58419, -49010, -40685, -33040, -25853, -18976, -12308, -5767, 718, 7209, 13773, 20479, 27414, 34689, 42461, 50982, 60723, 72858, 98280, 119854, 137603, 156168, 178158, 209455]  # per-segment start, Q8.16
COEFF3 = [-531, -1755, -2130, -1300, 1049, 6472, 12976, 16058, 16976, 16653, 15405, 13436, 10910, 7967, 4736, 1341, -2101, -5471, -8649, -11511, -13926, -15750, -16813, -16895, -15630, -11116, -4491, -374, 1603, 2140, 1541, 142]  # coefficient 3 of each segment, Q2.17
COEFF2 = [143, -1636, -4007, -6124, -7308, -7153, 1810, 12711, 21165, 28507, 34871, 40272, 44700, 48138, 50573, 51992, 52390, 51764, 50118, 47457, 43796, 39146, 33524, 26931, 19319, 9934, -2707, -6859, -7073, -5633, -3359, -550]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-119, -1321, -3716, -6918, -10594, -14256, -16710, -12795, -6903, 224, 8271, 17031, 26346, 36083, 46122, 56355, 66679, 76992, 87191, 97173, 106827, 116032, 124651, 132516, 139407, 145024, 147820, 144627, 140849, 137233, 134160, 131758]  # coefficient 1 of each segment, Q2.17
COEFF0 = [-15, -434, -1447, -3112, -5530, -8956, -15852, -20015, -21773, -22278, -21755, -20292, -17922, -14653, -10475, -5362, 724, 7841, 16065, 25503, 36304, 48683, 62967, 79705, 99941, 126316, 183419, 231627, 270285, 309653, 355147, 418631]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -201022  # bound -3.0673472655424994, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -172796  # bound -2.6366522397263528, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -151863  # bound -2.317252299531664, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -133681  # bound -2.039809363403499, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -115747  # bound -1.7661557468869775, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -87727  # bound -1.338603590252739, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -69833  # bound -1.0655691297091174, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -58419  # bound -0.8914064816156941, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -49010  # bound -0.7478373070019756, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -40685  # bound -0.6208008725480225, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -33040  # bound -0.504157283183712, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -25853  # bound -0.39447934523779077, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -18976  # bound -0.2895572545059205, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -12308  # bound -0.18780811602143874, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -5767  # bound -0.08799121198129418, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 718  # bound 0.010951712175287079, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 7209  # bound 0.11000236707856123, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 13773  # bound 0.2101516962715004, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 20479  # bound 0.31248804381033823, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 27414  # bound 0.41831130187442395, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 34689  # bound 0.5293122512328836, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 42461  # bound 0.6479018950847086, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 50982  # bound 0.777924522483518, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 60723  # bound 0.9265595794972918, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 72858  # bound 1.1117247905216445, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 98280  # bound 1.4996379442524381, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 119854  # bound 1.8288279878766882, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 137603  # bound 2.099654656918082, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 156168  # bound 2.3829272205344, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 178158  # bound 2.718469529940513, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 209455  # bound 3.1960301633708146, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_acc = _requant(r_acc, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -262144  # bound -4.0, Q8.16
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 327680  # bound 5.0, Q8.16
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 16, -16777216, 16777215, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 65536
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.8413543701171875), (-1.0, -0.1586456298828125), (0.1234, 0.0677642822265625), (-0.1234, -0.055633544921875), (3.99, 3.98992919921875), (-3.99, -0.0001220703125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.758941650390625), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512298583984375), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.78997802734375), (-5.967137997958223, 0.0), (4.288851319050831, 4.2888641357421875), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7477874755859375), (-3.892132552769292, -0.0001983642578125), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.1639862060546875), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.6979827880859375), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
