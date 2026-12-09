"""GELU unit as a PyTorch function, generated from gelu_16b_193c6d4353.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.11, round_nearest, saturate); the output is a multiple of
2**-11. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START64 = [-4096, -3605, -2917, -2284, -1946, -1672, -1431, -1211, -1005, -810, -623, -440, -261, -84, 92, 269, 448, 631, 819, 1015, 1221, 1441, 1684, 1960, 2302, 2988, 3629, 4118, 4606, 5144, 5800, 6756]  # per-segment start, Q8.11
COEFF2 = [-426, -238, 290, 896, 1350, 1749, 2102, 2409, 2671, 2885, 3053, 3172, 3244, 3267, 3242, 3168, 3046, 2876, 2659, 2396, 2087, 1732, 1330, 873, 243, -264, -428, -428, -352, -237, -112, -1]  # coefficient 2 of each segment, Q2.13
COEFF1 = [-700, -919, -1089, -885, -586, -222, 191, 644, 1128, 1637, 2167, 2711, 3267, 3828, 4391, 4952, 5507, 6051, 6580, 7088, 7571, 8022, 8434, 8798, 9119, 9263, 9087, 8879, 8673, 8486, 8331, 8200]  # coefficient 1 of each segment, Q2.13
COEFF0 = [-373, -565, -901, -1209, -1331, -1385, -1387, -1342, -1254, -1122, -948, -730, -469, -163, 191, 595, 1052, 1568, 2147, 2800, 3537, 4377, 5351, 6514, 8007, 11089, 13962, 16106, 18199, 20453, 23147, 27012]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.11) -> result codes (Q8.11)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 11, 11, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.11
    r_bound = -3605  # bound -1.760225873368808, Q8.11
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -2917  # bound -1.424101764396587, Q8.11
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -2284  # bound -1.1151408162557976, Q8.11
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -1946  # bound -0.9503527773816968, Q8.11
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -1672  # bound -0.8162665252003546, Q8.11
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -1431  # bound -0.698536500991939, Q8.11
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -1211  # bound -0.5911572038501762, Q8.11
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -1005  # bound -0.4908634678732907, Q8.11
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -810  # bound -0.39560501120397507, Q8.11
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -623  # bound -0.3039610550577836, Q8.11
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -440  # bound -0.21486771737554167, Q8.11
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -261  # bound -0.12747246417228994, Q8.11
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -84  # bound -0.04104676291018878, Q8.11
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 92  # bound 0.04507243796337179, Q8.11
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 269  # bound 0.13152832999707628, Q8.11
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 448  # bound 0.2189859837490777, Q8.11
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 631  # bound 0.30817824773070507, Q8.11
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 819  # bound 0.39996526956283834, Q8.11
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 1015  # bound 0.4954237362166907, Q8.11
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 1221  # bound 0.5959964612431743, Q8.11
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 1441  # bound 0.7037734665634068, Q8.11
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 1684  # bound 0.8221018591314606, Q8.11
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 1960  # bound 0.9571909844612686, Q8.11
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 2302  # bound 1.1241474825980593, Q8.11
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 2988  # bound 1.4590900924494492, Q8.11
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 3629  # bound 1.7719858927634629, Q8.11
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 4118  # bound 2.010613639442041, Q8.11
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 4606  # bound 2.2490743699677536, Q8.11
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 5144  # bound 2.5118391636792006, Q8.11
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 5800  # bound 2.832112332024457, Q8.11
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 6756  # bound 3.298943474184044, Q8.11
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 11, r_const, 11)  # exact subtract
    r_x = _requant(r_x, 11, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_acc = _requant(r_acc, 11, 11, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into output Q8.11
    r_bound = -4096  # bound -2.0, Q8.11
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.11
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 16384  # bound 8.0, Q8.11
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 11, 11, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into output Q8.11
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 11, -524288, 524287, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 2048
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.841796875), (-1.0, -0.158203125), (0.1234, 0.06787109375), (-0.1234, -0.0556640625), (3.99, 3.9892578125), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, 0.0), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.75830078125), (4.95306692733266, 4.953125), (1.2796293092061584, 1.15185546875), (2.7539587318079803, 2.74609375), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.22119140625), (3.790242649458385, 3.7890625), (-5.967137997958223, 0.0), (4.288851319050831, 4.28857421875), (-5.596973096334428, 0.0), (2.7558653571593297, 2.748046875), (-3.892132552769292, 0.0), (4.3581470681986385, 4.357421875), (0.4975346429891001, 0.34326171875), (-2.4034573135513826, 0.0), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005859375), (1.766274138891001, 1.69775390625), (-256.0, 0.0), (255.99951171875, 255.99951171875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
