"""GELU unit as a PyTorch function, generated from gelu_12b_0f2979705c.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.8, round_nearest, saturate); the output is a multiple of
2**-8. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START128 = [-2048, -2004, -1960, -1916, -1872, -1828, -1784, -1740, -1696, -1652, -1608, -1564, -1520, -1476, -1432, -1388, -1344, -1300, -1256, -1212, -1168, -1124, -1080, -1036, -992, -948, -904, -860, -816, -772, -728, -684, -640, -596, -552, -508, -464, -420, -376, -332, -288, -244, -200, -156, -112, -68, -24, 20, 64, 108, 152, 196, 240, 284, 328, 372, 416, 460, 504, 548, 592, 636, 680, 724]  # per-segment start, Q8.8
COEFF2 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -2, -3, -4, -6, -9, -13, -17, -21, -25, -27, -27, -22, -13, 4, 26, 55, 88, 122, 154, 180, 198, 204, 199, 182, 156, 125, 91, 58, 29, 5, -11, -22, -27, -27, -25, -22, -17, -13, -10]  # coefficient 2 of each segment, Q2.9
COEFF1 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -2, -4, -6, -9, -13, -19, -26, -35, -45, -54, -62, -66, -65, -56, -37, -7, 35, 88, 150, 218, 288, 357, 419, 473, 516, 547, 567, 577, 578, 574, 567, 557, 548, 539, 532, 526, 521]  # coefficient 1 of each segment, Q2.9
COEFF0 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -2, -3, -5, -8, -12, -17, -24, -32, -42, -53, -65, -75, -83, -87, -85, -74, -54, -22, 21, 77, 143, 220, 305, 396, 492, 590, 690, 789, 887, 983, 1078, 1172, 1264, 1355, 1445]  # coefficient 0 of each segment, Q2.9


def _unit(r_x):
    """Input codes (Q8.8) -> result codes (Q8.8)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 8, 8, -2048, 2047, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.8
    r_bound = -2004  # bound -7.828125, Q8.8
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -1960  # bound -7.65625, Q8.8
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -1916  # bound -7.484375, Q8.8
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -1872  # bound -7.3125, Q8.8
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -1828  # bound -7.140625, Q8.8
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -1784  # bound -6.96875, Q8.8
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -1740  # bound -6.796875, Q8.8
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -1696  # bound -6.625, Q8.8
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -1652  # bound -6.453125, Q8.8
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -1608  # bound -6.28125, Q8.8
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -1564  # bound -6.109375, Q8.8
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -1520  # bound -5.9375, Q8.8
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -1476  # bound -5.765625, Q8.8
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -1432  # bound -5.59375, Q8.8
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -1388  # bound -5.421875, Q8.8
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -1344  # bound -5.25, Q8.8
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -1300  # bound -5.078125, Q8.8
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -1256  # bound -4.90625, Q8.8
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -1212  # bound -4.734375, Q8.8
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -1168  # bound -4.5625, Q8.8
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -1124  # bound -4.390625, Q8.8
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -1080  # bound -4.21875, Q8.8
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -1036  # bound -4.046875, Q8.8
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -992  # bound -3.875, Q8.8
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -948  # bound -3.703125, Q8.8
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -904  # bound -3.53125, Q8.8
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -860  # bound -3.359375, Q8.8
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -816  # bound -3.1875, Q8.8
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -772  # bound -3.015625, Q8.8
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -728  # bound -2.84375, Q8.8
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -684  # bound -2.671875, Q8.8
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = -640  # bound -2.5, Q8.8
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = -596  # bound -2.328125, Q8.8
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = -552  # bound -2.15625, Q8.8
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = -508  # bound -1.984375, Q8.8
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = -464  # bound -1.8125, Q8.8
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = -420  # bound -1.640625, Q8.8
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = -376  # bound -1.46875, Q8.8
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = -332  # bound -1.296875, Q8.8
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = -288  # bound -1.125, Q8.8
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = -244  # bound -0.953125, Q8.8
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = -200  # bound -0.78125, Q8.8
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = -156  # bound -0.609375, Q8.8
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = -112  # bound -0.4375, Q8.8
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = -68  # bound -0.265625, Q8.8
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = -24  # bound -0.09375, Q8.8
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 20  # bound 0.078125, Q8.8
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 64  # bound 0.25, Q8.8
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 108  # bound 0.421875, Q8.8
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 152  # bound 0.59375, Q8.8
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 196  # bound 0.765625, Q8.8
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 240  # bound 0.9375, Q8.8
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 284  # bound 1.109375, Q8.8
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 328  # bound 1.28125, Q8.8
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 372  # bound 1.453125, Q8.8
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 416  # bound 1.625, Q8.8
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 460  # bound 1.796875, Q8.8
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 504  # bound 1.96875, Q8.8
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 548  # bound 2.140625, Q8.8
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 592  # bound 2.3125, Q8.8
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 636  # bound 2.484375, Q8.8
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 680  # bound 2.65625, Q8.8
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 724  # bound 2.828125, Q8.8
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 8, r_const, 8)  # exact subtract
    r_x = _requant(r_x, 8, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q4.7
    r_acc = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 16, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 9, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 16, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 9, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_acc = _requant(r_acc, 9, 8, -65536, 65535, 'round_nearest', 'saturate')  # round/overflow into output Q8.8
    r_bound = -2048  # bound -8.0, Q8.8
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.8
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 768  # bound 3.0, Q8.8
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 8, 8, -65536, 65535, 'round_nearest', 'saturate')  # round/overflow into output Q8.8
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 8, -65536, 65535, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 256
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.83984375), (-1.0, -0.15625), (0.1234, 0.0703125), (-0.1234, -0.0546875), (3.99, 3.98828125), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56640625), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7578125), (4.95306692733266, 4.953125), (1.2796293092061584, 1.15234375), (2.7539587318079803, 2.75), (0.523499897585074, 0.3671875), (5.220869085453218, 5.22265625), (3.790242649458385, 3.7890625), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.75), (-3.892132552769292, 0.0), (4.3581470681986385, 4.359375), (0.4975346429891001, 0.34765625), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00390625), (1.766274138891001, 1.69921875), (-256.0, 0.0), (255.99609375, 255.99609375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
