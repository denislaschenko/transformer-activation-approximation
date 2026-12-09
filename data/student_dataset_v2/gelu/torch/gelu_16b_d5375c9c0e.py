"""GELU unit as a PyTorch function, generated from gelu_16b_d5375c9c0e.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.13, round_nearest, saturate); the output is a multiple of
2**-13. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START64 = [-16384, -15360, -14336, -13312, -12288, -11264, -10240, -9216, -8192, -7168, -6144, -5120, -4096, -3072, -2048, -1024, 0, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192, 9216, 10240, 11264, 12288, 13312, 14336, 15360]  # per-segment start, Q8.13
COEFF5 = [148, 140, 115, 73, 13, -61, -143, -226, -299, -355, -385, -382, -345, -274, -177, -61, 61, 177, 274, 345, 382, 385, 355, 299, 226, 143, 61, -13, -73, -115, -140, -148]  # coefficient 5 of each segment, Q1.14
COEFF4 = [295, 388, 477, 550, 596, 604, 566, 477, 335, 147, -77, -319, -559, -776, -949, -1060, -1098, -1059, -948, -775, -558, -317, -75, 148, 336, 477, 566, 604, 595, 549, 476, 388]  # coefficient 4 of each segment, Q1.14
COEFF3 = [0, 171, 386, 642, 928, 1227, 1519, 1779, 1982, 2102, 2120, 2022, 1803, 1470, 1040, 539, 1, -538, -1039, -1469, -1802, -2022, -2120, -2103, -1983, -1780, -1520, -1228, -929, -643, -387, -171]  # coefficient 3 of each segment, Q1.14
COEFF2 = [-885, -854, -751, -559, -265, 139, 655, 1275, 1982, 2751, 3546, 4326, 5047, 5664, 6137, 6435, 6536, 6435, 6137, 5664, 5047, 4326, 3546, 2751, 1982, 1275, 655, 139, -265, -559, -751, -854]  # coefficient 2 of each segment, Q1.14
COEFF1 = [-1396, -1615, -1817, -1983, -2088, -2107, -2010, -1771, -1365, -774, 13, 998, 2171, 3512, 4991, 6566, 8192, 9818, 11393, 12872, 14213, 15386, 16371, 17158, 17749, 18155, 18394, 18491, 18472, 18367, 18201, 17999]  # coefficient 1 of each segment, Q1.14
COEFF0 = [-745, -934, -1149, -1387, -1642, -1905, -2164, -2402, -2599, -2735, -2785, -2724, -2528, -2174, -1644, -922, 0, 1126, 2452, 3970, 5664, 7516, 9503, 11601, 13785, 16030, 18316, 20623, 22934, 25237, 27523, 29786]  # coefficient 0 of each segment, Q1.14


def _unit(r_x):
    """Input codes (Q8.13) -> result codes (Q8.13)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 13, 13, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q2.13
    r_bound = -15360  # bound -1.875, Q8.13
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -14336  # bound -1.75, Q8.13
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -13312  # bound -1.625, Q8.13
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -12288  # bound -1.5, Q8.13
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -11264  # bound -1.375, Q8.13
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -10240  # bound -1.25, Q8.13
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -9216  # bound -1.125, Q8.13
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -8192  # bound -1.0, Q8.13
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -7168  # bound -0.875, Q8.13
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -6144  # bound -0.75, Q8.13
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -5120  # bound -0.625, Q8.13
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -4096  # bound -0.5, Q8.13
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -3072  # bound -0.375, Q8.13
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -2048  # bound -0.25, Q8.13
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -1024  # bound -0.125, Q8.13
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 0  # bound 0.0, Q8.13
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 1024  # bound 0.125, Q8.13
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 2048  # bound 0.25, Q8.13
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 3072  # bound 0.375, Q8.13
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 4096  # bound 0.5, Q8.13
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 5120  # bound 0.625, Q8.13
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 6144  # bound 0.75, Q8.13
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 7168  # bound 0.875, Q8.13
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 8192  # bound 1.0, Q8.13
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 9216  # bound 1.125, Q8.13
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 10240  # bound 1.25, Q8.13
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 11264  # bound 1.375, Q8.13
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 12288  # bound 1.5, Q8.13
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 13312  # bound 1.625, Q8.13
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 14336  # bound 1.75, Q8.13
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 15360  # bound 1.875, Q8.13
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 13, r_const, 13)  # exact subtract
    r_x = _requant(r_x, 13, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q2.13
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 27, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 14, r_coeff, 14)  # exact add
    r_acc = _requant(r_acc, 14, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 27, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 14, r_coeff, 14)  # exact add
    r_acc = _requant(r_acc, 14, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 27, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 14, r_coeff, 14)  # exact add
    r_acc = _requant(r_acc, 14, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 27, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 14, r_coeff, 14)  # exact add
    r_acc = _requant(r_acc, 14, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 27, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 14, r_coeff, 14)  # exact add
    r_acc = _requant(r_acc, 14, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_acc = _requant(r_acc, 14, 13, -2097152, 2097151, 'round_nearest', 'saturate')  # round/overflow into output Q8.13
    r_bound = -16384  # bound -2.0, Q8.13
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.13
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 16384  # bound 2.0, Q8.13
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 13, 13, -2097152, 2097151, 'round_nearest', 'saturate')  # round/overflow into output Q8.13
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 13, -2097152, 2097151, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 8192
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.8414306640625), (-1.0, -0.1585693359375), (0.1234, 0.0677490234375), (-0.1234, -0.0556640625), (3.99, 3.989990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611572265625), (-2.7625594348335563, 0.0), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.75927734375), (4.95306692733266, 4.953125), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.75390625), (0.523499897585074, 0.3663330078125), (5.220869085453218, 5.2208251953125), (3.790242649458385, 3.790283203125), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.755859375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.3436279296875), (-2.4034573135513826, 0.0), (-0.9277533456280986, -0.1639404296875), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0474853515625), (1.766274138891001, 1.6978759765625), (-256.0, 0.0), (255.9998779296875, 255.9998779296875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
