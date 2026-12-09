"""GELU unit as a PyTorch function, generated from gelu_16b_5f37ece794.json.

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

SEG_START32 = [-24576, -19501, -15734, -10625, -7622, -5686, -4068, -2607, -1227, 119, 1467, 2858, 4340, 5998, 8026, 12171]  # per-segment start, Q8.13
COEFF3 = [-251, -138, 687, 1794, 2120, 1977, 1563, 977, 293, -418, -1090, -1652, -2025, -2107, -1551, -409]  # coefficient 3 of each segment, Q1.14
COEFF2 = [-230, -744, -1116, 364, 2399, 3916, 5092, 5932, 6427, 6571, 6363, 5805, 4902, 3656, 1946, -396]  # coefficient 2 of each segment, Q1.14
COEFF1 = [-199, -770, -1505, -2055, -1059, 429, 2204, 4168, 6248, 8380, 10508, 12571, 14508, 16243, 17683, 18497]  # coefficient 1 of each segment, Q1.14
COEFF0 = [-66, -337, -862, -2068, -2684, -2773, -2520, -1956, -1081, 120, 1676, 3637, 6093, 9212, 13425, 22670]  # coefficient 0 of each segment, Q1.14


def _unit(r_x):
    """Input codes (Q8.13) -> result codes (Q8.13)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 13, 13, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q2.13
    r_bound = -19501  # bound -2.380479934410584, Q8.13
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -15734  # bound -1.9207082571596514, Q8.13
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -10625  # bound -1.297017426556984, Q8.13
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -7622  # bound -0.9303701449598811, Q8.13
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -5686  # bound -0.6940517299969325, Q8.13
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -4068  # bound -0.49658956009833644, Q8.13
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -2607  # bound -0.31819684539647836, Q8.13
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -1227  # bound -0.14974807945895383, Q8.13
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 119  # bound 0.01448944612090556, Q8.13
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 1467  # bound 0.1791227911907957, Q8.13
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 2858  # bound 0.3488579804094179, Q8.13
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 4340  # bound 0.5298051401468881, Q8.13
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 5998  # bound 0.7321589647998243, Q8.13
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 8026  # bound 0.9797296450467147, Q8.13
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 12171  # bound 1.4856981146405521, Q8.13
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START32, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 13, r_const, 13)  # exact subtract
    r_x = _requant(r_x, 13, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q2.13
    r_acc = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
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
    r_bound = -24576  # bound -3.0, Q8.13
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.84130859375), (-1.0, -0.1585693359375), (0.1234, 0.0677490234375), (-0.1234, -0.0556640625), (3.99, 3.989990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611572265625), (-2.7625594348335563, -0.0079345703125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.75927734375), (4.95306692733266, 4.953125), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.75390625), (0.523499897585074, 0.3663330078125), (5.220869085453218, 5.2208251953125), (3.790242649458385, 3.790283203125), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.755859375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.3436279296875), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1639404296875), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0474853515625), (1.766274138891001, 1.697998046875), (-256.0, 0.0), (255.9998779296875, 255.9998779296875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
