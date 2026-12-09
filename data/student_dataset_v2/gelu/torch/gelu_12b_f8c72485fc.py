"""GELU unit as a PyTorch function, generated from gelu_12b_f8c72485fc.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.9, round_nearest, saturate); the output is a multiple of
2**-9. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START39 = [0, 96, 192, 288, 384, 480, 576, 672, 768, 864, 960, 1056, 1152, 1248, 1344, 1440]  # per-segment start, Q8.9
COEFF5 = [3, 8, 11, 12, 11, 8, 4, 0, -3, -4, -5, -4, -3, -2, -1, 0]  # coefficient 5 of each segment, Q2.9
COEFF4 = [-35, -32, -24, -14, -2, 8, 15, 19, 19, 16, 12, 8, 4, 1, -1, -2]  # coefficient 4 of each segment, Q2.9
COEFF3 = [0, -25, -46, -60, -66, -64, -56, -43, -29, -16, -5, 2, 6, 8, 8, 7]  # coefficient 3 of each segment, Q2.9
COEFF2 = [204, 197, 177, 147, 111, 74, 40, 12, -8, -21, -27, -27, -25, -21, -16, -12]  # coefficient 2 of each segment, Q2.9
COEFF1 = [256, 332, 402, 463, 512, 546, 567, 577, 577, 572, 562, 552, 542, 534, 527, 522]  # coefficient 1 of each segment, Q2.9
COEFF0 = [0, 55, 124, 205, 297, 396, 501, 608, 717, 824, 931, 1035, 1138, 1239, 1338, 1436]  # coefficient 0 of each segment, Q2.9


def _unit(r_x):
    """Input codes (Q8.9) -> result codes (Q8.9)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_bound = 0  # bound 0.0, Q8.9
    m_flip = r_x0 < r_bound  # fold: is the input on the mirrored side?
    r_const = 0  # constant 0.0, Q9.9
    r_x = _sub(r_const, 9, r_x0, 9)  # exact subtract
    r_x = _requant(r_x, 9, 9, -131072, 131071, 'round_nearest', 'saturate')  # round/overflow into input Q8.9
    r_x0 = _sel(m_flip, r_x, r_x0)  # select
    r_x = r_x0  # register shift
    r_x = _requant(r_x, 9, 9, -2048, 2047, 'round_nearest', 'wrap')  # round/overflow into live_input Q2.9
    r_bound = 96  # bound 0.1875, Q8.9
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = 192  # bound 0.375, Q8.9
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = 288  # bound 0.5625, Q8.9
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = 384  # bound 0.75, Q8.9
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = 480  # bound 0.9375, Q8.9
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = 576  # bound 1.125, Q8.9
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = 672  # bound 1.3125, Q8.9
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = 768  # bound 1.5, Q8.9
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 864  # bound 1.6875, Q8.9
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 960  # bound 1.875, Q8.9
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 1056  # bound 2.0625, Q8.9
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 1152  # bound 2.25, Q8.9
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 1248  # bound 2.4375, Q8.9
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 1344  # bound 2.625, Q8.9
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 1440  # bound 2.8125, Q8.9
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START39, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 9, r_const, 9)  # exact subtract
    r_x = _requant(r_x, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q2.9
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 9, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 9, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 9, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 9, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 9, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_acc = _requant(r_acc, 9, 9, -131072, 131071, 'round_nearest', 'saturate')  # round/overflow into output Q8.9
    r_bound = 1536  # bound 3.0, Q8.9
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 9, 9, -131072, 131071, 'round_nearest', 'saturate')  # round/overflow into output Q8.9
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_mir = r_x0  # register shift
    r_mir = _sub(r_acc, 9, r_mir, 9)  # exact subtract
    r_mir = _requant(r_mir, 9, 9, -131072, 131071, 'round_nearest', 'saturate')  # round/overflow into output Q8.9
    r_acc = _sel(m_flip, r_mir, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 9, -131072, 131071, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 512
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.83984375), (-1.0, -0.16015625), (0.1234, 0.068359375), (-0.1234, -0.0546875), (3.99, 3.990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.560546875), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759765625), (4.95306692733266, 4.953125), (1.2796293092061584, 1.150390625), (2.7539587318079803, 2.74609375), (0.523499897585074, 0.365234375), (5.220869085453218, 5.220703125), (3.790242649458385, 3.791015625), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.748046875), (-3.892132552769292, 0.0), (4.3581470681986385, 4.357421875), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005859375), (1.766274138891001, 1.697265625), (-256.0, 0.0), (255.998046875, 255.998046875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
