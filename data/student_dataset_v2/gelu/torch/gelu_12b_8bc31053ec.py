"""GELU unit as a PyTorch function, generated from gelu_12b_8bc31053ec.json.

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

SEG_START32 = [-2048, -1402, -1121, -877, -555, -409, -296, -197, -106, -18, 70, 160, 255, 361, 489, 737]  # per-segment start, Q8.9
COEFF4 = [-3, 2, 21, 37, 15, -12, -37, -55, -66, -68, -61, -45, -23, 4, 33, 31]  # coefficient 4 of each segment, Q1.10
COEFF3 = [2, -18, -15, 27, 119, 135, 124, 95, 55, 9, -37, -80, -115, -134, -133, -63]  # coefficient 3 of each segment, Q1.10
COEFF2 = [-2, -26, -51, -44, 93, 202, 288, 351, 391, 408, 401, 370, 316, 240, 142, -6]  # coefficient 2 of each segment, Q1.10
COEFF1 = [0, -23, -67, -117, -104, -20, 89, 212, 346, 484, 623, 759, 887, 1002, 1097, 1156]  # coefficient 1 of each segment, Q1.10
COEFF0 = [0, -9, -32, -76, -154, -174, -167, -138, -88, -17, 78, 199, 352, 548, 812, 1364]  # coefficient 0 of each segment, Q1.10


def _unit(r_x):
    """Input codes (Q8.9) -> result codes (Q8.9)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 9, 9, -2048, 2047, 'round_nearest', 'wrap')  # round/overflow into live_input Q2.9
    r_bound = -1402  # bound -2.73829340129355, Q8.9
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -1121  # bound -2.188559743815573, Q8.9
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -877  # bound -1.7130777010395746, Q8.9
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -555  # bound -1.0844152912182456, Q8.9
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -409  # bound -0.7979951135874969, Q8.9
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -296  # bound -0.5777355113286201, Q8.9
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -197  # bound -0.3851267475503217, Q8.9
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -106  # bound -0.20651548128378988, Q8.9
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -18  # bound -0.03440092603519267, Q8.9
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 70  # bound 0.13668895546857737, Q8.9
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 160  # bound 0.3119446391512981, Q8.9
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 255  # bound 0.4977646177548281, Q8.9
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 361  # bound 0.7044704259772976, Q8.9
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 489  # bound 0.9554967941771206, Q8.9
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 737  # bound 1.439979665808049, Q8.9
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START32, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 9, r_const, 9)  # exact subtract
    r_x = _requant(r_x, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.8
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 10, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.10
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 10, r_coeff, 10)  # exact add
    r_acc = _requant(r_acc, 10, 10, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.10
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 10, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.10
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 10, r_coeff, 10)  # exact add
    r_acc = _requant(r_acc, 10, 10, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.10
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 10, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.10
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 10, r_coeff, 10)  # exact add
    r_acc = _requant(r_acc, 10, 10, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.10
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 10, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.10
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 10, r_coeff, 10)  # exact add
    r_acc = _requant(r_acc, 10, 10, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.10
    r_acc = _requant(r_acc, 10, 9, -131072, 131071, 'round_nearest', 'saturate')  # round/overflow into output Q8.9
    r_bound = -2048  # bound -4.0, Q8.9
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.9
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 1024  # bound 2.0, Q8.9
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 9, 9, -131072, 131071, 'round_nearest', 'saturate')  # round/overflow into output Q8.9
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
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


_SELFTEST = [(0.0, 0.001953125), (1.0, 0.84375), (-1.0, -0.158203125), (0.1234, 0.0703125), (-0.1234, -0.052734375), (3.99, 3.990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.560546875), (-2.7625594348335563, -0.005859375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759765625), (4.95306692733266, 4.953125), (1.2796293092061584, 1.150390625), (2.7539587318079803, 2.75390625), (0.523499897585074, 0.369140625), (5.220869085453218, 5.220703125), (3.790242649458385, 3.791015625), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.755859375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.357421875), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.162109375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.046875), (1.766274138891001, 1.701171875), (-256.0, 0.0), (255.998046875, 255.998046875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
