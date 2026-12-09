"""GELU unit as a PyTorch function, generated from gelu_20b_ef308d485a.json.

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

SEG_START32 = [-131072, -94371, -62619, -46168, -32622, -20444, -8958, 2254, 13534, 25240, 37862, 52297, 71068, 112268, 143429, 179457]  # per-segment start, Q8.16
COEFF2 = [-5477, 7400, 24297, 35738, 44190, 49663, 52106, 51489, 47819, 41139, 31495, 18736, 780, -6929, -5107, -956]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-11611, -18440, -10010, 2401, 17296, 33805, 51287, 69188, 86989, 104168, 120161, 134343, 146777, 146210, 139294, 133063]  # coefficient 1 of each segment, Q2.17
COEFF0 = [-5950, -14101, -21240, -22209, -20179, -15435, -7984, 2316, 15747, 32805, 54386, 82363, 122283, 214799, 282763, 357871]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -94371  # bound -1.4399796658067605, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -62619  # bound -0.9554967941742121, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -46168  # bound -0.7044704259749354, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -32622  # bound -0.49776461775269526, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -20444  # bound -0.31194463914923853, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -8958  # bound -0.13668895546652457, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = 2254  # bound 0.03440092603729707, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = 13534  # bound 0.20651548128601638, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 25240  # bound 0.38512674755275245, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 37862  # bound 0.5777355113313848, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 52297  # bound 0.7979951135908904, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 71068  # bound 1.0844152912234115, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 112268  # bound 1.7130777010431375, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 143429  # bound 2.188559743819288, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 179457  # bound 2.73829340129944, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START32, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q2.17
    r_acc = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 34, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 34, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _requant(r_acc, 17, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -131072  # bound -2.0, Q8.16
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 262144  # bound 4.0, Q8.16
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.8412628173828125), (-1.0, -0.1585540771484375), (0.1234, 0.0677642822265625), (-0.1234, -0.055633544921875), (3.99, 3.9896392822265625), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5609283447265625), (-2.7625594348335563, 0.0), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7592010498046875), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.15179443359375), (2.7539587318079803, 2.7462310791015625), (0.523499897585074, 0.3662567138671875), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.790191650390625), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7481689453125), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.3435821533203125), (-2.4034573135513826, 0.0), (-0.9277533456280986, -0.1640167236328125), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0059051513671875), (1.766274138891001, 1.697998046875), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
