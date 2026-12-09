"""GELU unit as a PyTorch function, generated from gelu_20b_183144ae74.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.17, round_nearest, saturate); the output is a multiple of
2**-17. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START32 = [-262144, -229376, -196608, -163840, -131072, -98304, -65536, -32768, 0, 32768, 65536, 98304, 131072, 163840, 196608, 229376]  # per-segment start, Q8.17
COEFF4 = [6195, 8723, 9552, 7504, 2274, -5082, -12299, -16774, -16774, -12299, -5082, 2274, 7504, 9552, 8723, 6195]  # coefficient 4 of each segment, Q1.18
COEFF3 = [-322, 5951, 14860, 24666, 32399, 34764, 29565, 16963, -189, -17266, -29681, -34673, -32171, -24412, -14674, -5872]  # coefficient 3 of each segment, Q1.18
COEFF2 = [-14125, -11995, -4246, 10441, 31654, 56664, 80692, 98167, 104599, 98253, 80831, 56806, 31755, 10481, -4261, -12043]  # coefficient 2 of each segment, Q1.18
COEFF1 = [-22344, -29079, -33415, -32154, -21839, 205, 34737, 79857, 131071, 182286, 227406, 261939, 283983, 294299, 295560, 291224]  # coefficient 1 of each segment, Q1.18
COEFF0 = [-11928, -18377, -26270, -34619, -41591, -44557, -40441, -26299, 0, 39237, 90631, 152051, 220553, 293061, 366946, 440375]  # coefficient 0 of each segment, Q1.18


def _unit(r_x):
    """Input codes (Q8.17) -> result codes (Q8.17)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 17, 17, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q2.17
    r_bound = -229376  # bound -1.75, Q8.17
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -196608  # bound -1.5, Q8.17
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -163840  # bound -1.25, Q8.17
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -131072  # bound -1.0, Q8.17
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -98304  # bound -0.75, Q8.17
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -65536  # bound -0.5, Q8.17
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -32768  # bound -0.25, Q8.17
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = 0  # bound 0.0, Q8.17
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 32768  # bound 0.25, Q8.17
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 65536  # bound 0.5, Q8.17
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 98304  # bound 0.75, Q8.17
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 131072  # bound 1.0, Q8.17
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 163840  # bound 1.25, Q8.17
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 196608  # bound 1.5, Q8.17
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 229376  # bound 1.75, Q8.17
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START32, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 17, r_const, 17)  # exact subtract
    r_x = _requant(r_x, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q2.17
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 35, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 35, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 35, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 35, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_acc = _requant(r_acc, 18, 17, -33554432, 33554431, 'round_nearest', 'saturate')  # round/overflow into output Q8.17
    r_bound = -262144  # bound -2.0, Q8.17
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.17
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 262144  # bound 2.0, Q8.17
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 17, 17, -33554432, 33554431, 'round_nearest', 'saturate')  # round/overflow into output Q8.17
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 17, -33554432, 33554431, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 131072
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.8413467407226562), (-1.0, -0.15865325927734375), (0.1234, 0.06775665283203125), (-0.1234, -0.055633544921875), (3.99, 3.9899978637695312), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, 0.0), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7592391967773438), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512374877929688), (2.7539587318079803, 2.7539596557617188), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7902450561523438), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7558670043945312), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358146667480469), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, 0.0), (-0.9277533456280986, -0.16399383544921875), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0474929809570312), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99999237060547, 255.99999237060547)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
