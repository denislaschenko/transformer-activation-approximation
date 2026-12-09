"""GELU unit as a PyTorch function, generated from gelu_12b_c31021f8b7.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.7, round_nearest, saturate); the output is a multiple of
2**-7. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START128 = [-640, -614, -588, -562, -536, -510, -484, -458, -432, -406, -380, -354, -328, -302, -276, -250, -224, -198, -172, -146, -120, -94, -68, -42, -16, 10, 36, 62, 88, 114, 140, 166, 192, 218, 244, 270, 296, 322, 348, 374, 400, 426, 452, 478, 504, 530, 556, 582, 608, 634, 660, 686, 712, 738, 764, 790, 816, 842, 868, 894, 920, 946, 972, 998]  # per-segment start, Q8.7
COEFF4 = [0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, 0, 2, 4, 6, 8, 9, 9, 6, 1, -5, -11, -15, -17, -16, -12, -6, 0, 5, 8, 9, 9, 7, 5, 2, 1, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 4 of each segment, Q3.8
COEFF3 = [0, 0, 0, 0, 0, 0, -1, -1, -1, -2, -3, -4, -4, -4, -3, 1, 6, 13, 20, 28, 33, 34, 30, 21, 8, -5, -18, -28, -33, -33, -29, -22, -14, -7, -2, 2, 4, 4, 4, 3, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 3 of each segment, Q3.8
COEFF2 = [0, 0, 0, 0, 0, 0, 0, -1, -2, -3, -4, -6, -9, -11, -13, -14, -12, -6, 4, 19, 37, 57, 76, 92, 101, 102, 94, 80, 62, 41, 23, 7, -4, -11, -14, -14, -12, -9, -7, -5, -3, -2, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 2 of each segment, Q3.8
COEFF1 = [0, 0, 0, 0, 0, 0, 0, -1, -1, -2, -3, -5, -8, -13, -18, -23, -28, -32, -33, -28, -17, 2, 29, 63, 103, 144, 184, 220, 248, 269, 282, 288, 289, 285, 280, 275, 270, 265, 262, 260, 258, 257, 257, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256]  # coefficient 1 of each segment, Q3.8
COEFF0 = [0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -2, -3, -6, -9, -13, -18, -24, -31, -37, -42, -43, -40, -31, -14, 11, 44, 85, 133, 185, 242, 300, 358, 417, 474, 531, 586, 640, 694, 747, 799, 852, 904, 956, 1008, 1060, 1112, 1164, 1216, 1268, 1320, 1372, 1424, 1476, 1528, 1580, 1632, 1684, 1736, 1788, 1840, 1892, 1944, 1996]  # coefficient 0 of each segment, Q3.8


def _unit(r_x):
    """Input codes (Q8.7) -> result codes (Q8.7)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 7, 7, -2048, 2047, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.7
    r_bound = -614  # bound -4.796875, Q8.7
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -588  # bound -4.59375, Q8.7
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -562  # bound -4.390625, Q8.7
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -536  # bound -4.1875, Q8.7
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -510  # bound -3.984375, Q8.7
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -484  # bound -3.78125, Q8.7
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -458  # bound -3.578125, Q8.7
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -432  # bound -3.375, Q8.7
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -406  # bound -3.171875, Q8.7
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -380  # bound -2.96875, Q8.7
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -354  # bound -2.765625, Q8.7
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -328  # bound -2.5625, Q8.7
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -302  # bound -2.359375, Q8.7
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -276  # bound -2.15625, Q8.7
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -250  # bound -1.953125, Q8.7
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -224  # bound -1.75, Q8.7
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -198  # bound -1.546875, Q8.7
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -172  # bound -1.34375, Q8.7
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -146  # bound -1.140625, Q8.7
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -120  # bound -0.9375, Q8.7
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -94  # bound -0.734375, Q8.7
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -68  # bound -0.53125, Q8.7
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -42  # bound -0.328125, Q8.7
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -16  # bound -0.125, Q8.7
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 10  # bound 0.078125, Q8.7
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 36  # bound 0.28125, Q8.7
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 62  # bound 0.484375, Q8.7
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 88  # bound 0.6875, Q8.7
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 114  # bound 0.890625, Q8.7
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 140  # bound 1.09375, Q8.7
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 166  # bound 1.296875, Q8.7
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 192  # bound 1.5, Q8.7
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 218  # bound 1.703125, Q8.7
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 244  # bound 1.90625, Q8.7
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 270  # bound 2.109375, Q8.7
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 296  # bound 2.3125, Q8.7
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 322  # bound 2.515625, Q8.7
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 348  # bound 2.71875, Q8.7
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 374  # bound 2.921875, Q8.7
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 400  # bound 3.125, Q8.7
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 426  # bound 3.328125, Q8.7
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 452  # bound 3.53125, Q8.7
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 478  # bound 3.734375, Q8.7
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 504  # bound 3.9375, Q8.7
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 530  # bound 4.140625, Q8.7
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 556  # bound 4.34375, Q8.7
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 582  # bound 4.546875, Q8.7
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 608  # bound 4.75, Q8.7
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 634  # bound 4.953125, Q8.7
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 660  # bound 5.15625, Q8.7
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 686  # bound 5.359375, Q8.7
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 712  # bound 5.5625, Q8.7
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 738  # bound 5.765625, Q8.7
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 764  # bound 5.96875, Q8.7
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 790  # bound 6.171875, Q8.7
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 816  # bound 6.375, Q8.7
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 842  # bound 6.578125, Q8.7
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 868  # bound 6.78125, Q8.7
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 894  # bound 6.984375, Q8.7
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 920  # bound 7.1875, Q8.7
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 946  # bound 7.390625, Q8.7
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 972  # bound 7.59375, Q8.7
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 998  # bound 7.796875, Q8.7
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 7, r_const, 7)  # exact subtract
    r_x = _requant(r_x, 7, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.8
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _requant(r_acc, 8, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 15, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 7, r_coeff, 8)  # exact add
    r_acc = _requant(r_acc, 8, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 15, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 7, r_coeff, 8)  # exact add
    r_acc = _requant(r_acc, 8, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 15, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 7, r_coeff, 8)  # exact add
    r_acc = _requant(r_acc, 8, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 15, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 7, r_coeff, 8)  # exact add
    r_acc = _requant(r_acc, 8, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_acc = _requant(r_acc, 7, 7, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into output Q8.7
    r_bound = -640  # bound -5.0, Q8.7
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.7
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 1024  # bound 8.0, Q8.7
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 7, 7, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into output Q8.7
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 7, -32768, 32767, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 128
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.84375), (-1.0, -0.15625), (0.1234, 0.0703125), (-0.1234, -0.0546875), (3.99, 3.9921875), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5546875), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7578125), (4.95306692733266, 4.953125), (1.2796293092061584, 1.15625), (2.7539587318079803, 2.75), (0.523499897585074, 0.3671875), (5.220869085453218, 5.21875), (3.790242649458385, 3.7890625), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.75), (-3.892132552769292, 0.0), (4.3581470681986385, 4.359375), (0.4975346429891001, 0.3515625), (-2.4034573135513826, -0.015625), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0078125), (1.766274138891001, 1.703125), (-256.0, 0.0), (255.9921875, 255.9921875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
