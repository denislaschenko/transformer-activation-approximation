"""GELU unit as a PyTorch function, generated from gelu_20b_c93367b26b.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.15, round_nearest, saturate); the output is a multiple of
2**-15. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START128 = [-65536, -60416, -55296, -50176, -45056, -39936, -34816, -29696, -24576, -19456, -14336, -9216, -4096, 1024, 6144, 11264, 16384, 21504, 26624, 31744, 36864, 41984, 47104, 52224, 57344, 62464, 67584, 72704, 77824, 82944, 88064, 93184, 98304, 103424, 108544, 113664, 118784, 123904, 129024, 134144, 139264, 144384, 149504, 154624, 159744, 164864, 169984, 175104, 180224, 185344, 190464, 195584, 200704, 205824, 210944, 216064, 221184, 226304, 231424, 236544, 241664, 246784, 251904, 257024]  # per-segment start, Q8.15
COEFF4 = [1411, 1857, 2213, 2394, 2320, 1937, 1234, 253, -908, -2106, -3176, -3958, -4331, -4236, -3688, -2774, -1633, -430, 674, 1553, 2129, 2384, 2348, 2086, 1684, 1226, 781, 398, 104, -97, -212, -261, -262, -234, -193, -150, -110, -77, -52, -34, -21, -13, -7, -4, -2, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 4 of each segment, Q3.16
COEFF3 = [-32, 853, 2019, 3413, 4923, 6389, 7615, 8398, 8562, 7992, 6666, 4663, 2168, -562, -3231, -5551, -7292, -8311, -8571, -8137, -7151, -5804, -4301, -2825, -1516, -463, 301, 785, 1030, 1090, 1026, 890, 725, 561, 414, 293, 200, 131, 83, 51, 30, 18, 10, 5, 3, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 3 of each segment, Q3.16
COEFF2 = [-3537, -3341, -2667, -1395, 555, 3199, 6473, 10215, 14180, 18052, 21481, 24135, 25738, 26121, 25241, 23193, 20193, 16545, 12595, 8683, 5100, 2062, -309, -1984, -3005, -3473, -3514, -3261, -2837, -2341, -1845, -1396, -1017, -715, -486, -320, -204, -126, -76, -44, -25, -14, -7, -4, -2, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 2 of each segment, Q3.16
COEFF1 = [-5586, -6672, -7625, -8277, -8426, -7857, -6360, -3760, 51, 5095, 11290, 18442, 26266, 34402, 42458, 50053, 56852, 62604, 67159, 70477, 72618, 73721, 73977, 73601, 72806, 71781, 70681, 69617, 68661, 67851, 67198, 66694, 66319, 66050, 65865, 65740, 65659, 65609, 65578, 65559, 65549, 65543, 65539, 65538, 65537, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536]  # coefficient 1 of each segment, Q3.16
COEFF0 = [-2982, -3940, -5060, -6308, -7620, -8903, -10027, -10833, -11139, -10753, -9487, -7175, -3689, 1050, 7058, 14294, 22658, 32005, 42159, 52928, 64122, 75567, 87115, 98652, 110094, 121391, 132521, 143481, 154282, 164945, 175494, 185953, 196343, 206683, 216988, 227269, 237534, 247789, 258037, 268282, 278525, 288766, 299007, 309248, 319488, 329728, 339968, 350208, 360448, 370688, 380928, 391168, 401408, 411648, 421888, 432128, 442368, 452608, 462848, 473088, 483328, 493568, 503808, 514048]  # coefficient 0 of each segment, Q3.16


def _unit(r_x):
    """Input codes (Q8.15) -> result codes (Q8.15)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 15, 15, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.15
    r_bound = -60416  # bound -1.84375, Q8.15
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -55296  # bound -1.6875, Q8.15
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -50176  # bound -1.53125, Q8.15
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -45056  # bound -1.375, Q8.15
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -39936  # bound -1.21875, Q8.15
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -34816  # bound -1.0625, Q8.15
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -29696  # bound -0.90625, Q8.15
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -24576  # bound -0.75, Q8.15
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -19456  # bound -0.59375, Q8.15
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -14336  # bound -0.4375, Q8.15
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -9216  # bound -0.28125, Q8.15
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -4096  # bound -0.125, Q8.15
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 1024  # bound 0.03125, Q8.15
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 6144  # bound 0.1875, Q8.15
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 11264  # bound 0.34375, Q8.15
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 16384  # bound 0.5, Q8.15
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 21504  # bound 0.65625, Q8.15
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 26624  # bound 0.8125, Q8.15
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 31744  # bound 0.96875, Q8.15
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 36864  # bound 1.125, Q8.15
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 41984  # bound 1.28125, Q8.15
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 47104  # bound 1.4375, Q8.15
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 52224  # bound 1.59375, Q8.15
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 57344  # bound 1.75, Q8.15
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 62464  # bound 1.90625, Q8.15
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 67584  # bound 2.0625, Q8.15
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 72704  # bound 2.21875, Q8.15
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 77824  # bound 2.375, Q8.15
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 82944  # bound 2.53125, Q8.15
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 88064  # bound 2.6875, Q8.15
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 93184  # bound 2.84375, Q8.15
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 98304  # bound 3.0, Q8.15
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 103424  # bound 3.15625, Q8.15
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 108544  # bound 3.3125, Q8.15
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 113664  # bound 3.46875, Q8.15
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 118784  # bound 3.625, Q8.15
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 123904  # bound 3.78125, Q8.15
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 129024  # bound 3.9375, Q8.15
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 134144  # bound 4.09375, Q8.15
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 139264  # bound 4.25, Q8.15
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 144384  # bound 4.40625, Q8.15
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 149504  # bound 4.5625, Q8.15
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 154624  # bound 4.71875, Q8.15
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 159744  # bound 4.875, Q8.15
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 164864  # bound 5.03125, Q8.15
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 169984  # bound 5.1875, Q8.15
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 175104  # bound 5.34375, Q8.15
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 180224  # bound 5.5, Q8.15
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 185344  # bound 5.65625, Q8.15
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 190464  # bound 5.8125, Q8.15
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 195584  # bound 5.96875, Q8.15
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 200704  # bound 6.125, Q8.15
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 205824  # bound 6.28125, Q8.15
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 210944  # bound 6.4375, Q8.15
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 216064  # bound 6.59375, Q8.15
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 221184  # bound 6.75, Q8.15
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 226304  # bound 6.90625, Q8.15
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 231424  # bound 7.0625, Q8.15
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 236544  # bound 7.21875, Q8.15
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 241664  # bound 7.375, Q8.15
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 246784  # bound 7.53125, Q8.15
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 251904  # bound 7.6875, Q8.15
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 257024  # bound 7.84375, Q8.15
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 15, r_const, 15)  # exact subtract
    r_x = _requant(r_x, 15, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _requant(r_acc, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_acc = _requant(r_acc, 15, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into output Q8.15
    r_bound = -65536  # bound -2.0, Q8.15
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.15
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 262144  # bound 8.0, Q8.15
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 15, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into output Q8.15
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 15, -8388608, 8388607, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 32768
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.841339111328125), (-1.0, -0.15863037109375), (0.1234, 0.067779541015625), (-0.1234, -0.055633544921875), (3.99, 3.9898681640625), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611572265625), (-2.7625594348335563, 0.0), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.758941650390625), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.36627197265625), (5.220869085453218, 5.220855712890625), (3.790242649458385, 3.78997802734375), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, 0.0), (-0.9277533456280986, -0.163970947265625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99996948242188, 255.99996948242188)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
