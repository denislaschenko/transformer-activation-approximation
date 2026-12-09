"""GELU unit as a PyTorch function, generated from gelu_16b_c3cb195299.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.12, round_nearest, saturate); the output is a multiple of
2**-12. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START128 = [-32768, -15163, -13512, -12434, -11600, -10902, -10288, -9731, -9212, -8717, -8235, -7754, -7258, -6714, -5976, -5057, -4604, -4239, -3920, -3633, -3367, -3118, -2883, -2657, -2441, -2232, -2029, -1831, -1638, -1449, -1262, -1078, -897, -717, -539, -361, -184, -8, 168, 345, 522, 701, 880, 1062, 1245, 1431, 1621, 1814, 2011, 2213, 2422, 2637, 2861, 3096, 3344, 3608, 3893, 4208, 4568, 5010, 5837, 6660, 7211, 7710]  # per-segment start, Q8.12
COEFF4 = [0, -41, -62, -65, -51, -18, 30, 91, 164, 245, 331, 418, 502, 577, 593, 516, 425, 325, 219, 109, -1, -111, -218, -323, -423, -518, -608, -691, -768, -837, -898, -951, -996, -1032, -1060, -1078, -1088, -1088, -1080, -1062, -1035, -1000, -956, -903, -843, -774, -699, -616, -527, -432, -332, -228, -121, -11, 99, 209, 315, 417, 508, 588, 584, 510, 426, 339]  # coefficient 4 of each segment, Q1.14
COEFF3 = [1, -37, -106, -172, -226, -261, -273, -257, -211, -132, -17, 138, 341, 606, 1029, 1557, 1785, 1936, 2037, 2098, 2126, 2126, 2100, 2052, 1983, 1897, 1794, 1677, 1546, 1404, 1251, 1090, 921, 746, 566, 382, 196, 9, -179, -365, -549, -730, -905, -1075, -1237, -1390, -1533, -1665, -1784, -1888, -1976, -2047, -2097, -2125, -2128, -2102, -2045, -1948, -1802, -1586, -1104, -636, -362, -155]  # coefficient 3 of each segment, Q1.14
COEFF2 = [-2, -41, -126, -235, -357, -481, -601, -708, -797, -858, -884, -862, -775, -586, -145, 725, 1279, 1777, 2240, 2676, 3087, 3474, 3839, 4181, 4501, 4798, 5072, 5323, 5551, 5756, 5937, 6095, 6228, 6338, 6424, 6486, 6523, 6536, 6525, 6490, 6431, 6347, 6240, 6108, 5953, 5774, 5571, 5345, 5096, 4824, 4529, 4212, 3871, 3509, 3123, 2715, 2282, 1821, 1327, 780, -36, -561, -763, -858]  # coefficient 2 of each segment, Q1.14
COEFF1 = [1, -24, -86, -178, -298, -440, -602, -780, -971, -1172, -1378, -1584, -1784, -1967, -2105, -1989, -1768, -1496, -1184, -839, -465, -67, 354, 795, 1254, 1729, 2218, 2720, 3233, 3756, 4289, 4829, 5375, 5927, 6483, 7042, 7604, 8166, 8729, 9290, 9850, 10406, 10959, 11506, 12046, 12579, 13104, 13618, 14121, 14611, 15087, 15547, 15990, 16413, 16814, 17190, 17538, 17853, 18129, 18355, 18496, 18366, 18186, 17987]  # coefficient 1 of each segment, Q1.14
COEFF0 = [0, -6, -26, -60, -107, -170, -247, -341, -452, -581, -731, -905, -1109, -1358, -1728, -2194, -2403, -2549, -2654, -2726, -2768, -2784, -2776, -2745, -2691, -2615, -2517, -2398, -2258, -2096, -1913, -1709, -1483, -1235, -964, -672, -356, -16, 348, 736, 1151, 1592, 2060, 2558, 3085, 3645, 4238, 4868, 5536, 6246, 7002, 7808, 8671, 9600, 10604, 11700, 12910, 14272, 15854, 17822, 21547, 25254, 27713, 29916]  # coefficient 0 of each segment, Q1.14


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = -15163  # bound -3.7018631995919686, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -13512  # bound -3.2987833162861953, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -12434  # bound -3.035590961470946, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -11600  # bound -2.8320103041952653, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -10902  # bound -2.661521102978143, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -10288  # bound -2.5117554536840783, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -9731  # bound -2.3757475946345132, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -9212  # bound -2.248997244505859, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -8717  # bound -2.1281993589571213, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -8235  # bound -2.010536402635566, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -7754  # bound -1.893085869174799, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -7258  # bound -1.7718992546010954, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -6714  # bound -1.6392346382298961, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -5976  # bound -1.4588820239677012, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -5057  # bound -1.2347336469453485, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -4604  # bound -1.1240931959881226, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -4239  # bound -1.0348754510964517, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -3920  # bound -0.9571469681702124, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -3633  # bound -0.8869153247617706, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -3367  # bound -0.8220620978764801, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -3118  # bound -0.7612913135870726, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -2883  # bound -0.7037358807569916, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -2657  # bound -0.6487787198902929, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -2441  # bound -0.5959598775676199, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -2232  # bound -0.5449238452302188, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -2029  # bound -0.49538762666938, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -1831  # bound -0.44712024549236123, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -1638  # bound -0.3999290655531611, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -1449  # bound -0.3536501751495334, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -1262  # bound -0.30814164700638136, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -1078  # bound -0.26327846903852187, Q8.12
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = -897  # bound -0.2189487355680849, Q8.12
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = -717  # bound -0.17505063724814895, Q8.12
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = -539  # bound -0.13149012943175808, Q8.12
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = -361  # bound -0.08817895856586305, Q8.12
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = -184  # bound -0.04503300731306614, Q8.12
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = -8  # bound -0.0019708260782614435, Q8.12
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 168  # bound 0.04108769769748525, Q8.12
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 345  # bound 0.08422262009665478, Q8.12
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 522  # bound 0.12751521595488566, Q8.12
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 701  # bound 0.17104929551359516, Q8.12
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 880  # bound 0.21491266900361117, Q8.12
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 1062  # bound 0.25919878434595117, Q8.12
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 1245  # bound 0.3040086363950652, Q8.12
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 1431  # bound 0.34945308798124036, Q8.12
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 1621  # bound 0.39565582093782004, Q8.12
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 1814  # bound 0.4427570401854462, Q8.12
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 2011  # bound 0.49091834997955763, Q8.12
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 2213  # bound 0.5403294399222408, Q8.12
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 2422  # bound 0.5912172657358838, Q8.12
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 2637  # bound 0.6438593826142542, Q8.12
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 2861  # bound 0.6986034711207113, Q8.12
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 3096  # bound 0.7558982400437703, Q8.12
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 3344  # bound 0.8163432767812064, Q8.12
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 3608  # bound 0.8807771436576391, Q8.12
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 3893  # bound 0.9504450671197061, Q8.12
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 4208  # bound 1.0273624906591656, Q8.12
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 4568  # bound 1.1152654621580642, Q8.12
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 5010  # bound 1.2231138898072351, Q8.12
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 5837  # bound 1.4249628649263326, Q8.12
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 6660  # bound 1.6259314387963868, Q8.12
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 7211  # bound 1.7604105150384215, Q8.12
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 7710  # bound 1.8822233850450192, Q8.12
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 12, r_const, 12)  # exact subtract
    r_x = _requant(r_x, 12, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q4.11
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 25, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 14, r_coeff, 14)  # exact add
    r_acc = _requant(r_acc, 14, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 25, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 14, r_coeff, 14)  # exact add
    r_acc = _requant(r_acc, 14, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 25, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 14, r_coeff, 14)  # exact add
    r_acc = _requant(r_acc, 14, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 25, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 14, r_coeff, 14)  # exact add
    r_acc = _requant(r_acc, 14, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_acc = _requant(r_acc, 14, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into output Q8.12
    r_bound = -32768  # bound -8.0, Q8.12
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.12
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 8192  # bound 2.0, Q8.12
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 12, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into output Q8.12
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 12, -1048576, 1048575, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 4096
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.841552734375), (-1.0, -0.15869140625), (0.1234, 0.067626953125), (-0.1234, -0.055419921875), (3.99, 3.989990234375), (-3.99, 0.002197265625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.000244140625), (-5.801668373657651, 0.000244140625), (3.75924287040327, 3.75927734375), (4.95306692733266, 4.953125), (1.2796293092061584, 1.1513671875), (2.7539587318079803, 2.75390625), (0.523499897585074, 0.366455078125), (5.220869085453218, 5.220947265625), (3.790242649458385, 3.790283203125), (-5.967137997958223, 0.000244140625), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.000244140625), (2.7558653571593297, 2.755859375), (-3.892132552769292, 0.002197265625), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.000244140625), (-4.508600682005232, 0.0009765625), (2.0474929763235643, 2.047607421875), (1.766274138891001, 1.697998046875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
