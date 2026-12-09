"""GELU unit as a PyTorch function, generated from gelu_16b_85211e6d2c.json.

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

SEG_START128 = [-20480, -15039, -13442, -12383, -11559, -10867, -10258, -9704, -9186, -8693, -8212, -7731, -7234, -6687, -5917, -5034, -4587, -4225, -3908, -3622, -3357, -3109, -2874, -2649, -2433, -2225, -2022, -1825, -1632, -1443, -1256, -1073, -892, -712, -534, -357, -180, -4, 172, 349, 526, 704, 884, 1065, 1249, 1435, 1624, 1817, 2014, 2216, 2424, 2640, 2864, 3099, 3346, 3610, 3895, 4210, 4570, 5012, 5846, 6662, 7212, 7710]  # per-segment start, Q8.12
COEFF5 = [-3, -14, -9, 7, 29, 55, 82, 107, 129, 143, 149, 142, 118, 62, -46, -152, -217, -269, -309, -340, -363, -378, -386, -388, -383, -373, -358, -338, -314, -286, -255, -220, -184, -145, -105, -64, -22, 20, 62, 103, 144, 182, 219, 253, 285, 313, 337, 357, 373, 383, 388, 387, 379, 364, 341, 311, 270, 220, 155, 53, -57, -117, -141, -149]  # coefficient 5 of each segment, Q1.14
COEFF4 = [6, -29, -57, -68, -62, -37, 5, 61, 129, 207, 291, 379, 466, 551, 615, 554, 469, 372, 268, 160, 49, -61, -169, -275, -378, -475, -568, -654, -734, -806, -871, -928, -977, -1018, -1049, -1072, -1086, -1090, -1086, -1073, -1050, -1019, -979, -931, -874, -809, -737, -658, -572, -479, -382, -280, -174, -65, 45, 155, 264, 369, 467, 561, 612, 549, 469, 382]  # coefficient 4 of each segment, Q1.14
COEFF3 = [-5, -45, -111, -175, -227, -260, -269, -251, -203, -123, -6, 152, 356, 625, 1059, 1566, 1789, 1938, 2037, 2097, 2124, 2122, 2096, 2047, 1978, 1892, 1788, 1671, 1540, 1398, 1245, 1084, 915, 740, 561, 377, 191, 4, -183, -369, -553, -733, -908, -1077, -1239, -1391, -1534, -1665, -1784, -1888, -1975, -2045, -2094, -2122, -2124, -2099, -2040, -1943, -1797, -1579, -1103, -640, -366, -159]  # coefficient 3 of each segment, Q1.14
COEFF2 = [1, -44, -131, -242, -363, -488, -607, -713, -801, -861, -885, -860, -769, -574, -100, 752, 1302, 1798, 2259, 2693, 3103, 3489, 3852, 4194, 4512, 4808, 5081, 5331, 5558, 5762, 5942, 6099, 6232, 6341, 6426, 6487, 6524, 6536, 6525, 6489, 6429, 6345, 6237, 6105, 5950, 5770, 5568, 5341, 5092, 4820, 4525, 4207, 3867, 3505, 3120, 2711, 2278, 1818, 1324, 777, -43, -562, -763, -858]  # coefficient 2 of each segment, Q1.14
COEFF1 = [0, -26, -90, -184, -305, -448, -611, -790, -981, -1182, -1388, -1594, -1793, -1975, -2109, -1980, -1757, -1484, -1170, -824, -450, -51, 371, 812, 1271, 1746, 2235, 2737, 3250, 3773, 4305, 4845, 5391, 5942, 6498, 7057, 7618, 8180, 8742, 9303, 9862, 10418, 10970, 11516, 12056, 12589, 13112, 13626, 14128, 14618, 15093, 15553, 15995, 16417, 16817, 17193, 17540, 17855, 18131, 18356, 18495, 18366, 18185, 17986]  # coefficient 1 of each segment, Q1.14
COEFF0 = [0, -7, -28, -62, -110, -173, -252, -346, -458, -588, -739, -914, -1120, -1372, -1758, -2205, -2411, -2555, -2658, -2728, -2769, -2785, -2776, -2743, -2689, -2612, -2514, -2394, -2253, -2091, -1907, -1702, -1476, -1227, -957, -664, -347, -7, 357, 745, 1160, 1601, 2070, 2567, 3095, 3655, 4248, 4878, 5546, 6256, 7012, 7818, 8681, 9610, 10614, 11710, 12920, 14281, 15864, 17834, 21588, 25263, 27718, 29919]  # coefficient 0 of each segment, Q1.14


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = -15039  # bound -3.6715267839267782, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -13442  # bound -3.281645287511929, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -12383  # bound -3.023206034524253, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -11559  # bound -2.82209524525694, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -10867  # bound -2.6531139991543724, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -10258  # bound -2.5043515370198093, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -9704  # bound -2.3690412993947776, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -9186  # bound -2.2427806532865118, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -8693  # bound -2.1223129569952874, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -8212  # bound -2.004837705784994, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -7731  # bound -1.8874170732432172, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -7234  # bound -1.7660232015080821, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -6687  # bound -1.6325834959177636, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -5917  # bound -1.4446806730146664, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -5034  # bound -1.2290669281541524, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -4587  # bound -1.1198942260435978, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -4225  # bound -1.0313809042273503, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -3908  # bound -0.9540976901072132, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -3622  # bound -0.8841838819234097, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -3357  # bound -0.8195740707047898, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -3109  # bound -0.7589982695188445, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -2874  # bound -0.7016042603234245, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -2649  # bound -0.6467839804359549, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -2433  # bound -0.5940833782693213, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -2225  # bound -0.5431510790051483, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -2022  # bound -0.49370697017855375, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -1825  # bound -0.4455222469539006, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -1632  # bound -0.39840587316875026, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -1443  # bound -0.35219522689737764, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -1256  # bound -0.3067493802560064, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -1073  # bound -0.26194410388398753, Q8.12
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = -892  # bound -0.2176681331076213, Q8.12
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = -712  # bound -0.17382020004934434, Q8.12
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = -534  # bound -0.13030670052263818, Q8.12
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = -357  # bound -0.08703976073593385, Q8.12
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = -180  # bound -0.04393557257791764, Q8.12
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = -4  # bound -0.0009129557107148058, Q8.12
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 172  # bound 0.042107969572777244, Q8.12
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 349  # bound 0.0852070601946609, Q8.12
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 526  # bound 0.1284654116867526, Q8.12
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 704  # bound 0.1719666863599134, Q8.12
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 884  # bound 0.2157985643259288, Q8.12
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 1065  # bound 0.26005437036048273, Q8.12
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 1249  # bound 0.3048349943424409, Q8.12
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 1435  # bound 0.3502512267755818, Q8.12
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 1624  # bound 0.3964266628938825, Q8.12
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 1817  # bound 0.4435014573993879, Q8.12
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 2014  # bound 0.4916371694243939, Q8.12
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 2216  # bound 0.5410234663504223, Q8.12
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 2424  # bound 0.5918873236476366, Q8.12
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 2640  # bound 0.6445062792549141, Q8.12
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 2864  # bound 0.6992282009996943, Q8.12
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 3099  # bound 0.7565019243676991, Q8.12
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 3346  # bound 0.8169274591540301, Q8.12
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 3610  # bound 0.8813440617057255, Q8.12
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 3895  # bound 0.9509983710761586, Q8.12
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 4210  # bound 1.0279089199867222, Q8.12
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 4570  # bound 1.115820182251312, Q8.12
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 5012  # bound 1.2237264731155781, Q8.12
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 5846  # bound 1.4271842854842813, Q8.12
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 6662  # bound 1.6263915218673926, Q8.12
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 7212  # bound 1.7606924696905313, Q8.12
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 7710  # bound 1.8823830369352688, Q8.12
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 12, r_const, 12)  # exact subtract
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 26, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 14, r_coeff, 14)  # exact add
    r_acc = _requant(r_acc, 14, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 26, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 14, r_coeff, 14)  # exact add
    r_acc = _requant(r_acc, 14, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 26, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 14, r_coeff, 14)  # exact add
    r_acc = _requant(r_acc, 14, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 26, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 14, r_coeff, 14)  # exact add
    r_acc = _requant(r_acc, 14, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 26, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 14, r_coeff, 14)  # exact add
    r_acc = _requant(r_acc, 14, 14, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.14
    r_acc = _requant(r_acc, 14, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into output Q8.12
    r_bound = -20480  # bound -5.0, Q8.12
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841552734375), (-1.0, -0.15869140625), (0.1234, 0.067626953125), (-0.1234, -0.0556640625), (3.99, 3.989990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.75927734375), (4.95306692733266, 4.953125), (1.2796293092061584, 1.1513671875), (2.7539587318079803, 2.75390625), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.220947265625), (3.790242649458385, 3.790283203125), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.755859375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.343505859375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.047607421875), (1.766274138891001, 1.697998046875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
