"""GELU unit as a PyTorch function, generated from gelu_16b_04420cbe3f.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.11, round_nearest, saturate); the output is a multiple of
2**-11. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START128 = [-8192, -6948, -6281, -5795, -5399, -5055, -4744, -4454, -4176, -3900, -3615, -3296, -2737, -2407, -2180, -1991, -1824, -1671, -1530, -1396, -1270, -1148, -1031, -917, -806, -697, -591, -486, -382, -280, -178, -76, 25, 126, 228, 330, 433, 537, 643, 750, 860, 972, 1088, 1207, 1331, 1461, 1598, 1745, 1904, 2081, 2285, 2546, 3091, 3460, 3757, 4036, 4312, 4595, 4894, 5219, 5585, 6019, 6576, 7422]  # per-segment start, Q8.11
COEFF5 = [-6, -6, 2, 15, 30, 45, 59, 69, 74, 71, 58, 15, -49, -94, -127, -151, -170, -183, -191, -194, -193, -188, -180, -169, -155, -138, -119, -99, -77, -54, -30, -6, 18, 42, 65, 88, 109, 129, 146, 162, 175, 184, 191, 194, 193, 187, 177, 162, 140, 112, 74, 11, -43, -66, -74, -73, -65, -53, -38, -22, -8, 2, 7, 0]  # coefficient 5 of each segment, Q2.13
COEFF4 = [-5, -25, -34, -31, -17, 9, 43, 85, 133, 183, 234, 287, 301, 259, 206, 147, 85, 22, -42, -104, -164, -221, -275, -325, -371, -412, -448, -478, -503, -523, -536, -544, -545, -541, -530, -514, -492, -464, -431, -392, -349, -301, -249, -193, -135, -73, -10, 53, 116, 177, 234, 291, 298, 257, 209, 158, 109, 64, 25, -5, -26, -34, -30, -1]  # coefficient 4 of each segment, Q2.13
COEFF3 = [-9, -44, -82, -113, -131, -134, -118, -81, -22, 63, 179, 337, 659, 840, 943, 1008, 1046, 1062, 1059, 1041, 1007, 962, 905, 838, 763, 680, 590, 496, 396, 294, 188, 81, -26, -134, -240, -344, -446, -543, -635, -721, -801, -872, -934, -986, -1025, -1052, -1063, -1057, -1031, -980, -899, -769, -454, -253, -118, -18, 54, 102, 128, 135, 124, 99, 64, 4]  # coefficient 3 of each segment, Q2.13
COEFF2 = [-8, -49, -110, -179, -251, -318, -376, -419, -441, -434, -384, -264, 143, 506, 804, 1075, 1327, 1563, 1783, 1988, 2179, 2354, 2515, 2660, 2790, 2905, 3004, 3088, 3156, 3208, 3244, 3264, 3268, 3256, 3228, 3184, 3124, 3049, 2958, 2851, 2728, 2591, 2438, 2270, 2087, 1889, 1676, 1449, 1205, 944, 662, 343, -145, -335, -415, -442, -433, -400, -349, -286, -216, -144, -78, -10]  # coefficient 2 of each segment, Q2.13
COEFF1 = [-4, -32, -82, -150, -233, -328, -433, -546, -664, -782, -897, -1000, -1045, -943, -798, -625, -429, -214, 17, 263, 521, 790, 1069, 1357, 1652, 1954, 2261, 2574, 2890, 3209, 3530, 3852, 4175, 4498, 4820, 5141, 5458, 5772, 6082, 6387, 6686, 6977, 7261, 7535, 7799, 8052, 8290, 8514, 8720, 8905, 9065, 9192, 9234, 9144, 9034, 8916, 8798, 8682, 8572, 8472, 8382, 8306, 8247, 8203]  # coefficient 1 of each segment, Q2.13
COEFF0 = [-1, -10, -27, -54, -91, -137, -195, -264, -346, -444, -561, -709, -993, -1155, -1252, -1318, -1361, -1385, -1392, -1383, -1359, -1320, -1267, -1200, -1118, -1023, -913, -790, -652, -499, -331, -148, 50, 265, 496, 745, 1012, 1297, 1603, 1930, 2280, 2655, 3056, 3487, 3952, 4454, 5002, 5603, 6272, 7033, 7933, 9095, 11551, 13209, 14528, 15750, 16944, 18152, 19410, 20763, 22270, 24037, 26287, 29686]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.11) -> result codes (Q8.11)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 11, 11, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.11
    r_bound = -6948  # bound -3.392594097141622, Q8.11
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -6281  # bound -3.0669610483016054, Q8.11
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -5795  # bound -2.8296335078124355, Q8.11
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -5399  # bound -2.6361229100999766, Q8.11
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -5055  # bound -2.46829363138161, Q8.11
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -4744  # bound -2.31659692345614, Q8.11
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -4454  # bound -2.1750121315339896, Q8.11
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -4176  # bound -2.0389982873295067, Q8.11
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -3900  # bound -1.90424200804721, Q8.11
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -3615  # bound -1.7650661989695977, Q8.11
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -3296  # bound -1.6092581359731526, Q8.11
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -2737  # bound -1.3364487735637656, Q8.11
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -2407  # bound -1.175457022547802, Q8.11
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -2180  # bound -1.06451325634854, Q8.11
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -1991  # bound -0.9721131431179777, Q8.11
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -1824  # bound -0.890465977158681, Q8.11
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -1671  # bound -0.8160587039957381, Q8.11
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -1530  # bound -0.7469234295400694, Q8.11
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -1396  # bound -0.6818151589493275, Q8.11
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -1270  # bound -0.619881520654209, Q8.11
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -1148  # bound -0.560504297836356, Q8.11
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -1031  # bound -0.5032153507661002, Q8.11
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -917  # bound -0.44764733093441045, Q8.11
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -806  # bound -0.39350318882468754, Q8.11
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -697  # bound -0.34053640336856233, Q8.11
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -591  # bound -0.2885375837539952, Q8.11
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -486  # bound -0.23732468146190125, Q8.11
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -382  # bound -0.18673618012128113, Q8.11
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -280  # bound -0.13662574877918618, Q8.11
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -178  # bound -0.08685797430521733, Q8.11
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -76  # bound -0.03730500910557776, Q8.11
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 25  # bound 0.01215640771900736, Q8.11
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 126  # bound 0.06164761023274628, Q8.11
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 228  # bound 0.11129056119536321, Q8.11
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 330  # bound 0.16121042007088707, Q8.11
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 433  # bound 0.21153836454642108, Q8.11
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 537  # bound 0.2624147147575826, Q8.11
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 643  # bound 0.31399270002506446, Q8.11
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 750  # bound 0.366443138946884, Q8.11
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 860  # bound 0.4199605059617598, Q8.11
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 972  # bound 0.4747710985815131, Q8.11
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 1088  # bound 0.5311442570539924, Q8.11
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 1207  # bound 0.5894085507329253, Q8.11
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 1331  # bound 0.6499762477151115, Q8.11
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 1461  # bound 0.7133813705552652, Q8.11
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 1598  # bound 0.7803435437262455, Q8.11
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 1745  # bound 0.8518811347297843, Q8.11
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 1904  # bound 0.9295350608078986, Q8.11
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 2081  # bound 1.0158724306254296, Q8.11
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 2285  # bound 1.1158984602073212, Q8.11
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 2546  # bound 1.2431005649652822, Q8.11
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 3091  # bound 1.5091238748290519, Q8.11
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 3460  # bound 1.6893912580929262, Q8.11
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 3757  # bound 1.8345320103073226, Q8.11
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 4036  # bound 1.9706320855708195, Q8.11
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 4312  # bound 2.1054327128111123, Q8.11
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 4595  # bound 2.243659668362484, Q8.11
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 4894  # bound 2.3895892696450334, Q8.11
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 5219  # bound 2.5483118580181214, Q8.11
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 5585  # bound 2.7272223036320757, Q8.11
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 6019  # bound 2.9390877978379613, Q8.11
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 6576  # bound 3.2109566115798236, Q8.11
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 7422  # bound 3.6242509035077037, Q8.11
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 11, r_const, 11)  # exact subtract
    r_x = _requant(r_x, 11, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_acc = _requant(r_acc, 11, 11, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into output Q8.11
    r_bound = -8192  # bound -4.0, Q8.11
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.11
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 16384  # bound 8.0, Q8.11
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 11, 11, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into output Q8.11
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 11, -524288, 524287, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 2048
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.84130859375), (-1.0, -0.15869140625), (0.1234, 0.06787109375), (-0.1234, -0.0556640625), (3.99, 3.99072265625), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.75927734375), (4.95306692733266, 4.95458984375), (1.2796293092061584, 1.1513671875), (2.7539587318079803, 2.74609375), (0.523499897585074, 0.36669921875), (5.220869085453218, 5.22314453125), (3.790242649458385, 3.7900390625), (-5.967137997958223, 0.0), (4.288851319050831, 4.28955078125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.748046875), (-3.892132552769292, 0.0), (4.3581470681986385, 4.3583984375), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.16357421875), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005859375), (1.766274138891001, 1.69775390625), (-256.0, 0.0), (255.99951171875, 255.99951171875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
