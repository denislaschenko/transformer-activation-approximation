"""GELU unit as a PyTorch function, generated from gelu_16b_328e11b1f6.json.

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

SEG_START128 = [-12288, -11402, -10663, -10013, -9421, -8865, -8329, -7797, -7248, -6638, -5584, -4888, -4433, -4057, -3727, -3426, -3148, -2886, -2637, -2398, -2169, -1946, -1730, -1518, -1311, -1107, -905, -706, -509, -313, -117, 78, 274, 470, 667, 866, 1067, 1270, 1477, 1687, 1903, 2124, 2352, 2589, 2835, 3095, 3370, 3665, 3989, 4354, 4788, 5394, 6501, 7134, 7690, 8224, 8758, 9309, 9892, 10529, 11247, 12096, 13183, 14816]  # per-segment start, Q8.12
COEFF5 = [5, 18, 33, 47, 60, 70, 74, 71, 59, 20, -42, -88, -121, -146, -166, -179, -188, -193, -194, -191, -184, -175, -163, -148, -131, -113, -92, -71, -49, -26, -2, 21, 44, 67, 88, 109, 128, 145, 160, 173, 183, 190, 193, 194, 190, 182, 169, 151, 127, 95, 53, -10, -54, -70, -74, -71, -62, -50, -36, -21, -7, 3, 7, 2]  # coefficient 5 of each segment, Q2.13
COEFF4 = [-35, -29, -13, 13, 48, 89, 135, 184, 232, 282, 304, 266, 216, 160, 101, 40, -22, -82, -141, -197, -251, -301, -347, -389, -427, -459, -487, -509, -527, -538, -544, -545, -540, -529, -513, -492, -465, -433, -397, -356, -310, -261, -208, -152, -94, -33, 28, 89, 149, 206, 258, 305, 284, 241, 193, 144, 98, 55, 19, -8, -27, -34, -30, -10]  # coefficient 4 of each segment, Q2.13
COEFF3 = [-91, -118, -133, -133, -115, -77, -19, 64, 175, 325, 627, 821, 928, 997, 1039, 1060, 1062, 1049, 1022, 983, 932, 873, 804, 728, 645, 557, 464, 367, 268, 166, 62, -42, -145, -247, -348, -445, -539, -628, -712, -790, -860, -921, -974, -1015, -1045, -1061, -1062, -1045, -1008, -945, -847, -684, -364, -201, -83, 5, 68, 109, 131, 134, 122, 97, 63, 22]  # coefficient 3 of each segment, Q2.13
COEFF2 = [-127, -195, -264, -327, -382, -422, -441, -433, -386, -275, 91, 462, 754, 1019, 1266, 1498, 1714, 1917, 2106, 2281, 2442, 2590, 2723, 2842, 2946, 3036, 3111, 3172, 3218, 3249, 3265, 3267, 3254, 3225, 3182, 3125, 3052, 2965, 2863, 2747, 2617, 2473, 2314, 2142, 1956, 1756, 1542, 1313, 1070, 808, 523, 183, -241, -371, -428, -442, -427, -391, -339, -277, -209, -140, -77, -25]  # coefficient 2 of each segment, Q2.13
COEFF1 = [-98, -167, -249, -343, -446, -555, -669, -783, -894, -994, -1051, -960, -826, -663, -479, -277, -58, 174, 419, 674, 939, 1212, 1493, 1781, 2074, 2372, 2675, 2980, 3288, 3598, 3909, 4221, 4532, 4842, 5151, 5457, 5760, 6059, 6353, 6642, 6924, 7199, 7466, 7724, 7970, 8205, 8426, 8632, 8821, 8988, 9128, 9231, 9203, 9107, 8997, 8883, 8769, 8659, 8555, 8459, 8374, 8302, 8246, 8208]  # coefficient 1 of each segment, Q2.13
COEFF0 = [-33, -61, -98, -145, -202, -270, -350, -444, -557, -698, -965, -1138, -1237, -1306, -1352, -1380, -1392, -1388, -1370, -1339, -1294, -1235, -1164, -1079, -982, -871, -747, -610, -458, -294, -114, 79, 288, 513, 753, 1011, 1286, 1579, 1893, 2227, 2584, 2965, 3374, 3812, 4285, 4797, 5355, 5971, 6661, 7454, 8415, 9774, 12270, 13686, 14915, 16080, 17231, 18403, 19629, 20951, 22425, 24154, 26349, 29628]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = -11402  # bound -2.7837360348106985, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -10663  # bound -2.603324098640256, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -10013  # bound -2.444694406662616, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -9421  # bound -2.3000543456007163, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -8865  # bound -2.1642778813711563, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -8329  # bound -2.033371676536631, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -7797  # bound -1.903459975745405, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -7248  # bound -1.769429420045789, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -6638  # bound -1.6206767523540824, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -5584  # bound -1.3632554547055382, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -4888  # bound -1.193241393102616, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -4433  # bound -1.082184402525893, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -4057  # bound -0.9905032971677057, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -3727  # bound -0.9098222267147807, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -3426  # bound -0.8364820085867605, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -3148  # bound -0.7684643727003128, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -2886  # bound -0.7045051883700691, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -2637  # bound -0.64374478262577, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -2398  # bound -0.5855633959120735, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -2169  # bound -0.5294938795100023, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -1946  # bound -0.47517143678441903, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -1730  # bound -0.422302573821612, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -1518  # bound -0.3706450719815846, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -1311  # bound -0.3199942836870806, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -1107  # bound -0.2701736633693652, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -905  # bound -0.22102776424584553, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -706  # bound -0.17241702082081417, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -509  # bound -0.12421370627357704, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -313  # bound -0.07629865161251358, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -117  # bound -0.028558536485257975, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 78  # bound 0.01911651196440711, Q8.12
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 274  # bound 0.06683509155296627, Q8.12
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 470  # bound 0.1147066465251979, Q8.12
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 667  # bound 0.16284364416308825, Q8.12
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 866  # bound 0.21136388194761122, Q8.12
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 1067  # bound 0.26039315934687823, Q8.12
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 1270  # bound 0.3100684012849672, Q8.12
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 1477  # bound 0.360541542161541, Q8.12
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 1687  # bound 0.411984469247793, Q8.12
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 1903  # bound 0.46459557907465643, Q8.12
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 2124  # bound 0.5186087498954891, Q8.12
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 2352  # bound 0.574305968707979, Q8.12
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 2589  # bound 0.6320359055275953, Q8.12
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 2835  # bound 0.6922421765216193, Q8.12
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 3095  # bound 0.7555090199999588, Q8.12
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 3370  # bound 0.8226387945370177, Q8.12
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 3665  # bound 0.8947962388321155, Q8.12
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 3989  # bound 0.9738059941195853, Q8.12
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 4354  # bound 1.0628765675267968, Q8.12
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 4788  # bound 1.1689166403920594, Q8.12
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 5394  # bound 1.3168197537435344, Q8.12
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 6501  # bound 1.5871004563984072, Q8.12
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 7134  # bound 1.7416988007626109, Q8.12
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 7690  # bound 1.877460339828752, Q8.12
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 8224  # bound 2.007704853972336, Q8.12
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 8758  # bound 2.1380922724395, Q8.12
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 9309  # bound 2.272605077701084, Q8.12
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 9892  # bound 2.415135400845317, Q8.12
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 10529  # bound 2.570492053903539, Q8.12
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 11247  # bound 2.7457589846870096, Q8.12
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 12096  # bound 2.953177995102527, Q8.12
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 13183  # bound 3.218469142997103, Q8.12
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 14816  # bound 3.617226664315005, Q8.12
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 12, r_const, 12)  # exact subtract
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_acc = _requant(r_acc, 12, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into output Q8.12
    r_bound = -12288  # bound -3.0, Q8.12
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.12
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 20480  # bound 5.0, Q8.12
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841552734375), (-1.0, -0.158447265625), (0.1234, 0.06787109375), (-0.1234, -0.055419921875), (3.99, 3.989990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759033203125), (4.95306692733266, 4.95361328125), (1.2796293092061584, 1.151123046875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.366455078125), (5.220869085453218, 5.220947265625), (3.790242649458385, 3.7900390625), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.3583984375), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.019287109375), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005859375), (1.766274138891001, 1.697998046875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
