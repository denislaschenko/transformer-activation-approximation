"""GELU unit as a PyTorch function, generated from gelu_16b_98797d09a3.json.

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

SEG_START128 = [-16384, -13897, -12564, -11592, -10800, -10113, -9492, -8912, -8355, -7804, -7234, -6598, -5483, -4820, -4365, -3986, -3651, -3346, -3063, -2796, -2543, -2300, -2065, -1837, -1616, -1399, -1186, -976, -769, -564, -360, -158, 45, 247, 451, 655, 861, 1069, 1280, 1495, 1713, 1938, 2168, 2406, 2654, 2913, 3186, 3478, 3795, 4147, 4554, 5068, 6142, 6894, 7491, 8049, 8600, 9165, 9760, 10407, 11135, 11994, 13091, 14737]  # per-segment start, Q8.12
COEFF5 = [-6, -6, 2, 15, 30, 45, 59, 69, 74, 71, 58, 16, -48, -94, -126, -151, -170, -183, -191, -194, -193, -188, -180, -169, -155, -138, -120, -99, -77, -55, -31, -7, 17, 41, 65, 87, 109, 128, 146, 161, 174, 184, 191, 194, 193, 188, 178, 162, 141, 113, 76, 13, -42, -66, -74, -73, -65, -53, -39, -23, -9, 2, 7, 2]  # coefficient 5 of each segment, Q2.13
COEFF4 = [-5, -25, -34, -31, -17, 9, 43, 85, 133, 183, 234, 286, 301, 260, 207, 148, 86, 23, -41, -103, -163, -220, -274, -324, -370, -411, -447, -478, -503, -522, -536, -544, -545, -541, -531, -514, -492, -465, -432, -394, -350, -303, -251, -195, -137, -75, -13, 51, 114, 175, 232, 289, 300, 259, 211, 160, 111, 66, 27, -4, -25, -34, -31, -10]  # coefficient 4 of each segment, Q2.13
COEFF3 = [-9, -44, -82, -113, -131, -134, -118, -82, -22, 63, 178, 336, 657, 839, 942, 1008, 1046, 1062, 1060, 1041, 1008, 963, 906, 839, 764, 682, 592, 498, 399, 296, 191, 84, -24, -131, -237, -342, -443, -540, -633, -719, -799, -870, -932, -984, -1024, -1051, -1063, -1058, -1032, -983, -902, -776, -465, -260, -123, -22, 52, 100, 127, 135, 125, 100, 66, 22]  # coefficient 3 of each segment, Q2.13
COEFF2 = [-8, -49, -110, -179, -250, -318, -376, -419, -441, -434, -384, -265, 139, 503, 801, 1072, 1324, 1560, 1780, 1985, 2176, 2352, 2512, 2658, 2788, 2903, 3003, 3086, 3154, 3207, 3243, 3263, 3268, 3256, 3229, 3185, 3126, 3051, 2960, 2854, 2732, 2595, 2443, 2276, 2093, 1896, 1684, 1457, 1214, 954, 673, 357, -132, -330, -413, -441, -434, -402, -351, -289, -219, -148, -81, -26]  # coefficient 2 of each segment, Q2.13
COEFF1 = [-4, -32, -82, -150, -232, -327, -433, -546, -663, -782, -896, -999, -1046, -944, -800, -627, -431, -217, 14, 259, 517, 786, 1065, 1352, 1647, 1948, 2255, 2567, 2883, 3201, 3522, 3845, 4168, 4490, 4812, 5132, 5450, 5764, 6073, 6378, 6677, 6968, 7252, 7527, 7791, 8043, 8282, 8506, 8713, 8899, 9060, 9188, 9236, 9148, 9038, 8921, 8803, 8687, 8577, 8476, 8386, 8310, 8250, 8209]  # coefficient 1 of each segment, Q2.13
COEFF0 = [-1, -10, -27, -54, -90, -137, -194, -264, -346, -443, -560, -708, -991, -1153, -1251, -1317, -1361, -1385, -1392, -1384, -1360, -1321, -1268, -1201, -1120, -1025, -916, -792, -655, -502, -335, -153, 45, 259, 490, 738, 1004, 1289, 1594, 1920, 2269, 2642, 3043, 3473, 3935, 4436, 4982, 5580, 6246, 7003, 7895, 9041, 11464, 13152, 14477, 15700, 16893, 18098, 19353, 20699, 22197, 23947, 26164, 29470]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = -13897  # bound -3.3929210663679723, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -12564  # bound -3.0673852532843755, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -11592  # bound -2.8301260469289926, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -10800  # bound -2.6366752809279546, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -10113  # bound -2.4689045465785235, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -9492  # bound -2.3172695622113935, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -8912  # bound -2.1757542178340503, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -8355  # bound -2.03982402477497, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -7804  # bound -1.9051779708038608, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -7234  # bound -1.766170295729909, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -6598  # bound -1.610720476367664, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -5483  # bound -1.3386288651799165, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -4820  # bound -1.1767047425727728, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -4365  # bound -1.0655788568191482, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -3986  # bound -0.9731000646251292, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -3651  # bound -0.891413082427466, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -3346  # bound -0.8169858657264408, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -3063  # bound -0.7478422466490787, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -2796  # bound -0.6827334163308391, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -2543  # bound -0.6208047157846466, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -2300  # bound -0.5614367114203168, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -2065  # bound -0.504160376940704, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -1837  # bound -0.44860780892411845, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -1616  # bound -0.39448167558857977, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -1399  # bound -0.3415352639806574, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -1186  # bound -0.2895589946900666, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -976  # bound -0.23837085255647614, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -769  # bound -0.18780932384308646, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -564  # bound -0.13772810370992553, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -360  # bound -0.08799191671753089, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -158  # bound -0.03847306589320615, Q8.12
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 45  # bound 0.01095150262306818, Q8.12
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 247  # bound 0.06040286196785901, Q8.12
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 451  # bound 0.11000265088382077, Q8.12
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 655  # bound 0.15987563476809785, Q8.12
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 861  # bound 0.21015248973353962, Q8.12
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 1069  # bound 0.26097291549211643, Q8.12
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 1280  # bound 0.3124893700341462, Q8.12
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 1495  # bound 0.36487173193488176, Q8.12
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 1713  # bound 0.4183132392231572, Q8.12
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 1938  # bound 0.47303855022916436, Q8.12
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 2168  # bound 0.5293148282808404, Q8.12
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 2406  # bound 0.587467724330725, Q8.12
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 2654  # bound 0.647905398256269, Q8.12
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 2913  # bound 0.7111557706639584, Q8.12
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 3186  # bound 0.7779290312325025, Q8.12
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 3478  # bound 0.849228101430915, Q8.12
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 3795  # bound 0.926565740213839, Q8.12
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 4147  # bound 1.0124506352853373, Q8.12
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 4554  # bound 1.1117343293169402, Q8.12
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 5068  # bound 1.237234579435009, Q8.12
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 6142  # bound 1.499627938411311, Q8.12
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 6894  # bound 1.68314215813792, Q8.12
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 7491  # bound 1.8288232395490325, Q8.12
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 8049  # bound 1.9650027172983289, Q8.12
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 8600  # bound 2.099651183859778, Q8.12
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 9165  # bound 2.237539337392427, Q8.12
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 9760  # bound 2.3829249018841723, Q8.12
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 10407  # bound 2.540824842454841, Q8.12
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 11135  # bound 2.7184685568910134, Q8.12
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 11994  # bound 2.928233140953703, Q8.12
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 13091  # bound 3.1960322171999995, Q8.12
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 14737  # bound 3.597979529488055, Q8.12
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
    r_bound = -16384  # bound -4.0, Q8.12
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


_SELFTEST = [(0.0, 0.000244140625), (1.0, 0.84130859375), (-1.0, -0.158447265625), (0.1234, 0.067626953125), (-0.1234, -0.0556640625), (3.99, 3.989990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561279296875), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759033203125), (4.95306692733266, 4.953369140625), (1.2796293092061584, 1.151123046875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.365966796875), (5.220869085453218, 5.220947265625), (3.790242649458385, 3.7900390625), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.3583984375), (0.4975346429891001, 0.343505859375), (-2.4034573135513826, -0.019287109375), (-0.9277533456280986, -0.163818359375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.006103515625), (1.766274138891001, 1.6982421875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
