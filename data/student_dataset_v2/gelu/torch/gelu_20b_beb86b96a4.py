"""GELU unit as a PyTorch function, generated from gelu_20b_beb86b96a4.json.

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

SEG_START128 = [-327680, -235554, -209171, -191589, -177812, -166139, -155758, -146192, -137111, -128229, -119221, -109525, -96854, -80219, -72174, -65734, -60138, -55087, -50422, -46049, -41902, -37937, -34120, -30423, -26827, -23313, -19867, -16477, -13131, -9819, -6533, -3262, 0, 3262, 6533, 9819, 13131, 16477, 19867, 23313, 26827, 30423, 34120, 37937, 41902, 46049, 50422, 55087, 60138, 65734, 72174, 80219, 96854, 109525, 119221, 128229, 137111, 146192, 155758, 166139, 177812, 191589, 209171, 235554]  # per-segment start, Q8.16
COEFF5 = [-31, -110, -30, 146, 378, 628, 863, 1053, 1168, 1176, 1031, 617, -300, -1278, -1857, -2297, -2627, -2864, -3017, -3093, -3099, -3041, -2925, -2757, -2542, -2286, -1995, -1673, -1327, -962, -582, -195, 195, 582, 962, 1327, 1673, 1995, 2286, 2542, 2757, 2925, 3041, 3099, 3093, 3017, 2864, 2627, 2297, 1857, 1278, 300, -617, -1031, -1176, -1168, -1053, -863, -628, -378, -146, 30, 110, 31]  # coefficient 5 of each segment, Q2.17
COEFF4 = [53, -274, -505, -545, -389, -49, 452, 1086, 1821, 2619, 3438, 4239, 4930, 4415, 3614, 2693, 1707, 691, -331, -1339, -2319, -3258, -4144, -4970, -5727, -6410, -7011, -7528, -7955, -8291, -8532, -8677, -8726, -8677, -8532, -8290, -7955, -7527, -7011, -6409, -5727, -4969, -4143, -3256, -2317, -1337, -328, 695, 1713, 2701, 3631, 4550, 4836, 4201, 3427, 2612, 1816, 1082, 448, -52, -392, -546, -496, -167]  # coefficient 4 of each segment, Q2.17
COEFF3 = [-47, -437, -1054, -1612, -2001, -2155, -2025, -1576, -770, 431, 2092, 4345, 7826, 12614, 14586, 15825, 16576, 16946, 16997, 16774, 16312, 15637, 14775, 13747, 12573, 11272, 9862, 8358, 6777, 5136, 3449, 1732, 0, -1732, -3449, -5136, -6777, -8357, -9861, -11272, -12573, -13747, -14775, -15637, -16312, -16774, -16997, -16946, -16577, -15827, -14590, -12639, -7854, -4352, -2093, -431, 771, 1578, 2028, 2159, 2006, 1617, 1057, 367]  # coefficient 3 of each segment, Q2.17
COEFF2 = [11, -447, -1314, -2386, -3533, -4655, -5662, -6464, -6966, -7049, -6544, -5130, -1614, 6202, 11223, 15714, 19872, 23753, 27382, 30767, 33911, 36814, 39474, 41890, 44059, 45978, 47647, 49062, 50222, 51126, 51773, 52161, 52290, 52161, 51773, 51126, 50222, 49062, 47647, 45978, 44059, 41890, 39474, 36814, 33911, 30767, 27382, 23753, 19872, 15714, 11223, 6203, -1615, -5130, -6544, -7049, -6966, -6464, -5662, -4655, -3533, -2386, -1314, -427]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-2, -273, -931, -1904, -3139, -4595, -6231, -8006, -9874, -11785, -13669, -15421, -16790, -15781, -13657, -11016, -7980, -4618, -979, 2902, 6995, 11275, 15720, 20311, 25030, 29859, 34783, 39788, 44860, 49983, 55146, 60335, 65536, 70737, 75926, 81089, 86212, 91284, 96289, 101213, 106042, 110761, 115352, 119797, 124077, 128170, 132051, 135690, 139052, 142088, 144729, 146853, 147862, 146493, 144741, 142857, 140946, 139078, 137303, 135667, 134211, 132976, 132003, 131343]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, -77, -296, -663, -1185, -1868, -2721, -3757, -4994, -6462, -8213, -10370, -13505, -17723, -19543, -20762, -21578, -22068, -22270, -22208, -21897, -21346, -20562, -19547, -18304, -16833, -15135, -13206, -11046, -8650, -6014, -3133, 0, 3392, 7051, 10989, 15216, 19748, 24600, 29793, 35350, 41300, 47678, 54528, 61907, 69889, 78575, 88106, 98698, 110705, 124805, 142715, 180203, 208680, 230230, 249996, 269227, 288628, 308795, 330410, 354438, 382515, 418047, 471031]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -235554  # bound -3.5942674437908697, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -209171  # bound -3.1917026078062207, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -191589  # bound -2.9234150221963286, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -177812  # bound -2.713191083699091, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -166139  # bound -2.535079260934008, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -155758  # bound -2.3766749823091584, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -146192  # bound -2.2307182077888235, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -137111  # bound -2.0921463449793625, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -128229  # bound -1.9566182698672743, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -119221  # bound -1.8191726363461918, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -109525  # bound -1.6712146004161506, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -96854  # bound -1.4778800735929325, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -80219  # bound -1.2240447893214759, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -72174  # bound -1.1012830306655244, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -65734  # bound -1.0030170541706, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -60138  # bound -0.9176316167226468, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -55087  # bound -0.8405542732687076, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -50422  # bound -0.7693810351226392, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -46049  # bound -0.702648135734834, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -41902  # bound -0.6393787863317246, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -37937  # bound -0.5788780711298407, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -34120  # bound -0.5206273388532915, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -30423  # bound -0.46422441785689733, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -26827  # bound -0.40934747086138534, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -23313  # bound -0.35573170711494184, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -19867  # bound -0.3031539022487742, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -16477  # bound -0.25142148631321065, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -13131  # bound -0.20036470548720536, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -9819  # bound -0.14983072124121996, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -6533  # bound -0.09967898434140436, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -3262  # bound -0.049777573913364286, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 0  # bound 4.3025874746707715e-12, Q8.16
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 3262  # bound 0.049777573921980706, Q8.16
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 6533  # bound 0.09967898435005029, Q8.16
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 9819  # bound 0.1498307212499223, Q8.16
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 13131  # bound 0.2003647054959808, Q8.16
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 16477  # bound 0.2514214863220923, Q8.16
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 19867  # bound 0.30315390225778327, Q8.16
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 23313  # bound 0.35573170712410646, Q8.16
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 26827  # bound 0.40934747087075934, Q8.16
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 30423  # bound 0.4642244178665047, Q8.16
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 34120  # bound 0.5206273388632283, Q8.16
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 37937  # bound 0.5788780711400742, Q8.16
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 41902  # bound 0.6393787863423792, Q8.16
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 46049  # bound 0.7026481357460421, Q8.16
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 50422  # bound 0.7693810351345414, Q8.16
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 55087  # bound 0.8405542732813713, Q8.16
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 60138  # bound 0.9176316167365924, Q8.16
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 65734  # bound 1.0030170541863415, Q8.16
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 72174  # bound 1.1012830306839996, Q8.16
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 80219  # bound 1.2240447893467918, Q8.16
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 96854  # bound 1.4778800736021047, Q8.16
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 109525  # bound 1.6712146004217379, Q8.16
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 119221  # bound 1.8191726363512986, Q8.16
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 128229  # bound 1.956618269871748, Q8.16
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 137111  # bound 2.092146344983741, Q8.16
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 146192  # bound 2.2307182077938035, Q8.16
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 155758  # bound 2.376674982315318, Q8.16
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 166139  # bound 2.535079260939914, Q8.16
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 177812  # bound 2.713191083702629, Q8.16
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 191589  # bound 2.9234150222074566, Q8.16
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 209171  # bound 3.1917026078132467, Q8.16
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 235554  # bound 3.594267443827623, Q8.16
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_acc = _requant(r_acc, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -327680  # bound -5.0, Q8.16
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 327680  # bound 5.0, Q8.16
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841339111328125), (-1.0, -0.158660888671875), (0.1234, 0.0677642822265625), (-0.1234, -0.0556488037109375), (3.99, 3.9898834228515625), (-3.99, -9.1552734375e-05), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7589263916015625), (4.95306692733266, 4.9531707763671875), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.7458343505859375), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7899627685546875), (-5.967137997958223, 0.0), (4.288851319050831, 4.2888336181640625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7477874755859375), (-3.892132552769292, -0.000152587890625), (4.3581470681986385, 4.3581390380859375), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0059051513671875), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
