"""GELU unit as a PyTorch function, generated from gelu_20b_1d4bed0fec.json.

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

SEG_START128 = [-163840, -157184, -150528, -143872, -137216, -130560, -123904, -117248, -110592, -103936, -97280, -90624, -83968, -77312, -70656, -64000, -57344, -50688, -44032, -37376, -30720, -24064, -17408, -10752, -4096, 2560, 9216, 15872, 22528, 29184, 35840, 42496, 49152, 55808, 62464, 69120, 75776, 82432, 89088, 95744, 102400, 109056, 115712, 122368, 129024, 135680, 142336, 148992, 155648, 162304, 168960, 175616, 182272, 188928, 195584, 202240, 208896, 215552, 222208, 228864, 235520, 242176, 248832, 255488]  # per-segment start, Q8.15
COEFF5 = [-2, -4, -8, -15, -24, -36, -48, -56, -50, -19, 50, 162, 310, 464, 575, 577, 414, 67, -427, -961, -1385, -1549, -1363, -837, -92, 678, 1269, 1539, 1450, 1074, 551, 37, -350, -555, -587, -496, -347, -194, -72, 7, 46, 56, 51, 39, 26, 16, 9, 5, 3, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 5 of each segment, Q3.16
COEFF4 = [-2, -4, -8, -16, -31, -55, -91, -141, -199, -253, -275, -228, -65, 251, 729, 1324, 1925, 2360, 2436, 2000, 1009, -423, -2027, -3435, -4296, -4382, -3672, -2354, -763, 728, 1825, 2378, 2402, 2032, 1455, 851, 345, -5, -199, -268, -259, -211, -153, -102, -62, -36, -19, -10, -5, -2, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 4 of each segment, Q3.16
COEFF3 = [-2, -4, -9, -19, -39, -74, -133, -228, -365, -547, -758, -958, -1073, -994, -596, 233, 1543, 3270, 5203, 6993, 8212, 8456, 7478, 5281, 2163, -1347, -4613, -7066, -8346, -8376, -7354, -5656, -3717, -1915, -494, 448, 939, 1080, 999, 810, 595, 404, 255, 151, 85, 45, 22, 11, 5, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 3 of each segment, Q3.16
COEFF2 = [-1, -3, -7, -15, -32, -65, -126, -234, -413, -689, -1086, -1612, -2239, -2883, -3388, -3522, -3004, -1552, 1030, 4768, 9444, 14582, 19500, 23441, 25738, 25985, 24137, 20523, 15764, 10611, 5777, 1794, -1061, -2761, -3471, -3461, -3019, -2391, -1750, -1196, -769, -467, -268, -146, -76, -37, -18, -8, -3, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 2 of each segment, Q3.16
COEFF1 = [0, -1, -3, -7, -16, -35, -73, -144, -272, -492, -849, -1393, -2172, -3214, -4496, -5917, -7270, -8231, -8377, -7236, -4375, 500, 7443, 16211, 26266, 36845, 47094, 56216, 63613, 68971, 72279, 73781, 73890, 73076, 71781, 70353, 69027, 67925, 67086, 66492, 66097, 65850, 65703, 65621, 65578, 65555, 65545, 65540, 65537, 65537, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536]  # coefficient 1 of each segment, Q3.16
COEFF0 = [0, 0, -1, -2, -4, -9, -19, -41, -82, -157, -291, -515, -873, -1415, -2195, -3252, -4594, -6179, -7883, -9494, -10706, -11135, -10362, -7987, -3689, 2719, 11257, 21774, 33977, 47479, 61858, 76719, 91737, 106674, 121391, 135827, 149980, 163885, 177592, 191155, 204618, 218017, 231376, 244713, 258037, 271355, 284670, 297983, 311296, 324608, 337920, 351232, 364544, 377856, 391168, 404480, 417792, 431104, 444416, 457728, 471040, 484352, 497664, 510976]  # coefficient 0 of each segment, Q3.16


def _unit(r_x):
    """Input codes (Q8.15) -> result codes (Q8.15)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 15, 15, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.15
    r_bound = -157184  # bound -4.796875, Q8.15
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -150528  # bound -4.59375, Q8.15
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -143872  # bound -4.390625, Q8.15
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -137216  # bound -4.1875, Q8.15
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -130560  # bound -3.984375, Q8.15
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -123904  # bound -3.78125, Q8.15
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -117248  # bound -3.578125, Q8.15
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -110592  # bound -3.375, Q8.15
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -103936  # bound -3.171875, Q8.15
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -97280  # bound -2.96875, Q8.15
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -90624  # bound -2.765625, Q8.15
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -83968  # bound -2.5625, Q8.15
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -77312  # bound -2.359375, Q8.15
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -70656  # bound -2.15625, Q8.15
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -64000  # bound -1.953125, Q8.15
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -57344  # bound -1.75, Q8.15
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -50688  # bound -1.546875, Q8.15
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -44032  # bound -1.34375, Q8.15
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -37376  # bound -1.140625, Q8.15
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -30720  # bound -0.9375, Q8.15
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -24064  # bound -0.734375, Q8.15
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -17408  # bound -0.53125, Q8.15
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -10752  # bound -0.328125, Q8.15
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -4096  # bound -0.125, Q8.15
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 2560  # bound 0.078125, Q8.15
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 9216  # bound 0.28125, Q8.15
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 15872  # bound 0.484375, Q8.15
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 22528  # bound 0.6875, Q8.15
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 29184  # bound 0.890625, Q8.15
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 35840  # bound 1.09375, Q8.15
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 42496  # bound 1.296875, Q8.15
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 49152  # bound 1.5, Q8.15
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 55808  # bound 1.703125, Q8.15
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 62464  # bound 1.90625, Q8.15
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 69120  # bound 2.109375, Q8.15
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 75776  # bound 2.3125, Q8.15
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 82432  # bound 2.515625, Q8.15
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 89088  # bound 2.71875, Q8.15
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 95744  # bound 2.921875, Q8.15
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 102400  # bound 3.125, Q8.15
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 109056  # bound 3.328125, Q8.15
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 115712  # bound 3.53125, Q8.15
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 122368  # bound 3.734375, Q8.15
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 129024  # bound 3.9375, Q8.15
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 135680  # bound 4.140625, Q8.15
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 142336  # bound 4.34375, Q8.15
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 148992  # bound 4.546875, Q8.15
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 155648  # bound 4.75, Q8.15
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 162304  # bound 4.953125, Q8.15
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 168960  # bound 5.15625, Q8.15
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 175616  # bound 5.359375, Q8.15
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 182272  # bound 5.5625, Q8.15
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 188928  # bound 5.765625, Q8.15
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 195584  # bound 5.96875, Q8.15
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 202240  # bound 6.171875, Q8.15
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 208896  # bound 6.375, Q8.15
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 215552  # bound 6.578125, Q8.15
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 222208  # bound 6.78125, Q8.15
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 228864  # bound 6.984375, Q8.15
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 235520  # bound 7.1875, Q8.15
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 242176  # bound 7.390625, Q8.15
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 248832  # bound 7.59375, Q8.15
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 255488  # bound 7.796875, Q8.15
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 15, r_const, 15)  # exact subtract
    r_x = _requant(r_x, 15, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_acc = _requant(r_acc, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 16)  # exact add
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
    r_bound = -163840  # bound -5.0, Q8.15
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.84136962890625), (-1.0, -0.158660888671875), (0.1234, 0.067779541015625), (-0.1234, -0.055633544921875), (3.99, 3.9898681640625), (-3.99, -0.0001220703125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561187744140625), (-2.7625594348335563, -0.007904052734375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.758941650390625), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.36627197265625), (5.220869085453218, 5.220855712890625), (3.790242649458385, 3.78997802734375), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, -0.00018310546875), (4.3581470681986385, 4.358123779296875), (0.4975346429891001, 0.34356689453125), (-2.4034573135513826, -0.019500732421875), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.69793701171875), (-256.0, 0.0), (255.99996948242188, 255.99996948242188)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
