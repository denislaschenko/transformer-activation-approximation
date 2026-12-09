"""GELU unit as a PyTorch function, generated from gelu_20b_ae9cb8d27b.json.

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

SEG_START128 = [-262144, -252928, -243712, -234496, -225280, -216064, -206848, -197632, -188416, -179200, -169984, -160768, -151552, -142336, -133120, -123904, -114688, -105472, -96256, -87040, -77824, -68608, -59392, -50176, -40960, -31744, -22528, -13312, -4096, 5120, 14336, 23552, 32768, 41984, 51200, 60416, 69632, 78848, 88064, 97280, 106496, 115712, 124928, 134144, 143360, 152576, 161792, 171008, 180224, 189440, 198656, 207872, 217088, 226304, 235520, 244736, 253952, 263168, 272384, 281600, 290816, 300032, 309248, 318464]  # per-segment start, Q8.16
COEFF5 = [-33, -42, -50, -55, -55, -46, -22, 18, 80, 162, 262, 371, 475, 557, 594, 564, 452, 250, -36, -385, -760, -1111, -1386, -1535, -1522, -1335, -985, -510, 31, 567, 1031, 1364, 1532, 1526, 1361, 1075, 718, 345, 1, -277, -469, -571, -592, -550, -465, -359, -250, -152, -72, -13, 26, 47, 56, 55, 49, 41, 32, 24, 17, 12, 8, 5, 3, 2]  # coefficient 5 of each segment, Q3.16
COEFF4 = [-53, -77, -106, -141, -181, -220, -253, -270, -258, -203, -90, 94, 356, 692, 1087, 1508, 1910, 2233, 2413, 2390, 2119, 1582, 795, -188, -1277, -2357, -3304, -4002, -4362, -4338, -3934, -3200, -2231, -1144, -64, 899, 1657, 2161, 2401, 2397, 2198, 1863, 1457, 1038, 650, 322, 70, -105, -211, -260, -268, -249, -215, -176, -137, -102, -74, -51, -35, -23, -14, -9, -5, -3]  # coefficient 4 of each segment, Q3.16
COEFF3 = [-70, -107, -158, -228, -318, -430, -563, -709, -857, -985, -1066, -1064, -936, -641, -142, 587, 1545, 2707, 4009, 5355, 6619, 7657, 8324, 8495, 8086, 7069, 5483, 3435, 1089, -1353, -3676, -5681, -7210, -8162, -8506, -8275, -7561, -6491, -5211, -3863, -2571, -1429, -494, 209, 685, 959, 1071, 1062, 973, 841, 693, 548, 417, 307, 219, 152, 102, 67, 43, 26, 16, 9, 5, 3]  # coefficient 3 of each segment, Q3.16
COEFF2 = [-61, -98, -154, -234, -349, -506, -715, -983, -1314, -1703, -2139, -2592, -3019, -3359, -3532, -3446, -3004, -2113, -699, 1278, 3810, 6832, 10219, 13787, 17306, 20523, 23189, 25083, 26043, 25986, 24916, 22927, 20189, 16925, 13388, 9830, 6476, 3502, 1030, -883, -2236, -3074, -3471, -3523, -3328, -2975, -2542, -2089, -1658, -1274, -950, -689, -486, -334, -224, -146, -93, -58, -35, -21, -12, -7, -4, -2]  # coefficient 2 of each segment, Q3.16
COEFF1 = [-33, -55, -90, -144, -225, -344, -514, -752, -1073, -1496, -2036, -2701, -3491, -4391, -5365, -6353, -7270, -8001, -8409, -8341, -7638, -6152, -3761, -386, 3990, 9320, 15483, 22291, 29504, 36845, 44026, 50774, 56852, 62081, 66347, 69610, 71896, 73288, 73913, 73920, 73469, 72711, 71781, 70791, 69822, 68933, 68157, 67506, 66980, 66569, 66257, 66028, 65865, 65750, 65673, 65621, 65588, 65567, 65554, 65546, 65542, 65539, 65538, 65537]  # coefficient 1 of each segment, Q3.16
COEFF0 = [-8, -14, -24, -41, -66, -106, -165, -253, -381, -560, -807, -1138, -1572, -2125, -2811, -3635, -4594, -5671, -6829, -8014, -9146, -10125, -10833, -11137, -10895, -9970, -8234, -5585, -1946, 2719, 8409, 15081, 22658, 31031, 40073, 49644, 59605, 69823, 80181, 90582, 100950, 111231, 121391, 131416, 141302, 151057, 160695, 170232, 179687, 189076, 198414, 207715, 216988, 226241, 235482, 244713, 253938, 263160, 272380, 281598, 290815, 300031, 309248, 318464]  # coefficient 0 of each segment, Q3.16


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -252928  # bound -3.859375, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -243712  # bound -3.71875, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -234496  # bound -3.578125, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -225280  # bound -3.4375, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -216064  # bound -3.296875, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -206848  # bound -3.15625, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -197632  # bound -3.015625, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -188416  # bound -2.875, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -179200  # bound -2.734375, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -169984  # bound -2.59375, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -160768  # bound -2.453125, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -151552  # bound -2.3125, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -142336  # bound -2.171875, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -133120  # bound -2.03125, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -123904  # bound -1.890625, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -114688  # bound -1.75, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -105472  # bound -1.609375, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -96256  # bound -1.46875, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -87040  # bound -1.328125, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -77824  # bound -1.1875, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -68608  # bound -1.046875, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -59392  # bound -0.90625, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -50176  # bound -0.765625, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -40960  # bound -0.625, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -31744  # bound -0.484375, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -22528  # bound -0.34375, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -13312  # bound -0.203125, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -4096  # bound -0.0625, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 5120  # bound 0.078125, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 14336  # bound 0.21875, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 23552  # bound 0.359375, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 32768  # bound 0.5, Q8.16
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 41984  # bound 0.640625, Q8.16
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 51200  # bound 0.78125, Q8.16
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 60416  # bound 0.921875, Q8.16
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 69632  # bound 1.0625, Q8.16
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 78848  # bound 1.203125, Q8.16
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 88064  # bound 1.34375, Q8.16
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 97280  # bound 1.484375, Q8.16
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 106496  # bound 1.625, Q8.16
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 115712  # bound 1.765625, Q8.16
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 124928  # bound 1.90625, Q8.16
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 134144  # bound 2.046875, Q8.16
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 143360  # bound 2.1875, Q8.16
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 152576  # bound 2.328125, Q8.16
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 161792  # bound 2.46875, Q8.16
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 171008  # bound 2.609375, Q8.16
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 180224  # bound 2.75, Q8.16
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 189440  # bound 2.890625, Q8.16
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 198656  # bound 3.03125, Q8.16
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 207872  # bound 3.171875, Q8.16
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 217088  # bound 3.3125, Q8.16
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 226304  # bound 3.453125, Q8.16
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 235520  # bound 3.59375, Q8.16
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 244736  # bound 3.734375, Q8.16
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 253952  # bound 3.875, Q8.16
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 263168  # bound 4.015625, Q8.16
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 272384  # bound 4.15625, Q8.16
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 281600  # bound 4.296875, Q8.16
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 290816  # bound 4.4375, Q8.16
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 300032  # bound 4.578125, Q8.16
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 309248  # bound 4.71875, Q8.16
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 318464  # bound 4.859375, Q8.16
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_acc = _requant(r_acc, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -262144  # bound -4.0, Q8.16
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841339111328125), (-1.0, -0.158660888671875), (0.1234, 0.0677490234375), (-0.1234, -0.0556488037109375), (3.99, 3.9898681640625), (-3.99, -0.0001220703125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, -0.0079345703125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7589263916015625), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.789947509765625), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7477874755859375), (-3.892132552769292, -0.00018310546875), (4.3581470681986385, 4.3581390380859375), (0.4975346429891001, 0.3435821533203125), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0059051513671875), (1.766274138891001, 1.6979827880859375), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
