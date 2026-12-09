"""GELU unit as a PyTorch function, generated from gelu_16b_e92197e2ea.json.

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

SEG_START128 = [-10240, -7360, -6536, -5986, -5555, -5191, -4866, -4567, -4283, -4005, -3723, -3420, -3021, -2504, -2253, -2052, -1877, -1719, -1574, -1437, -1308, -1184, -1064, -949, -836, -726, -619, -513, -408, -305, -202, -100, 2, 105, 207, 310, 413, 518, 624, 732, 842, 954, 1070, 1190, 1314, 1444, 1581, 1727, 1885, 2061, 2264, 2518, 3049, 3436, 3738, 4019, 4297, 4581, 4881, 5207, 5575, 6009, 6567, 7415]  # per-segment start, Q8.11
COEFF5 = [-2, -7, -2, 9, 24, 39, 54, 66, 73, 73, 64, 38, -19, -80, -116, -144, -164, -179, -189, -193, -194, -190, -183, -172, -159, -143, -124, -104, -82, -60, -36, -12, 13, 37, 61, 84, 105, 125, 143, 159, 173, 183, 190, 194, 193, 188, 179, 164, 143, 115, 78, 16, -40, -65, -74, -73, -65, -53, -39, -23, -9, 2, 7, 0]  # coefficient 5 of each segment, Q2.13
COEFF4 = [3, -17, -32, -34, -24, -3, 28, 68, 114, 164, 215, 265, 308, 276, 225, 168, 106, 42, -22, -85, -146, -205, -260, -312, -359, -401, -439, -471, -498, -519, -534, -542, -545, -542, -533, -518, -497, -470, -437, -399, -357, -309, -257, -202, -143, -81, -18, 46, 109, 171, 229, 286, 301, 261, 212, 161, 111, 66, 26, -4, -25, -34, -31, -1]  # coefficient 4 of each segment, Q2.13
COEFF3 = [-3, -27, -66, -101, -125, -135, -127, -98, -48, 28, 132, 273, 492, 790, 913, 990, 1036, 1059, 1062, 1048, 1019, 977, 922, 858, 784, 703, 615, 520, 421, 319, 213, 106, -3, -111, -218, -324, -426, -525, -619, -707, -788, -861, -925, -979, -1021, -1049, -1063, -1059, -1035, -987, -908, -784, -478, -265, -126, -23, 51, 100, 128, 135, 125, 100, 64, 6]  # coefficient 3 of each segment, Q2.13
COEFF2 = [1, -28, -82, -149, -221, -291, -354, -404, -435, -440, -409, -320, -97, 391, 705, 985, 1245, 1488, 1714, 1926, 2122, 2304, 2470, 2621, 2756, 2876, 2980, 3068, 3140, 3196, 3237, 3260, 3268, 3260, 3235, 3194, 3137, 3064, 2975, 2870, 2750, 2614, 2462, 2295, 2113, 1916, 1704, 1476, 1233, 972, 690, 374, -117, -326, -411, -441, -434, -402, -351, -288, -218, -146, -79, -13]  # coefficient 2 of each segment, Q2.13
COEFF1 = [0, -17, -58, -119, -196, -288, -390, -501, -618, -737, -855, -965, -1050, -985, -852, -686, -496, -286, -58, 185, 441, 709, 987, 1275, 1570, 1872, 2180, 2493, 2811, 3131, 3454, 3779, 4104, 4429, 4754, 5077, 5397, 5714, 6027, 6335, 6637, 6932, 7219, 7496, 7764, 8019, 8261, 8488, 8698, 8887, 9051, 9183, 9239, 9152, 9042, 8924, 8804, 8687, 8577, 8475, 8384, 8308, 8248, 8205]  # coefficient 1 of each segment, Q2.13
COEFF0 = [0, -5, -19, -42, -74, -117, -170, -235, -313, -405, -514, -649, -847, -1109, -1222, -1298, -1349, -1379, -1392, -1388, -1368, -1333, -1284, -1220, -1142, -1050, -944, -823, -687, -537, -372, -191, 5, 218, 447, 694, 959, 1243, 1547, 1872, 2220, 2593, 2993, 3423, 3885, 4386, 4931, 5529, 6194, 6949, 7837, 8972, 11363, 13101, 14442, 15675, 16878, 18093, 19357, 20714, 22226, 23998, 26251, 29656]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.11) -> result codes (Q8.11)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 11, 11, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.11
    r_bound = -7360  # bound -3.5938556259914343, Q8.11
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -6536  # bound -3.1912240819387967, Q8.11
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -5986  # bound -2.9228831470887853, Q8.11
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -5555  # bound -2.712608704204203, Q8.11
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -5191  # bound -2.534445326822764, Q8.11
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -4866  # bound -2.375985338224412, Q8.11
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -4567  # bound -2.2299652451339025, Q8.11
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -4283  # bound -2.0913174474466256, Q8.11
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -4005  # bound -1.9556912535927935, Q8.11
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -3723  # bound -1.8181034181682105, Q8.11
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -3420  # bound -1.6698855087265014, Q8.11
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -3021  # bound -1.4752728961545554, Q8.11
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -2504  # bound -1.2226041192166028, Q8.11
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -2253  # bound -1.1001295139508016, Q8.11
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -2052  # bound -1.0019730533308113, Q8.11
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -1877  # bound -0.9166417993920394, Q8.11
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -1719  # bound -0.8395927906308795, Q8.11
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -1574  # bound -0.7684332778782071, Q8.11
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -1437  # bound -0.7017047271575304, Q8.11
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -1308  # bound -0.6384332461771821, Q8.11
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -1184  # bound -0.5779255185810398, Q8.11
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -1064  # bound -0.5196639167743918, Q8.11
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -949  # bound -0.463246985949786, Q8.11
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -836  # bound -0.4083531892698937, Q8.11
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -726  # bound -0.3547180895632167, Q8.11
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -619  # bound -0.30211859997523166, Q8.11
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -513  # bound -0.2503621951287041, Q8.11
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -408  # bound -0.1992791411216815, Q8.11
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -305  # bound -0.14871655459419814, Q8.11
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -202  # bound -0.09853378954424559, Q8.11
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -100  # bound -0.04859878112370033, Q8.11
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 2  # bound 0.0012151573398268252, Q8.11
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 105  # bound 0.05103211374459568, Q8.11
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 207  # bound 0.10097624299958662, Q8.11
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 310  # bound 0.15117442319450125, Q8.11
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 413  # bound 0.20175906417633185, Q8.11
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 518  # bound 0.2528713151691503, Q8.11
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 624  # bound 0.30466477174243023, Q8.11
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 732  # bound 0.3573101319750765, Q8.11
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 842  # bound 0.41100120412362595, Q8.11
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 954  # bound 0.46596277027610516, Q8.11
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 1070  # bound 0.5224617831985232, Q8.11
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 1190  # bound 0.5808228941030534, Q8.11
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 1314  # bound 0.6414523284466571, Q8.11
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 1444  # bound 0.704874690060247, Q8.11
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 1581  # bound 0.7717940218496255, Q8.11
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 1727  # bound 0.8432019204366539, Q8.11
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 1885  # bound 0.9205890279128444, Q8.11
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 2061  # bound 1.006414125770488, Q8.11
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 2264  # bound 1.1053905299911393, Q8.11
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 2518  # bound 1.229707053439017, Q8.11
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 3049  # bound 1.488688169955795, Q8.11
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 3436  # bound 1.6776052889418307, Q8.11
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 3738  # bound 1.8249528896399105, Q8.11
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 4019  # bound 1.9622967004025185, Q8.11
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 4297  # bound 2.097966521478708, Q8.11
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 4581  # bound 2.236871571482729, Q8.11
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 4881  # bound 2.383369345649612, Q8.11
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 5207  # bound 2.542594830458871, Q8.11
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 5575  # bound 2.7219735130697753, Q8.11
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 6009  # bound 2.9343003277582347, Q8.11
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 6567  # bound 3.2066636731290603, Q8.11
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 7415  # bound 3.6205965952088084, Q8.11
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
    r_bound = -10240  # bound -5.0, Q8.11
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841796875), (-1.0, -0.158203125), (0.1234, 0.06787109375), (-0.1234, -0.0556640625), (3.99, 3.990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7587890625), (4.95306692733266, 4.95458984375), (1.2796293092061584, 1.15185546875), (2.7539587318079803, 2.74560546875), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.22265625), (3.790242649458385, 3.78955078125), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.748046875), (-3.892132552769292, 0.0), (4.3581470681986385, 4.35791015625), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.16357421875), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005859375), (1.766274138891001, 1.69775390625), (-256.0, 0.0), (255.99951171875, 255.99951171875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
