"""GELU unit as a PyTorch function, generated from gelu_20b_bf4693cf89.json.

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

SEG_START128 = [-163840, -117763, -104570, -95777, -88887, -83049, -77856, -73072, -68528, -64084, -59576, -54719, -48342, -40062, -36049, -32833, -30037, -27512, -25180, -22993, -20920, -18937, -17028, -15180, -13381, -11623, -9900, -8204, -6530, -4873, -3229, -1592, 40, 1672, 3309, 4954, 6611, 8286, 9983, 11708, 13468, 15269, 17120, 19032, 21019, 23097, 25290, 27630, 30166, 32978, 36221, 40295, 48781, 54972, 59800, 64301, 68746, 73298, 78098, 83316, 89194, 96151, 105076, 118640]  # per-segment start, Q8.15
COEFF5 = [-31, -110, -30, 147, 379, 629, 864, 1054, 1169, 1175, 1029, 611, -309, -1285, -1863, -2301, -2631, -2867, -3018, -3093, -3098, -3039, -2923, -2754, -2538, -2281, -1989, -1666, -1319, -953, -573, -186, 205, 592, 971, 1337, 1683, 2004, 2294, 2549, 2763, 2930, 3044, 3099, 3091, 3013, 2857, 2617, 2283, 1838, 1251, 260, -645, -1041, -1178, -1165, -1046, -853, -617, -367, -137, 37, 111, 1]  # coefficient 5 of each segment, Q2.17
COEFF4 = [54, -274, -505, -546, -389, -48, 454, 1089, 1825, 2625, 3445, 4247, 4936, 4409, 3605, 2682, 1695, 678, -345, -1354, -2334, -3272, -4159, -4984, -5741, -6422, -7022, -7537, -7963, -8297, -8536, -8680, -8726, -8675, -8527, -8283, -7944, -7514, -6995, -6390, -5705, -4945, -4116, -3226, -2285, -1303, -292, 732, 1750, 2738, 3666, 4586, 4817, 4172, 3394, 2578, 1782, 1052, 423, -72, -403, -548, -489, -14]  # coefficient 4 of each segment, Q2.17
COEFF3 = [-50, -438, -1054, -1613, -2002, -2155, -2024, -1572, -764, 441, 2106, 4366, 7875, 12639, 14602, 15836, 16583, 16948, 16996, 16769, 16303, 15625, 14759, 13728, 12551, 11246, 9833, 8326, 6743, 5099, 3410, 1691, -42, -1775, -3493, -5180, -6821, -8401, -9904, -11312, -12611, -13781, -14805, -15662, -16331, -16786, -17001, -16939, -16557, -15791, -14531, -12543, -7648, -4246, -2015, -372, 814, 1604, 2041, 2158, 1993, 1595, 1028, 69]  # coefficient 3 of each segment, Q2.17
COEFF2 = [14, -448, -1315, -2388, -3537, -4659, -5666, -6467, -6968, -7048, -6537, -5113, -1552, 6256, 11273, 15764, 19921, 23802, 27431, 30815, 33957, 36859, 39517, 41930, 44096, 46013, 47677, 49089, 50244, 51143, 51784, 52167, 52290, 52154, 51759, 51105, 50194, 49026, 47602, 45925, 43996, 41818, 39393, 36723, 33810, 30655, 27259, 23619, 19725, 15553, 11043, 5990, -1866, -5213, -6579, -7056, -6952, -6435, -5621, -4607, -3481, -2333, -1267, -161]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-3, -273, -933, -1906, -3143, -4601, -6239, -8015, -9886, -11798, -13683, -15434, -16799, -15763, -13631, -10983, -7940, -4573, -927, 2960, 7059, 11345, 15797, 20393, 25117, 29952, 34882, 39892, 44969, 50097, 55265, 60458, 65663, 70868, 76060, 81226, 86352, 91426, 96432, 101358, 106188, 110906, 115496, 119940, 124217, 128307, 132183, 135816, 139169, 142194, 144820, 146922, 147825, 146427, 144665, 142777, 140865, 138998, 137227, 135598, 134150, 132924, 131965, 131243]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, -77, -296, -664, -1187, -1871, -2725, -3763, -5003, -6473, -8227, -10390, -13549, -17746, -19558, -20774, -21586, -22072, -22271, -22205, -21891, -21335, -20546, -19527, -18279, -16803, -15098, -13164, -10997, -8594, -5951, -3062, 80, 3481, 7150, 11098, 15337, 19881, 24746, 29953, 35526, 41493, 47890, 54762, 62165, 70175, 78893, 88465, 99109, 111188, 125399, 143547, 181801, 209616, 231066, 250807, 270048, 289483, 309713, 331429, 355617, 383962, 420022, 474494]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.15) -> result codes (Q8.15)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 15, 15, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.15
    r_bound = -117763  # bound -3.5938556259914343, Q8.15
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -104570  # bound -3.1912240819387967, Q8.15
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -95777  # bound -2.9228831470887853, Q8.15
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -88887  # bound -2.712608704204203, Q8.15
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -83049  # bound -2.534445326822764, Q8.15
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -77856  # bound -2.375985338224412, Q8.15
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -73072  # bound -2.2299652451339025, Q8.15
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -68528  # bound -2.0913174474466256, Q8.15
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -64084  # bound -1.9556912535927935, Q8.15
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -59576  # bound -1.8181034181682105, Q8.15
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -54719  # bound -1.6698855087265014, Q8.15
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -48342  # bound -1.4752728961545554, Q8.15
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -40062  # bound -1.2226041192166028, Q8.15
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -36049  # bound -1.1001295139508016, Q8.15
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -32833  # bound -1.0019730533308113, Q8.15
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -30037  # bound -0.9166417993920394, Q8.15
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -27512  # bound -0.8395927906308795, Q8.15
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -25180  # bound -0.7684332778782071, Q8.15
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -22993  # bound -0.7017047271575304, Q8.15
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -20920  # bound -0.6384332461771821, Q8.15
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -18937  # bound -0.5779255185810398, Q8.15
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -17028  # bound -0.5196639167743918, Q8.15
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -15180  # bound -0.463246985949786, Q8.15
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -13381  # bound -0.4083531892698937, Q8.15
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -11623  # bound -0.3547180895632167, Q8.15
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -9900  # bound -0.30211859997523166, Q8.15
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -8204  # bound -0.2503621951287041, Q8.15
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -6530  # bound -0.1992791411216815, Q8.15
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -4873  # bound -0.14871655459419814, Q8.15
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -3229  # bound -0.09853378954424559, Q8.15
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -1592  # bound -0.04859878112370033, Q8.15
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 40  # bound 0.0012151573398268252, Q8.15
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 1672  # bound 0.05103211374459568, Q8.15
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 3309  # bound 0.10097624299958662, Q8.15
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 4954  # bound 0.15117442319450125, Q8.15
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 6611  # bound 0.20175906417633185, Q8.15
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 8286  # bound 0.2528713151691503, Q8.15
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 9983  # bound 0.30466477174243023, Q8.15
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 11708  # bound 0.3573101319750765, Q8.15
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 13468  # bound 0.41100120412362595, Q8.15
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 15269  # bound 0.46596277027610516, Q8.15
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 17120  # bound 0.5224617831985232, Q8.15
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 19032  # bound 0.5808228941030534, Q8.15
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 21019  # bound 0.6414523284466571, Q8.15
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 23097  # bound 0.704874690060247, Q8.15
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 25290  # bound 0.7717940218496255, Q8.15
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 27630  # bound 0.8432019204366539, Q8.15
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 30166  # bound 0.9205890279128444, Q8.15
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 32978  # bound 1.006414125770488, Q8.15
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 36221  # bound 1.1053905299911393, Q8.15
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 40295  # bound 1.229707053439017, Q8.15
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 48781  # bound 1.488688169955795, Q8.15
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 54972  # bound 1.6776052889418307, Q8.15
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 59800  # bound 1.8249528896399105, Q8.15
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 64301  # bound 1.9622967004025185, Q8.15
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 68746  # bound 2.097966521478708, Q8.15
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 73298  # bound 2.236871571482729, Q8.15
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 78098  # bound 2.383369345649612, Q8.15
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 83316  # bound 2.542594830458871, Q8.15
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 89194  # bound 2.7219735130697753, Q8.15
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 96151  # bound 2.9343003277582347, Q8.15
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 105076  # bound 3.2066636731290603, Q8.15
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 118640  # bound 3.6205965952088084, Q8.15
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 15, r_const, 15)  # exact subtract
    r_x = _requant(r_x, 15, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841339111328125), (-1.0, -0.15863037109375), (0.1234, 0.067779541015625), (-0.1234, -0.055633544921875), (3.99, 3.989837646484375), (-3.99, -9.1552734375e-05), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611572265625), (-2.7625594348335563, -0.007904052734375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7589111328125), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.366302490234375), (5.220869085453218, 5.220794677734375), (3.790242649458385, 3.789947509765625), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747772216796875), (-3.892132552769292, -0.0001220703125), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.34356689453125), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.163970947265625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005889892578125), (1.766274138891001, 1.69793701171875), (-256.0, 0.0), (255.99996948242188, 255.99996948242188)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
