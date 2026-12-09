"""GELU unit as a PyTorch function, generated from gelu_16b_a52269ed5d.json.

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

SEG_START128 = [-6144, -5701, -5331, -5006, -4710, -4431, -4163, -3897, -3622, -3317, -2787, -2441, -2214, -2027, -1862, -1711, -1572, -1441, -1317, -1197, -1083, -971, -863, -757, -653, -551, -451, -351, -252, -154, -56, 42, 139, 237, 336, 436, 536, 638, 741, 847, 955, 1066, 1180, 1298, 1422, 1552, 1690, 1838, 2001, 2184, 2404, 2714, 3265, 3579, 3856, 4123, 4391, 4667, 4960, 5280, 5642, 6071, 6623, 7463]  # per-segment start, Q8.11
COEFF4 = [-32, -21, 0, 31, 68, 112, 159, 208, 255, 296, 286, 241, 188, 130, 70, 8, -52, -112, -170, -225, -277, -325, -369, -409, -444, -474, -499, -518, -533, -541, -545, -542, -534, -521, -502, -478, -448, -414, -375, -332, -284, -233, -178, -121, -61, -1, 60, 121, 179, 233, 280, 298, 261, 215, 167, 119, 75, 36, 4, -18, -31, -32, -22, 0]  # coefficient 4 of each segment, Q2.13
COEFF3 = [-91, -119, -135, -135, -117, -80, -21, 62, 173, 323, 633, 825, 931, 1000, 1042, 1062, 1064, 1050, 1023, 983, 933, 873, 804, 727, 645, 556, 463, 366, 266, 163, 60, -44, -148, -250, -351, -448, -542, -632, -716, -793, -863, -924, -977, -1018, -1047, -1063, -1063, -1046, -1008, -944, -845, -673, -353, -193, -76, 10, 72, 113, 133, 135, 122, 95, 58, 1]  # coefficient 3 of each segment, Q2.13
COEFF2 = [-127, -195, -264, -327, -382, -422, -441, -433, -386, -274, 95, 465, 757, 1022, 1269, 1500, 1717, 1920, 2109, 2284, 2445, 2592, 2725, 2844, 2948, 3038, 3113, 3173, 3219, 3250, 3266, 3267, 3253, 3224, 3181, 3123, 3050, 2962, 2860, 2744, 2613, 2468, 2309, 2136, 1949, 1748, 1534, 1305, 1060, 798, 511, 166, -248, -374, -429, -442, -426, -389, -336, -274, -206, -137, -74, -4]  # coefficient 2 of each segment, Q2.13
COEFF1 = [-98, -167, -250, -343, -446, -556, -669, -784, -895, -995, -1051, -959, -824, -662, -477, -274, -55, 177, 422, 678, 943, 1217, 1498, 1786, 2080, 2378, 2681, 2987, 3295, 3605, 3917, 4229, 4540, 4850, 5159, 5466, 5769, 6068, 6362, 6651, 6933, 7208, 7475, 7732, 7979, 8213, 8434, 8640, 8827, 8994, 9133, 9234, 9200, 9103, 8993, 8878, 8765, 8654, 8550, 8455, 8371, 8299, 8244, 8199]  # coefficient 1 of each segment, Q2.13
COEFF0 = [-33, -61, -99, -145, -202, -270, -350, -445, -558, -699, -967, -1139, -1238, -1307, -1353, -1381, -1392, -1388, -1370, -1338, -1293, -1234, -1162, -1078, -980, -869, -744, -606, -455, -290, -110, 84, 294, 519, 760, 1018, 1294, 1588, 1902, 2237, 2595, 2978, 3388, 3828, 4302, 4816, 5376, 5995, 6688, 7487, 8458, 9850, 12336, 13739, 14965, 16129, 17281, 18456, 19687, 21015, 22500, 24246, 26474, 29848]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.11) -> result codes (Q8.11)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 11, 11, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.11
    r_bound = -5701  # bound -2.7835417277478625, Q8.11
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -5331  # bound -2.603026186861457, Q8.11
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -5006  # bound -2.4443097778820837, Q8.11
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -4710  # bound -2.299589515783844, Q8.11
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -4431  # bound -2.1637321905087528, Q8.11
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -4163  # bound -2.0327372057644295, Q8.11
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -3897  # bound -1.902717632144672, Q8.11
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -3622  # bound -1.768534762430451, Q8.11
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -3317  # bound -1.6194882968509532, Q8.11
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -2787  # bound -1.3610022391335779, Q8.11
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -2441  # bound -1.19213103516438, Q8.11
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -2214  # bound -1.081237532930357, Q8.11
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -2027  # bound -0.989622216714302, Q8.11
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -1862  # bound -0.9089720328094099, Q8.11
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -1711  # bound -0.8356452540945823, Q8.11
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -1572  # bound -0.7676310306158712, Q8.11
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -1441  # bound -0.7036686405179886, Q8.11
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -1317  # bound -0.6429003958850765, Q8.11
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -1197  # bound -0.5847075771892293, Q8.11
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -1083  # bound -0.5286238495968504, Q8.11
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -971  # bound -0.47428476535960556, Q8.11
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -863  # bound -0.4213971518144109, Q8.11
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -757  # bound -0.36971893067478556, Q8.11
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -653  # bound -0.3190455762724147, Q8.11
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -551  # bound -0.26920056277461113, Q8.11
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -451  # bound -0.22002844410875705, Q8.11
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -351  # bound -0.1713895849275195, Q8.11
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -252  # bound -0.12315618556636346, Q8.11
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -154  # bound -0.07520893826368016, Q8.11
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -56  # bound -0.027434368625694587, Q8.11
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 42  # bound 0.020277604674265863, Q8.11
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 139  # bound 0.0680358283027309, Q8.11
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 237  # bound 0.11595004709952723, Q8.11
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 336  # bound 0.16413310282196888, Q8.11
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 436  # bound 0.2127032492653436, Q8.11
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 536  # bound 0.2617868220104262, Q8.11
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 638  # bound 0.3115214568272098, Q8.11
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 741  # bound 0.3620598949206844, Q8.11
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 847  # bound 0.4135751572884138, Q8.11
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 955  # bound 0.466267028757926, Q8.11
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 1066  # bound 0.5203711713963971, Q8.11
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 1180  # bound 0.5761720813507456, Q8.11
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 1298  # bound 0.6340217942032595, Q8.11
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 1422  # bound 0.694368839844759, Q8.11
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 1552  # bound 0.7578047158993904, Q8.11
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 1690  # bound 0.825143426899676, Q8.11
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 1838  # bound 0.8975695148333058, Q8.11
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 2001  # bound 0.9769456983057516, Q8.11
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 2184  # bound 1.0665667433947552, Q8.11
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 2404  # bound 1.1736097467928357, Q8.11
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 2714  # bound 1.3250652377281584, Q8.11
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 3265  # bound 1.5941912399732134, Q8.11
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 3579  # bound 1.747554709226716, Q8.11
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 3856  # bound 1.8830225572284403, Q8.11
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 4123  # bound 2.0132801656265245, Q8.11
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 4391  # bound 2.1438704097578625, Q8.11
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 4667  # bound 2.278757426361054, Q8.11
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 4960  # bound 2.4218620393458186, Q8.11
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 5280  # bound 2.578072168776799, Q8.11
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 5642  # bound 2.754643100912269, Q8.11
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 6071  # bound 2.96421622705876, Q8.11
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 6623  # bound 3.2336716930803964, Q8.11
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 7463  # bound 3.644023188572787, Q8.11
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 11, r_const, 11)  # exact subtract
    r_x = _requant(r_x, 11, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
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
    r_bound = -6144  # bound -3.0, Q8.11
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.84130859375), (-1.0, -0.158203125), (0.1234, 0.068359375), (-0.1234, -0.05517578125), (3.99, 3.990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7587890625), (4.95306692733266, 4.953125), (1.2796293092061584, 1.1513671875), (2.7539587318079803, 2.74609375), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.22021484375), (3.790242649458385, 3.78955078125), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.74755859375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.35791015625), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005859375), (1.766274138891001, 1.69775390625), (-256.0, 0.0), (255.99951171875, 255.99951171875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
