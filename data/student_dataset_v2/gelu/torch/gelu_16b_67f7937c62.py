"""GELU unit as a PyTorch function, generated from gelu_16b_67f7937c62.json.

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

SEG_START128 = [-12288, -11402, -10662, -10012, -9419, -8863, -8326, -7794, -7244, -6634, -5575, -4883, -4429, -4054, -3723, -3423, -3144, -2882, -2633, -2395, -2165, -1943, -1726, -1514, -1307, -1103, -901, -702, -504, -308, -112, 83, 279, 475, 672, 871, 1072, 1276, 1483, 1694, 1910, 2131, 2360, 2597, 2844, 3104, 3380, 3676, 4001, 4368, 4807, 5427, 6530, 7158, 7713, 8246, 8781, 9334, 9920, 10560, 11283, 12141, 13245, 14925]  # per-segment start, Q8.12
COEFF4 = [-32, -21, 0, 31, 68, 112, 159, 208, 254, 296, 286, 241, 187, 130, 70, 8, -52, -112, -170, -225, -277, -325, -369, -409, -444, -474, -499, -518, -533, -541, -545, -542, -534, -521, -502, -478, -448, -414, -375, -332, -284, -233, -178, -121, -62, -1, 60, 121, 179, 233, 280, 298, 261, 215, 167, 119, 75, 36, 4, -18, -31, -32, -22, -1]  # coefficient 4 of each segment, Q2.13
COEFF3 = [-91, -119, -135, -135, -117, -80, -21, 62, 173, 323, 633, 825, 931, 1000, 1041, 1062, 1064, 1050, 1023, 983, 933, 873, 804, 727, 645, 556, 463, 366, 266, 163, 60, -44, -148, -250, -351, -448, -542, -632, -715, -793, -863, -924, -976, -1018, -1047, -1063, -1063, -1046, -1008, -944, -845, -673, -353, -193, -76, 10, 72, 113, 133, 135, 122, 95, 59, 6]  # coefficient 3 of each segment, Q2.13
COEFF2 = [-127, -195, -264, -327, -382, -422, -441, -433, -386, -274, 95, 465, 757, 1022, 1269, 1500, 1717, 1920, 2109, 2284, 2445, 2592, 2725, 2844, 2948, 3038, 3113, 3173, 3219, 3250, 3266, 3267, 3253, 3224, 3181, 3123, 3050, 2962, 2860, 2744, 2613, 2468, 2309, 2136, 1949, 1748, 1534, 1305, 1060, 798, 511, 166, -248, -374, -429, -442, -426, -389, -336, -274, -206, -137, -74, -14]  # coefficient 2 of each segment, Q2.13
COEFF1 = [-98, -167, -250, -343, -446, -556, -669, -784, -895, -995, -1051, -959, -824, -662, -477, -274, -55, 177, 422, 678, 943, 1217, 1498, 1786, 2080, 2378, 2681, 2987, 3295, 3605, 3917, 4228, 4540, 4850, 5159, 5465, 5769, 6068, 6362, 6651, 6933, 7208, 7475, 7732, 7978, 8213, 8434, 8640, 8827, 8993, 9133, 9234, 9200, 9103, 8993, 8879, 8765, 8654, 8550, 8455, 8371, 8299, 8244, 8204]  # coefficient 1 of each segment, Q2.13
COEFF0 = [-33, -61, -99, -145, -202, -270, -350, -445, -558, -699, -967, -1139, -1238, -1307, -1353, -1381, -1392, -1388, -1370, -1338, -1293, -1234, -1162, -1078, -980, -869, -744, -607, -455, -290, -110, 84, 294, 519, 760, 1018, 1294, 1588, 1902, 2237, 2595, 2978, 3388, 3828, 4302, 4815, 5376, 5994, 6688, 7487, 8457, 9849, 12335, 13739, 14965, 16129, 17281, 18455, 19686, 21014, 22499, 24245, 26473, 29846]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = -11402  # bound -2.7835714351882324, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -10662  # bound -2.6030530211453855, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -10012  # bound -2.4443350185647965, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -9419  # bound -2.2996139594289313, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -8863  # bound -2.1637564946588377, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -8326  # bound -2.032761979405288, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -7794  # bound -1.90274365747892, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -7244  # bound -1.7685634537513633, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -6634  # bound -1.6195236706656195, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -5575  # bound -1.3610318149458656, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -4883  # bound -1.1921452780800537, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -4429  # bound -1.0812494561297417, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -4054  # bound -0.9896332167117583, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -3723  # bound -0.9089824165438968, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -3423  # bound -0.835655413057386, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -3144  # bound -0.7676410162565165, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -2882  # bound -0.703678548510558, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -2633  # bound -0.64291028953209, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -2395  # bound -0.5847175634422331, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -2165  # bound -0.5286338967380039, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -1943  # bound -0.4742949335151486, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -1726  # bound -0.4214074746671747, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -1514  # bound -0.3697294405297005, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -1307  # bound -0.3190562880230283, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -1103  # bound -0.2692115094157935, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -901  # bound -0.2200396286071423, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -702  # bound -0.1714010477480256, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -504  # bound -0.12316793277100592, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -308  # bound -0.07522100720421956, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -112  # bound -0.027446775467290775, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 83  # bound 0.020264828243441894, Q8.12
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 279  # bound 0.06802265159061804, Q8.12
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 475  # bound 0.11593644347603814, Q8.12
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 672  # bound 0.16411903180524653, Q8.12
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 871  # bound 0.21268866004660747, Q8.12
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 1072  # bound 0.2617716864604466, Q8.12
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 1276  # bound 0.31150569843789266, Q8.12
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 1483  # bound 0.3620434831203097, Q8.12
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 1694  # bound 0.4135579852781412, Q8.12
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 1910  # bound 0.46624900087858984, Q8.12
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 2131  # bound 0.5203521936772741, Q8.12
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 2360  # bound 0.5761520251558355, Q8.12
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 2597  # bound 0.6340004672825511, Q8.12
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 2844  # bound 0.6943460643565896, Q8.12
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 3104  # bound 0.7577801352738419, Q8.12
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 3380  # bound 0.8251166575323824, Q8.12
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 3676  # bound 0.8975399546508095, Q8.12
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 4001  # bound 0.9769122388294289, Q8.12
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 4368  # bound 1.0665273776509456, Q8.12
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 4807  # bound 1.173559669500604, Q8.12
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 5427  # bound 1.324975763640432, Q8.12
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 6530  # bound 1.5941341221844587, Q8.12
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 7158  # bound 1.7475070482314565, Q8.12
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 7713  # bound 1.882977024052132, Q8.12
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 8246  # bound 2.0132342975043116, Q8.12
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 8781  # bound 2.1438226447815207, Q8.12
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 9334  # bound 2.278706358830313, Q8.12
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 9920  # bound 2.4218059825107545, Q8.12
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 10560  # bound 2.5780087572333783, Q8.12
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 11283  # bound 2.754568468823186, Q8.12
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 12141  # bound 2.96412303706315, Q8.12
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 13245  # bound 3.2335425408144425, Q8.12
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 14925  # bound 3.6437926212905585, Q8.12
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 12, r_const, 12)  # exact subtract
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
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
    r_bound = 24576  # bound 6.0, Q8.12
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841552734375), (-1.0, -0.15869140625), (0.1234, 0.06787109375), (-0.1234, -0.055419921875), (3.99, 3.98974609375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561279296875), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759033203125), (4.95306692733266, 4.953369140625), (1.2796293092061584, 1.151123046875), (2.7539587318079803, 2.74560546875), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.2216796875), (3.790242649458385, 3.7900390625), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.35791015625), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.019287109375), (-0.9277533456280986, -0.163818359375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00634765625), (1.766274138891001, 1.697998046875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
