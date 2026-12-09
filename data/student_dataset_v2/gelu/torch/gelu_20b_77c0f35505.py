"""GELU unit as a PyTorch function, generated from gelu_20b_77c0f35505.json.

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

SEG_START128 = [-524288, -237280, -210136, -192278, -178357, -166597, -156157, -146552, -137443, -128545, -119535, -109862, -97412, -80499, -72370, -65891, -60269, -55199, -50520, -46134, -41978, -38004, -34178, -30474, -26871, -23351, -19899, -16503, -13152, -9835, -6543, -3267, 0, 3267, 6543, 9835, 13152, 16503, 19899, 23351, 26871, 30474, 34178, 38004, 41978, 46134, 50520, 55199, 60269, 65891, 72371, 80500, 97411, 109862, 119534, 128545, 137443, 146551, 156157, 166596, 178357, 192277, 210135, 237278]  # per-segment start, Q8.16
COEFF5 = [-1, -111, -37, 137, 368, 618, 854, 1047, 1166, 1178, 1039, 639, -269, -1258, -1844, -2287, -2621, -2860, -3014, -3092, -3099, -3042, -2927, -2760, -2545, -2289, -1998, -1676, -1329, -963, -583, -195, 195, 583, 963, 1329, 1676, 1998, 2289, 2545, 2760, 2927, 3042, 3099, 3092, 3014, 2860, 2621, 2287, 1844, 1258, 269, -639, -1039, -1178, -1166, -1047, -854, -618, -368, -137, 37, 111, 9]  # coefficient 5 of each segment, Q2.17
COEFF4 = [9, -259, -498, -548, -400, -67, 429, 1059, 1792, 2590, 3411, 4214, 4925, 4437, 3639, 2719, 1733, 715, -308, -1319, -2301, -3242, -4131, -4959, -5719, -6403, -7006, -7524, -7953, -8289, -8531, -8677, -8726, -8677, -8531, -8289, -7953, -7524, -7006, -6402, -5718, -4958, -4130, -3241, -2300, -1317, -306, 719, 1738, 2727, 3657, 4578, 4821, 4178, 3400, 2583, 1787, 1055, 425, -71, -403, -548, -489, -72]  # coefficient 4 of each segment, Q2.17
COEFF3 = [-27, -409, -1025, -1590, -1989, -2154, -2036, -1599, -807, 381, 2026, 4259, 7662, 12539, 14543, 15799, 16562, 16941, 16999, 16781, 16322, 15650, 14790, 13763, 12589, 11287, 9875, 8370, 6787, 5144, 3455, 1735, 0, -1734, -3454, -5143, -6787, -8369, -9875, -11287, -12588, -13762, -14789, -15650, -16322, -16781, -16999, -16942, -16564, -15801, -14547, -12567, -7692, -4266, -2028, -381, 808, 1602, 2040, 2158, 1994, 1595, 1029, 215]  # coefficient 3 of each segment, Q2.17
COEFF2 = [32, -414, -1268, -2335, -3483, -4610, -5624, -6438, -6954, -7055, -6573, -5197, -1812, 6040, 11092, 15601, 19772, 23666, 27306, 30702, 33855, 36767, 39435, 41858, 44033, 45959, 47633, 49052, 50216, 51123, 51771, 52160, 52290, 52160, 51771, 51123, 50216, 49052, 47632, 45959, 44033, 41858, 39435, 36766, 33855, 30701, 27306, 23666, 19772, 15601, 11092, 6041, -1813, -5197, -6573, -7055, -6954, -6438, -5625, -4610, -3483, -2335, -1268, -317]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-13, -250, -894, -1854, -3081, -4530, -6162, -7935, -9804, -11717, -13606, -15368, -16761, -15833, -13724, -11091, -8059, -4700, -1061, 2822, 6917, 11201, 15651, 20246, 24971, 29806, 34737, 39750, 44828, 49959, 55130, 60327, 65536, 70746, 75942, 81113, 86244, 91323, 96335, 101266, 106102, 110826, 115422, 119871, 124155, 128250, 132133, 135772, 139131, 142163, 144796, 146905, 147833, 146440, 144678, 142789, 140876, 139007, 137234, 135603, 134153, 132926, 131966, 131304]  # coefficient 1 of each segment, Q2.17
COEFF0 = [1, -70, -282, -644, -1159, -1836, -2683, -3713, -4944, -6405, -8147, -10290, -13363, -17656, -19502, -20736, -21562, -22060, -22268, -22212, -21905, -21358, -20575, -19562, -18320, -16850, -15151, -13222, -11060, -8661, -6022, -3137, 0, 3397, 7063, 11008, 15244, 19784, 24647, 29852, 35422, 41386, 47781, 54650, 62050, 70057, 78772, 88339, 98976, 111046, 125240, 143344, 181460, 209433, 230922, 250684, 269941, 289389, 309631, 331357, 355555, 383911, 419987, 474487]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -237280  # bound -3.620601570092111, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -210136  # bound -3.2064142190794316, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -192278  # bound -2.933930676528861, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -178357  # bound -2.7215186303455523, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -166597  # bound -2.542067142903005, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -156157  # bound -2.3827718497188566, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -146552  # bound -2.236201149493785, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -137443  # bound -2.0972137775356927, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -128545  # bound -1.9614425199088938, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -119535  # bound -1.8239574007067658, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -109862  # bound -1.6763616756837891, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -97412  # bound -1.4863870794847236, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -80499  # bound -1.2283229657962018, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -72370  # bound -1.104284846560331, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -65891  # bound -1.0054102078340605, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -60269  # bound -0.9196334213675995, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -55199  # bound -0.8422701577136011, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -50520  # bound -0.770872264238246, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -46134  # bound -0.7039541809062944, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -41978  # bound -0.640526949402389, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -38004  # bound -0.5798880719646843, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -34178  # bound -0.5215139141528324, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -30474  # bound -0.46499886754207653, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -26871  # bound -0.4100186267387127, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -23351  # bound -0.3563064691729335, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -19899  # bound -0.3036377689169503, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -16503  # bound -0.25181875378892843, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -13152  # bound -0.20067869791075302, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -9835  # bound -0.15006398561580717, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -6543  # bound -0.09983333648693614, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -3267  # bound -0.04985418590093517, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 0  # bound 5.515040168941406e-07, Q8.16
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 3267  # bound 0.04985528984466195, Q8.16
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 6543  # bound 0.09983444791606443, Q8.16
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 9835  # bound 0.1500651016629062, Q8.16
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 13152  # bound 0.2006798382519166, Q8.16
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 16503  # bound 0.251819873808432, Q8.16
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 19899  # bound 0.3036389239389824, Q8.16
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 23351  # bound 0.35630766770038164, Q8.16
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 26871  # bound 0.4100198166212672, Q8.16
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 30474  # bound 0.4650001230870422, Q8.16
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 34178  # bound 0.5215151804847428, Q8.16
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 38004  # bound 0.5798893345456322, Q8.16
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 41978  # bound 0.6405283168570151, Q8.16
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 46134  # bound 0.7039556312862125, Q8.16
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 50520  # bound 0.7708737730960421, Q8.16
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 55199  # bound 0.8422717806108402, Q8.16
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 60269  # bound 0.9196351925164189, Q8.16
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 65891  # bound 1.0054122120963727, Q8.16
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 72371  # bound 1.10428721730218, Q8.16
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 80500  # bound 1.2283259210036355, Q8.16
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 97411  # bound 1.4863764848223047, Q8.16
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 109862  # bound 1.6763553473141337, Q8.16
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 119534  # bound 1.823951648785969, Q8.16
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 128545  # bound 1.9614369893725152, Q8.16
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 137443  # bound 2.0972081944420147, Q8.16
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 146551  # bound 2.2361953604609144, Q8.16
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 156157  # bound 2.3827656544578315, Q8.16
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 166596  # bound 2.542060309046884, Q8.16
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 178357  # bound 2.721510790353814, Q8.16
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 192277  # bound 2.9339210106540086, Q8.16
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 210135  # bound 3.206401269057304, Q8.16
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 237278  # bound 3.620578690665034, Q8.16
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q4.15
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_acc = _requant(r_acc, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -524288  # bound -8.0, Q8.16
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 393216  # bound 6.0, Q8.16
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.84136962890625), (-1.0, -0.158660888671875), (0.1234, 0.0677642822265625), (-0.1234, -0.0556182861328125), (3.99, 3.989898681640625), (-3.99, 0.0104217529296875), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0011138916015625), (-5.801668373657651, 0.0006866455078125), (3.75924287040327, 3.7589263916015625), (4.95306692733266, 4.9531097412109375), (1.2796293092061584, 1.1512298583984375), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.366302490234375), (5.220869085453218, 5.220977783203125), (3.790242649458385, 3.78997802734375), (-5.967137997958223, 0.0004425048828125), (4.288851319050831, 4.2888336181640625), (-5.596973096334428, 0.00103759765625), (2.7558653571593297, 2.7478179931640625), (-3.892132552769292, 0.012237548828125), (4.3581470681986385, 4.3581390380859375), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0009765625), (-4.508600682005232, 0.0052947998046875), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.697998046875), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
