"""GELU unit as a PyTorch function, generated from gelu_20b_e0b55ff551.json.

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

SEG_START128 = [-131072, -111169, -100498, -92721, -86380, -80881, -75910, -71271, -66814, -62398, -57838, -52732, -43793, -38517, -34882, -31854, -29179, -26741, -24475, -22342, -20312, -18367, -16489, -14669, -12894, -11159, -9455, -7777, -6119, -4477, -2846, -1222, 398, 2020, 3647, 5283, 6932, 8599, 10289, 12008, 13761, 15557, 17405, 19314, 21298, 23376, 25570, 27914, 30459, 33288, 36566, 40734, 49451, 55358, 60114, 64574, 68991, 73520, 78302, 83503, 89366, 96308, 105217, 118759]  # per-segment start, Q8.15
COEFF5 = [-94, -91, 35, 239, 481, 727, 946, 1109, 1186, 1142, 921, 246, -781, -1505, -2026, -2422, -2718, -2924, -3050, -3102, -3087, -3011, -2879, -2698, -2472, -2207, -1908, -1581, -1232, -864, -485, -99, 289, 673, 1047, 1406, 1745, 2059, 2342, 2588, 2793, 2951, 3056, 3102, 3085, 2997, 2833, 2584, 2241, 1788, 1187, 180, -694, -1057, -1181, -1161, -1038, -844, -607, -359, -132, 39, 111, 1]  # coefficient 5 of each segment, Q2.17
COEFF4 = [-83, -395, -547, -503, -269, 138, 694, 1368, 2128, 2934, 3745, 4585, 4814, 4145, 3298, 2355, 1362, 347, -666, -1660, -2622, -3540, -4404, -5205, -5936, -6591, -7165, -7654, -8054, -8363, -8578, -8699, -8723, -8651, -8484, -8223, -7869, -7424, -6893, -6278, -5585, -4818, -3985, -3094, -2153, -1172, -166, 851, 1860, 2836, 3750, 4652, 4772, 4116, 3338, 2528, 1741, 1019, 400, -86, -410, -549, -486, -14]  # coefficient 4 of each segment, Q2.17
COEFF3 = [-148, -702, -1308, -1801, -2097, -2138, -1884, -1300, -350, 1012, 2864, 5396, 10551, 13440, 15091, 16135, 16742, 16996, 16952, 16649, 16119, 15387, 14478, 13410, 12204, 10878, 9448, 7930, 6342, 4697, 3011, 1299, -423, -2143, -3843, -5511, -7130, -8686, -10162, -11544, -12813, -13953, -14946, -15771, -16406, -16829, -17009, -16912, -16493, -15686, -14377, -12307, -7260, -4051, -1886, -287, 867, 1633, 2051, 2156, 1985, 1585, 1020, 68]  # coefficient 3 of each segment, Q2.17
COEFF2 = [-122, -788, -1756, -2867, -4008, -5086, -6015, -6705, -7056, -6936, -6142, -4222, 2290, 8101, 12860, 17196, 21230, 25001, 28526, 31812, 34860, 37669, 40238, 42565, 44648, 46483, 48070, 49406, 50490, 51321, 51897, 52217, 52282, 52092, 51646, 50944, 49989, 48781, 47321, 45612, 43655, 41452, 39005, 36318, 33391, 30226, 26823, 23178, 19281, 15107, 10588, 5491, -2323, -5359, -6635, -7064, -6933, -6402, -5583, -4570, -3449, -2311, -1254, -159]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-66, -517, -1312, -2395, -3720, -5246, -6933, -8740, -10620, -12518, -14356, -16002, -16722, -15087, -12771, -9999, -6863, -3424, 277, 4206, 8336, 12644, 17108, 21711, 26435, 31264, 36183, 41177, 46232, 51336, 56475, 61636, 66807, 71975, 77127, 82250, 87332, 92359, 97318, 102194, 106973, 111640, 116177, 120567, 124790, 128825, 132645, 136222, 139518, 142484, 145047, 147075, 147739, 146302, 144538, 142659, 140762, 138911, 137158, 135545, 134113, 132902, 131954, 131241]  # coefficient 1 of each segment, Q2.17
COEFF0 = [-17, -154, -435, -864, -1449, -2196, -3116, -4223, -5539, -7098, -8971, -11344, -15888, -18474, -20029, -21087, -21780, -22166, -22278, -22134, -21748, -21127, -20276, -19198, -17896, -16369, -14616, -12636, -10425, -7981, -5298, -2372, 804, 4239, 7940, 11918, 16186, 20757, 25650, 30883, 36481, 42473, 48896, 55794, 63226, 71269, 80025, 89646, 100356, 112534, 126922, 145515, 184821, 211341, 232452, 251997, 271099, 290426, 310567, 332205, 356321, 384598, 420588, 474974]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.15) -> result codes (Q8.15)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 15, 15, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.15
    r_bound = -111169  # bound -3.392594097141622, Q8.15
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -100498  # bound -3.0669610483016054, Q8.15
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -92721  # bound -2.8296335078124355, Q8.15
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -86380  # bound -2.6361229100999766, Q8.15
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -80881  # bound -2.46829363138161, Q8.15
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -75910  # bound -2.31659692345614, Q8.15
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -71271  # bound -2.1750121315339896, Q8.15
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -66814  # bound -2.0389982873295067, Q8.15
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -62398  # bound -1.90424200804721, Q8.15
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -57838  # bound -1.7650661989695977, Q8.15
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -52732  # bound -1.6092581359731526, Q8.15
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -43793  # bound -1.3364487735637656, Q8.15
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -38517  # bound -1.175457022547802, Q8.15
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -34882  # bound -1.06451325634854, Q8.15
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -31854  # bound -0.9721131431179777, Q8.15
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -29179  # bound -0.890465977158681, Q8.15
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -26741  # bound -0.8160587039957381, Q8.15
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -24475  # bound -0.7469234295400694, Q8.15
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -22342  # bound -0.6818151589493275, Q8.15
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -20312  # bound -0.619881520654209, Q8.15
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -18367  # bound -0.560504297836356, Q8.15
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -16489  # bound -0.5032153507661002, Q8.15
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -14669  # bound -0.44764733093441045, Q8.15
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -12894  # bound -0.39350318882468754, Q8.15
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -11159  # bound -0.34053640336856233, Q8.15
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -9455  # bound -0.2885375837539952, Q8.15
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -7777  # bound -0.23732468146190125, Q8.15
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -6119  # bound -0.18673618012128113, Q8.15
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -4477  # bound -0.13662574877918618, Q8.15
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -2846  # bound -0.08685797430521733, Q8.15
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -1222  # bound -0.03730500910557776, Q8.15
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 398  # bound 0.01215640771900736, Q8.15
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 2020  # bound 0.06164761023274628, Q8.15
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 3647  # bound 0.11129056119536321, Q8.15
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 5283  # bound 0.16121042007088707, Q8.15
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 6932  # bound 0.21153836454642108, Q8.15
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 8599  # bound 0.2624147147575826, Q8.15
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 10289  # bound 0.31399270002506446, Q8.15
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 12008  # bound 0.366443138946884, Q8.15
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 13761  # bound 0.4199605059617598, Q8.15
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 15557  # bound 0.4747710985815131, Q8.15
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 17405  # bound 0.5311442570539924, Q8.15
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 19314  # bound 0.5894085507329253, Q8.15
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 21298  # bound 0.6499762477151115, Q8.15
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 23376  # bound 0.7133813705552652, Q8.15
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 25570  # bound 0.7803435437262455, Q8.15
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 27914  # bound 0.8518811347297843, Q8.15
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 30459  # bound 0.9295350608078986, Q8.15
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 33288  # bound 1.0158724306254296, Q8.15
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 36566  # bound 1.1158984602073212, Q8.15
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 40734  # bound 1.2431005649652822, Q8.15
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 49451  # bound 1.5091238748290519, Q8.15
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 55358  # bound 1.6893912580929262, Q8.15
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 60114  # bound 1.8345320103073226, Q8.15
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 64574  # bound 1.9706320855708195, Q8.15
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 68991  # bound 2.1054327128111123, Q8.15
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 73520  # bound 2.243659668362484, Q8.15
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 78302  # bound 2.3895892696450334, Q8.15
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 83503  # bound 2.5483118580181214, Q8.15
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 89366  # bound 2.7272223036320757, Q8.15
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 96308  # bound 2.9390877978379613, Q8.15
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 105217  # bound 3.2109566115798236, Q8.15
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 118759  # bound 3.6242509035077037, Q8.15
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
    r_bound = -131072  # bound -4.0, Q8.15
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841339111328125), (-1.0, -0.158660888671875), (0.1234, 0.067779541015625), (-0.1234, -0.055633544921875), (3.99, 3.9898681640625), (-3.99, -0.0001220703125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611572265625), (-2.7625594348335563, -0.0079345703125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.758941650390625), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.36627197265625), (5.220869085453218, 5.220794677734375), (3.790242649458385, 3.78997802734375), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747772216796875), (-3.892132552769292, -0.00018310546875), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005889892578125), (1.766274138891001, 1.69793701171875), (-256.0, 0.0), (255.99996948242188, 255.99996948242188)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
