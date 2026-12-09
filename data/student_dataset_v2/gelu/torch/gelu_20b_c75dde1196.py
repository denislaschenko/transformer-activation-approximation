"""GELU unit as a PyTorch function, generated from gelu_20b_c75dde1196.json.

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

SEG_START128 = [-393216, -238851, -211942, -194278, -180540, -168967, -158728, -149349, -140508, -131950, -123413, -114536, -104486, -86850, -76919, -69903, -64029, -58826, -54080, -49666, -45509, -41554, -37762, -34105, -30559, -27106, -23730, -20418, -17158, -13941, -10758, -7600, -4460, -1330, 1797, 4928, 8070, 11231, 14419, 17641, 20908, 24229, 27616, 31082, 34643, 38318, 42132, 46115, 50307, 54764, 59569, 64855, 70859, 78126, 89192, 106135, 115903, 124697, 133218, 141803, 150707, 160191, 170593, 182424]  # per-segment start, Q8.16
COEFF4 = [-16, -360, -517, -495, -295, 68, 573, 1195, 1904, 2666, 3441, 4176, 4768, 4475, 3730, 2865, 1933, 966, -12, -983, -1933, -2850, -3723, -4544, -5305, -6001, -6625, -7174, -7644, -8031, -8333, -8549, -8676, -8714, -8662, -8522, -8294, -7979, -7579, -7097, -6537, -5901, -5195, -4425, -3596, -2716, -1793, -839, 134, 1112, 2075, 3000, 3850, 4574, 4731, 4072, 3326, 2550, 1794, 1096, 490, 4, -336, -510]  # coefficient 4 of each segment, Q2.17
COEFF3 = [50, -345, -965, -1536, -1957, -2170, -2130, -1804, -1160, -167, 1220, 3081, 5632, 10804, 13506, 15098, 16121, 16732, 17009, 17004, 16752, 16283, 15622, 14789, 13805, 12685, 11447, 10106, 8677, 7175, 5613, 4006, 2366, 707, -957, -2614, -4249, -5851, -7405, -8897, -10313, -11640, -12861, -13962, -14925, -15734, -16368, -16806, -17023, -16989, -16667, -16001, -14907, -13213, -10066, -5196, -2771, -987, 338, 1276, 1870, 2151, 2149, 1899]  # coefficient 3 of each segment, Q2.17
COEFF2 = [-46, -390, -1186, -2192, -3286, -4375, -5379, -6220, -6816, -7072, -6863, -5984, -3971, 2647, 8171, 12763, 16959, 20870, 24535, 27970, 31181, 34171, 36939, 39484, 41804, 43897, 45762, 47395, 48797, 49964, 50895, 51590, 52048, 52269, 52251, 51995, 51502, 50771, 49805, 48603, 47167, 45499, 43600, 41473, 39119, 36541, 33740, 30717, 27473, 24004, 20305, 16355, 12111, 7439, 1528, -4389, -6174, -6934, -7064, -6750, -6112, -5241, -4219, -3123]  # coefficient 2 of each segment, Q2.17
COEFF1 = [11, -231, -826, -1716, -2855, -4206, -5730, -7394, -9159, -10982, -12809, -14567, -16125, -16667, -15058, -12826, -10166, -7164, -3876, -341, 3412, 7357, 11472, 15738, 20138, 24655, 29276, 33986, 38772, 43621, 48522, 53462, 58430, 63414, 68402, 73385, 78349, 83284, 88178, 93018, 97794, 102491, 107097, 111598, 115979, 120223, 124314, 128232, 131954, 135455, 138703, 141658, 144261, 146418, 147888, 146986, 145385, 143611, 141780, 139963, 138211, 136565, 135064, 133743]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, -64, -259, -589, -1060, -1678, -2450, -3386, -4501, -5815, -7366, -9222, -11583, -16076, -18500, -20002, -21038, -21730, -22133, -22277, -22182, -21859, -21316, -20558, -19589, -18409, -17021, -15423, -13614, -11593, -9355, -6899, -4218, -1309, 1836, 5223, 8861, 12759, 16929, 21385, 26141, 31216, 36633, 42417, 48601, 55226, 62343, 70018, 78342, 87438, 97493, 108803, 121906, 138032, 162908, 201089, 222885, 242276, 260830, 279283, 298178, 318058, 339610, 363867]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -238851  # bound -3.644581999538087, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -211942  # bound -3.2339855256353305, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -194278  # bound -2.9644434956535988, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -180540  # bound -2.7548258850580054, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -168967  # bound -2.578228135718815, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -158728  # bound -2.422000492367263, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -149349  # bound -2.278884116829437, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -140508  # bound -2.1439894916177606, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -131950  # bound -2.0133951645252064, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -123413  # bound -1.8831373630911188, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -114536  # bound -1.7476755896475125, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -104486  # bound -1.5943370537520136, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -86850  # bound -1.3252192872834785, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -76919  # bound -1.1736957429871806, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -69903  # bound -1.0666340735566018, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -64029  # bound -0.977002889907856, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -58826  # bound -0.8976199793625297, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -54080  # bound -0.8251888847935455, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -49666  # bound -0.7578463380299253, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -45509  # bound -0.6944073647603989, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -41554  # bound -0.6340577000285519, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -37762  # bound -0.5762057877337632, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -34105  # bound -0.5204029593912892, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -30559  # bound -0.4662971227242726, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -27106  # bound -0.41360377989053665, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -23730  # bound -0.36208718087909003, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -20418  # bound -0.3115475056079246, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -17158  # bound -0.2618117783625227, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -13941  # bound -0.2127271814943582, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -10758  # bound -0.16415610595661148, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -7600  # bound -0.11597218579170024, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = -4460  # bound -0.06805715658200791, Q8.16
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = -1330  # bound -0.020298185233403456, Q8.16
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 1797  # bound 0.02741448929818909, Q8.16
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 4928  # bound 0.07518972069292594, Q8.16
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 8070  # bound 0.12313758138707559, Q8.16
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 11231  # bound 0.17137157013705961, Q8.16
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 14419  # bound 0.22001096676984186, Q8.16
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 17641  # bound 0.2691836127129454, Q8.16
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 20908  # bound 0.31902910066883167, Q8.16
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 24229  # bound 0.3697029128094841, Q8.16
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 27616  # bound 0.42138155261612403, Q8.16
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 31082  # bound 0.4742695628326963, Q8.16
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 34643  # bound 0.5286090222602758, Q8.16
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 38318  # bound 0.5846931107055587, Q8.16
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 42132  # bound 0.6428861855956367, Q8.16
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 46115  # bound 0.7036546905486765, Q8.16
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 50307  # bound 0.7676172696449924, Q8.16
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 54764  # bound 0.8356315952081566, Q8.16
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 59569  # bound 0.9089582515250988, Q8.16
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 64855  # bound 0.9896082025150817, Q8.16
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 70859  # bound 1.081222616990704, Q8.16
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 78126  # bound 1.1921138832908067, Q8.16
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 89192  # bound 1.3609688738348056, Q8.16
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 106135  # bound 1.619490229790214, Q8.16
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 115903  # bound 1.7685383991470855, Q8.16
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 124697  # bound 1.9027229745645904, Q8.16
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 133218  # bound 2.0327444150470013, Q8.16
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 141803  # bound 2.1637415208978013, Q8.16
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 150707  # bound 2.299601371899494, Q8.16
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 160191  # bound 2.444324821872064, Q8.16
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 170593  # bound 2.6030454447938065, Q8.16
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 182424  # bound 2.783567031756927, Q8.16
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 33, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 33, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 33, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 33, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _requant(r_acc, 17, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -393216  # bound -6.0, Q8.16
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 196608  # bound 3.0, Q8.16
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.8413543701171875), (-1.0, -0.1586456298828125), (0.1234, 0.0677642822265625), (-0.1234, -0.055633544921875), (3.99, 3.9900054931640625), (-3.99, -0.0001373291015625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0), (-5.801668373657651, 1.52587890625e-05), (3.75924287040327, 3.759246826171875), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7902374267578125), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, -0.0002288818359375), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.3435821533203125), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0), (-4.508600682005232, 1.52587890625e-05), (2.0474929763235643, 2.0059051513671875), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
