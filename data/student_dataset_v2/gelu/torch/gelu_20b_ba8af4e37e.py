"""GELU unit as a PyTorch function, generated from gelu_20b_ba8af4e37e.json.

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

SEG_START135 = [0, 1636, 3268, 4901, 6538, 8179, 9825, 11477, 13136, 14804, 16482, 18171, 19872, 21588, 23318, 25066, 26832, 28619, 30428, 32263, 34124, 36017, 37942, 39904, 41907, 43955, 46053, 48208, 50427, 52718, 55091, 57561, 60143, 62859, 65739, 68824, 72179, 75910, 80226, 85699, 96867, 103980, 109531, 114523, 119226, 123771, 128233, 132667, 137115, 141613, 146196, 150899, 155761, 160825, 166142, 171777, 177815, 184366, 191592, 199731, 209174, 220619, 235556, 258309]  # per-segment start, Q8.16
COEFF5 = [98, 293, 487, 679, 868, 1055, 1238, 1416, 1589, 1757, 1917, 2071, 2217, 2354, 2482, 2600, 2708, 2804, 2888, 2959, 3017, 3061, 3090, 3104, 3101, 3081, 3043, 2987, 2911, 2815, 2697, 2557, 2393, 2203, 1985, 1737, 1453, 1125, 728, 99, -477, -781, -968, -1088, -1158, -1187, -1182, -1149, -1091, -1012, -917, -809, -691, -568, -443, -320, -204, -99, -9, 59, 101, 112, 86, 19]  # coefficient 5 of each segment, Q2.17
COEFF4 = [-8718, -8706, -8669, -8608, -8524, -8415, -8282, -8126, -7947, -7745, -7520, -7273, -7004, -6714, -6403, -6072, -5721, -5352, -4965, -4561, -4140, -3704, -3255, -2792, -2317, -1833, -1339, -838, -332, 177, 687, 1196, 1700, 2197, 2682, 3150, 3597, 4014, 4392, 4753, 4789, 4519, 4185, 3814, 3422, 3020, 2615, 2214, 1824, 1449, 1094, 765, 464, 197, -34, -225, -372, -474, -529, -534, -491, -400, -267, -80]  # coefficient 4 of each segment, Q2.17
COEFF3 = [0, -870, -1735, -2596, -3452, -4300, -5138, -5966, -6780, -7578, -8360, -9122, -9864, -10581, -11274, -11939, -12575, -13179, -13748, -14282, -14776, -15229, -15638, -16000, -16312, -16572, -16775, -16918, -16997, -17008, -16946, -16804, -16576, -16253, -15825, -15276, -14586, -13721, -12616, -11106, -7845, -5824, -4349, -3131, -2092, -1198, -431, 223, 771, 1221, 1577, 1844, 2027, 2130, 2157, 2113, 2004, 1835, 1615, 1351, 1056, 744, 436, 144]  # coefficient 3 of each segment, Q2.17
COEFF2 = [52290, 52258, 52160, 51998, 51772, 51481, 51125, 50705, 50221, 49672, 49060, 48384, 47645, 46842, 45976, 45047, 44056, 43003, 41887, 40710, 39471, 38171, 36811, 35389, 33908, 32366, 30764, 29101, 27379, 25595, 23750, 21841, 19868, 17826, 15711, 13513, 11219, 8801, 6198, 3225, -1620, -3842, -5132, -5984, -6544, -6885, -7049, -7068, -6966, -6759, -6464, -6094, -5661, -5178, -4655, -4103, -3533, -2956, -2385, -1833, -1313, -844, -447, -144]  # coefficient 2 of each segment, Q2.17
COEFF1 = [65536, 68147, 70746, 73343, 75935, 78520, 81097, 83664, 86220, 88763, 91291, 93802, 96296, 98769, 101220, 103647, 106049, 108423, 110767, 113079, 115357, 117599, 119802, 121964, 124082, 126153, 128174, 130143, 132055, 133907, 135694, 137412, 139055, 140617, 142090, 143465, 144731, 145869, 146854, 147636, 147862, 147257, 146492, 145642, 144740, 143806, 142856, 141899, 140945, 140002, 139077, 138175, 137302, 136465, 135667, 134914, 134211, 133563, 132975, 132454, 132003, 131631, 131345, 131153]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, 1669, 3398, 5194, 7058, 8991, 10995, 13072, 15223, 17450, 19755, 22140, 24608, 27160, 29801, 32532, 35358, 38282, 41308, 44441, 47686, 51049, 54537, 58156, 61916, 65826, 69898, 74145, 78584, 83232, 88115, 93261, 98708, 104504, 110716, 117439, 124817, 133090, 142730, 155031, 180231, 196251, 208694, 219820, 230241, 240246, 250006, 259638, 269236, 278877, 288635, 298584, 308801, 319377, 330416, 342049, 354444, 367828, 382520, 399002, 418052, 441071, 471036, 516597]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_bound = 0  # bound 0.0, Q8.16
    m_flip = r_x0 < r_bound  # fold: is the input on the mirrored side?
    r_const = 0  # constant 0.0, Q9.16
    r_x = _sub(r_const, 16, r_x0, 16)  # exact subtract
    r_x = _requant(r_x, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into input Q8.16
    r_x0 = _sel(m_flip, r_x, r_x0)  # select
    r_x = r_x0  # register shift
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = 1636  # bound 0.024967397125616922, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = 3268  # bound 0.04986262800065487, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = 4901  # bound 0.07478882697945707, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = 6538  # bound 0.09976165644182851, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = 8179  # bound 0.12479702855543909, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = 9825  # bound 0.14991119241224565, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = 11477  # bound 0.17512083060977962, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = 13136  # bound 0.20044315850631775, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 14804  # bound 0.22589603353721333, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 16482  # bound 0.25149808002669294, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 18171  # bound 0.2772688145537191, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 19872  # bound 0.30322880476346076, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 21588  # bound 0.3293998289087679, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 23318  # bound 0.3558050910221925, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 25066  # bound 0.3824694060322796, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 26832  # bound 0.4094195025677117, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 28619  # bound 0.43668430809609454, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 30428  # bound 0.4642952980438849, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 32263  # bound 0.4922869491800696, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 34124  # bound 0.5206972507985412, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 36017  # bound 0.5495683416310557, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 37942  # bound 0.5789472684194487, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 39904  # bound 0.6088869819475544, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 41907  # bound 0.6394475400525168, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 43955  # bound 0.6706976799539675, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 46053  # bound 0.7027168243957982, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 48208  # bound 0.7355977326396086, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 50427  # bound 0.7694501231755482, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 52718  # bound 0.8044055754601688, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 55091  # bound 0.8406244782914427, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 57561  # bound 0.878306136284549, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 60143  # bound 0.9177040213644218, Q8.16
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 62859  # bound 0.959149824705647, Q8.16
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 65739  # bound 1.003093598698685, Q8.16
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 68824  # bound 1.0501755149774328, Q8.16
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 72179  # bound 1.1013677918401974, Q8.16
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 75910  # bound 1.1582964342335949, Q8.16
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 80226  # bound 1.2241511022576235, Q8.16
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 85699  # bound 1.3076685661869856, Q8.16
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 96867  # bound 1.4780666627806325, Q8.16
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 103980  # bound 1.5866046254048383, Q8.16
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 109531  # bound 1.671310665861623, Q8.16
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 114523  # bound 1.7474758345778796, Q8.16
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 119226  # bound 1.8192500094058865, Q8.16
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 123771  # bound 1.8885950309796715, Q8.16
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 128233  # bound 1.9566854764093549, Q8.16
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 132667  # bound 2.024341202717929, Q8.16
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 137115  # bound 2.0922065674786237, Q8.16
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 141613  # bound 2.160840922102626, Q8.16
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 146196  # bound 2.230773061769496, Q8.16
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 150899  # bound 2.302540707374553, Q8.16
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 155761  # bound 2.3767254423401676, Q8.16
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 160825  # bound 2.4539902137573275, Q8.16
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 166142  # bound 2.5351258903978198, Q8.16
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 171777  # bound 2.6211160429812814, Q8.16
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 177815  # bound 2.713234297296569, Q8.16
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 184366  # bound 2.8132012182193504, Q8.16
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 191592  # bound 2.923455084873469, Q8.16
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 199731  # bound 3.047657705979259, Q8.16
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 209174  # bound 3.191739758592448, Q8.16
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 220619  # bound 3.366383119560693, Q8.16
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 235556  # bound 3.594302310393552, Q8.16
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 258309  # bound 3.9414819855923313, Q8.16
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START135, dev)[seg]  # load per-segment start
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
    r_bound = 327680  # bound 5.0, Q8.16
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_mir = r_x0  # register shift
    r_mir = _sub(r_acc, 16, r_mir, 16)  # exact subtract
    r_mir = _requant(r_mir, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_acc = _sel(m_flip, r_mir, r_acc)  # select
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841339111328125), (-1.0, -0.158660888671875), (0.1234, 0.0677642822265625), (-0.1234, -0.055633544921875), (3.99, 3.9898834228515625), (-3.99, -0.0001220703125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, -0.0079345703125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7589263916015625), (4.95306692733266, 4.9530792236328125), (1.2796293092061584, 1.1512298583984375), (2.7539587318079803, 2.7458343505859375), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7899627685546875), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7477874755859375), (-3.892132552769292, -0.00018310546875), (4.3581470681986385, 4.3581390380859375), (0.4975346429891001, 0.3435821533203125), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0059051513671875), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
