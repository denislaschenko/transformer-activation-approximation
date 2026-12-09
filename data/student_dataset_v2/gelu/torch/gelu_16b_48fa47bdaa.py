"""GELU unit as a PyTorch function, generated from gelu_16b_48fa47bdaa.json.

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

SEG_START128 = [-24576, -14829, -13133, -12017, -11147, -10412, -9760, -9159, -8590, -8034, -7471, -6866, -6088, -5031, -4523, -4118, -3767, -3450, -3157, -2883, -2624, -2375, -2136, -1905, -1679, -1459, -1244, -1031, -822, -615, -409, -204, 0, 204, 409, 615, 822, 1031, 1244, 1459, 1679, 1905, 2136, 2375, 2624, 2883, 3157, 3450, 3767, 4118, 4523, 5031, 6088, 6866, 7471, 8034, 8590, 9159, 9760, 10412, 11147, 12017, 13133, 14829]  # per-segment start, Q8.12
COEFF5 = [-1, -7, -2, 9, 23, 39, 53, 65, 73, 74, 65, 40, -17, -79, -115, -143, -164, -179, -188, -193, -194, -190, -183, -172, -159, -143, -125, -105, -83, -60, -36, -12, 12, 36, 60, 83, 105, 125, 143, 159, 172, 183, 190, 194, 193, 188, 179, 164, 143, 115, 79, 17, -40, -65, -74, -73, -65, -53, -39, -23, -9, 2, 7, 1]  # coefficient 5 of each segment, Q2.13
COEFF4 = [3, -16, -31, -34, -25, -4, 27, 66, 112, 162, 213, 263, 308, 277, 227, 170, 108, 45, -19, -82, -144, -203, -258, -310, -357, -400, -438, -470, -497, -518, -533, -542, -545, -542, -533, -518, -497, -470, -438, -400, -357, -310, -258, -203, -144, -82, -19, 45, 109, 170, 228, 286, 301, 261, 212, 161, 112, 66, 27, -4, -25, -34, -31, -5]  # coefficient 4 of each segment, Q2.13
COEFF3 = [-4, -26, -64, -99, -124, -135, -127, -100, -50, 24, 127, 266, 479, 784, 909, 987, 1035, 1059, 1062, 1049, 1020, 978, 924, 860, 787, 705, 617, 523, 424, 321, 216, 108, 0, -108, -216, -321, -424, -523, -617, -705, -787, -860, -924, -978, -1020, -1049, -1062, -1059, -1035, -988, -909, -785, -481, -267, -127, -24, 50, 100, 127, 135, 125, 100, 64, 14]  # coefficient 3 of each segment, Q2.13
COEFF2 = [2, -26, -79, -146, -218, -288, -352, -402, -435, -441, -411, -325, -113, 378, 693, 975, 1236, 1479, 1707, 1919, 2116, 2298, 2465, 2616, 2752, 2872, 2977, 3066, 3138, 3195, 3236, 3260, 3268, 3260, 3236, 3195, 3138, 3066, 2977, 2872, 2752, 2616, 2465, 2298, 2116, 1919, 1707, 1479, 1236, 975, 693, 378, -113, -325, -411, -441, -435, -402, -352, -288, -218, -146, -79, -21]  # coefficient 2 of each segment, Q2.13
COEFF1 = [0, -16, -56, -116, -193, -283, -385, -496, -613, -732, -850, -961, -1048, -990, -858, -693, -504, -294, -66, 176, 432, 700, 978, 1265, 1561, 1863, 2171, 2484, 2802, 3122, 3446, 3770, 4096, 4422, 4746, 5070, 5390, 5708, 6021, 6329, 6631, 6927, 7214, 7492, 7760, 8016, 8258, 8486, 8696, 8885, 9050, 9182, 9240, 9153, 9042, 8924, 8805, 8688, 8577, 8475, 8385, 8308, 8248, 8207]  # coefficient 1 of each segment, Q2.13
COEFF0 = [0, -4, -18, -40, -72, -115, -168, -232, -309, -400, -509, -643, -835, -1104, -1219, -1296, -1348, -1379, -1392, -1388, -1369, -1335, -1286, -1223, -1145, -1053, -947, -826, -691, -541, -376, -196, 0, 212, 441, 688, 953, 1236, 1540, 1866, 2214, 2587, 2986, 3415, 3878, 4378, 4923, 5521, 6186, 6940, 7827, 8958, 11340, 13089, 14432, 15667, 16871, 18086, 19351, 20709, 22221, 23993, 26248, 29653]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = -14829  # bound -3.620282204356805, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -13133  # bound -3.206238879334912, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -12017  # bound -2.9338065634003625, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -11147  # bound -2.7214213532638887, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -10412  # bound -2.5419863187875205, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -9760  # bound -2.3827020426085697, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -9159  # bound -2.23613906926469, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -8590  # bound -2.097157100588211, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -8034  # bound -1.9613892895116731, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -7471  # bound -1.8239054029884694, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -6866  # bound -1.676306796510435, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -6088  # bound -1.4863006270981116, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -5031  # bound -1.2282630264500274, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -4523  # bound -1.1042431101278436, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -4118  # bound -1.0053769895680118, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -3767  # bound -0.9196057741207722, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -3450  # bound -0.8422465486959261, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -3157  # bound -0.7708517876645061, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -2883  # bound -0.7039363056254282, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -2624  # bound -0.6405113372832412, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -2375  # bound -0.5798744048129522, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -2136  # bound -0.5215019914407824, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -1905  # bound -0.46498857108791136, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -1679  # bound -0.4100097643089902, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -1459  # bound -0.35629900924433267, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -1244  # bound -0.3036315868934542, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -1031  # bound -0.25181380281479687, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -822  # bound -0.2006749492033959, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -615  # bound -0.15006139580779368, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -409  # bound -0.09983187944511804, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -204  # bound -0.0498538426115547, Q8.12
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 0  # bound -2.2058484450766976e-07, Q8.12
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 204  # bound 0.0498534009008121, Q8.12
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 409  # bound 0.09983143607209652, Q8.12
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 615  # bound 0.1500609496320712, Q8.12
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 822  # bound 0.20067449898353798, Q8.12
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 1031  # bound 0.25181334729320176, Q8.12
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 1244  # bound 0.3036311246385465, Q8.12
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 1459  # bound 0.35629853867363265, Q8.12
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 1679  # bound 0.4100092835002447, Q8.12
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 1905  # bound 0.4649880779899988, Q8.12
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 2136  # bound 0.5215014834932629, Q8.12
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 2375  # bound 0.5798738787217246, Q8.12
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 2624  # bound 0.6405107889952929, Q8.12
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 2883  # bound 0.7039357297125676, Q8.12
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 3157  # bound 0.7708511770653493, Q8.12
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 3450  # bound 0.8422458929021653, Q8.12
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 3767  # bound 0.9196050567426628, Q8.12
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 4118  # bound 1.005376182310872, Q8.12
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 4523  # bound 1.1042421526383197, Q8.12
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 5031  # bound 1.2282617273634397, Q8.12
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 6088  # bound 1.4862982611666629, Q8.12
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 6866  # bound 1.6763053970960222, Q8.12
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 7471  # bound 1.8239041587876017, Q8.12
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 8034  # bound 1.9613880884305588, Q8.12
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 8590  # bound 2.097155890814199, Q8.12
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 9159  # bound 2.2361378120737716, Q8.12
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 9760  # bound 2.382700697342702, Q8.12
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 10412  # bound 2.5419848331304986, Q8.12
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 11147  # bound 2.7214196444427907, Q8.12
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 12017  # bound 2.933804476679439, Q8.12
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 13133  # bound 3.2062360456442858, Q8.12
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 14829  # bound 3.6202772444493716, Q8.12
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 12, r_const, 12)  # exact subtract
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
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
    r_bound = -24576  # bound -6.0, Q8.12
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.84130859375), (-1.0, -0.15869140625), (0.1234, 0.06787109375), (-0.1234, -0.055419921875), (3.99, 3.989990234375), (-3.99, 0.0048828125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759033203125), (4.95306692733266, 4.954345703125), (1.2796293092061584, 1.151123046875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.224365234375), (3.790242649458385, 3.7900390625), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, 0.005615234375), (4.3581470681986385, 4.3583984375), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.019287109375), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0009765625), (2.0474929763235643, 2.006103515625), (1.766274138891001, 1.6982421875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
