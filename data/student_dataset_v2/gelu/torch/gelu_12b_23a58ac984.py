"""GELU unit as a PyTorch function, generated from gelu_12b_23a58ac984.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.9, round_nearest, saturate); the output is a multiple of
2**-9. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START135 = [0, 12, 23, 35, 47, 58, 70, 82, 94, 106, 118, 130, 142, 154, 166, 179, 191, 204, 216, 229, 242, 255, 269, 282, 296, 310, 325, 339, 354, 369, 385, 401, 418, 435, 453, 471, 491, 511, 533, 557, 582, 611, 645, 692, 777, 823, 861, 897, 930, 963, 995, 1027, 1059, 1091, 1123, 1156, 1190, 1225, 1262, 1300, 1341, 1383, 1430, 1480]  # per-segment start, Q8.9
COEFF4 = [-34, -34, -34, -34, -33, -33, -32, -32, -31, -30, -30, -29, -28, -27, -26, -25, -24, -22, -21, -20, -18, -17, -15, -14, -12, -10, -9, -7, -5, -3, -1, 0, 2, 4, 6, 8, 9, 11, 13, 14, 16, 17, 18, 19, 18, 17, 15, 14, 13, 11, 10, 8, 7, 6, 4, 3, 2, 1, 0, -1, -1, -2, -2, -2]  # coefficient 4 of each segment, Q2.9
COEFF3 = [0, -3, -6, -9, -12, -15, -18, -21, -24, -27, -30, -33, -36, -38, -41, -43, -46, -48, -50, -52, -54, -56, -58, -60, -61, -62, -64, -65, -65, -66, -66, -66, -66, -66, -66, -65, -64, -62, -60, -58, -55, -51, -47, -40, -28, -21, -16, -12, -8, -5, -2, 0, 2, 4, 6, 7, 7, 8, 8, 8, 8, 8, 7, 7]  # coefficient 3 of each segment, Q2.9
COEFF2 = [204, 204, 204, 203, 203, 202, 200, 199, 197, 196, 194, 191, 189, 186, 184, 180, 177, 174, 170, 166, 162, 158, 153, 149, 144, 139, 134, 128, 122, 117, 110, 104, 98, 91, 84, 77, 70, 62, 54, 46, 38, 29, 19, 7, -10, -16, -21, -24, -26, -27, -27, -28, -27, -27, -26, -25, -23, -22, -20, -18, -16, -14, -12, -10]  # coefficient 2 of each segment, Q2.9
COEFF1 = [256, 265, 275, 284, 293, 302, 312, 321, 330, 339, 348, 357, 366, 375, 384, 393, 402, 410, 419, 427, 436, 444, 452, 460, 468, 476, 483, 491, 498, 505, 512, 519, 525, 532, 538, 544, 549, 554, 559, 564, 568, 572, 575, 578, 577, 575, 572, 569, 565, 562, 559, 555, 552, 549, 545, 542, 539, 536, 533, 530, 527, 525, 522, 520]  # coefficient 1 of each segment, Q2.9
COEFF0 = [0, 6, 12, 18, 25, 32, 39, 46, 54, 62, 70, 78, 86, 95, 104, 114, 123, 133, 144, 154, 165, 177, 188, 200, 213, 226, 239, 253, 267, 282, 298, 314, 331, 349, 367, 387, 408, 430, 454, 479, 508, 540, 579, 631, 726, 778, 822, 861, 898, 934, 969, 1004, 1038, 1073, 1107, 1142, 1178, 1215, 1253, 1293, 1335, 1379, 1426, 1477]  # coefficient 0 of each segment, Q2.9


def _unit(r_x):
    """Input codes (Q8.9) -> result codes (Q8.9)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_bound = 0  # bound 0.0, Q8.9
    m_flip = r_x0 < r_bound  # fold: is the input on the mirrored side?
    r_const = 0  # constant 0.0, Q9.9
    r_x = _sub(r_const, 9, r_x0, 9)  # exact subtract
    r_x = _requant(r_x, 9, 9, -131072, 131071, 'round_nearest', 'saturate')  # round/overflow into input Q8.9
    r_x0 = _sel(m_flip, r_x, r_x0)  # select
    r_x = r_x0  # register shift
    r_x = _requant(r_x, 9, 9, -2048, 2047, 'round_nearest', 'wrap')  # round/overflow into live_input Q2.9
    r_bound = 12  # bound 0.022845471057898224, Q8.9
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = 23  # bound 0.04565023857433045, Q8.9
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = 35  # bound 0.0684787884909903, Q8.9
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = 47  # bound 0.09134313062872462, Q8.9
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = 58  # bound 0.11425543513735673, Q8.9
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = 70  # bound 0.13722808801498426, Q8.9
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = 82  # bound 0.16027375263050886, Q8.9
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = 94  # bound 0.18340542984909927, Q8.9
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 106  # bound 0.20663652825408257, Q8.9
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 118  # bound 0.22998093684985443, Q8.9
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 130  # bound 0.25345310058700227, Q8.9
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 142  # bound 0.27706811557450206, Q8.9
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 154  # bound 0.30084182217814887, Q8.9
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 166  # bound 0.3247909160048625, Q8.9
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 179  # bound 0.3489330750474971, Q8.9
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 191  # bound 0.37328709641614893, Q8.9
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 204  # bound 0.39787305998487044, Q8.9
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 216  # bound 0.42271252001501436, Q8.9
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 229  # bound 0.4478287152570742, Q8.9
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 242  # bound 0.47324683147495594, Q8.9
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 255  # bound 0.4989943003903711, Q8.9
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 269  # bound 0.5251011597925391, Q8.9
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 282  # bound 0.5516004805796718, Q8.9
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 296  # bound 0.5785288972444478, Q8.9
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 310  # bound 0.6059272426821903, Q8.9
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 325  # bound 0.63384133802544, Q8.9
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 339  # bound 0.6623229853197273, Q8.9
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 354  # bound 0.6914312196456519, Q8.9
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 369  # bound 0.7212339094210592, Q8.9
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 385  # bound 0.7518098666172102, Q8.9
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 401  # bound 0.7832516219692404, Q8.9
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 418  # bound 0.8156692153561291, Q8.9
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 435  # bound 0.8491954231496818, Q8.9
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 453  # bound 0.8839932247164165, Q8.9
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 471  # bound 0.9202668164213371, Q8.9
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 491  # bound 0.9582784614533056, Q8.9
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 511  # bound 0.9983755540812312, Q8.9
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 533  # bound 1.0410368884053207, Q8.9
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 557  # bound 1.0869582158188884, Q8.9
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 582  # bound 1.1372288123375864, Q8.9
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 611  # bound 1.1937601034871868, Q8.9
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 645  # bound 1.2606520663781748, Q8.9
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 692  # bound 1.3525082420253165, Q8.9
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 777  # bound 1.5168149028398477, Q8.9
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 823  # bound 1.6067904492271943, Q8.9
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 861  # bound 1.6824259886121753, Q8.9
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 897  # bound 1.75166656037487, Q8.9
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 930  # bound 1.8173658145861031, Q8.9
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 963  # bound 1.881001487140932, Q8.9
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 995  # bound 1.943497760001829, Q8.9
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 1027  # bound 2.005512230375715, Q8.9
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 1059  # bound 2.0675628802103443, Q8.9
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 1091  # bound 2.130094376296899, Q8.9
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 1123  # bound 2.1935180886842343, Q8.9
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 1156  # bound 2.258240153776259, Q8.9
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 1190  # bound 2.324684649443315, Q8.9
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 1225  # bound 2.3933162127942205, Q8.9
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 1262  # bound 2.464665569041292, Q8.9
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 1300  # bound 2.539361809718344, Q8.9
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 1341  # bound 2.618176695531506, Q8.9
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 1383  # bound 2.7020896018501643, Q8.9
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 1430  # bound 2.7923881146301333, Q8.9
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 1480  # bound 2.890833087922669, Q8.9
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START135, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 9, r_const, 9)  # exact subtract
    r_x = _requant(r_x, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q2.9
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 9, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 9, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 9, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 9, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_acc = _requant(r_acc, 9, 9, -131072, 131071, 'round_nearest', 'saturate')  # round/overflow into output Q8.9
    r_bound = 1536  # bound 3.0, Q8.9
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 9, 9, -131072, 131071, 'round_nearest', 'saturate')  # round/overflow into output Q8.9
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_mir = r_x0  # register shift
    r_mir = _sub(r_acc, 9, r_mir, 9)  # exact subtract
    r_mir = _requant(r_mir, 9, 9, -131072, 131071, 'round_nearest', 'saturate')  # round/overflow into output Q8.9
    r_acc = _sel(m_flip, r_mir, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 9, -131072, 131071, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 512
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.841796875), (-1.0, -0.158203125), (0.1234, 0.068359375), (-0.1234, -0.0546875), (3.99, 3.990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.55859375), (-2.7625594348335563, -0.005859375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759765625), (4.95306692733266, 4.953125), (1.2796293092061584, 1.15234375), (2.7539587318079803, 2.748046875), (0.523499897585074, 0.3671875), (5.220869085453218, 5.220703125), (3.790242649458385, 3.791015625), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.75), (-3.892132552769292, 0.0), (4.3581470681986385, 4.357421875), (0.4975346429891001, 0.345703125), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005859375), (1.766274138891001, 1.697265625), (-256.0, 0.0), (255.998046875, 255.998046875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
