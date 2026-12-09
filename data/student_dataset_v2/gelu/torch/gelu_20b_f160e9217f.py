"""GELU unit as a PyTorch function, generated from gelu_20b_f160e9217f.json.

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

SEG_START128 = [-327680, -316416, -305152, -293888, -282624, -271360, -260096, -248832, -237568, -226304, -215040, -203776, -192512, -181248, -169984, -158720, -147456, -136192, -124928, -113664, -102400, -91136, -79872, -68608, -57344, -46080, -34816, -23552, -12288, -1024, 10240, 21504, 32768, 44032, 55296, 66560, 77824, 89088, 100352, 111616, 122880, 134144, 145408, 156672, 167936, 179200, 190464, 201728, 212992, 224256, 235520, 246784, 258048, 269312, 280576, 291840, 303104, 314368, 325632, 336896, 348160, 359424, 370688, 381952]  # per-segment start, Q8.16
COEFF4 = [-3, -5, -9, -17, -29, -47, -73, -108, -152, -200, -243, -265, -246, -158, 24, 316, 719, 1203, 1706, 2136, 2380, 2329, 1908, 1102, -26, -1331, -2612, -3649, -4250, -4302, -3795, -2825, -1572, -255, 918, 1790, 2282, 2395, 2197, 1793, 1295, 802, 382, 68, -133, -236, -266, -249, -208, -161, -116, -79, -51, -31, -18, -10, -6, -3, -1, -1, 0, 0, 0, 0]  # coefficient 4 of each segment, Q3.16
COEFF3 = [-2, -3, -7, -13, -24, -43, -75, -125, -199, -303, -442, -610, -795, -969, -1083, -1073, -861, -370, 458, 1638, 3120, 4774, 6396, 7727, 8499, 8486, 7563, 5749, 3213, 261, -2725, -5354, -7306, -8385, -8548, -7898, -6647, -5059, -3399, -1880, -645, 243, 789, 1046, 1087, 991, 826, 641, 469, 326, 216, 137, 83, 48, 27, 15, 8, 4, 2, 1, 0, 0, 0, 0]  # coefficient 3 of each segment, Q3.16
COEFF2 = [-1, -2, -5, -10, -20, -38, -68, -120, -204, -334, -526, -797, -1159, -1612, -2138, -2689, -3183, -3496, -3469, -2927, -1702, 328, 3199, 6829, 10999, 15366, 19495, 22924, 25236, 26139, 25515, 23446, 20194, 16159, 11800, 7562, 3811, 789, -1397, -2763, -3418, -3525, -3261, -2789, -2240, -1704, -1235, -856, -569, -364, -224, -133, -76, -42, -22, -11, -6, -3, -1, -1, 0, 0, 0, 0]  # coefficient 2 of each segment, Q3.16
COEFF1 = [0, -1, -2, -5, -10, -19, -37, -69, -123, -214, -360, -585, -919, -1393, -2036, -2866, -3879, -5035, -6245, -7362, -8180, -8440, -7857, -6152, -3097, 1436, 7444, 14762, 23078, 31951, 40872, 49325, 56852, 63114, 67921, 71238, 73174, 73941, 73813, 73076, 71996, 70791, 69617, 68573, 67708, 67032, 66529, 66173, 65930, 65772, 65673, 65613, 65578, 65558, 65547, 65541, 65539, 65537, 65537, 65536, 65536, 65536, 65536, 65536]  # coefficient 1 of each segment, Q3.16
COEFF0 = [0, 0, 0, -1, -2, -5, -9, -18, -34, -63, -111, -191, -318, -515, -807, -1225, -1803, -2567, -3537, -4709, -6050, -7489, -8903, -10125, -10940, -11105, -10362, -8471, -5230, -506, 5756, 13517, 22658, 32987, 44270, 56250, 68678, 81336, 94044, 106674, 119145, 131416, 143481, 155354, 167063, 178640, 190116, 201518, 212869, 224186, 235482, 246764, 258037, 269307, 280573, 291839, 303103, 314368, 325632, 336896, 348160, 359424, 370688, 381952]  # coefficient 0 of each segment, Q3.16


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -316416  # bound -4.828125, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -305152  # bound -4.65625, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -293888  # bound -4.484375, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -282624  # bound -4.3125, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -271360  # bound -4.140625, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -260096  # bound -3.96875, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -248832  # bound -3.796875, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -237568  # bound -3.625, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -226304  # bound -3.453125, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -215040  # bound -3.28125, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -203776  # bound -3.109375, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -192512  # bound -2.9375, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -181248  # bound -2.765625, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -169984  # bound -2.59375, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -158720  # bound -2.421875, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -147456  # bound -2.25, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -136192  # bound -2.078125, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -124928  # bound -1.90625, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -113664  # bound -1.734375, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -102400  # bound -1.5625, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -91136  # bound -1.390625, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -79872  # bound -1.21875, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -68608  # bound -1.046875, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -57344  # bound -0.875, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -46080  # bound -0.703125, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -34816  # bound -0.53125, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -23552  # bound -0.359375, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -12288  # bound -0.1875, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -1024  # bound -0.015625, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 10240  # bound 0.15625, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 21504  # bound 0.328125, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 32768  # bound 0.5, Q8.16
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 44032  # bound 0.671875, Q8.16
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 55296  # bound 0.84375, Q8.16
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 66560  # bound 1.015625, Q8.16
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 77824  # bound 1.1875, Q8.16
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 89088  # bound 1.359375, Q8.16
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 100352  # bound 1.53125, Q8.16
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 111616  # bound 1.703125, Q8.16
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 122880  # bound 1.875, Q8.16
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 134144  # bound 2.046875, Q8.16
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 145408  # bound 2.21875, Q8.16
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 156672  # bound 2.390625, Q8.16
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 167936  # bound 2.5625, Q8.16
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 179200  # bound 2.734375, Q8.16
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 190464  # bound 2.90625, Q8.16
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 201728  # bound 3.078125, Q8.16
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 212992  # bound 3.25, Q8.16
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 224256  # bound 3.421875, Q8.16
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 235520  # bound 3.59375, Q8.16
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 246784  # bound 3.765625, Q8.16
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 258048  # bound 3.9375, Q8.16
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 269312  # bound 4.109375, Q8.16
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 280576  # bound 4.28125, Q8.16
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 291840  # bound 4.453125, Q8.16
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 303104  # bound 4.625, Q8.16
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 314368  # bound 4.796875, Q8.16
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 325632  # bound 4.96875, Q8.16
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 336896  # bound 5.140625, Q8.16
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 348160  # bound 5.3125, Q8.16
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 359424  # bound 5.484375, Q8.16
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 370688  # bound 5.65625, Q8.16
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 381952  # bound 5.828125, Q8.16
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_acc = _requant(r_acc, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -327680  # bound -5.0, Q8.16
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.8413543701171875), (-1.0, -0.158660888671875), (0.1234, 0.0677490234375), (-0.1234, -0.055633544921875), (3.99, 3.9898681640625), (-3.99, -0.0001373291015625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561126708984375), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7589263916015625), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512298583984375), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7899627685546875), (-5.967137997958223, 0.0), (4.288851319050831, 4.2888031005859375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7477874755859375), (-3.892132552769292, -0.00018310546875), (4.3581470681986385, 4.358123779296875), (0.4975346429891001, 0.3435821533203125), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0059051513671875), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
