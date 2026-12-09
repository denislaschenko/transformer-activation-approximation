"""GELU unit as a PyTorch function, generated from gelu_20b_7e5d9a9fa3.json.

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

SEG_START128 = [-524288, -513024, -501760, -490496, -479232, -467968, -456704, -445440, -434176, -422912, -411648, -400384, -389120, -377856, -366592, -355328, -344064, -332800, -321536, -310272, -299008, -287744, -276480, -265216, -253952, -242688, -231424, -220160, -208896, -197632, -186368, -175104, -163840, -152576, -141312, -130048, -118784, -107520, -96256, -84992, -73728, -62464, -51200, -39936, -28672, -17408, -6144, 5120, 16384, 27648, 38912, 50176, 61440, 72704, 83968, 95232, 106496, 117760, 129024, 140288, 151552, 162816, 174080, 185344]  # per-segment start, Q8.16
COEFF4 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -2, -4, -8, -14, -26, -45, -75, -120, -182, -263, -356, -449, -518, -523, -416, -144, 338, 1046, 1952, 2961, 3913, 4599, 4789, 4296, 3028, 1039, -1455, -4095, -6443, -8080, -8699, -8182, -6627, -4327, -1696, 828, 2875, 4213, 4775, 4640, 3990, 3052, 2041, 1121, 393, -109, -399, -519]  # coefficient 4 of each segment, Q2.17
COEFF3 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -2, -5, -10, -19, -36, -67, -118, -199, -324, -504, -749, -1060, -1421, -1788, -2084, -2195, -1975, -1264, 76, 2120, 4830, 8024, 11356, 14351, 16467, 17200, 16196, 13353, 8876, 3262, -2778, -8452, -13038, -16018, -17167, -16565, -14547, -11610, -8295, -5083, -2331, -233, 1162, 1921, 2179, 2093, 1812]  # coefficient 3 of each segment, Q2.17
COEFF2 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -2, -3, -7, -15, -30, -57, -105, -187, -323, -537, -861, -1327, -1966, -2790, -3784, -4880, -5946, -6771, -7069, -6497, -4705, -1398, 3584, 10191, 18111, 26766, 35355, 42962, 48692, 51831, 51976, 49105, 43591, 36123, 27583, 18895, 10874, 4125, -1016, -4476, -6398, -7067, -6833, -6041, -4985, -3883, -2875]  # coefficient 2 of each segment, Q2.17
COEFF1 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -3, -7, -14, -29, -55, -104, -190, -335, -571, -943, -1503, -2316, -3442, -4930, -6795, -8993, -11393, -13756, -15722, -16818, -16490, -14164, -9328, -1622, 9074, 22579, 38400, 55760, 73690, 91144, 107140, 120881, 131844, 139822, 144907, 147442, 147928, 146937, 145029, 142686, 140277, 138054, 136156, 134633, 133476]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -2, -3, -7, -14, -27, -52, -96, -172, -300, -507, -831, -1321, -2035, -3037, -4390, -6140, -8304, -10846, -13659, -16546, -19213, -21271, -22254, -21656, -18974, -13762, -5685, 5439, 19618, 36686, 56318, 78079, 101468, 125977, 151134, 176542, 201899, 226999, 251728, 276044, 299959, 323519, 346785, 369820]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -513024  # bound -7.828125, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -501760  # bound -7.65625, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -490496  # bound -7.484375, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -479232  # bound -7.3125, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -467968  # bound -7.140625, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -456704  # bound -6.96875, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -445440  # bound -6.796875, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -434176  # bound -6.625, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -422912  # bound -6.453125, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -411648  # bound -6.28125, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -400384  # bound -6.109375, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -389120  # bound -5.9375, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -377856  # bound -5.765625, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -366592  # bound -5.59375, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -355328  # bound -5.421875, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -344064  # bound -5.25, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -332800  # bound -5.078125, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -321536  # bound -4.90625, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -310272  # bound -4.734375, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -299008  # bound -4.5625, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -287744  # bound -4.390625, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -276480  # bound -4.21875, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -265216  # bound -4.046875, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -253952  # bound -3.875, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -242688  # bound -3.703125, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -231424  # bound -3.53125, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -220160  # bound -3.359375, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -208896  # bound -3.1875, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -197632  # bound -3.015625, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -186368  # bound -2.84375, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -175104  # bound -2.671875, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = -163840  # bound -2.5, Q8.16
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = -152576  # bound -2.328125, Q8.16
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = -141312  # bound -2.15625, Q8.16
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = -130048  # bound -1.984375, Q8.16
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = -118784  # bound -1.8125, Q8.16
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = -107520  # bound -1.640625, Q8.16
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = -96256  # bound -1.46875, Q8.16
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = -84992  # bound -1.296875, Q8.16
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = -73728  # bound -1.125, Q8.16
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = -62464  # bound -0.953125, Q8.16
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = -51200  # bound -0.78125, Q8.16
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = -39936  # bound -0.609375, Q8.16
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = -28672  # bound -0.4375, Q8.16
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = -17408  # bound -0.265625, Q8.16
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = -6144  # bound -0.09375, Q8.16
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 5120  # bound 0.078125, Q8.16
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 16384  # bound 0.25, Q8.16
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 27648  # bound 0.421875, Q8.16
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 38912  # bound 0.59375, Q8.16
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 50176  # bound 0.765625, Q8.16
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 61440  # bound 0.9375, Q8.16
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 72704  # bound 1.109375, Q8.16
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 83968  # bound 1.28125, Q8.16
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 95232  # bound 1.453125, Q8.16
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 106496  # bound 1.625, Q8.16
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 117760  # bound 1.796875, Q8.16
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 129024  # bound 1.96875, Q8.16
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 140288  # bound 2.140625, Q8.16
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 151552  # bound 2.3125, Q8.16
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 162816  # bound 2.484375, Q8.16
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 174080  # bound 2.65625, Q8.16
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 185344  # bound 2.828125, Q8.16
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q4.15
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _requant(r_acc, 17, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -524288  # bound -8.0, Q8.16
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.8413543701171875), (-1.0, -0.1586456298828125), (0.1234, 0.067779541015625), (-0.1234, -0.055633544921875), (3.99, 3.9900054931640625), (-3.99, -0.0001220703125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611572265625), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759246826171875), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.7458648681640625), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7902374267578125), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, -0.00018310546875), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0), (-4.508600682005232, -1.52587890625e-05), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.697998046875), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
