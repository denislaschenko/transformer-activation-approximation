"""GELU unit as a PyTorch function, generated from gelu_16b_e14c14088e.json.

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

SEG_START128 = [-20480, -19968, -19456, -18944, -18432, -17920, -17408, -16896, -16384, -15872, -15360, -14848, -14336, -13824, -13312, -12800, -12288, -11776, -11264, -10752, -10240, -9728, -9216, -8704, -8192, -7680, -7168, -6656, -6144, -5632, -5120, -4608, -4096, -3584, -3072, -2560, -2048, -1536, -1024, -512, 0, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120, 5632, 6144, 6656, 7168, 7680, 8192, 8704, 9216, 9728, 10240, 10752, 11264, 11776]  # per-segment start, Q8.12
COEFF4 = [0, 0, -1, -1, -2, -3, -4, -6, -8, -11, -14, -18, -23, -27, -31, -33, -33, -29, -21, -6, 16, 46, 82, 125, 171, 216, 256, 286, 300, 293, 261, 203, 121, 18, -98, -219, -333, -431, -502, -539, -539, -502, -431, -333, -219, -98, 18, 121, 203, 261, 293, 300, 286, 256, 216, 171, 125, 82, 46, 16, -6, -21, -29, -33]  # coefficient 4 of each segment, Q2.13
COEFF3 = [0, 0, -1, -1, -2, -2, -4, -6, -9, -13, -18, -25, -34, -45, -59, -74, -91, -107, -122, -133, -136, -128, -106, -65, -2, 83, 191, 320, 464, 615, 762, 893, 996, 1057, 1066, 1017, 907, 740, 523, 270, -1, -272, -524, -740, -908, -1017, -1066, -1056, -995, -892, -761, -614, -463, -319, -191, -83, 2, 65, 105, 128, 136, 132, 122, 107]  # coefficient 3 of each segment, Q2.13
COEFF2 = [0, 0, 0, -1, -1, -2, -3, -5, -8, -12, -17, -26, -37, -52, -71, -96, -127, -164, -207, -255, -305, -354, -398, -430, -442, -427, -375, -280, -133, 69, 327, 637, 991, 1375, 1773, 2163, 2523, 2832, 3068, 3217, 3268, 3217, 3069, 2832, 2524, 2163, 1773, 1376, 991, 637, 327, 69, -133, -280, -376, -427, -442, -430, -398, -355, -305, -255, -207, -164]  # coefficient 2 of each segment, Q2.13
COEFF1 = [0, 0, 0, 0, -1, -1, -2, -3, -4, -7, -10, -15, -23, -34, -49, -70, -98, -134, -180, -238, -308, -391, -485, -589, -698, -808, -909, -992, -1044, -1053, -1005, -885, -683, -387, 6, 499, 1085, 1756, 2496, 3283, 4096, 4909, 5696, 6436, 7107, 7693, 8186, 8579, 8875, 9077, 9197, 9245, 9236, 9184, 9101, 9000, 8890, 8781, 8677, 8583, 8500, 8430, 8372, 8326]  # coefficient 1 of each segment, Q2.13
COEFF0 = [0, 0, 0, 0, 0, 0, 0, -1, -1, -2, -3, -4, -7, -10, -15, -23, -33, -48, -67, -93, -127, -171, -225, -292, -373, -467, -574, -693, -821, -953, -1082, -1201, -1300, -1368, -1392, -1362, -1264, -1087, -822, -461, 0, 563, 1226, 1985, 2832, 3758, 4752, 5800, 6892, 8015, 9158, 10311, 11467, 12619, 13762, 14893, 16011, 17116, 18207, 19285, 20353, 21411, 22461, 23504]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = -19968  # bound -4.875, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -19456  # bound -4.75, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -18944  # bound -4.625, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -18432  # bound -4.5, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -17920  # bound -4.375, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -17408  # bound -4.25, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -16896  # bound -4.125, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -16384  # bound -4.0, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -15872  # bound -3.875, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -15360  # bound -3.75, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -14848  # bound -3.625, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -14336  # bound -3.5, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -13824  # bound -3.375, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -13312  # bound -3.25, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -12800  # bound -3.125, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -12288  # bound -3.0, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -11776  # bound -2.875, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -11264  # bound -2.75, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -10752  # bound -2.625, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -10240  # bound -2.5, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -9728  # bound -2.375, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -9216  # bound -2.25, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -8704  # bound -2.125, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -8192  # bound -2.0, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -7680  # bound -1.875, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -7168  # bound -1.75, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -6656  # bound -1.625, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -6144  # bound -1.5, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -5632  # bound -1.375, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -5120  # bound -1.25, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -4608  # bound -1.125, Q8.12
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = -4096  # bound -1.0, Q8.12
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = -3584  # bound -0.875, Q8.12
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = -3072  # bound -0.75, Q8.12
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = -2560  # bound -0.625, Q8.12
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = -2048  # bound -0.5, Q8.12
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = -1536  # bound -0.375, Q8.12
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = -1024  # bound -0.25, Q8.12
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = -512  # bound -0.125, Q8.12
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 0  # bound 0.0, Q8.12
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 512  # bound 0.125, Q8.12
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 1024  # bound 0.25, Q8.12
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 1536  # bound 0.375, Q8.12
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 2048  # bound 0.5, Q8.12
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 2560  # bound 0.625, Q8.12
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 3072  # bound 0.75, Q8.12
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 3584  # bound 0.875, Q8.12
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 4096  # bound 1.0, Q8.12
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 4608  # bound 1.125, Q8.12
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 5120  # bound 1.25, Q8.12
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 5632  # bound 1.375, Q8.12
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 6144  # bound 1.5, Q8.12
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 6656  # bound 1.625, Q8.12
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 7168  # bound 1.75, Q8.12
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 7680  # bound 1.875, Q8.12
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 8192  # bound 2.0, Q8.12
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 8704  # bound 2.125, Q8.12
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 9216  # bound 2.25, Q8.12
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 9728  # bound 2.375, Q8.12
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 10240  # bound 2.5, Q8.12
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 10752  # bound 2.625, Q8.12
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 11264  # bound 2.75, Q8.12
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 11776  # bound 2.875, Q8.12
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 12, r_const, 12)  # exact subtract
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 25, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 13, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 25, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 13, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 25, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 13, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 25, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 13, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_acc = _requant(r_acc, 13, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into output Q8.12
    r_bound = -20480  # bound -5.0, Q8.12
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.12
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 12288  # bound 3.0, Q8.12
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.84130859375), (-1.0, -0.15869140625), (0.1234, 0.06787109375), (-0.1234, -0.055419921875), (3.99, 3.989990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561279296875), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.75927734375), (4.95306692733266, 4.953125), (1.2796293092061584, 1.151123046875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.220947265625), (3.790242649458385, 3.790283203125), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, -0.000244140625), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.006103515625), (1.766274138891001, 1.6982421875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
