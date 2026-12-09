"""GELU unit as a PyTorch function, generated from gelu_20b_3ae7650b69.json.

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

SEG_START128 = [-327680, -317440, -307200, -296960, -286720, -276480, -266240, -256000, -245760, -235520, -225280, -215040, -204800, -194560, -184320, -174080, -163840, -153600, -143360, -133120, -122880, -112640, -102400, -92160, -81920, -71680, -61440, -51200, -40960, -30720, -20480, -10240, 0, 10240, 20480, 30720, 40960, 51200, 61440, 71680, 81920, 92160, 102400, 112640, 122880, 133120, 143360, 153600, 163840, 174080, 184320, 194560, 204800, 215040, 225280, 235520, 245760, 256000, 266240, 276480, 286720, 296960, 307200, 317440]  # per-segment start, Q8.16
COEFF4 = [-3, -5, -8, -14, -23, -37, -56, -83, -118, -158, -202, -241, -264, -255, -195, -64, 155, 468, 866, 1318, 1772, 2152, 2375, 2357, 2039, 1399, 467, -668, -1871, -2980, -3830, -4292, -4292, -3830, -2980, -1871, -668, 467, 1399, 2039, 2357, 2375, 2152, 1772, 1318, 866, 468, 155, -64, -195, -255, -264, -241, -202, -158, -118, -83, -56, -37, -23, -14, -8, -5, -3]  # coefficient 4 of each segment, Q3.16
COEFF3 = [-2, -3, -6, -11, -19, -34, -56, -91, -143, -216, -315, -442, -594, -761, -924, -1049, -1094, -1001, -712, -172, 653, 1766, 3121, 4619, 6107, 7397, 8284, 8583, 8165, 6987, 5109, 2694, -11, -2715, -5125, -6996, -8166, -8576, -8272, -7382, -6092, -4605, -3111, -1761, -652, 171, 709, 997, 1089, 1046, 921, 759, 593, 442, 315, 216, 143, 92, 57, 34, 20, 11, 6, 3]  # coefficient 3 of each segment, Q3.16
COEFF2 = [-1, -2, -4, -8, -16, -28, -50, -84, -139, -224, -349, -526, -769, -1086, -1480, -1940, -2440, -2928, -3326, -3530, -3415, -2846, -1702, 109, 2617, 5774, 9440, 13384, 17302, 20848, 23681, 25512, 26146, 25515, 23687, 20855, 17310, 13392, 9447, 5779, 2619, 109, -1703, -2849, -3418, -3533, -3329, -2930, -2442, -1941, -1480, -1086, -769, -526, -349, -224, -139, -84, -49, -28, -16, -8, -4, -2]  # coefficient 2 of each segment, Q3.16
COEFF1 = [0, -1, -2, -4, -8, -14, -26, -47, -81, -137, -225, -360, -561, -849, -1248, -1781, -2465, -3305, -4286, -5365, -6460, -7453, -8180, -8447, -8039, -6742, -4375, -811, 3990, 9967, 16948, 24664, 32768, 40872, 48588, 55569, 61546, 66347, 69911, 72278, 73575, 73983, 73716, 72989, 71996, 70901, 69822, 68841, 68001, 67317, 66784, 66385, 66097, 65896, 65761, 65673, 65617, 65583, 65562, 65550, 65544, 65540, 65538, 65537]  # coefficient 1 of each segment, Q3.16
COEFF0 = [0, 0, 0, -1, -2, -3, -6, -12, -22, -38, -66, -111, -182, -291, -453, -688, -1017, -1466, -2058, -2811, -3735, -4824, -6050, -7357, -8655, -9822, -10706, -11127, -10895, -9819, -7728, -4484, 0, 5756, 12752, 20901, 30065, 40073, 50734, 61858, 73265, 84803, 96350, 107816, 119145, 130309, 141302, 152134, 162823, 173392, 183867, 194269, 204618, 214929, 225214, 235482, 245738, 255988, 266234, 276477, 286718, 296959, 307200, 317440]  # coefficient 0 of each segment, Q3.16


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -317440  # bound -4.84375, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -307200  # bound -4.6875, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -296960  # bound -4.53125, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -286720  # bound -4.375, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -276480  # bound -4.21875, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -266240  # bound -4.0625, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -256000  # bound -3.90625, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -245760  # bound -3.75, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -235520  # bound -3.59375, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -225280  # bound -3.4375, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -215040  # bound -3.28125, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -204800  # bound -3.125, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -194560  # bound -2.96875, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -184320  # bound -2.8125, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -174080  # bound -2.65625, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -163840  # bound -2.5, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -153600  # bound -2.34375, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -143360  # bound -2.1875, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -133120  # bound -2.03125, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -122880  # bound -1.875, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -112640  # bound -1.71875, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -102400  # bound -1.5625, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -92160  # bound -1.40625, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -81920  # bound -1.25, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -71680  # bound -1.09375, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -61440  # bound -0.9375, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -51200  # bound -0.78125, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -40960  # bound -0.625, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -30720  # bound -0.46875, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -20480  # bound -0.3125, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -10240  # bound -0.15625, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 0  # bound 0.0, Q8.16
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 10240  # bound 0.15625, Q8.16
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 20480  # bound 0.3125, Q8.16
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 30720  # bound 0.46875, Q8.16
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 40960  # bound 0.625, Q8.16
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 51200  # bound 0.78125, Q8.16
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 61440  # bound 0.9375, Q8.16
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 71680  # bound 1.09375, Q8.16
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 81920  # bound 1.25, Q8.16
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 92160  # bound 1.40625, Q8.16
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 102400  # bound 1.5625, Q8.16
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 112640  # bound 1.71875, Q8.16
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 122880  # bound 1.875, Q8.16
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 133120  # bound 2.03125, Q8.16
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 143360  # bound 2.1875, Q8.16
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 153600  # bound 2.34375, Q8.16
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 163840  # bound 2.5, Q8.16
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 174080  # bound 2.65625, Q8.16
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 184320  # bound 2.8125, Q8.16
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 194560  # bound 2.96875, Q8.16
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 204800  # bound 3.125, Q8.16
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 215040  # bound 3.28125, Q8.16
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 225280  # bound 3.4375, Q8.16
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 235520  # bound 3.59375, Q8.16
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 245760  # bound 3.75, Q8.16
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 256000  # bound 3.90625, Q8.16
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 266240  # bound 4.0625, Q8.16
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 276480  # bound 4.21875, Q8.16
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 286720  # bound 4.375, Q8.16
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 296960  # bound 4.53125, Q8.16
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 307200  # bound 4.6875, Q8.16
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 317440  # bound 4.84375, Q8.16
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
    r_bound = 327680  # bound 5.0, Q8.16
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841339111328125), (-1.0, -0.1586456298828125), (0.1234, 0.0677642822265625), (-0.1234, -0.055633544921875), (3.99, 3.9898681640625), (-3.99, -0.0001220703125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7589263916015625), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512298583984375), (2.7539587318079803, 2.7458343505859375), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.789947509765625), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7477874755859375), (-3.892132552769292, -0.0001983642578125), (4.3581470681986385, 4.3581390380859375), (0.4975346429891001, 0.3435821533203125), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0), (-4.508600682005232, -1.52587890625e-05), (2.0474929763235643, 2.0059051513671875), (1.766274138891001, 1.6979827880859375), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
