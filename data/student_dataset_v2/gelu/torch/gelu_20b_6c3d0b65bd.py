"""GELU unit as a PyTorch function, generated from gelu_20b_6c3d0b65bd.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.17, round_nearest, saturate); the output is a multiple of
2**-17. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START128 = [-393216, -380928, -368640, -356352, -344064, -331776, -319488, -307200, -294912, -282624, -270336, -258048, -245760, -233472, -221184, -208896, -196608, -184320, -172032, -159744, -147456, -135168, -122880, -110592, -98304, -86016, -73728, -61440, -49152, -36864, -24576, -12288, 0, 12288, 24576, 36864, 49152, 61440, 73728, 86016, 98304, 110592, 122880, 135168, 147456, 159744, 172032, 184320, 196608, 208896, 221184, 233472, 245760, 258048, 270336, 282624, 294912, 307200, 319488, 331776, 344064, 356352, 368640, 380928]  # per-segment start, Q8.17
COEFF4 = [-529, -497, -426, -306, -129, 111, 419, 795, 1235, 1731, 2267, 2822, 3370, 3876, 4307, 4624, 4790, 4772, 4542, 4084, 3391, 2472, 1351, 65, -1334, -2784, -4214, -5551, -6723, -7667, -8327, -8668, -8668, -8327, -7667, -6723, -5551, -4214, -2784, -1334, 65, 1351, 2472, 3391, 4084, 4542, 4772, 4790, 4624, 4307, 3876, 3370, 2822, 2267, 1731, 1235, 795, 419, 111, -129, -306, -426, -497, -529]  # coefficient 4 of each segment, Q2.17
COEFF3 = [-1453, -1652, -1840, -2001, -2117, -2167, -2128, -1972, -1676, -1214, -566, 284, 1343, 2609, 4065, 5684, 7423, 9225, 11021, 12731, 14269, 15547, 16479, 16990, 17017, 16517, 15472, 13888, 11800, 9272, 6388, 3255, -5, -3265, -6397, -9279, -11806, -13891, -15473, -16517, -17015, -16986, -16474, -15541, -14262, -12724, -11014, -9219, -7418, -5680, -4062, -2607, -1343, -284, 565, 1213, 1674, 1970, 2126, 2165, 2115, 1999, 1838, 1651]  # coefficient 3 of each segment, Q2.17
COEFF2 = [-2033, -2469, -2960, -3500, -4078, -4680, -5283, -5858, -6370, -6775, -7024, -7062, -6832, -6275, -5336, -3965, -2122, 218, 3064, 6402, 10196, 14386, 18886, 23589, 28368, 33080, 37575, 41701, 45311, 48273, 50475, 51832, 52290, 51833, 50477, 48276, 45314, 41704, 37579, 33083, 28371, 23592, 18889, 14388, 10198, 6403, 3065, 218, -2122, -3966, -5337, -6276, -6833, -7063, -7025, -6776, -6371, -5859, -5283, -4680, -4078, -3500, -2960, -2470]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-1566, -1987, -2495, -3100, -3810, -4631, -5565, -6610, -7758, -8993, -10289, -11614, -12921, -14155, -15250, -16129, -16708, -16894, -16594, -15714, -14165, -11865, -8750, -4770, 102, 5865, 12494, 19933, 28100, 36885, 46155, 55760, 65536, 75312, 84917, 94187, 102972, 111139, 118578, 125207, 130970, 135842, 139822, 142937, 145237, 146786, 147666, 147966, 147780, 147201, 146322, 145227, 143993, 142686, 141361, 140065, 138830, 137682, 136637, 135703, 134882, 134172, 133567, 133059]  # coefficient 1 of each segment, Q2.17
COEFF0 = [-531, -697, -906, -1168, -1491, -1885, -2362, -2932, -3605, -4390, -5293, -6320, -7470, -8740, -10120, -11593, -13135, -14713, -16287, -17807, -19213, -20439, -21412, -22053, -22278, -22006, -21152, -19638, -17391, -14350, -10460, -5685, 0, 6603, 14116, 22514, 31761, 41802, 52576, 64010, 76026, 88539, 101468, 114729, 128243, 141937, 155745, 169607, 183473, 197303, 211064, 224732, 238290, 251728, 265043, 278234, 291307, 304268, 317126, 329891, 342573, 355184, 367734, 380231]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.17) -> result codes (Q8.17)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 17, 17, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q2.17
    r_bound = -380928  # bound -2.90625, Q8.17
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -368640  # bound -2.8125, Q8.17
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -356352  # bound -2.71875, Q8.17
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -344064  # bound -2.625, Q8.17
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -331776  # bound -2.53125, Q8.17
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -319488  # bound -2.4375, Q8.17
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -307200  # bound -2.34375, Q8.17
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -294912  # bound -2.25, Q8.17
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -282624  # bound -2.15625, Q8.17
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -270336  # bound -2.0625, Q8.17
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -258048  # bound -1.96875, Q8.17
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -245760  # bound -1.875, Q8.17
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -233472  # bound -1.78125, Q8.17
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -221184  # bound -1.6875, Q8.17
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -208896  # bound -1.59375, Q8.17
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -196608  # bound -1.5, Q8.17
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -184320  # bound -1.40625, Q8.17
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -172032  # bound -1.3125, Q8.17
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -159744  # bound -1.21875, Q8.17
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -147456  # bound -1.125, Q8.17
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -135168  # bound -1.03125, Q8.17
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -122880  # bound -0.9375, Q8.17
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -110592  # bound -0.84375, Q8.17
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -98304  # bound -0.75, Q8.17
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -86016  # bound -0.65625, Q8.17
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -73728  # bound -0.5625, Q8.17
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -61440  # bound -0.46875, Q8.17
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -49152  # bound -0.375, Q8.17
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -36864  # bound -0.28125, Q8.17
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -24576  # bound -0.1875, Q8.17
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -12288  # bound -0.09375, Q8.17
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 0  # bound 0.0, Q8.17
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 12288  # bound 0.09375, Q8.17
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 24576  # bound 0.1875, Q8.17
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 36864  # bound 0.28125, Q8.17
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 49152  # bound 0.375, Q8.17
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 61440  # bound 0.46875, Q8.17
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 73728  # bound 0.5625, Q8.17
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 86016  # bound 0.65625, Q8.17
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 98304  # bound 0.75, Q8.17
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 110592  # bound 0.84375, Q8.17
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 122880  # bound 0.9375, Q8.17
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 135168  # bound 1.03125, Q8.17
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 147456  # bound 1.125, Q8.17
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 159744  # bound 1.21875, Q8.17
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 172032  # bound 1.3125, Q8.17
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 184320  # bound 1.40625, Q8.17
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 196608  # bound 1.5, Q8.17
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 208896  # bound 1.59375, Q8.17
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 221184  # bound 1.6875, Q8.17
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 233472  # bound 1.78125, Q8.17
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 245760  # bound 1.875, Q8.17
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 258048  # bound 1.96875, Q8.17
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 270336  # bound 2.0625, Q8.17
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 282624  # bound 2.15625, Q8.17
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 294912  # bound 2.25, Q8.17
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 307200  # bound 2.34375, Q8.17
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 319488  # bound 2.4375, Q8.17
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 331776  # bound 2.53125, Q8.17
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 344064  # bound 2.625, Q8.17
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 356352  # bound 2.71875, Q8.17
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 368640  # bound 2.8125, Q8.17
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 380928  # bound 2.90625, Q8.17
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 17, r_const, 17)  # exact subtract
    r_x = _requant(r_x, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q2.17
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 34, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 34, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 34, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 34, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _requant(r_acc, 17, 17, -33554432, 33554431, 'round_nearest', 'saturate')  # round/overflow into output Q8.17
    r_bound = -393216  # bound -3.0, Q8.17
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.17
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 393216  # bound 3.0, Q8.17
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 17, 17, -33554432, 33554431, 'round_nearest', 'saturate')  # round/overflow into output Q8.17
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 17, -33554432, 33554431, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 131072
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.8413467407226562), (-1.0, -0.15865325927734375), (0.1234, 0.06775665283203125), (-0.1234, -0.055633544921875), (3.99, 3.9899978637695312), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7592391967773438), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512374877929688), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.36627960205078125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7902450561523438), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7477951049804688), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358146667480469), (0.4975346429891001, 0.34358978271484375), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.6979598999023438), (-256.0, 0.0), (255.99999237060547, 255.99999237060547)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
