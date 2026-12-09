"""GELU unit as a PyTorch function, generated from gelu_20b_70d19b3550.json.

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

SEG_START128 = [-262144, -253952, -245760, -237568, -229376, -221184, -212992, -204800, -196608, -188416, -180224, -172032, -163840, -155648, -147456, -139264, -131072, -122880, -114688, -106496, -98304, -90112, -81920, -73728, -65536, -57344, -49152, -40960, -32768, -24576, -16384, -8192, 0, 8192, 16384, 24576, 32768, 40960, 49152, 57344, 65536, 73728, 81920, 90112, 98304, 106496, 114688, 122880, 131072, 139264, 147456, 155648, 163840, 172032, 180224, 188416, 196608, 204800, 212992, 221184, 229376, 237568, 245760, 253952]  # per-segment start, Q8.15
COEFF4 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -3, -8, -18, -39, -75, -129, -198, -255, -251, -111, 241, 824, 1549, 2181, 2388, 1876, 569, -1271, -3075, -4194, -4194, -3075, -1271, 569, 1876, 2388, 2181, 1549, 824, 241, -111, -251, -255, -198, -129, -75, -39, -18, -8, -3, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 4 of each segment, Q3.16
COEFF3 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -4, -11, -28, -66, -139, -268, -468, -731, -996, -1125, -901, -81, 1488, 3715, 6167, 8100, 8691, 7391, 4241, -47, -4316, -7420, -8668, -8043, -6103, -3668, -1468, 77, 884, 1106, 982, 723, 465, 268, 140, 67, 29, 12, 4, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 3 of each segment, Q3.16
COEFF2 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -3, -10, -25, -62, -140, -294, -570, -1016, -1655, -2437, -3179, -3531, -2999, -1061, 2610, 7913, 14166, 20173, 24542, 26150, 24563, 20208, 14201, 7939, 2620, -1065, -3011, -3545, -3190, -2444, -1658, -1016, -569, -292, -139, -61, -25, -9, -3, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 2 of each segment, Q3.16
COEFF1 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -4, -13, -33, -81, -185, -394, -783, -1444, -2465, -3879, -5586, -7270, -8354, -8038, -5460, 51, 8684, 19964, 32768, 45572, 56852, 65485, 70996, 73575, 73890, 72806, 71122, 69415, 68001, 66980, 66319, 65930, 65721, 65617, 65569, 65549, 65540, 65537, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536]  # coefficient 1 of each segment, Q3.16
COEFF0 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -3, -8, -22, -53, -123, -265, -537, -1017, -1803, -2982, -4594, -6567, -8655, -10398, -11139, -10110, -6575, 0, 9809, 22658, 38013, 55138, 73265, 91737, 110094, 128090, 145653, 162823, 179687, 196343, 212869, 229323, 245738, 262136, 278525, 294911, 311296, 327680, 344064, 360448, 376832, 393216, 409600, 425984, 442368, 458752, 475136, 491520, 507904]  # coefficient 0 of each segment, Q3.16


def _unit(r_x):
    """Input codes (Q8.15) -> result codes (Q8.15)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 15, 15, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.15
    r_bound = -253952  # bound -7.75, Q8.15
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -245760  # bound -7.5, Q8.15
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -237568  # bound -7.25, Q8.15
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -229376  # bound -7.0, Q8.15
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -221184  # bound -6.75, Q8.15
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -212992  # bound -6.5, Q8.15
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -204800  # bound -6.25, Q8.15
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -196608  # bound -6.0, Q8.15
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -188416  # bound -5.75, Q8.15
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -180224  # bound -5.5, Q8.15
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -172032  # bound -5.25, Q8.15
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -163840  # bound -5.0, Q8.15
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -155648  # bound -4.75, Q8.15
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -147456  # bound -4.5, Q8.15
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -139264  # bound -4.25, Q8.15
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -131072  # bound -4.0, Q8.15
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -122880  # bound -3.75, Q8.15
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -114688  # bound -3.5, Q8.15
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -106496  # bound -3.25, Q8.15
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -98304  # bound -3.0, Q8.15
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -90112  # bound -2.75, Q8.15
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -81920  # bound -2.5, Q8.15
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -73728  # bound -2.25, Q8.15
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -65536  # bound -2.0, Q8.15
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -57344  # bound -1.75, Q8.15
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -49152  # bound -1.5, Q8.15
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -40960  # bound -1.25, Q8.15
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -32768  # bound -1.0, Q8.15
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -24576  # bound -0.75, Q8.15
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -16384  # bound -0.5, Q8.15
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -8192  # bound -0.25, Q8.15
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 0  # bound 0.0, Q8.15
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 8192  # bound 0.25, Q8.15
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 16384  # bound 0.5, Q8.15
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 24576  # bound 0.75, Q8.15
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 32768  # bound 1.0, Q8.15
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 40960  # bound 1.25, Q8.15
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 49152  # bound 1.5, Q8.15
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 57344  # bound 1.75, Q8.15
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 65536  # bound 2.0, Q8.15
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 73728  # bound 2.25, Q8.15
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 81920  # bound 2.5, Q8.15
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 90112  # bound 2.75, Q8.15
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 98304  # bound 3.0, Q8.15
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 106496  # bound 3.25, Q8.15
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 114688  # bound 3.5, Q8.15
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 122880  # bound 3.75, Q8.15
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 131072  # bound 4.0, Q8.15
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 139264  # bound 4.25, Q8.15
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 147456  # bound 4.5, Q8.15
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 155648  # bound 4.75, Q8.15
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 163840  # bound 5.0, Q8.15
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 172032  # bound 5.25, Q8.15
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 180224  # bound 5.5, Q8.15
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 188416  # bound 5.75, Q8.15
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 196608  # bound 6.0, Q8.15
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 204800  # bound 6.25, Q8.15
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 212992  # bound 6.5, Q8.15
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 221184  # bound 6.75, Q8.15
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 229376  # bound 7.0, Q8.15
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 237568  # bound 7.25, Q8.15
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 245760  # bound 7.5, Q8.15
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 253952  # bound 7.75, Q8.15
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 15, r_const, 15)  # exact subtract
    r_x = _requant(r_x, 15, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q4.15
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _requant(r_acc, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 30, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 30, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 30, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 30, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_acc = _requant(r_acc, 15, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into output Q8.15
    r_bound = -262144  # bound -8.0, Q8.15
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841339111328125), (-1.0, -0.158660888671875), (0.1234, 0.067779541015625), (-0.1234, -0.055633544921875), (3.99, 3.9898681640625), (-3.99, -0.0001220703125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561187744140625), (-2.7625594348335563, -0.007904052734375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7589111328125), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.745880126953125), (0.523499897585074, 0.36627197265625), (5.220869085453218, 5.220855712890625), (3.790242649458385, 3.78997802734375), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, -0.00018310546875), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.019500732421875), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99996948242188, 255.99996948242188)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
