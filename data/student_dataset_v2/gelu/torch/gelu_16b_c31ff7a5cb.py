"""GELU unit as a PyTorch function, generated from gelu_16b_c31ff7a5cb.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.11, round_nearest, saturate); the output is a multiple of
2**-11. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START128 = [-10240, -9824, -9408, -8992, -8576, -8160, -7744, -7328, -6912, -6496, -6080, -5664, -5248, -4832, -4416, -4000, -3584, -3168, -2752, -2336, -1920, -1504, -1088, -672, -256, 160, 576, 992, 1408, 1824, 2240, 2656, 3072, 3488, 3904, 4320, 4736, 5152, 5568, 5984, 6400, 6816, 7232, 7648, 8064, 8480, 8896, 9312, 9728, 10144, 10560, 10976, 11392, 11808, 12224, 12640, 13056, 13472, 13888, 14304, 14720, 15136, 15552, 15968]  # per-segment start, Q8.11
COEFF4 = [0, 0, -1, -1, -3, -5, -7, -11, -14, -16, -16, -9, 6, 30, 64, 101, 133, 150, 139, 95, 19, -76, -170, -241, -271, -252, -189, -98, -2, 80, 132, 150, 139, 109, 72, 37, 11, -6, -15, -17, -15, -11, -8, -5, -3, -2, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 4 of each segment, Q3.12
COEFF3 = [0, 0, -1, -1, -2, -4, -8, -14, -23, -34, -48, -61, -69, -65, -40, 11, 94, 204, 328, 442, 521, 537, 475, 335, 136, -88, -295, -450, -530, -530, -463, -354, -230, -117, -28, 31, 61, 69, 63, 51, 37, 25, 16, 9, 5, 3, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 3 of each segment, Q3.12
COEFF2 = [0, 0, 0, -1, -2, -4, -8, -15, -26, -43, -68, -101, -140, -180, -211, -220, -188, -97, 64, 298, 590, 911, 1218, 1465, 1609, 1624, 1509, 1283, 986, 664, 361, 112, -66, -173, -217, -217, -189, -149, -109, -75, -48, -29, -17, -9, -5, -2, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 2 of each segment, Q3.12
COEFF1 = [0, 0, 0, 0, -1, -2, -5, -9, -17, -31, -53, -87, -136, -201, -281, -370, -454, -514, -524, -452, -273, 31, 465, 1013, 1642, 2303, 2943, 3513, 3976, 4311, 4517, 4611, 4618, 4567, 4486, 4397, 4314, 4245, 4193, 4156, 4131, 4116, 4106, 4101, 4099, 4097, 4097, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096]  # coefficient 1 of each segment, Q3.12
COEFF0 = [0, 0, 0, 0, 0, -1, -1, -3, -5, -10, -18, -32, -55, -88, -137, -203, -287, -386, -493, -593, -669, -696, -648, -499, -231, 170, 704, 1361, 2124, 2967, 3866, 4795, 5734, 6667, 7587, 8489, 9374, 10243, 11100, 11947, 12789, 13626, 14461, 15295, 16127, 16960, 17792, 18624, 19456, 20288, 21120, 21952, 22784, 23616, 24448, 25280, 26112, 26944, 27776, 28608, 29440, 30272, 31104, 31936]  # coefficient 0 of each segment, Q3.12


def _unit(r_x):
    """Input codes (Q8.11) -> result codes (Q8.11)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 11, 11, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.11
    r_bound = -9824  # bound -4.796875, Q8.11
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -9408  # bound -4.59375, Q8.11
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -8992  # bound -4.390625, Q8.11
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -8576  # bound -4.1875, Q8.11
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -8160  # bound -3.984375, Q8.11
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -7744  # bound -3.78125, Q8.11
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -7328  # bound -3.578125, Q8.11
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -6912  # bound -3.375, Q8.11
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -6496  # bound -3.171875, Q8.11
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -6080  # bound -2.96875, Q8.11
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -5664  # bound -2.765625, Q8.11
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -5248  # bound -2.5625, Q8.11
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -4832  # bound -2.359375, Q8.11
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -4416  # bound -2.15625, Q8.11
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -4000  # bound -1.953125, Q8.11
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -3584  # bound -1.75, Q8.11
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -3168  # bound -1.546875, Q8.11
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -2752  # bound -1.34375, Q8.11
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -2336  # bound -1.140625, Q8.11
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -1920  # bound -0.9375, Q8.11
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -1504  # bound -0.734375, Q8.11
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -1088  # bound -0.53125, Q8.11
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -672  # bound -0.328125, Q8.11
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -256  # bound -0.125, Q8.11
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 160  # bound 0.078125, Q8.11
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 576  # bound 0.28125, Q8.11
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 992  # bound 0.484375, Q8.11
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 1408  # bound 0.6875, Q8.11
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 1824  # bound 0.890625, Q8.11
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 2240  # bound 1.09375, Q8.11
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 2656  # bound 1.296875, Q8.11
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 3072  # bound 1.5, Q8.11
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 3488  # bound 1.703125, Q8.11
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 3904  # bound 1.90625, Q8.11
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 4320  # bound 2.109375, Q8.11
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 4736  # bound 2.3125, Q8.11
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 5152  # bound 2.515625, Q8.11
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 5568  # bound 2.71875, Q8.11
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 5984  # bound 2.921875, Q8.11
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 6400  # bound 3.125, Q8.11
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 6816  # bound 3.328125, Q8.11
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 7232  # bound 3.53125, Q8.11
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 7648  # bound 3.734375, Q8.11
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 8064  # bound 3.9375, Q8.11
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 8480  # bound 4.140625, Q8.11
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 8896  # bound 4.34375, Q8.11
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 9312  # bound 4.546875, Q8.11
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 9728  # bound 4.75, Q8.11
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 10144  # bound 4.953125, Q8.11
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 10560  # bound 5.15625, Q8.11
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 10976  # bound 5.359375, Q8.11
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 11392  # bound 5.5625, Q8.11
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 11808  # bound 5.765625, Q8.11
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 12224  # bound 5.96875, Q8.11
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 12640  # bound 6.171875, Q8.11
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 13056  # bound 6.375, Q8.11
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 13472  # bound 6.578125, Q8.11
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 13888  # bound 6.78125, Q8.11
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 14304  # bound 6.984375, Q8.11
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 14720  # bound 7.1875, Q8.11
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 15136  # bound 7.390625, Q8.11
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 15552  # bound 7.59375, Q8.11
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 15968  # bound 7.796875, Q8.11
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 11, r_const, 11)  # exact subtract
    r_x = _requant(r_x, 11, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _requant(r_acc, 12, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 12)  # exact add
    r_acc = _requant(r_acc, 12, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 12)  # exact add
    r_acc = _requant(r_acc, 12, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 12)  # exact add
    r_acc = _requant(r_acc, 12, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 12)  # exact add
    r_acc = _requant(r_acc, 12, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_acc = _requant(r_acc, 11, 11, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into output Q8.11
    r_bound = -10240  # bound -5.0, Q8.11
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.11
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 16384  # bound 8.0, Q8.11
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 11, 11, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into output Q8.11
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 11, -524288, 524287, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 2048
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.84130859375), (-1.0, -0.158203125), (0.1234, 0.06787109375), (-0.1234, -0.0556640625), (3.99, 3.990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.75927734375), (4.95306692733266, 4.953125), (1.2796293092061584, 1.1513671875), (2.7539587318079803, 2.74609375), (0.523499897585074, 0.36669921875), (5.220869085453218, 5.220703125), (3.790242649458385, 3.7900390625), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.748046875), (-3.892132552769292, 0.0), (4.3581470681986385, 4.35791015625), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.16357421875), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005859375), (1.766274138891001, 1.69775390625), (-256.0, 0.0), (255.99951171875, 255.99951171875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
