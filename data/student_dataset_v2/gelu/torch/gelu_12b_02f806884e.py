"""GELU unit as a PyTorch function, generated from gelu_12b_02f806884e.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.8, round_nearest, saturate); the output is a multiple of
2**-8. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START128 = [-512, -484, -456, -428, -400, -372, -344, -316, -288, -260, -232, -204, -176, -148, -120, -92, -64, -36, -8, 20, 48, 76, 104, 132, 160, 188, 216, 244, 272, 300, 328, 356, 384, 412, 440, 468, 496, 524, 552, 580, 608, 636, 664, 692, 720, 748, 776, 804, 832, 860, 888, 916, 944, 972, 1000, 1028, 1056, 1084, 1112, 1140, 1168, 1196, 1224, 1252]  # per-segment start, Q8.8
COEFF3 = [1, 4, 7, 10, 14, 18, 22, 26, 29, 32, 33, 33, 32, 29, 25, 19, 13, 6, -2, -9, -16, -22, -27, -30, -32, -33, -33, -31, -28, -25, -21, -17, -13, -9, -5, -2, 0, 2, 3, 4, 4, 4, 4, 4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 3 of each segment, Q3.8
COEFF2 = [-14, -14, -12, -10, -7, -2, 4, 11, 20, 29, 40, 51, 62, 72, 82, 90, 96, 100, 102, 102, 99, 94, 86, 78, 68, 57, 46, 35, 25, 16, 8, 1, -4, -8, -11, -13, -14, -14, -13, -12, -11, -10, -8, -7, -6, -5, -4, -3, -2, -2, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 2 of each segment, Q3.8
COEFF1 = [-22, -25, -28, -30, -32, -33, -33, -31, -28, -22, -15, -5, 8, 22, 39, 58, 78, 99, 122, 144, 166, 187, 207, 225, 240, 254, 265, 274, 281, 285, 288, 289, 289, 287, 285, 282, 280, 277, 274, 271, 268, 266, 264, 262, 261, 260, 259, 258, 258, 257, 257, 257, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256]  # coefficient 1 of each segment, Q3.8
COEFF0 = [-12, -14, -17, -20, -24, -27, -31, -34, -38, -40, -42, -43, -43, -42, -38, -33, -26, -16, -4, 11, 28, 47, 68, 92, 117, 145, 173, 202, 233, 264, 295, 327, 358, 390, 421, 452, 483, 513, 543, 573, 603, 632, 661, 690, 718, 747, 775, 803, 832, 860, 888, 916, 944, 972, 1000, 1028, 1056, 1084, 1112, 1140, 1168, 1196, 1224, 1252]  # coefficient 0 of each segment, Q3.8


def _unit(r_x):
    """Input codes (Q8.8) -> result codes (Q8.8)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 8, 8, -2048, 2047, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.8
    r_bound = -484  # bound -1.890625, Q8.8
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -456  # bound -1.78125, Q8.8
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -428  # bound -1.671875, Q8.8
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -400  # bound -1.5625, Q8.8
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -372  # bound -1.453125, Q8.8
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -344  # bound -1.34375, Q8.8
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -316  # bound -1.234375, Q8.8
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -288  # bound -1.125, Q8.8
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -260  # bound -1.015625, Q8.8
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -232  # bound -0.90625, Q8.8
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -204  # bound -0.796875, Q8.8
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -176  # bound -0.6875, Q8.8
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -148  # bound -0.578125, Q8.8
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -120  # bound -0.46875, Q8.8
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -92  # bound -0.359375, Q8.8
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -64  # bound -0.25, Q8.8
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -36  # bound -0.140625, Q8.8
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -8  # bound -0.03125, Q8.8
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 20  # bound 0.078125, Q8.8
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 48  # bound 0.1875, Q8.8
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 76  # bound 0.296875, Q8.8
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 104  # bound 0.40625, Q8.8
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 132  # bound 0.515625, Q8.8
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 160  # bound 0.625, Q8.8
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 188  # bound 0.734375, Q8.8
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 216  # bound 0.84375, Q8.8
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 244  # bound 0.953125, Q8.8
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 272  # bound 1.0625, Q8.8
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 300  # bound 1.171875, Q8.8
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 328  # bound 1.28125, Q8.8
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 356  # bound 1.390625, Q8.8
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 384  # bound 1.5, Q8.8
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 412  # bound 1.609375, Q8.8
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 440  # bound 1.71875, Q8.8
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 468  # bound 1.828125, Q8.8
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 496  # bound 1.9375, Q8.8
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 524  # bound 2.046875, Q8.8
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 552  # bound 2.15625, Q8.8
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 580  # bound 2.265625, Q8.8
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 608  # bound 2.375, Q8.8
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 636  # bound 2.484375, Q8.8
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 664  # bound 2.59375, Q8.8
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 692  # bound 2.703125, Q8.8
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 720  # bound 2.8125, Q8.8
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 748  # bound 2.921875, Q8.8
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 776  # bound 3.03125, Q8.8
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 804  # bound 3.140625, Q8.8
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 832  # bound 3.25, Q8.8
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 860  # bound 3.359375, Q8.8
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 888  # bound 3.46875, Q8.8
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 916  # bound 3.578125, Q8.8
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 944  # bound 3.6875, Q8.8
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 972  # bound 3.796875, Q8.8
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 1000  # bound 3.90625, Q8.8
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 1028  # bound 4.015625, Q8.8
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 1056  # bound 4.125, Q8.8
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 1084  # bound 4.234375, Q8.8
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 1112  # bound 4.34375, Q8.8
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 1140  # bound 4.453125, Q8.8
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 1168  # bound 4.5625, Q8.8
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 1196  # bound 4.671875, Q8.8
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 1224  # bound 4.78125, Q8.8
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 1252  # bound 4.890625, Q8.8
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 8, r_const, 8)  # exact subtract
    r_x = _requant(r_x, 8, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.8
    r_acc = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 16, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 8, r_coeff, 8)  # exact add
    r_acc = _requant(r_acc, 8, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 16, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 8, r_coeff, 8)  # exact add
    r_acc = _requant(r_acc, 8, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 16, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 8, r_coeff, 8)  # exact add
    r_acc = _requant(r_acc, 8, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_acc = _requant(r_acc, 8, 8, -65536, 65535, 'round_nearest', 'saturate')  # round/overflow into output Q8.8
    r_bound = -512  # bound -2.0, Q8.8
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.8
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 1280  # bound 5.0, Q8.8
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 8, 8, -65536, 65535, 'round_nearest', 'saturate')  # round/overflow into output Q8.8
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 8, -65536, 65535, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 256
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.83984375), (-1.0, -0.15625), (0.1234, 0.0703125), (-0.1234, -0.0546875), (3.99, 3.98828125), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5625), (-2.7625594348335563, 0.0), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7578125), (4.95306692733266, 4.953125), (1.2796293092061584, 1.15234375), (2.7539587318079803, 2.74609375), (0.523499897585074, 0.3671875), (5.220869085453218, 5.22265625), (3.790242649458385, 3.7890625), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.75), (-3.892132552769292, 0.0), (4.3581470681986385, 4.359375), (0.4975346429891001, 0.33984375), (-2.4034573135513826, 0.0), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00390625), (1.766274138891001, 1.6953125), (-256.0, 0.0), (255.99609375, 255.99609375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
