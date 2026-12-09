"""GELU unit as a PyTorch function, generated from gelu_16b_e0a63a9f39.json.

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

SEG_START128 = [-20480, -19776, -19072, -18368, -17664, -16960, -16256, -15552, -14848, -14144, -13440, -12736, -12032, -11328, -10624, -9920, -9216, -8512, -7808, -7104, -6400, -5696, -4992, -4288, -3584, -2880, -2176, -1472, -768, -64, 640, 1344, 2048, 2752, 3456, 4160, 4864, 5568, 6272, 6976, 7680, 8384, 9088, 9792, 10496, 11200, 11904, 12608, 13312, 14016, 14720, 15424, 16128, 16832, 17536, 18240, 18944, 19648, 20352, 21056, 21760, 22464, 23168, 23872]  # per-segment start, Q8.12
COEFF2 = [0, 0, 0, -1, -2, -3, -6, -10, -16, -26, -41, -61, -86, -117, -151, -184, -211, -221, -204, -150, -48, 105, 309, 555, 824, 1093, 1332, 1514, 1615, 1624, 1539, 1370, 1139, 874, 603, 351, 138, -24, -135, -197, -220, -214, -190, -157, -123, -91, -65, -44, -29, -18, -11, -6, -4, -2, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 2 of each segment, Q3.12
COEFF1 = [0, 0, 0, 0, -1, -1, -2, -4, -7, -13, -22, -36, -57, -86, -126, -178, -242, -315, -391, -462, -515, -532, -497, -392, -201, 82, 459, 918, 1440, 1998, 2558, 3088, 3560, 3952, 4253, 4459, 4579, 4625, 4616, 4569, 4500, 4424, 4350, 4285, 4231, 4189, 4157, 4135, 4120, 4110, 4104, 4101, 4099, 4097, 4097, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096]  # coefficient 1 of each segment, Q3.12
COEFF0 = [0, 0, 0, 0, 0, 0, -1, -1, -2, -4, -7, -12, -20, -32, -50, -77, -113, -160, -221, -294, -378, -468, -556, -633, -684, -694, -648, -529, -327, -32, 360, 845, 1416, 2062, 2767, 3516, 4292, 5084, 5878, 6667, 7447, 8214, 8968, 9710, 10441, 11165, 11882, 12595, 13304, 14012, 14718, 15423, 16127, 16832, 17536, 18240, 18944, 19648, 20352, 21056, 21760, 22464, 23168, 23872]  # coefficient 0 of each segment, Q3.12


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = -19776  # bound -4.828125, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -19072  # bound -4.65625, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -18368  # bound -4.484375, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -17664  # bound -4.3125, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -16960  # bound -4.140625, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -16256  # bound -3.96875, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -15552  # bound -3.796875, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -14848  # bound -3.625, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -14144  # bound -3.453125, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -13440  # bound -3.28125, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -12736  # bound -3.109375, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -12032  # bound -2.9375, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -11328  # bound -2.765625, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -10624  # bound -2.59375, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -9920  # bound -2.421875, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -9216  # bound -2.25, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -8512  # bound -2.078125, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -7808  # bound -1.90625, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -7104  # bound -1.734375, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -6400  # bound -1.5625, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -5696  # bound -1.390625, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -4992  # bound -1.21875, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -4288  # bound -1.046875, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -3584  # bound -0.875, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -2880  # bound -0.703125, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -2176  # bound -0.53125, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -1472  # bound -0.359375, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -768  # bound -0.1875, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -64  # bound -0.015625, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 640  # bound 0.15625, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 1344  # bound 0.328125, Q8.12
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 2048  # bound 0.5, Q8.12
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 2752  # bound 0.671875, Q8.12
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 3456  # bound 0.84375, Q8.12
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 4160  # bound 1.015625, Q8.12
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 4864  # bound 1.1875, Q8.12
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 5568  # bound 1.359375, Q8.12
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 6272  # bound 1.53125, Q8.12
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 6976  # bound 1.703125, Q8.12
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 7680  # bound 1.875, Q8.12
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 8384  # bound 2.046875, Q8.12
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 9088  # bound 2.21875, Q8.12
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 9792  # bound 2.390625, Q8.12
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 10496  # bound 2.5625, Q8.12
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 11200  # bound 2.734375, Q8.12
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 11904  # bound 2.90625, Q8.12
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 12608  # bound 3.078125, Q8.12
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 13312  # bound 3.25, Q8.12
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 14016  # bound 3.421875, Q8.12
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 14720  # bound 3.59375, Q8.12
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 15424  # bound 3.765625, Q8.12
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 16128  # bound 3.9375, Q8.12
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 16832  # bound 4.109375, Q8.12
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 17536  # bound 4.28125, Q8.12
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 18240  # bound 4.453125, Q8.12
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 18944  # bound 4.625, Q8.12
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 19648  # bound 4.796875, Q8.12
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 20352  # bound 4.96875, Q8.12
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 21056  # bound 5.140625, Q8.12
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 21760  # bound 5.3125, Q8.12
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 22464  # bound 5.484375, Q8.12
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 23168  # bound 5.65625, Q8.12
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 23872  # bound 5.828125, Q8.12
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 12, r_const, 12)  # exact subtract
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 12)  # exact add
    r_acc = _requant(r_acc, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 12)  # exact add
    r_acc = _requant(r_acc, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_acc = _requant(r_acc, 12, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into output Q8.12
    r_bound = -20480  # bound -5.0, Q8.12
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.84130859375), (-1.0, -0.15869140625), (0.1234, 0.067626953125), (-0.1234, -0.0556640625), (3.99, 3.98974609375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561279296875), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759033203125), (4.95306692733266, 4.953125), (1.2796293092061584, 1.151123046875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.220947265625), (3.790242649458385, 3.7900390625), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, -0.000244140625), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.006103515625), (1.766274138891001, 1.697998046875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
