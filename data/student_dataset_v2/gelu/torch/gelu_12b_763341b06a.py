"""GELU unit as a PyTorch function, generated from gelu_12b_763341b06a.json.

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

SEG_START128 = [-1024, -869, -786, -726, -676, -633, -595, -559, -524, -490, -455, -416, -348, -304, -275, -251, -230, -211, -194, -177, -161, -146, -131, -117, -103, -90, -77, -63, -51, -38, -25, -13, 0, 13, 25, 38, 51, 63, 77, 90, 103, 117, 131, 146, 161, 177, 194, 211, 230, 251, 275, 304, 348, 416, 455, 490, 524, 559, 595, 633, 676, 726, 786, 869]  # per-segment start, Q8.8
COEFF3 = [-1, -4, -6, -8, -8, -8, -6, -4, 1, 7, 15, 30, 46, 55, 61, 64, 66, 66, 66, 64, 62, 59, 55, 51, 46, 41, 35, 29, 23, 17, 10, 3, -3, -10, -17, -23, -29, -35, -41, -46, -51, -55, -59, -62, -64, -66, -66, -66, -64, -61, -55, -46, -30, -15, -7, -1, 4, 6, 8, 8, 8, 6, 4, 1]  # coefficient 3 of each segment, Q2.9
COEFF2 = [0, -3, -7, -11, -16, -20, -23, -26, -28, -27, -25, -19, 5, 29, 48, 65, 81, 96, 110, 122, 134, 145, 156, 165, 173, 180, 187, 192, 196, 200, 202, 204, 204, 204, 202, 200, 196, 192, 187, 180, 173, 165, 156, 145, 134, 122, 110, 96, 81, 65, 48, 29, 5, -18, -25, -27, -28, -26, -23, -20, -15, -11, -7, -3]  # coefficient 2 of each segment, Q2.9
COEFF1 = [0, -2, -5, -9, -14, -20, -27, -34, -41, -48, -56, -62, -66, -60, -51, -40, -28, -15, -1, 14, 30, 47, 64, 82, 100, 118, 137, 157, 176, 196, 216, 236, 256, 276, 296, 316, 336, 355, 375, 394, 412, 430, 448, 465, 482, 498, 513, 527, 540, 552, 563, 572, 578, 574, 568, 560, 553, 546, 539, 532, 526, 521, 517, 514]  # coefficient 1 of each segment, Q2.9
COEFF0 = [0, -1, -2, -3, -6, -8, -12, -16, -21, -27, -34, -43, -61, -71, -78, -82, -85, -86, -87, -87, -85, -83, -80, -76, -71, -65, -59, -51, -43, -33, -23, -12, 0, 13, 27, 42, 59, 76, 94, 114, 136, 158, 183, 209, 237, 267, 300, 336, 376, 421, 473, 537, 636, 788, 875, 953, 1027, 1101, 1178, 1258, 1347, 1448, 1571, 1738]  # coefficient 0 of each segment, Q2.9


def _unit(r_x):
    """Input codes (Q8.8) -> result codes (Q8.8)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 8, 8, -2048, 2047, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.8
    r_bound = -869  # bound -3.3957229869068595, Q8.8
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -786  # bound -3.071134718372495, Q8.8
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -726  # bound -2.834525532995388, Q8.8
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -676  # bound -2.641634410373331, Q8.8
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -633  # bound -2.4744051426262765, Q8.8
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -595  # bound -2.323336657249104, Q8.8
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -559  # bound -2.1824543134573404, Q8.8
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -524  # bound -2.0472819165299416, Q8.8
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -490  # bound -1.913627439855529, Q8.8
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -455  # bound -1.7761163197596908, Q8.8
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -416  # bound -1.6237731984591146, Q8.8
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -348  # bound -1.3602976935827233, Q8.8
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -304  # bound -1.1882097002847996, Q8.8
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -275  # bound -1.0753429114662163, Q8.8
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -251  # bound -0.9821219342693542, Q8.8
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -230  # bound -0.9000610360849183, Q8.8
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -211  # bound -0.8254445958624081, Q8.8
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -194  # bound -0.7562209034916514, Q8.8
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -177  # bound -0.6911037708465192, Q8.8
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -161  # bound -0.6292177999035148, Q8.8
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -146  # bound -0.56993135739175, Q8.8
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -131  # bound -0.5127677682054592, Q8.8
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -117  # bound -0.4573542880084918, Q8.8
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -103  # bound -0.4033904254298538, Q8.8
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -90  # bound -0.35062756158667807, Q8.8
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -77  # bound -0.29885503693184395, Q8.8
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -63  # bound -0.24789038734233781, Q8.8
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -51  # bound -0.19757218475892097, Q8.8
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -38  # bound -0.1477546587519795, Q8.8
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -25  # bound -0.09830349398840225, Q8.8
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -13  # bound -0.049092357196678094, Q8.8
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 0  # bound 4.4603391618179555e-12, Q8.8
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 13  # bound 0.04909235720560701, Q8.8
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 25  # bound 0.09830349399736774, Q8.8
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 38  # bound 0.1477546587609946, Q8.8
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 51  # bound 0.19757218476801516, Q8.8
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 63  # bound 0.24789038735153704, Q8.8
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 77  # bound 0.2988550369411741, Q8.8
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 90  # bound 0.35062756159616826, Q8.8
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 103  # bound 0.4033904254395335, Q8.8
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 117  # bound 0.4573542880184233, Q8.8
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 131  # bound 0.5127677682157131, Q8.8
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 146  # bound 0.5699313574023485, Q8.8
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 161  # bound 0.6292177999145527, Q8.8
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 177  # bound 0.691103770858015, Q8.8
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 194  # bound 0.756220903503864, Q8.8
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 211  # bound 0.8254445958754894, Q8.8
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 230  # bound 0.9000610360990025, Q8.8
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 251  # bound 0.9821219342852552, Q8.8
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 275  # bound 1.0753429114846114, Q8.8
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 304  # bound 1.1882097003079948, Q8.8
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 348  # bound 1.3602976936371771, Q8.8
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 416  # bound 1.6237731984857107, Q8.8
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 455  # bound 1.7761163197819525, Q8.8
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 490  # bound 1.9136274398768938, Q8.8
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 524  # bound 2.047281916551177, Q8.8
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 559  # bound 2.1824543134796732, Q8.8
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 595  # bound 2.3233366572725624, Q8.8
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 633  # bound 2.474405142652202, Q8.8
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 676  # bound 2.641634410401219, Q8.8
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 726  # bound 2.8345255330286134, Q8.8
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 786  # bound 3.071134718418132, Q8.8
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 869  # bound 3.3957229869748864, Q8.8
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 8, r_const, 8)  # exact subtract
    r_x = _requant(r_x, 8, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.8
    r_acc = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 16, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 16, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 16, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_acc = _requant(r_acc, 8, 8, -65536, 65535, 'round_nearest', 'saturate')  # round/overflow into output Q8.8
    r_bound = -1024  # bound -4.0, Q8.8
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.8
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 1024  # bound 4.0, Q8.8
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.84375), (-1.0, -0.16015625), (0.1234, 0.0703125), (-0.1234, -0.0546875), (3.99, 3.9921875), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5625), (-2.7625594348335563, -0.00390625), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7578125), (4.95306692733266, 4.953125), (1.2796293092061584, 1.15625), (2.7539587318079803, 2.75), (0.523499897585074, 0.37109375), (5.220869085453218, 5.22265625), (3.790242649458385, 3.7890625), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.75390625), (-3.892132552769292, 0.0), (4.3581470681986385, 4.359375), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0078125), (1.766274138891001, 1.6953125), (-256.0, 0.0), (255.99609375, 255.99609375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
