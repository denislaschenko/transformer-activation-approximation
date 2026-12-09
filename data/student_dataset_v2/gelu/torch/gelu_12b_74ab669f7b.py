"""GELU unit as a PyTorch function, generated from gelu_12b_74ab669f7b.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.9, round_nearest, saturate); the output is a multiple of
2**-9. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

BREAKPOINTS = [-1008, -992, -976, -960, -944, -928, -912, -896, -880, -864, -848, -832, -816, -800, -784, -768, -752, -736, -720, -704, -688, -672, -656, -640, -624, -608, -592, -576, -560, -544, -528, -512, -496, -480, -464, -448, -432, -416, -400, -384, -368, -352, -336, -320, -304, -288, -272, -256, -240, -224, -208, -192, -176, -160, -144, -128, -112, -96, -80, -64, -48, -32, -16, 0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384, 400, 416, 432, 448, 464, 480, 496, 512, 528, 544, 560, 576, 592, 608, 624, 640, 656, 672, 688, 704, 720, 736, 752, 768, 784, 800, 816, 832, 848, 864, 880, 896, 912, 928, 944, 960, 976, 992, 1008]  # interior segment boundaries as input codes (frac 9)
SEG_START = [-1024, -1008, -992, -976, -960, -944, -928, -912, -896, -880, -864, -848, -832, -816, -800, -784, -768, -752, -736, -720, -704, -688, -672, -656, -640, -624, -608, -592, -576, -560, -544, -528, -512, -496, -480, -464, -448, -432, -416, -400, -384, -368, -352, -336, -320, -304, -288, -272, -256, -240, -224, -208, -192, -176, -160, -144, -128, -112, -96, -80, -64, -48, -32, -16, 0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384, 400, 416, 432, 448, 464, 480, 496, 512, 528, 544, 560, 576, 592, 608, 624, 640, 656, 672, 688, 704, 720, 736, 752, 768, 784, 800, 816, 832, 848, 864, 880, 896, 912, 928, 944, 960, 976, 992, 1008]  # segment starts as input codes (frac 9)
COEFF1 = [-25, -26, -28, -29, -31, -32, -34, -36, -38, -40, -41, -43, -45, -47, -49, -51, -53, -55, -57, -60, -62, -64, -66, -68, -70, -71, -73, -75, -77, -78, -80, -81, -83, -84, -85, -85, -86, -87, -87, -87, -87, -87, -86, -85, -84, -83, -81, -79, -77, -74, -71, -68, -64, -60, -56, -51, -46, -41, -35, -29, -22, -15, -8, 0, 8, 17, 26, 35, 45, 55, 66, 77, 88, 100, 112, 124, 137, 150, 163, 177, 191, 205, 220, 235, 250, 265, 281, 297, 313, 329, 346, 363, 379, 396, 413, 431, 448, 466, 483, 501, 519, 537, 554, 572, 590, 608, 626, 644, 663, 681, 699, 717, 735, 753, 771, 789, 807, 824, 842, 860, 878, 896, 913, 931, 948, 966, 983, 1001]  # coefficient 1 of each segment, Q2.9
COEFF0 = [-23, -25, -26, -28, -29, -31, -32, -34, -36, -38, -40, -41, -43, -45, -47, -49, -51, -53, -55, -57, -60, -62, -64, -66, -68, -70, -71, -73, -75, -77, -78, -80, -81, -83, -84, -85, -85, -86, -87, -87, -87, -87, -87, -86, -85, -84, -83, -81, -79, -77, -74, -71, -68, -64, -60, -56, -51, -46, -41, -35, -29, -22, -15, -8, 0, 8, 17, 26, 35, 45, 55, 66, 77, 88, 100, 112, 124, 137, 150, 163, 177, 191, 205, 220, 235, 250, 265, 281, 297, 313, 329, 346, 363, 379, 396, 413, 431, 448, 466, 483, 501, 519, 537, 554, 572, 590, 608, 626, 644, 663, 681, 699, 717, 735, 753, 771, 789, 807, 824, 842, 860, 878, 896, 913, 931, 948, 966, 983]  # coefficient 0 of each segment, Q2.9


def _unit(r_x):
    """Input codes (Q8.9) -> result codes (Q8.9)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 9, 9, -2048, 2047, 'round_nearest', 'wrap')  # round/overflow into live_input Q2.9
    seg = torch.bucketize(r_x0, _tab(BREAKPOINTS, dev), right=True)  # segment index (bit slice of the input)
    t = r_x - _tab(SEG_START, dev)[seg]  # x minus the segment start
    t = t * 32  # exact scale by 2**5
    r_x = _requant(t, 9, 4, -16, 15, 'truncate', 'wrap')  # local_unit, Q0.4
    r_acc = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _sub(r_acc, 9, r_coeff, 9)  # exact subtract
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 13, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 13, 9, -131072, 131071, 'round_nearest', 'saturate')  # round/overflow into output Q8.9
    r_bound = -1024  # bound -2.0, Q8.9
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.9
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 1024  # bound 2.0, Q8.9
    m_cmp = ~(r_x0 < r_bound)  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 9, 9, -131072, 131071, 'round_nearest', 'saturate')  # round/overflow into output Q8.9
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 9, -131072, 131071, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 512
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.841796875), (-1.0, -0.158203125), (0.1234, 0.06640625), (-0.1234, -0.056640625), (3.99, 3.990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.560546875), (-2.7625594348335563, 0.0), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759765625), (4.95306692733266, 4.953125), (1.2796293092061584, 1.150390625), (2.7539587318079803, 2.75390625), (0.523499897585074, 0.3671875), (5.220869085453218, 5.220703125), (3.790242649458385, 3.791015625), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.755859375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.357421875), (0.4975346429891001, 0.34375), (-2.4034573135513826, 0.0), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.046875), (1.766274138891001, 1.697265625), (-256.0, 0.0), (255.998046875, 255.998046875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
