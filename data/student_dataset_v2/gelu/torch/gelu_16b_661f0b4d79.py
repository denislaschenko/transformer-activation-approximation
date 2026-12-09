"""GELU unit as a PyTorch function, generated from gelu_16b_661f0b4d79.json.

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

SEG_START64 = [-16384, -12564, -10800, -9491, -8355, -7234, -5483, -4365, -3651, -3063, -2543, -2065, -1616, -1186, -769, -360, 45, 451, 861, 1280, 1713, 2168, 2654, 3186, 3795, 4554, 6143, 7491, 8600, 9760, 11135, 13091]  # per-segment start, Q8.12
COEFF5 = [-7, 7, 37, 64, 74, 33, -67, -138, -176, -193, -191, -175, -147, -110, -66, -19, 30, 76, 119, 154, 180, 193, 191, 170, 126, 33, -54, -74, -59, -30, -2, 3]  # coefficient 5 of each segment, Q2.13
COEFF4 = [-4, -38, -21, 41, 133, 250, 310, 210, 87, -40, -163, -275, -372, -449, -505, -538, -547, -532, -494, -433, -351, -251, -136, -11, 118, 256, 306, 211, 108, 22, -30, -21]  # coefficient 4 of each segment, Q2.13
COEFF3 = [-10, -81, -130, -117, -22, 174, 655, 942, 1046, 1060, 1008, 906, 764, 592, 399, 191, -24, -237, -443, -632, -798, -932, -1024, -1063, -1033, -907, -466, -123, 52, 128, 126, 56]  # coefficient 3 of each segment, Q2.13
COEFF2 = [-7, -110, -250, -376, -441, -384, 139, 801, 1324, 1780, 2176, 2512, 2788, 3003, 3154, 3243, 3268, 3229, 3126, 2960, 2732, 2443, 2093, 1684, 1214, 673, -132, -413, -434, -352, -219, -78]  # coefficient 2 of each segment, Q2.13
COEFF1 = [-4, -82, -232, -433, -663, -896, -1046, -800, -431, 14, 517, 1065, 1647, 2255, 2883, 3522, 4168, 4812, 5450, 6073, 6677, 7252, 7791, 8282, 8713, 9060, 9236, 9038, 8803, 8577, 8386, 8249]  # coefficient 1 of each segment, Q2.13
COEFF0 = [-1, -27, -90, -194, -346, -560, -991, -1251, -1361, -1392, -1360, -1268, -1120, -916, -655, -335, 45, 490, 1004, 1594, 2269, 3043, 3935, 4982, 6246, 7895, 11464, 14477, 16893, 19353, 22197, 26164]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = -12564  # bound -3.0673472655424994, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -10800  # bound -2.6366522397263528, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -9491  # bound -2.317252299531664, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -8355  # bound -2.039809363403499, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -7234  # bound -1.7661557468869775, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -5483  # bound -1.338603590252739, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -4365  # bound -1.0655691297091174, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -3651  # bound -0.8914064816156941, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -3063  # bound -0.7478373070019756, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -2543  # bound -0.6208008725480225, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -2065  # bound -0.504157283183712, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -1616  # bound -0.39447934523779077, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -1186  # bound -0.2895572545059205, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -769  # bound -0.18780811602143874, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -360  # bound -0.08799121198129418, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 45  # bound 0.010951712175287079, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 451  # bound 0.11000236707856123, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 861  # bound 0.2101516962715004, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 1280  # bound 0.31248804381033823, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 1713  # bound 0.41831130187442395, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 2168  # bound 0.5293122512328836, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 2654  # bound 0.6479018950847086, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 3186  # bound 0.777924522483518, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 3795  # bound 0.9265595794972918, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 4554  # bound 1.1117247905216445, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 6143  # bound 1.4996379442524381, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 7491  # bound 1.8288279878766882, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 8600  # bound 2.099654656918082, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 9760  # bound 2.3829272205344, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 11135  # bound 2.718469529940513, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 13091  # bound 3.1960301633708146, Q8.12
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 12, r_const, 12)  # exact subtract
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_acc = _requant(r_acc, 12, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into output Q8.12
    r_bound = -16384  # bound -4.0, Q8.12
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.12
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 20480  # bound 5.0, Q8.12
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.84130859375), (-1.0, -0.158447265625), (0.1234, 0.067626953125), (-0.1234, -0.055419921875), (3.99, 3.990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759033203125), (4.95306692733266, 4.95654296875), (1.2796293092061584, 1.151123046875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.366455078125), (5.220869085453218, 5.220947265625), (3.790242649458385, 3.7900390625), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.3583984375), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.163818359375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.006103515625), (1.766274138891001, 1.697998046875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
