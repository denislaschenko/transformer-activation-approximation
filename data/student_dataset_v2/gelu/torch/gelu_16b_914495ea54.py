"""GELU unit as a PyTorch function, generated from gelu_16b_914495ea54.json.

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

SEG_START64 = [-6144, -5331, -4709, -4163, -3622, -2787, -2214, -1861, -1572, -1316, -1082, -863, -653, -450, -252, -56, 140, 336, 536, 742, 955, 1180, 1422, 1690, 2001, 2404, 3266, 3857, 4391, 4961, 5643, 6624]  # per-segment start, Q8.11
COEFF2 = [-190, -324, -420, -430, -203, 400, 1007, 1492, 1915, 2280, 2589, 2842, 3036, 3172, 3248, 3266, 3223, 3121, 2960, 2741, 2464, 2131, 1741, 1294, 775, 66, -364, -440, -386, -270, -130, -1]  # coefficient 2 of each segment, Q2.13
COEFF1 = [-89, -243, -443, -671, -922, -1080, -839, -487, -63, 416, 939, 1495, 2077, 2679, 3295, 3917, 4542, 5162, 5772, 6367, 6939, 7482, 7988, 8447, 8846, 9192, 9210, 8993, 8760, 8543, 8359, 8202]  # coefficient 1 of each segment, Q2.13
COEFF0 = [-33, -99, -202, -350, -558, -968, -1238, -1353, -1392, -1370, -1293, -1162, -980, -744, -455, -110, 294, 760, 1294, 1903, 2596, 3389, 4303, 5377, 6690, 8460, 12339, 14968, 17284, 19690, 22504, 26481]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.11) -> result codes (Q8.11)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 11, 11, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.11
    r_bound = -5331  # bound -2.6028841390264206, Q8.11
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -4709  # bound -2.2994640207313877, Q8.11
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -4163  # bound -2.0326133006210094, Q8.11
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -3622  # bound -1.7683942429491912, Q8.11
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -2787  # bound -1.3606885711588805, Q8.11
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -2214  # bound -1.081121063476272, Q8.11
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -1861  # bound -0.9088780151255192, Q8.11
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -1572  # bound -0.7675467023840119, Q8.11
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -1316  # bound -0.642820969179185, Q8.11
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -1082  # bound -0.5285471392823465, Q8.11
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -863  # bound -0.42132164748844275, Q8.11
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -653  # bound -0.3189702854434653, Q8.11
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -450  # bound -0.21995250203207062, Q8.11
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -252  # bound -0.12307885352515473, Q8.11
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -56  # bound -0.02735500148397241, Q8.11
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 140  # bound 0.06811795661218181, Q8.11
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 336  # bound 0.16421878749701296, Q8.11
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 536  # bound 0.26187700996195984, Q8.11
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 742  # bound 0.36215582371766725, Q8.11
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 955  # bound 0.4663703286001296, Q8.11
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 1180  # bound 0.5762850713148172, Q8.11
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 1422  # bound 0.6944951771463691, Q8.11
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 1690  # bound 0.8252895667053656, Q8.11
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 2001  # bound 0.9771257813116005, Q8.11
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 2404  # bound 1.173875601445095, Q8.11
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 3266  # bound 1.5946053464218193, Q8.11
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 3857  # bound 1.8833455209364856, Q8.11
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 4391  # bound 2.14420185875511, Q8.11
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 4961  # bound 2.422243181866635, Q8.11
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 5643  # bound 2.7551408873420393, Q8.11
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 6624  # bound 3.234517480647851, Q8.11
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 11, r_const, 11)  # exact subtract
    r_x = _requant(r_x, 11, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_acc = _requant(r_acc, 11, 11, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into output Q8.11
    r_bound = -6144  # bound -3.0, Q8.11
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841796875), (-1.0, -0.158203125), (0.1234, 0.06787109375), (-0.1234, -0.0556640625), (3.99, 3.9892578125), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.75830078125), (4.95306692733266, 4.95361328125), (1.2796293092061584, 1.15185546875), (2.7539587318079803, 2.74609375), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.2216796875), (3.790242649458385, 3.7890625), (-5.967137997958223, 0.0), (4.288851319050831, 4.28857421875), (-5.596973096334428, 0.0), (2.7558653571593297, 2.74755859375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.357421875), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.16357421875), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005859375), (1.766274138891001, 1.69775390625), (-256.0, 0.0), (255.99951171875, 255.99951171875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
