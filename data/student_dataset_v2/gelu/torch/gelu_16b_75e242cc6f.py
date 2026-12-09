"""GELU unit as a PyTorch function, generated from gelu_16b_75e242cc6f.json.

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

SEG_START64 = [-32768, -13138, -11151, -9764, -8595, -7476, -6100, -4529, -3771, -3162, -2628, -2140, -1684, -1248, -827, -414, -5, 403, 816, 1237, 1672, 2128, 2615, 3147, 3754, 4506, 6042, 7447, 8566, 9732, 11111, 13071]  # per-segment start, Q8.12
COEFF4 = [0, -33, -4, 66, 162, 264, 288, 173, 47, -80, -200, -308, -398, -469, -517, -541, -542, -518, -470, -400, -310, -203, -83, 44, 170, 286, 267, 164, 68, -3, -33, -6]  # coefficient 4 of each segment, Q2.13
COEFF3 = [2, -64, -131, -137, -63, 111, 483, 917, 1043, 1070, 1027, 930, 792, 622, 428, 219, 2, -214, -424, -618, -789, -928, -1026, -1071, -1047, -930, -483, -120, 59, 135, 128, 32]  # coefficient 3 of each segment, Q2.13
COEFF2 = [-5, -79, -217, -350, -433, -410, -118, 689, 1232, 1703, 2113, 2462, 2749, 2975, 3137, 3235, 3268, 3237, 3140, 2980, 2756, 2470, 2123, 1715, 1246, 707, -98, -410, -437, -355, -221, -62]  # coefficient 2 of each segment, Q2.13
COEFF1 = [3, -56, -192, -385, -612, -849, -1047, -860, -506, -70, 428, 973, 1555, 2165, 2795, 3438, 4088, 4738, 5381, 6012, 6622, 7204, 7751, 8250, 8688, 9044, 9242, 9047, 8810, 8582, 8388, 8246]  # coefficient 1 of each segment, Q2.13
COEFF0 = [0, -18, -72, -167, -308, -508, -832, -1218, -1347, -1392, -1370, -1287, -1147, -949, -694, -381, -5, 435, 945, 1531, 2202, 2973, 3862, 4903, 6160, 7789, 11237, 14379, 16819, 19293, 22147, 26124]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = -13138  # bound -3.2074578221440264, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -11151  # bound -2.722435679366155, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -9764  # bound -2.383719331786258, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -8595  # bound -2.0982686897698986, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -7476  # bound -1.8252502232608914, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -6100  # bound -1.489218909106964, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -4529  # bound -1.1056129110704647, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -3771  # bound -0.9207480341315186, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -3162  # bound -0.7719233158127126, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -2628  # bound -0.6415627931184512, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -2140  # bound -0.522558763775268, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -1684  # bound -0.4110881492244483, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -1248  # bound -0.304743495262107, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -827  # bound -0.20183114424009604, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -414  # bound -0.10104264123346082, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -5  # bound -0.0012766549312396205, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 403  # bound 0.09847655877063559, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 816  # bound 0.19922567095648905, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 1237  # bound 0.30206852625879504, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 1672  # bound 0.40830609394660444, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 2128  # bound 0.5196193549452607, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 2615  # bound 0.6383908073990331, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 3147  # bound 0.7683922833936246, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 3754  # bound 0.916601030807378, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 4506  # bound 1.100084829279003, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 6042  # bound 1.4751056132808915, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 7447  # bound 1.81803644668398, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 8566  # bound 2.091265391664991, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 9732  # bound 2.3759415234134917, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 11111  # bound 2.7125705118305907, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 13071  # bound 3.1911885764150942, Q8.12
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 12, r_const, 12)  # exact subtract
    r_x = _requant(r_x, 12, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q4.11
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_acc = _requant(r_acc, 12, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into output Q8.12
    r_bound = -32768  # bound -8.0, Q8.12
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


_SELFTEST = [(0.0, 0.000244140625), (1.0, 0.841552734375), (-1.0, -0.15869140625), (0.1234, 0.06787109375), (-0.1234, -0.055419921875), (3.99, 3.989990234375), (-3.99, 0.009765625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561279296875), (-2.7625594348335563, -0.008056640625), (-5.508317712765663, 0.001220703125), (-5.801668373657651, 0.0009765625), (3.75924287040327, 3.75927734375), (4.95306692733266, 4.953857421875), (1.2796293092061584, 1.1513671875), (2.7539587318079803, 2.74609375), (0.523499897585074, 0.366455078125), (5.220869085453218, 5.220947265625), (3.790242649458385, 3.7900390625), (-5.967137997958223, 0.0009765625), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.001220703125), (2.7558653571593297, 2.748046875), (-3.892132552769292, 0.010009765625), (4.3581470681986385, 4.35791015625), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.001220703125), (-4.508600682005232, 0.004150390625), (2.0474929763235643, 2.006103515625), (1.766274138891001, 1.698486328125), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
