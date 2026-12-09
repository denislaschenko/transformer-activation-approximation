"""GELU unit as a PyTorch function, generated from gelu_12b_99a7c4f274.json.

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

SEG_START64 = [-1536, -821, -697, -610, -537, -467, -381, -283, -236, -198, -164, -134, -105, -78, -52, -26, 0, 25, 51, 77, 105, 133, 163, 197, 235, 282, 378, 465, 535, 608, 694, 817]  # per-segment start, Q8.8
COEFF4 = [0, -2, 0, 4, 10, 17, 18, 11, 3, -5, -13, -19, -25, -29, -32, -34, -34, -32, -29, -25, -19, -13, -5, 3, 11, 18, 17, 10, 4, 0, -2, 0]  # coefficient 4 of each segment, Q2.9
COEFF3 = [1, -4, -8, -9, -4, 7, 30, 57, 65, 67, 64, 58, 50, 39, 27, 14, 0, -13, -26, -39, -49, -58, -64, -67, -65, -58, -30, -7, 4, 8, 8, 2]  # coefficient 3 of each segment, Q2.9
COEFF2 = [-1, -5, -14, -22, -27, -26, -7, 43, 77, 106, 132, 154, 172, 186, 196, 202, 204, 202, 196, 186, 172, 154, 133, 107, 78, 44, -6, -26, -27, -22, -14, -4]  # coefficient 2 of each segment, Q2.9
COEFF1 = [0, -3, -12, -24, -38, -53, -65, -54, -32, -4, 27, 61, 97, 135, 175, 215, 255, 296, 336, 376, 414, 450, 484, 516, 543, 565, 578, 565, 551, 536, 524, 515]  # coefficient 1 of each segment, Q2.9
COEFF0 = [0, -1, -5, -10, -19, -32, -52, -76, -84, -87, -86, -80, -72, -59, -43, -24, 0, 27, 59, 96, 138, 186, 241, 306, 385, 487, 702, 899, 1051, 1206, 1384, 1633]  # coefficient 0 of each segment, Q2.9


def _unit(r_x):
    """Input codes (Q8.8) -> result codes (Q8.8)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 8, 8, -2048, 2047, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.8
    r_bound = -821  # bound -3.2068994286861505, Q8.8
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -697  # bound -2.7221095986557255, Q8.8
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -610  # bound -2.3834712612915356, Q8.8
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -537  # bound -2.0980534590071347, Q8.8
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -467  # bound -1.825037223542457, Q8.8
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -381  # bound -1.4888348887016518, Q8.8
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -283  # bound -1.1054596855412477, Q8.8
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -236  # bound -0.9206381093991264, Q8.8
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -198  # bound -0.7718333707274727, Q8.8
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -164  # bound -0.6414856484767275, Q8.8
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -134  # bound -0.5224905876143559, Q8.8
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -105  # bound -0.41102661912046196, Q8.8
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -78  # bound -0.30468742661414444, Q8.8
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -52  # bound -0.20177936245247063, Q8.8
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -26  # bound -0.10099449090223485, Q8.8
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 0  # bound -0.0012315804183966523, Q8.8
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 25  # bound 0.09851902494380865, Q8.8
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 51  # bound 0.19926587920638814, Q8.8
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 77  # bound 0.3021068175373686, Q8.8
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 105  # bound 0.408342771200376, Q8.8
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 133  # bound 0.5196548716729862, Q8.8
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 163  # bound 0.6384257043642019, Q8.8
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 197  # bound 0.7684271320125974, Q8.8
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 235  # bound 0.916637418696351, Q8.8
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 282  # bound 1.1001269641868134, Q8.8
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 378  # bound 1.4752065732475166, Q8.8
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 465  # bound 1.8180771183479705, Q8.8
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 535  # bound 2.091296916463403, Q8.8
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 608  # bound 2.3759678092081327, Q8.8
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 694  # bound 2.712593070370637, Q8.8
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 817  # bound 3.191208540336892, Q8.8
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 8, r_const, 8)  # exact subtract
    r_x = _requant(r_x, 8, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.8
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 16, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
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
    r_bound = -1536  # bound -6.0, Q8.8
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.84375), (-1.0, -0.16015625), (0.1234, 0.0703125), (-0.1234, -0.05078125), (3.99, 3.9921875), (-3.99, 0.03125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.55859375), (-2.7625594348335563, -0.00390625), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.76171875), (4.95306692733266, 4.96875), (1.2796293092061584, 1.15234375), (2.7539587318079803, 2.74609375), (0.523499897585074, 0.3671875), (5.220869085453218, 5.22265625), (3.790242649458385, 3.79296875), (-5.967137997958223, 0.0), (4.288851319050831, 4.29296875), (-5.596973096334428, 0.0), (2.7558653571593297, 2.75), (-3.892132552769292, 0.03125), (4.3581470681986385, 4.36328125), (0.4975346429891001, 0.33984375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.00390625), (2.0474929763235643, 2.01171875), (1.766274138891001, 1.6953125), (-256.0, 0.0), (255.99609375, 255.99609375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
