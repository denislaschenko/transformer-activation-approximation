"""GELU unit as a PyTorch function, generated from gelu_16b_effd96db83.json.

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

SEG_START64 = [-24576, -23296, -22016, -20736, -19456, -18176, -16896, -15616, -14336, -13056, -11776, -10496, -9216, -7936, -6656, -5376, -4096, -2816, -1536, -256, 1024, 2304, 3584, 4864, 6144, 7424, 8704, 9984, 11264, 12544, 13824, 15104]  # per-segment start, Q8.12
COEFF5 = [0, 0, 0, 0, -1, -2, -4, -6, -7, -1, 16, 44, 70, 67, 14, -82, -171, -187, -101, 45, 164, 189, 122, 21, -53, -74, -56, -26, -4, 6, 7, 5]  # coefficient 5 of each segment, Q2.13
COEFF4 = [0, 0, 0, 0, 0, -2, -4, -10, -20, -32, -35, -11, 59, 174, 286, 311, 178, -102, -406, -566, -487, -217, 88, 279, 305, 217, 98, 11, -29, -34, -25, -14]  # coefficient 4 of each segment, Q2.13
COEFF3 = [0, 0, 0, 0, -1, -2, -6, -15, -34, -66, -106, -133, -103, 39, 319, 685, 989, 1044, 738, 140, -517, -964, -1054, -830, -466, -137, 63, 133, 122, 83, 46, 21]  # coefficient 3 of each segment, Q2.13
COEFF2 = [0, 0, 0, 0, 0, -2, -5, -14, -37, -83, -164, -280, -398, -439, -279, 192, 991, 1970, 2832, 3255, 3068, 2349, 1376, 476, -133, -406, -430, -330, -207, -111, -52, -21]  # coefficient 2 of each segment, Q2.13
COEFF1 = [0, 0, 0, 0, 0, -1, -3, -8, -23, -59, -134, -272, -485, -753, -992, -1037, -683, 240, 1756, 3688, 5697, 7411, 8579, 9147, 9236, 9052, 8781, 8540, 8372, 8275, 8226, 8205]  # coefficient 1 of each segment, Q2.13
COEFF0 = [0, 0, 0, 0, 0, 0, -1, -2, -7, -19, -48, -109, -225, -418, -693, -1018, -1300, -1385, -1087, -243, 1226, 3286, 5800, 8585, 11467, 14329, 17116, 19820, 22461, 25060, 27638, 30205]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = -23296  # bound -5.6875, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -22016  # bound -5.375, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -20736  # bound -5.0625, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -19456  # bound -4.75, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -18176  # bound -4.4375, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -16896  # bound -4.125, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -15616  # bound -3.8125, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -14336  # bound -3.5, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -13056  # bound -3.1875, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -11776  # bound -2.875, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -10496  # bound -2.5625, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -9216  # bound -2.25, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -7936  # bound -1.9375, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -6656  # bound -1.625, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -5376  # bound -1.3125, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -4096  # bound -1.0, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -2816  # bound -0.6875, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -1536  # bound -0.375, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -256  # bound -0.0625, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 1024  # bound 0.25, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 2304  # bound 0.5625, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 3584  # bound 0.875, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 4864  # bound 1.1875, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 6144  # bound 1.5, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 7424  # bound 1.8125, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 8704  # bound 2.125, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 9984  # bound 2.4375, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 11264  # bound 2.75, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 12544  # bound 3.0625, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 13824  # bound 3.375, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 15104  # bound 3.6875, Q8.12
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
    r_bound = -24576  # bound -6.0, Q8.12
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.12
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 16384  # bound 4.0, Q8.12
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


_SELFTEST = [(0.0, 0.000244140625), (1.0, 0.84130859375), (-1.0, -0.15869140625), (0.1234, 0.06787109375), (-0.1234, -0.055419921875), (3.99, 3.990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561279296875), (-2.7625594348335563, -0.008056640625), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759033203125), (4.95306692733266, 4.953125), (1.2796293092061584, 1.1513671875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.220947265625), (3.790242649458385, 3.790283203125), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.748046875), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.019287109375), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.006103515625), (1.766274138891001, 1.6982421875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
