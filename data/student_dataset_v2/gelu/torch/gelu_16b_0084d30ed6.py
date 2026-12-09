"""GELU unit as a PyTorch function, generated from gelu_16b_0084d30ed6.json.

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

SEG_START32 = [-32768, -11286, -8784, -6533, -4003, -2845, -1911, -1073, -279, 504, 1306, 2165, 3143, 4428, 7242, 9418]  # per-segment start, Q8.12
COEFF4 = [-1, 16, 195, 281, 38, -202, -393, -511, -543, -485, -345, -137, 109, 292, 136, -14]  # coefficient 4 of each segment, Q2.13
COEFF3 = [9, -147, -117, 366, 1033, 1067, 876, 549, 148, -272, -659, -955, -1096, -956, -133, 146]  # coefficient 3 of each segment, Q2.13
COEFF2 = [-19, -200, -418, -252, 1057, 1947, 2611, 3049, 3253, 3219, 2949, 2447, 1721, 762, -393, -389]  # coefficient 2 of each segment, Q2.13
COEFF1 = [10, -179, -572, -1007, -636, 213, 1258, 2422, 3651, 4896, 6111, 7248, 8246, 9016, 9087, 8639]  # coefficient 1 of each segment, Q2.13
COEFF0 = [0, -66, -281, -723, -1315, -1386, -1224, -851, -264, 553, 1633, 3037, 4895, 7617, 13927, 18633]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = -11286  # bound -2.755465100624601, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -8784  # bound -2.1444213067127804, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -6533  # bound -1.5948792755085563, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -4003  # bound -0.9772747545604692, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -2845  # bound -0.6946028064279562, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -1911  # bound -0.4664611098501468, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -1073  # bound -0.2619587913264219, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -279  # bound -0.06819496049894164, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 504  # bound 0.12300369042164667, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 1306  # bound 0.31889412875689094, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 2165  # bound 0.5284661429527246, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 3143  # bound 0.7674527601877825, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 4428  # bound 1.0809831566393948, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 7242  # bound 1.768162186355909, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 9418  # bound 2.299238820555618, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START32, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 12, r_const, 12)  # exact subtract
    r_x = _requant(r_x, 12, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q4.11
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 13, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 13, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 13, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 13, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_acc = _requant(r_acc, 13, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into output Q8.12
    r_bound = -32768  # bound -8.0, Q8.12
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.12
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 12288  # bound 3.0, Q8.12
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


_SELFTEST = [(0.0, 0.000244140625), (1.0, 0.841796875), (-1.0, -0.158447265625), (0.1234, 0.06787109375), (-0.1234, -0.055419921875), (3.99, 3.989990234375), (-3.99, 0.0068359375), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561279296875), (-2.7625594348335563, 0.012939453125), (-5.508317712765663, 0.00146484375), (-5.801668373657651, 0.000244140625), (3.75924287040327, 3.75927734375), (4.95306692733266, 4.953125), (1.2796293092061584, 1.1513671875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.220947265625), (3.790242649458385, 3.790283203125), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.00146484375), (2.7558653571593297, 2.747802734375), (-3.892132552769292, 0.009033203125), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0009765625), (-4.508600682005232, 0.00732421875), (2.0474929763235643, 2.00634765625), (1.766274138891001, 1.6982421875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
