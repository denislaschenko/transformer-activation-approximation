"""GELU unit as a PyTorch function, generated from gelu_12b_6598891adc.json.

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

SEG_START64 = [-1024, -785, -675, -593, -522, -452, -342, -273, -228, -191, -159, -129, -101, -74, -48, -22, 3, 28, 54, 80, 108, 136, 166, 200, 238, 286, 386, 470, 539, 612, 698, 822]  # per-segment start, Q8.8
COEFF5 = [0, 0, 2, 4, 5, 2, -4, -9, -11, -12, -12, -11, -9, -7, -4, -1, 2, 5, 7, 10, 11, 12, 12, 11, 8, 2, -3, -5, -4, -2, 0, 0]  # coefficient 5 of each segment, Q2.9
COEFF4 = [0, -2, -1, 3, 8, 16, 19, 13, 5, -3, -10, -17, -23, -28, -32, -34, -34, -33, -31, -27, -22, -16, -8, -1, 8, 16, 19, 13, 7, 1, -2, -1]  # coefficient 4 of each segment, Q2.9
COEFF3 = [-1, -5, -8, -7, -1, 11, 41, 59, 65, 66, 63, 57, 48, 37, 25, 12, -2, -15, -28, -40, -50, -58, -64, -66, -64, -57, -28, -7, 3, 8, 8, 2]  # coefficient 3 of each segment, Q2.9
COEFF2 = [0, -7, -16, -23, -28, -24, 9, 50, 83, 111, 136, 157, 174, 188, 197, 203, 204, 202, 195, 185, 171, 152, 130, 105, 75, 41, -9, -26, -27, -22, -13, -4]  # coefficient 2 of each segment, Q2.9
COEFF1 = [0, -5, -15, -27, -41, -56, -65, -50, -27, 1, 33, 67, 103, 141, 181, 221, 261, 301, 341, 380, 418, 454, 487, 518, 545, 567, 577, 565, 550, 536, 524, 515]  # coefficient 1 of each segment, Q2.9
COEFF0 = [0, -2, -6, -12, -22, -35, -62, -78, -85, -87, -85, -79, -70, -57, -41, -21, 3, 31, 63, 100, 143, 191, 247, 313, 392, 496, 722, 908, 1059, 1213, 1392, 1643]  # coefficient 0 of each segment, Q2.9


def _unit(r_x):
    """Input codes (Q8.8) -> result codes (Q8.8)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 8, 8, -2048, 2047, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.8
    r_bound = -785  # bound -3.066916779435661, Q8.8
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -675  # bound -2.636088114404842, Q8.8
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -593  # bound -2.316564141121279, Q8.8
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -522  # bound -2.0389637294442347, Q8.8
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -452  # bound -1.7650243770467176, Q8.8
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -342  # bound -1.3363808401413635, Q8.8
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -273  # bound -1.0644813499739747, Q8.8
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -228  # bound -0.890438918568459, Q8.8
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -191  # bound -0.7468979666389103, Q8.8
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -159  # bound -0.6198566126021632, Q8.8
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -129  # bound -0.5031904015981096, Q8.8
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -101  # bound -0.3934778267274475, Q8.8
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -74  # bound -0.28851153589098766, Q8.8
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -48  # bound -0.18670920081204256, Q8.8
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -22  # bound -0.08682978851553845, Q8.8
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 3  # bound 0.012186044014823741, Q8.8
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 28  # bound 0.11132194853427725, Q8.8
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 54  # bound 0.21157185839015125, Q8.8
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 80  # bound 0.3140287485606521, Q8.8
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 108  # bound 0.4199997797868236, Q8.8
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 136  # bound 0.5311875991397621, Q8.8
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 166  # bound 0.6500250015158872, Q8.8
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 200  # bound 0.7803999988313128, Q8.8
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 238  # bound 0.9296041693323736, Q8.8
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 286  # bound 1.1159951306675469, Q8.8
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 386  # bound 1.509347390113598, Q8.8
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 470  # bound 1.8346693261022926, Q8.8
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 539  # bound 2.105571489078766, Q8.8
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 612  # bound 2.389748696234849, Q8.8
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 698  # bound 2.727431066464243, Q8.8
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 822  # bound 3.2113123718464216, Q8.8
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 8, r_const, 8)  # exact subtract
    r_x = _requant(r_x, 8, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.8
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 16, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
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
    r_bound = -1024  # bound -4.0, Q8.8
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.8
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 1536  # bound 6.0, Q8.8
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.83984375), (-1.0, -0.16015625), (0.1234, 0.0703125), (-0.1234, -0.0546875), (3.99, 3.9921875), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5625), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.76171875), (4.95306692733266, 4.96484375), (1.2796293092061584, 1.15234375), (2.7539587318079803, 2.74609375), (0.523499897585074, 0.3671875), (5.220869085453218, 5.23828125), (3.790242649458385, 3.79296875), (-5.967137997958223, 0.0), (4.288851319050831, 4.29296875), (-5.596973096334428, 0.0), (2.7558653571593297, 2.75), (-3.892132552769292, 0.0), (4.3581470681986385, 4.36328125), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00390625), (1.766274138891001, 1.69921875), (-256.0, 0.0), (255.99609375, 255.99609375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
