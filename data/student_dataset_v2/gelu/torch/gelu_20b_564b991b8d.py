"""GELU unit as a PyTorch function, generated from gelu_20b_564b991b8d.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.16, round_nearest, saturate); the output is a multiple of
2**-16. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START64 = [-327680, -209171, -177811, -155758, -137111, -119221, -96854, -72174, -60138, -50422, -41902, -34120, -26827, -19868, -13131, -6533, 0, 6533, 13131, 19868, 26827, 34120, 41902, 50422, 60138, 72174, 96854, 119221, 137111, 155758, 177811, 209171]  # per-segment start, Q8.16
COEFF1 = [-164, -1858, -4565, -7990, -11790, -15508, -16031, -11083, -4665, 2866, 11247, 20290, 29843, 39777, 49977, 60332, 70740, 81095, 91295, 101229, 110782, 119825, 128206, 135737, 142155, 147103, 146580, 142862, 139062, 135637, 132930, 131236]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, -296, -1185, -2721, -4994, -8213, -13506, -19543, -21578, -22270, -21897, -20562, -18304, -15135, -11046, -6014, 0, 7051, 15216, 24601, 35350, 47678, 61908, 78575, 98698, 124805, 180201, 230229, 269227, 308794, 354438, 418046]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -209171  # bound -3.1916961093770637, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -177811  # bound -2.7131868804240393, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -155758  # bound -2.3766713703670694, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -137111  # bound -2.0921425709230914, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -119221  # bound -1.8191680561564445, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -96854  # bound -1.477867239911512, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -72174  # bound -1.101285855756777, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -60138  # bound -0.9176335964626493, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -50422  # bound -0.7693824187442354, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -41902  # bound -0.6393798705495952, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -34120  # bound -0.5206281858154485, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -26827  # bound -0.4093481241817007, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -19868  # bound -0.3031543645263145, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -13131  # bound -0.20036504169106384, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -6533  # bound -0.09967915143312651, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 0  # bound 1.7220675189652535e-11, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 6533  # bound 0.09967915146774253, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 13131  # bound 0.20036504172621125, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 19868  # bound 0.3031543645623848, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 26827  # bound 0.40934812421921424, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 34120  # bound 0.5206281858550837, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 41902  # bound 0.6393798705923496, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 50422  # bound 0.7693824187917868, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 60138  # bound 0.9176335965184634, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 72174  # bound 1.1012858558310952, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 96854  # bound 1.4778672400912574, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 119221  # bound 1.8191680562456398, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 137111  # bound 2.092142571008715, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 155758  # bound 2.37667137046248, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 177811  # bound 2.713186880544813, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 209171  # bound 3.1916961095732135, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_acc = _requant(r_acc, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -327680  # bound -5.0, Q8.16
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 327680  # bound 5.0, Q8.16
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 16, -16777216, 16777215, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 65536
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.8423309326171875), (-1.0, -0.15765380859375), (0.1234, 0.0684661865234375), (-0.1234, -0.054931640625), (3.99, 3.988739013671875), (-3.99, -0.0012664794921875), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5601043701171875), (-2.7625594348335563, -0.0083465576171875), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7577056884765625), (4.95306692733266, 4.9530029296875), (1.2796293092061584, 1.1523590087890625), (2.7539587318079803, 2.7454986572265625), (0.523499897585074, 0.3663787841796875), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.788726806640625), (-5.967137997958223, 0.0), (4.288851319050831, 4.2879638671875), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7474365234375), (-3.892132552769292, -0.0013885498046875), (4.3581470681986385, 4.35736083984375), (0.4975346429891001, 0.3442230224609375), (-2.4034573135513826, -0.0198211669921875), (-0.9277533456280986, -0.1637725830078125), (-5.660163946254444, 0.0), (-4.508600682005232, -0.0006103515625), (2.0474929763235643, 2.00537109375), (1.766274138891001, 1.697357177734375), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
