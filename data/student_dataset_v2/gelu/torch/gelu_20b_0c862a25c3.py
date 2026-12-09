"""GELU unit as a PyTorch function, generated from gelu_20b_0c862a25c3.json.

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

SEG_START71 = [0, 3273, 6543, 9830, 13141, 16487, 19877, 23323, 26836, 30433, 34129, 37946, 41911, 46058, 50431, 55096, 60147, 65744, 72185, 80233, 96878, 109537, 119231, 128238, 137119, 146199, 155764, 166145, 177817, 191594, 209176, 235558]  # per-segment start, Q8.16
COEFF2 = [52252, 51992, 51474, 50697, 49664, 48375, 46831, 45035, 42989, 40694, 38153, 35369, 32342, 29072, 25560, 21796, 17766, 13423, 8629, 1904, -3590, -5943, -6868, -7058, -6749, -6083, -5164, -4085, -2933, -1802, -802, -68]  # coefficient 2 of each segment, Q2.17
COEFF1 = [65537, 70758, 75948, 81112, 86238, 91310, 96317, 101243, 106075, 110795, 115388, 119836, 124119, 128216, 132102, 135747, 139117, 142167, 144837, 147206, 147982, 146529, 144752, 142854, 140934, 139057, 137275, 135633, 134169, 132925, 131939, 131222]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, 3404, 7064, 11002, 15230, 19762, 24615, 29808, 35366, 41316, 47694, 54545, 61925, 69907, 78593, 88125, 98718, 110727, 124829, 142746, 180258, 208707, 230252, 250015, 269244, 288643, 308808, 330422, 354450, 382525, 418056, 471039]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_bound = 0  # bound 0.0, Q8.16
    m_flip = r_x0 < r_bound  # fold: is the input on the mirrored side?
    r_const = 0  # constant 0.0, Q9.16
    r_x = _sub(r_const, 16, r_x0, 16)  # exact subtract
    r_x = _requant(r_x, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into input Q8.16
    r_x0 = _sel(m_flip, r_x, r_x0)  # select
    r_x = r_x0  # register shift
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = 3273  # bound 0.04994767173636685, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = 6543  # bound 0.09984429764499606, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = 9830  # bound 0.14999161020621682, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = 13141  # bound 0.2005215357181816, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = 16487  # bound 0.25157458623262025, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = 19877  # bound 0.3033035965271341, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = 23323  # bound 0.35587834046791694, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = 26836  # bound 0.4094913720754362, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 30433  # bound 0.4643659721002749, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 34129  # bound 0.5207669389747243, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 37946  # bound 0.579016207827078, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 41911  # bound 0.639515990262576, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 46058  # bound 0.7027851644169874, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 50431  # bound 0.7695187965696806, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 55096  # bound 0.8406941767718946, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 60147  # bound 0.9177758449988345, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 65744  # bound 1.0031693907490569, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 72185  # bound 1.1014516092746427, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 80233  # bound 1.2242560733287107, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 96878  # bound 1.478248100697393, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 109537  # bound 1.6714041885593913, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 119231  # bound 1.8193252115628151, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 128238  # bound 1.9567505960128007, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 137119  # bound 2.092264673611354, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 146199  # bound 2.2308256818675636, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 155764  # bound 2.376773441538077, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 166145  # bound 2.535169721960021, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 177817  # bound 2.713274158412929, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 191594  # bound 2.9234908076771178, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 209176  # bound 3.1917707505344066, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 235558  # bound 3.594325874986697, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START71, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_acc = _requant(r_acc, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = 327680  # bound 5.0, Q8.16
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_mir = r_x0  # register shift
    r_mir = _sub(r_acc, 16, r_mir, 16)  # exact subtract
    r_mir = _requant(r_mir, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_acc = _sel(m_flip, r_mir, r_acc)  # select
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.8413543701171875), (-1.0, -0.1586456298828125), (0.1234, 0.0677642822265625), (-0.1234, -0.055633544921875), (3.99, 3.98980712890625), (-3.99, -0.0001983642578125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7588348388671875), (4.95306692733266, 4.9530792236328125), (1.2796293092061584, 1.15130615234375), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.78985595703125), (-5.967137997958223, 0.0), (4.288851319050831, 4.2888031005859375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7477874755859375), (-3.892132552769292, -0.0002899169921875), (4.3581470681986385, 4.3581390380859375), (0.4975346429891001, 0.3435821533203125), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.1639862060546875), (-5.660163946254444, 0.0), (-4.508600682005232, 3.0517578125e-05), (2.0474929763235643, 2.0059051513671875), (1.766274138891001, 1.6979827880859375), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
