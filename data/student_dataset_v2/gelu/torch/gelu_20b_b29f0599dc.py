"""GELU unit as a PyTorch function, generated from gelu_20b_b29f0599dc.json.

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

SEG_START71 = [0, 3281, 6556, 9847, 13164, 16515, 19911, 23362, 26882, 30485, 34188, 38014, 41987, 46144, 50530, 55209, 60279, 65901, 72381, 80513, 97433, 109873, 119543, 128552, 137448, 146556, 156160, 166599, 178357, 192276, 210129, 237263]  # per-segment start, Q8.16
COEFF3 = [-872, -2605, -4311, -5979, -7594, -9139, -10599, -11958, -13197, -14299, -15245, -16013, -16580, -16920, -17002, -16786, -16217, -15209, -13582, -10149, -5920, -3095, -1155, 261, 1248, 1859, 2131, 2099, 1805, 1304, 678, 22]  # coefficient 3 of each segment, Q2.17
COEFF2 = [52316, 52185, 51794, 51144, 50236, 49071, 47650, 45974, 44047, 41869, 39443, 36772, 33857, 30699, 27298, 23651, 19746, 15558, 11012, 5661, -2017, -5300, -6644, -7105, -6988, -6458, -5632, -4603, -3459, -2289, -1186, -109]  # coefficient 2 of each segment, Q2.17
COEFF1 = [65536, 70766, 75962, 81132, 86262, 91340, 96351, 101281, 106116, 110839, 115434, 119882, 124165, 128259, 132141, 135779, 139137, 142168, 144801, 146923, 147838, 146440, 144678, 142788, 140875, 139007, 137234, 135602, 134152, 132924, 131960, 131235]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, 3412, 7078, 11023, 15259, 19801, 24664, 29869, 35439, 41404, 47799, 54668, 62069, 70076, 78791, 88358, 98997, 111067, 125263, 143373, 181508, 209458, 230941, 250700, 269953, 289399, 309638, 331361, 355556, 383908, 419976, 474457]  # coefficient 0 of each segment, Q2.17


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
    r_bound = 3281  # bound 0.05005788223119288, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = 6556  # bound 0.10003031263069181, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = 9847  # bound 0.15025467238235987, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = 13164  # bound 0.20086350317787577, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = 16515  # bound 0.25199801954959783, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = 19911  # bound 0.30381188099113343, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = 23362  # bound 0.35647580535932466, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = 26882  # bound 0.410183485314723, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 30485  # bound 0.4651596457141938, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 34188  # bound 0.5216709765572772, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 38014  # bound 0.5800418361994335, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 41987  # bound 0.6406779202710615, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 46144  # bound 0.70410303562363, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 50530  # bound 0.7710197376415063, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 55209  # bound 0.8424175058675409, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 60279  # bound 0.9197825324552837, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 65901  # bound 1.0055644771975734, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 72381  # bound 1.1044516492804373, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 80513  # bound 1.2285270161849726, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 97433  # bound 1.4867065425349584, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 109873  # bound 1.6765266115042148, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 119543  # bound 1.824082936683055, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 128552  # bound 1.961543404569089, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 137448  # bound 2.0972949375680088, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 146556  # bound 2.2362642756608655, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 156160  # bound 2.3828166634065697, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 166599  # bound 2.5420915275349296, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 178357  # bound 2.7215178840816123, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 192276  # bound 2.9338945199228275, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 210129  # bound 3.2063174742415597, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 237263  # bound 3.6203485005792424, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START71, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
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
    r_bound = 393216  # bound 6.0, Q8.16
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.8413543701171875), (-1.0, -0.1586456298828125), (0.1234, 0.0677490234375), (-0.1234, -0.0556488037109375), (3.99, 3.9898529052734375), (-3.99, -0.000152587890625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561126708984375), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 6.103515625e-05), (-5.801668373657651, 4.57763671875e-05), (3.75924287040327, 3.758880615234375), (4.95306692733266, 4.953155517578125), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.366302490234375), (5.220869085453218, 5.2209320068359375), (3.790242649458385, 3.7899017333984375), (-5.967137997958223, 6.103515625e-05), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 6.103515625e-05), (2.7558653571593297, 2.747802734375), (-3.892132552769292, -0.000244140625), (4.3581470681986385, 4.3581695556640625), (0.4975346429891001, 0.3435821533203125), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.1639862060546875), (-5.660163946254444, 1.52587890625e-05), (-4.508600682005232, 6.103515625e-05), (2.0474929763235643, 2.0059051513671875), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
