"""GELU unit as a PyTorch function, generated from gelu_20b_0b6412139b.json.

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

SEG_START64 = [-524288, -210494, -178767, -156631, -138005, -120251, -98940, -73147, -60929, -51150, -42605, -34816, -27529, -20584, -13869, -7299, -801, 5688, 12234, 18906, 25785, 32975, 40621, 48947, 58354, 69759, 87576, 115670, 133623, 151816, 172757, 200991]  # per-segment start, Q8.16
COEFF5 = [-3, 24, 472, 942, 1182, 879, -493, -2001, -2709, -3046, -3085, -2878, -2471, -1907, -1230, -482, 292, 1050, 1748, 2344, 2794, 3055, 3081, 2824, 2218, 1076, -525, -1176, -1032, -597, -118, 105]  # coefficient 5 of each segment, Q2.17
COEFF4 = [30, -549, -472, 356, 1735, 3441, 5116, 3799, 1888, -156, -2156, -3998, -5605, -6918, -7898, -8515, -8754, -8609, -8082, -7189, -5953, -4412, -2617, -640, 1423, 3491, 5133, 3744, 2087, 622, -354, -555]  # coefficient 4 of each segment, Q2.17
COEFF3 = [-93, -999, -1967, -2041, -866, 1862, 7164, 14362, 16488, 17007, 16408, 14948, 12817, 10167, 7135, 3848, 428, -3006, -6337, -9444, -12201, -14476, -16119, -16954, -16749, -15122, -10640, -2870, 356, 1899, 2121, 1316]  # coefficient 3 of each segment, Q2.17
COEFF2 = [105, -1253, -3447, -5581, -6932, -6636, -2329, 10578, 19273, 26816, 33385, 39001, 43651, 47319, 49987, 51645, 52282, 51897, 50492, 48072, 44650, 40241, 34863, 28529, 21233, 12865, 2301, -6141, -7056, -6016, -4010, -1756]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-31, -880, -3037, -6081, -9685, -13462, -16665, -13980, -8452, -1581, 6274, 14887, 24090, 33746, 43732, 53937, 64257, 74590, 84833, 94883, 104631, 113959, 122732, 130792, 137933, 143842, 147793, 145429, 141693, 138006, 134793, 132385]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, -278, -1140, -2639, -4861, -7999, -12973, -19337, -21479, -22256, -21968, -20724, -18567, -15509, -11544, -6651, -794, 6081, 14045, 23197, 33675, 45675, 59494, 75615, 94927, 119489, 159261, 222367, 261707, 300516, 344065, 401548]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -210494  # bound -3.211883309850954, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -178767  # bound -2.727765797992822, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -156631  # bound -2.39000433051174, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -138005  # bound -2.105793987841226, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -120251  # bound -1.834889655433274, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -98940  # bound -1.5097060197553436, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -73147  # bound -1.1161367963061883, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -60929  # bound -0.9297049388939121, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -51150  # bound -0.7804822523055526, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -42605  # bound -0.6500955562141572, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -34816  # bound -0.5312500506845409, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -27529  # bound -0.4200561034372064, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -20584  # bound -0.314080271340234, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -13869  # bound -0.2116194701697607, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -7299  # bound -0.11136628922565726, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -801  # bound -0.012227640682281415, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 5688  # bound 0.08679052756567712, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 12234  # bound 0.18667187820752568, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 18906  # bound 0.28847584031678913, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 25785  # bound 0.39344346328393776, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 32975  # bound 0.5031570132293469, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 40621  # bound 0.6198237624191648, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 48947  # bound 0.7468651071341311, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 58354  # bound 0.89040447412759, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 69759  # bound 1.0644421543331777, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 87576  # bound 1.3362995853655075, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 115670  # bound 1.764978967076563, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 133623  # bound 2.0389282049804627, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 151816  # bound 2.316532935581677, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 172757  # bound 2.636058852431063, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 200991  # bound 3.066885330175129, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q4.15
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _requant(r_acc, 17, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -524288  # bound -8.0, Q8.16
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 262144  # bound 4.0, Q8.16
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841339111328125), (-1.0, -0.1586456298828125), (0.1234, 0.0677642822265625), (-0.1234, -0.055633544921875), (3.99, 3.9898834228515625), (-3.99, 0.0016326904296875), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611572265625), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0001220703125), (-5.801668373657651, -3.0517578125e-05), (3.75924287040327, 3.7589569091796875), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512603759765625), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.366302490234375), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.78997802734375), (-5.967137997958223, 3.0517578125e-05), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 6.103515625e-05), (2.7558653571593297, 2.7478179931640625), (-3.892132552769292, 0.0025177001953125), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.1639862060546875), (-5.660163946254444, 4.57763671875e-05), (-4.508600682005232, 0.001495361328125), (2.0474929763235643, 2.0059356689453125), (1.766274138891001, 1.6979827880859375), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
