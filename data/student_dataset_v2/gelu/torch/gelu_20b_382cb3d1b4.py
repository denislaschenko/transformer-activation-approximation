"""GELU unit as a PyTorch function, generated from gelu_20b_382cb3d1b4.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.15, round_nearest, saturate); the output is a multiple of
2**-15. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START71 = [0, 1643, 3280, 4926, 6584, 8260, 9957, 11683, 13443, 15244, 17096, 19009, 20996, 23074, 25267, 27607, 30142, 32953, 36194, 40261, 48725, 54941, 59776, 64280, 68728, 73282, 78084, 83304, 89183, 96143, 105072, 118644]  # per-segment start, Q8.15
COEFF4 = [-8701, -8604, -8409, -8119, -7736, -7263, -6702, -6057, -5335, -4542, -3683, -2768, -1806, -809, 208, 1229, 2231, 3185, 4049, 4752, 4516, 3793, 2993, 2186, 1422, 741, 178, -236, -476, -523, -374, -3]  # coefficient 4 of each segment, Q2.17
COEFF3 = [-1, -1747, -3468, -5159, -6804, -8388, -9895, -11308, -12611, -13787, -14815, -15677, -16351, -16811, -17031, -16974, -16598, -15837, -14584, -12599, -7632, -4213, -1977, -333, 853, 1641, 2073, 2183, 2007, 1589, 988, 28]  # coefficient 3 of each segment, Q2.17
COEFF2 = [52290, 52159, 51768, 51119, 50211, 49046, 47626, 45951, 44025, 41849, 39425, 36757, 33845, 30691, 27296, 23656, 19762, 15591, 11082, 6032, -1829, -5203, -6577, -7057, -6955, -6439, -5625, -4611, -3483, -2334, -1262, -107]  # coefficient 2 of each segment, Q2.17
COEFF1 = [65536, 70774, 75969, 81139, 86269, 91346, 96357, 101287, 106122, 110844, 115439, 119887, 124169, 128264, 132144, 135782, 139140, 142170, 144801, 146909, 147831, 146436, 144675, 142786, 140873, 139005, 137232, 135601, 134152, 132925, 131965, 131229]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, 3416, 7083, 11029, 15265, 19807, 24670, 29875, 35446, 41411, 47806, 54676, 62077, 70085, 78800, 88368, 99008, 111079, 125277, 143392, 181547, 209480, 230959, 250717, 269970, 289415, 309654, 331379, 355575, 383930, 420005, 474506]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.15) -> result codes (Q8.15)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_bound = 0  # bound 0.0, Q8.15
    m_flip = r_x0 < r_bound  # fold: is the input on the mirrored side?
    r_const = 0  # constant 0.0, Q9.15
    r_x = _sub(r_const, 15, r_x0, 15)  # exact subtract
    r_x = _requant(r_x, 15, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into input Q8.15
    r_x0 = _sel(m_flip, r_x, r_x0)  # select
    r_x = r_x0  # register shift
    r_x = _requant(r_x, 15, 15, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.15
    r_bound = 1643  # bound 0.05012668270828872, Q8.15
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = 3280  # bound 0.10009796259148827, Q8.15
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = 4926  # bound 0.15032134404975447, Q8.15
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = 6584  # bound 0.20092933807007893, Q8.15
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = 8260  # bound 0.25206318724651616, Q8.15
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = 9957  # bound 0.3038765630457803, Q8.15
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = 11683  # bound 0.35654016906216407, Q8.15
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = 13443  # bound 0.41024770489992224, Q8.15
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 15244  # bound 0.46522394619525165, Q8.15
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 17096  # bound 0.5217356129568382, Q8.15
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 19009  # bound 0.5801070542977618, Q8.15
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 20996  # bound 0.6407442261603747, Q8.15
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 23074  # bound 0.7041707519121397, Q8.15
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 25267  # bound 0.7710895945500947, Q8.15
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 27607  # bound 0.8424905790428509, Q8.15
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 30142  # bound 0.9198601322083225, Q8.15
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 32953  # bound 1.0056492762768858, Q8.15
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 36194  # bound 1.1045491561958807, Q8.15
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 40261  # bound 1.2286551350361723, Q8.15
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 48725  # bound 1.4869659765568146, Q8.15
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 54941  # bound 1.6766762211903117, Q8.15
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 59776  # bound 1.8242122462812156, Q8.15
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 64280  # bound 1.9616644368323444, Q8.15
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 68728  # bound 2.0974130529361883, Q8.15
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 73282  # bound 2.236383038276543, Q8.15
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 78084  # bound 2.3829394847026526, Q8.15
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 83304  # bound 2.542222445775021, Q8.15
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 89183  # bound 2.721663050472371, Q8.15
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 96143  # bound 2.9340651008188807, Q8.15
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 105072  # bound 3.206539774744791, Q8.15
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 118644  # bound 3.6207215998298743, Q8.15
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START71, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 15, r_const, 15)  # exact subtract
    r_x = _requant(r_x, 15, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_acc = _requant(r_acc, 15, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into output Q8.15
    r_bound = 262144  # bound 8.0, Q8.15
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 15, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into output Q8.15
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_mir = r_x0  # register shift
    r_mir = _sub(r_acc, 15, r_mir, 15)  # exact subtract
    r_mir = _requant(r_mir, 15, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into output Q8.15
    r_acc = _sel(m_flip, r_mir, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 15, -8388608, 8388607, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 32768
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.841339111328125), (-1.0, -0.158660888671875), (0.1234, 0.067779541015625), (-0.1234, -0.055633544921875), (3.99, 3.98980712890625), (-3.99, -0.00018310546875), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611572265625), (-2.7625594348335563, -0.007904052734375), (-5.508317712765663, -0.000244140625), (-5.801668373657651, -0.000244140625), (3.75924287040327, 3.758880615234375), (4.95306692733266, 4.953125), (1.2796293092061584, 1.151214599609375), (2.7539587318079803, 2.745880126953125), (0.523499897585074, 0.366302490234375), (5.220869085453218, 5.22076416015625), (3.790242649458385, 3.7899169921875), (-5.967137997958223, -0.000244140625), (4.288851319050831, 4.288818359375), (-5.596973096334428, -0.000213623046875), (2.7558653571593297, 2.747802734375), (-3.892132552769292, -0.000244140625), (4.3581470681986385, 4.358123779296875), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.019500732421875), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, -0.000274658203125), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005889892578125), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99996948242188, 255.99996948242188)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
