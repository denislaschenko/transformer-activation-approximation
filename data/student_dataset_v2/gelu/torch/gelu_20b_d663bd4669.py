"""GELU unit as a PyTorch function, generated from gelu_20b_d663bd4669.json.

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

SEG_START64 = [-196608, -170765, -150995, -133622, -116479, -90877, -71484, -60131, -50858, -42691, -35220, -28217, -21538, -15083, -8773, -2544, 3662, 9901, 16232, 22721, 29449, 36525, 44101, 52428, 61974, 73933, 99266, 119663, 136668, 154307, 174798, 202536]  # per-segment start, Q8.16
COEFF4 = [-452, 207, 1401, 2903, 4498, 4413, 2679, 766, -1173, -3015, -4679, -6104, -7246, -8074, -8566, -8710, -8503, -7949, -7063, -5867, -4396, -2695, -828, 1116, 3008, 4669, 4171, 2622, 1156, 44, -499, -303]  # coefficient 4 of each segment, Q2.17
COEFF3 = [-1490, -2237, -2001, -526, 2422, 9723, 14866, 16694, 17107, 16507, 15118, 13105, 10605, 7740, 4620, 1353, -1957, -5206, -8288, -11097, -13520, -15432, -16695, -17137, -16517, -14430, -6989, -1827, 883, 2112, 2124, 1073]  # coefficient 3 of each segment, Q2.17
COEFF2 = [-2027, -4189, -6071, -7039, -6209, 757, 11677, 19871, 27039, 33316, 38721, 43242, 46864, 49574, 51359, 52211, 52128, 51108, 49157, 46283, 42499, 37819, 32260, 25827, 18496, 10093, -2462, -6601, -6996, -5809, -3822, -1603]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-1566, -3971, -7086, -10622, -14206, -16874, -13415, -7976, -1341, 6185, 14408, 23178, 32374, 41887, 51620, 61478, 71373, 81216, 90915, 100379, 109506, 118188, 126297, 133679, 140126, 145299, 147713, 144653, 141041, 137557, 134549, 132297]  # coefficient 1 of each segment, Q2.17
COEFF0 = [-531, -1566, -3204, -5540, -8796, -15044, -19685, -21579, -22262, -21977, -20814, -18815, -15990, -12337, -7839, -2465, 3825, 11090, 19407, 28882, 39663, 51963, 66108, 82641, 102609, 128698, 185643, 231206, 268274, 305752, 348258, 404667]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -170765  # bound -2.605666957059431, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -150995  # bound -2.3040079657755297, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -133622  # bound -2.0389111098010533, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -116479  # bound -1.777322420615231, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -90877  # bound -1.3866718567896454, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -71484  # bound -1.0907635009233492, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -60131  # bound -0.9175279722233041, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -50858  # bound -0.7760284676366171, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -42691  # bound -0.6514203187714255, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -35220  # bound -0.5374120418648602, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -28217  # bound -0.43055097798837694, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -21538  # bound -0.3286435810203055, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -15083  # bound -0.2301438383987467, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -8773  # bound -0.13386477918360393, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -2544  # bound -0.038820551873245276, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 3662  # bound 0.05587296820537268, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 9901  # bound 0.15107228653713883, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 16232  # bound 0.24767390960554153, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 22721  # bound 0.3466914261904542, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 29449  # bound 0.4493623094565095, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 36525  # bound 0.5573220293771681, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 44101  # bound 0.6729307311677559, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 52428  # bound 0.7999863654159927, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 61974  # bound 0.94565351042182, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 73933  # bound 1.1281315149040516, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 99266  # bound 1.5146861833151573, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 119663  # bound 1.8259180611409676, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 136668  # bound 2.085384650490785, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 154307  # bound 2.3545331381470866, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 174798  # bound 2.6672006779183746, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 202536  # bound 3.0904549931165257, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q2.17
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 34, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 34, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 34, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 34, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _requant(r_acc, 17, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -196608  # bound -3.0, Q8.16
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.8413543701171875), (-1.0, -0.1586456298828125), (0.1234, 0.0677642822265625), (-0.1234, -0.055633544921875), (3.99, 3.9898834228515625), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611572265625), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7589263916015625), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.7458343505859375), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.789947509765625), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7477874755859375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.1639862060546875), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.6979827880859375), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
