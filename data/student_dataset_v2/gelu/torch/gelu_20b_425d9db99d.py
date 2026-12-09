"""GELU unit as a PyTorch function, generated from gelu_20b_425d9db99d.json.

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

SEG_START64 = [-196608, -170586, -150701, -133212, -115897, -89183, -70855, -59567, -50304, -42130, -34641, -27614, -20906, -14417, -8068, -1795, 4462, 10760, 17160, 23732, 30562, 37765, 45511, 54083, 64033, 76925, 104493, 123418, 140514, 158734, 180548, 211955]  # per-segment start, Q8.16
COEFF3 = [-1850, -2113, -1232, 1076, 6247, 12651, 15894, 16938, 16776, 15714, 13949, 11631, 8890, 5846, 2611, -709, -4006, -7173, -10102, -12677, -14777, -16263, -16969, -16667, -14930, -9641, -3284, 107, 1763, 2125, 1463, 45]  # coefficient 3 of each segment, Q2.17
COEFF2 = [-1937, -4229, -6221, -7300, -7075, 1095, 12007, 20283, 27494, 33788, 39186, 43680, 47256, 49900, 51600, 52350, 52146, 50989, 48885, 45840, 41869, 36983, 31195, 24498, 16807, 7139, -4398, -7077, -6918, -5376, -3139, -251]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-1573, -3992, -7134, -10697, -14240, -16791, -13184, -7629, -881, 6759, 15094, 23976, 33279, 42895, 52724, 62671, 72644, 82551, 92302, 101797, 110936, 119601, 127662, 134952, 141246, 146219, 147220, 143891, 140236, 136801, 133912, 131505]  # coefficient 1 of each segment, Q2.17
COEFF0 = [-531, -1577, -3237, -5607, -8923, -15480, -19813, -21646, -22271, -21921, -20684, -18598, -15674, -11907, -7278, -1756, 4704, 12163, 20705, 30442, 41534, 54213, 68840, 86033, 107028, 135349, 197404, 239472, 276527, 315019, 360036, 423684]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -170586  # bound -2.602935236433571, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -150701  # bound -2.2995088657229483, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -133212  # bound -2.0326572945284997, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -115897  # bound -1.7684438713983, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -89183  # bound -1.3608188775966332, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -70855  # bound -1.0811688820247125, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -59567  # bound -0.9089162218169261, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -50304  # bound -0.7675805700938921, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -42130  # bound -0.6428526140430664, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -34641  # bound -0.5285775186224918, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -27614  # bound -0.42135128957136037, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -20906  # bound -0.3189996233661896, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -14417  # bound -0.21998190432945716, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -8068  # bound -0.12310862403845561, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -1795  # bound -0.027385372445269077, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 4462  # bound 0.06808669853047573, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 10760  # bound 0.16418635883861918, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 17160  # bound 0.26184303073335075, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 23732  # bound 0.3621198599771782, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 30562  # bound 0.46633173393563115, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 37765  # bound 0.5762430574477447, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 45511  # bound 0.6944483858752732, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 54083  # bound 0.8252356095883849, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 64033  # bound 0.9770596770780513, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 76925  # bound 1.1737783666381523, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 104493  # bound 1.5944363596213615, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 123418  # bound 1.8832144924678391, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 140514  # bound 2.1440679972644516, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 158734  # bound 2.4220899673313787, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 180548  # bound 2.754941716778352, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 211955  # bound 3.2341803537351335, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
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
    r_bound = -196608  # bound -3.0, Q8.16
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 393216  # bound 6.0, Q8.16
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841339111328125), (-1.0, -0.1586456298828125), (0.1234, 0.0677642822265625), (-0.1234, -0.055633544921875), (3.99, 3.989837646484375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7587890625), (4.95306692733266, 4.9532012939453125), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.7458648681640625), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2209625244140625), (3.790242649458385, 3.789825439453125), (-5.967137997958223, 0.0), (4.288851319050831, 4.2888946533203125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7477874755859375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358245849609375), (0.4975346429891001, 0.3435821533203125), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.1639862060546875), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
