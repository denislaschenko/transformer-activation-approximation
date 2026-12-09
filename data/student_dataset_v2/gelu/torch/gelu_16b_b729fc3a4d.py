"""GELU unit as a PyTorch function, generated from gelu_16b_b729fc3a4d.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.11, round_nearest, saturate); the output is a multiple of
2**-11. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START64 = [-10240, -6536, -5555, -4866, -4283, -3723, -3021, -2253, -1877, -1574, -1307, -1064, -836, -619, -408, -202, 3, 207, 413, 624, 842, 1070, 1314, 1581, 1886, 2264, 3050, 3738, 4297, 4882, 5575, 6569]  # per-segment start, Q8.11
COEFF4 = [-6, -32, -3, 68, 164, 267, 286, 170, 44, -83, -203, -310, -400, -470, -518, -541, -541, -517, -469, -398, -308, -200, -80, 47, 173, 288, 264, 162, 66, -4, -33, 0]  # coefficient 4 of each segment, Q2.13
COEFF3 = [13, -66, -132, -136, -59, 117, 501, 921, 1044, 1069, 1025, 927, 788, 617, 423, 214, -3, -220, -429, -623, -793, -931, -1028, -1071, -1045, -924, -466, -114, 62, 136, 127, 5]  # coefficient 3 of each segment, Q2.13
COEFF2 = [-9, -82, -220, -353, -434, -407, -98, 704, 1245, 1714, 2122, 2470, 2756, 2980, 3140, 3237, 3268, 3235, 3137, 2975, 2750, 2462, 2113, 1704, 1233, 692, -119, -412, -435, -352, -218, -22]  # coefficient 2 of each segment, Q2.13
COEFF1 = [2, -58, -196, -390, -618, -855, -1050, -852, -496, -58, 441, 987, 1570, 2180, 2811, 3454, 4104, 4754, 5397, 6027, 6637, 7219, 7764, 8262, 8698, 9051, 9239, 9041, 8804, 8577, 8384, 8228]  # coefficient 1 of each segment, Q2.13
COEFF0 = [0, -19, -74, -170, -313, -514, -847, -1222, -1349, -1392, -1368, -1284, -1142, -944, -687, -372, 5, 447, 959, 1547, 2221, 2994, 3886, 4932, 6195, 7839, 11367, 14444, 16880, 19360, 22229, 26257]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.11) -> result codes (Q8.11)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 11, 11, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.11
    r_bound = -6536  # bound -3.191192424369538, Q8.11
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -5555  # bound -2.712575200425553, Q8.11
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -4866  # bound -2.3759470807321446, Q8.11
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -4283  # bound -2.091272073508008, Q8.11
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -3723  # bound -1.8180450667780232, Q8.11
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -3021  # bound -1.4751267618123032, Q8.11
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -2253  # bound -1.1000940251021993, Q8.11
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -1877  # bound -0.9166089341289055, Q8.11
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -1574  # bound -0.7683998625578589, Q8.11
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -1307  # bound -0.63839837560369, Q8.11
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -1064  # bound -0.519627072332326, Q8.11
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -836  # bound -0.40831406048215374, Q8.11
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -619  # bound -0.3020768281085479, Q8.11
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -408  # bound -0.19923438062859042, Q8.11
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -202  # bound -0.09848575009641543, Q8.11
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 3  # bound 0.0012668990137153823, Q8.11
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 207  # bound 0.10103222282247047, Q8.11
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 413  # bound 0.20181994266337425, Q8.11
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 624  # bound 0.3047313499467506, Q8.11
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 842  # bound 0.4110748538305107, Q8.11
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 1070  # bound 0.5225440045733999, Q8.11
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 1314  # bound 0.6415461053061291, Q8.11
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 1581  # bound 0.7719038901374814, Q8.11
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 1886  # bound 0.9207241821626801, Q8.11
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 2264  # bound 1.1055797615843201, Q8.11
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 3050  # bound 1.4891349588318736, Q8.11
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 3738  # bound 1.8252038133475088, Q8.11
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 4297  # bound 2.098221865042476, Q8.11
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 4882  # bound 2.383665376564495, Q8.11
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 5575  # bound 2.722364766624152, Q8.11
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 6569  # bound 3.2073361698179133, Q8.11
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 11, r_const, 11)  # exact subtract
    r_x = _requant(r_x, 11, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_acc = _requant(r_acc, 11, 11, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into output Q8.11
    r_bound = -10240  # bound -5.0, Q8.11
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.11
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 16384  # bound 8.0, Q8.11
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 11, 11, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into output Q8.11
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 11, -524288, 524287, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 2048
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.84130859375), (-1.0, -0.158203125), (0.1234, 0.06787109375), (-0.1234, -0.0556640625), (3.99, 3.990234375), (-3.99, 0.00048828125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7587890625), (4.95306692733266, 4.9541015625), (1.2796293092061584, 1.15185546875), (2.7539587318079803, 2.74560546875), (0.523499897585074, 0.36669921875), (5.220869085453218, 5.22119140625), (3.790242649458385, 3.78955078125), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.748046875), (-3.892132552769292, 0.00048828125), (4.3581470681986385, 4.35791015625), (0.4975346429891001, 0.34326171875), (-2.4034573135513826, -0.01904296875), (-0.9277533456280986, -0.16357421875), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005859375), (1.766274138891001, 1.69775390625), (-256.0, 0.0), (255.99951171875, 255.99951171875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
