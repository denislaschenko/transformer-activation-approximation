"""GELU unit as a PyTorch function, generated from gelu_20b_153dce8af9.json.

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

SEG_START39 = [0, 6569, 13176, 19923, 26894, 34200, 41999, 50542, 60292, 72397, 97466, 119559, 137462, 156173, 178370, 210146]  # per-segment start, Q8.16
COEFF1 = [70771, 81165, 91381, 101330, 110897, 119951, 128342, 135882, 142309, 147349, 146582, 142792, 138971, 135539, 132834, 131108]  # coefficient 1 of each segment, Q2.17
COEFF0 = [-66, 7028, 15210, 24616, 35392, 47753, 62024, 78747, 98953, 125188, 181640, 231040, 270049, 309734, 355659, 420206]  # coefficient 0 of each segment, Q2.17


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
    r_bound = 6569  # bound 0.10023060683886842, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = 13176  # bound 0.2010555154423957, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = 19923  # bound 0.30399747386745923, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = 26894  # bound 0.4103644158595771, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = 34200  # bound 0.5218492965688377, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = 41999  # bound 0.6408565396788504, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = 50542  # bound 0.7712030968802264, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = 60292  # bound 0.9199799957307266, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 72397  # bound 1.1046910925052664, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 97466  # bound 1.4872143166839504, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 119559  # bound 1.8243209512781522, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 137462  # bound 2.0974961682312374, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 156173  # bound 2.383006623280205, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 178370  # bound 2.721715803449472, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 210146  # bound 3.206573332709595, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START39, dev)[seg]  # load per-segment start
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


_SELFTEST = [(0.0, -0.0005035400390625), (1.0, 0.8418426513671875), (-1.0, -0.1581573486328125), (0.1234, 0.067962646484375), (-0.1234, -0.0554351806640625), (3.99, 3.98956298828125), (-3.99, -0.0004425048828125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5606231689453125), (-2.7625594348335563, -0.0076904296875), (-5.508317712765663, -3.0517578125e-05), (-5.801668373657651, 6.103515625e-05), (3.75924287040327, 3.7587432861328125), (4.95306692733266, 4.952880859375), (1.2796293092061584, 1.1517791748046875), (2.7539587318079803, 2.7461395263671875), (0.523499897585074, 0.3658447265625), (5.220869085453218, 5.22076416015625), (3.790242649458385, 3.7897491455078125), (-5.967137997958223, 0.0001068115234375), (4.288851319050831, 4.288482666015625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.748077392578125), (-3.892132552769292, -0.0004730224609375), (4.3581470681986385, 4.357818603515625), (0.4975346429891001, 0.3437652587890625), (-2.4034573135513826, -0.01922607421875), (-0.9277533456280986, -0.1643524169921875), (-5.660163946254444, 1.52587890625e-05), (-4.508600682005232, -0.00030517578125), (2.0474929763235643, 2.0058135986328125), (1.766274138891001, 1.6978912353515625), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
