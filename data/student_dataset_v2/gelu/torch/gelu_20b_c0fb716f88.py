"""GELU unit as a PyTorch function, generated from gelu_20b_c0fb716f88.json.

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

SEG_START32 = [-262144, -89194, -68732, -48722, -30137, -20990, -13436, -6576, 0, 6576, 13436, 20990, 30137, 48722, 68732, 89194]  # per-segment start, Q8.15
COEFF3 = [-41, -1996, 2596, 12869, 16937, 14802, 9894, 3462, -3462, -9894, -14802, -16937, -12869, -2596, 1996, 41]  # coefficient 3 of each segment, Q2.17
COEFF2 = [215, -3543, -8323, -3529, 19737, 34080, 44379, 50616, 52701, 50593, 44317, 33921, 18368, -3568, -7281, -434]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-212, -3069, -9663, -16609, -8061, 6906, 24957, 44814, 65523, 86233, 106094, 124155, 139264, 147996, 140900, 132440]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, -1158, -4941, -13354, -21562, -21905, -18321, -11060, 0, 15245, 35424, 62056, 98987, 181536, 269985, 355620]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.15) -> result codes (Q8.15)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 15, 15, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.15
    r_bound = -89194  # bound -2.7219952658911604, Q8.15
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -68732  # bound -2.0975194463227993, Q8.15
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -48722  # bound -1.4868915057097019, Q8.15
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -30137  # bound -0.9197119154867258, Q8.15
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -20990  # bound -0.6405729089579606, Q8.15
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -13436  # bound -0.4100451706441457, Q8.15
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -6576  # bound -0.20069181788177307, Q8.15
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = 0  # bound 1.9560241013710788e-10, Q8.15
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 6576  # bound 0.20069181828092506, Q8.15
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 13436  # bound 0.4100451710701046, Q8.15
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 20990  # bound 0.6405729094440147, Q8.15
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 30137  # bound 0.9197119161233933, Q8.15
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 48722  # bound 1.4868915078150415, Q8.15
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 68732  # bound 2.0975194474109187, Q8.15
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 89194  # bound 2.7219952674280905, Q8.15
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START32, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 15, r_const, 15)  # exact subtract
    r_x = _requant(r_x, 15, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q4.15
    r_acc = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 30, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 30, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 30, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_acc = _requant(r_acc, 15, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into output Q8.15
    r_bound = -262144  # bound -8.0, Q8.15
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.15
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 262144  # bound 8.0, Q8.15
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 15, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into output Q8.15
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.84136962890625), (-1.0, -0.158599853515625), (0.1234, 0.067779541015625), (-0.1234, -0.055633544921875), (3.99, 3.98974609375), (-3.99, 0.0003662109375), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611572265625), (-2.7625594348335563, -0.006866455078125), (-5.508317712765663, 0.001434326171875), (-5.801668373657651, 0.001129150390625), (3.75924287040327, 3.758026123046875), (4.95306692733266, 4.9544677734375), (1.2796293092061584, 1.151214599609375), (2.7539587318079803, 2.7454833984375), (0.523499897585074, 0.366302490234375), (5.220869085453218, 5.222320556640625), (3.790242649458385, 3.7891845703125), (-5.967137997958223, 0.001007080078125), (4.288851319050831, 4.28948974609375), (-5.596973096334428, 0.00140380859375), (2.7558653571593297, 2.74737548828125), (-3.892132552769292, 0.0), (4.3581470681986385, 4.35888671875), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.019500732421875), (-0.9277533456280986, -0.163970947265625), (-5.660163946254444, 0.001434326171875), (-4.508600682005232, 0.001373291015625), (2.0474929763235643, 2.005950927734375), (1.766274138891001, 1.697906494140625), (-256.0, 0.0), (255.99996948242188, 255.99996948242188)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
