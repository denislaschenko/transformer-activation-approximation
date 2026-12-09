"""GELU unit as a PyTorch function, generated from gelu_12b_a278ef583d.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.7, round_nearest, saturate); the output is a multiple of
2**-7. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START16 = [-256, -122, -63, -16, 28, 76, 144, 288]  # per-segment start, Q8.7
COEFF5 = [1, -12, -8, 1, 10, 10, -3, 0]  # coefficient 5 of each segment, Q2.9
COEFF4 = [16, 9, -19, -35, -32, -10, 24, -1]  # coefficient 4 of each segment, Q2.9
COEFF3 = [-4, 64, 56, 17, -29, -62, -61, 6]  # coefficient 3 of each segment, Q2.9
COEFF2 = [-27, 71, 159, 201, 195, 141, 41, -18]  # coefficient 2 of each segment, Q2.9
COEFF1 = [-44, -36, 71, 204, 344, 473, 567, 538]  # coefficient 1 of each segment, Q2.9
COEFF0 = [-23, -83, -78, -29, 66, 221, 501, 1138]  # coefficient 0 of each segment, Q2.9


def _unit(r_x):
    """Input codes (Q8.7) -> result codes (Q8.7)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 7, 7, -2048, 2047, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.7
    r_bound = -122  # bound -0.949740329317643, Q8.7
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -63  # bound -0.49049624849055473, Q8.7
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -16  # bound -0.12718150755873817, Q8.7
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = 28  # bound 0.21924606963100032, Q8.7
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = 76  # bound 0.5962600128032712, Q8.7
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = 144  # bound 1.1245535535411149, Q8.7
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = 288  # bound 2.249489167214783, Q8.7
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START16, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 7, r_const, 7)  # exact subtract
    r_x = _requant(r_x, 7, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.8
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_acc = _requant(r_acc, 9, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 15, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 7, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 15, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 7, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 15, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 7, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 15, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 7, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 15, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 7, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 7, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.7
    r_acc = _requant(r_acc, 7, 7, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into output Q8.7
    r_bound = -256  # bound -2.0, Q8.7
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.7
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 1024  # bound 8.0, Q8.7
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 7, 7, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into output Q8.7
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 7, -32768, 32767, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 128
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.84375), (-1.0, -0.1640625), (0.1234, 0.0703125), (-0.1234, -0.0546875), (3.99, 4.0390625), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5546875), (-2.7625594348335563, 0.0), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.796875), (4.95306692733266, 5.140625), (1.2796293092061584, 1.1484375), (2.7539587318079803, 2.7578125), (0.523499897585074, 0.3671875), (5.220869085453218, 5.5), (3.790242649458385, 3.828125), (-5.967137997958223, 0.0), (4.288851319050831, 4.375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7578125), (-3.892132552769292, 0.0), (4.3581470681986385, 4.453125), (0.4975346429891001, 0.3515625), (-2.4034573135513826, 0.0), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0078125), (1.766274138891001, 1.6953125), (-256.0, 0.0), (255.9921875, 255.9921875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
