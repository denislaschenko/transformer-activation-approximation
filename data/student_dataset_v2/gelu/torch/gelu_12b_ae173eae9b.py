"""GELU unit as a PyTorch function, generated from gelu_12b_ae173eae9b.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.8, round_nearest, saturate); the output is a multiple of
2**-8. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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



def _unit(r_x):
    """Input codes (Q8.8) -> result codes (Q8.8)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 8, 8, -2048, 2047, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.8
    r_const = 93  # constant 0.18181818181818182, Q2.9
    r_x = r_x * r_const  # exact product
    r_x = _requant(r_x, 17, 10, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q1.10
    r_const = 47  # constant 0.09090909090909091, Q2.9
    r_x = _add(r_x, 10, r_const, 9)  # exact add
    r_x = _requant(r_x, 10, 10, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q1.10
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_x2 = r_x << 1  # 2x, exact
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 18, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = -32  # coefficient 8, Q2.9
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_acc = _sub(r_acc, 8, r_d2, 8)  # exact subtract
    r_acc = _requant(r_acc, 8, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 18, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = 17  # coefficient 7, Q2.9
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_acc = _sub(r_acc, 8, r_d2, 8)  # exact subtract
    r_acc = _requant(r_acc, 8, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 18, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = 55  # coefficient 6, Q2.9
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_acc = _sub(r_acc, 8, r_d2, 8)  # exact subtract
    r_acc = _requant(r_acc, 8, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 18, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = -34  # coefficient 5, Q2.9
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_acc = _sub(r_acc, 8, r_d2, 8)  # exact subtract
    r_acc = _requant(r_acc, 8, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 18, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = -131  # coefficient 4, Q2.9
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_acc = _sub(r_acc, 8, r_d2, 8)  # exact subtract
    r_acc = _requant(r_acc, 8, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 18, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = 59  # coefficient 3, Q2.9
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_acc = _sub(r_acc, 8, r_d2, 8)  # exact subtract
    r_acc = _requant(r_acc, 8, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 18, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = 617  # coefficient 2, Q2.9
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_acc = _sub(r_acc, 8, r_d2, 8)  # exact subtract
    r_acc = _requant(r_acc, 8, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 18, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = 1243  # coefficient 1, Q2.9
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_acc = _sub(r_acc, 8, r_d2, 8)  # exact subtract
    r_acc = _requant(r_acc, 8, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = 757  # coefficient 0, Q2.9
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_acc = _sub(r_acc, 8, r_d2, 8)  # exact subtract
    r_acc = _requant(r_acc, 8, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_acc = _requant(r_acc, 8, 8, -65536, 65535, 'round_nearest', 'saturate')  # round/overflow into output Q8.8
    r_bound = -1536  # bound -6.0, Q8.8
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.8
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 1280  # bound 5.0, Q8.8
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 8, 8, -65536, 65535, 'round_nearest', 'saturate')  # round/overflow into output Q8.8
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 8, -65536, 65535, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 256
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.05859375), (1.0, 0.8671875), (-1.0, -0.22265625), (0.1234, 0.12890625), (-0.1234, -0.00390625), (3.99, 3.98046875), (-3.99, 0.00390625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56640625), (-2.7625594348335563, 0.03515625), (-5.508317712765663, 0.03125), (-5.801668373657651, 0.02734375), (3.75924287040327, 3.74609375), (4.95306692733266, 4.95703125), (1.2796293092061584, 1.16015625), (2.7539587318079803, 2.75390625), (0.523499897585074, 0.42578125), (5.220869085453218, 5.22265625), (3.790242649458385, 3.7734375), (-5.967137997958223, -0.015625), (4.288851319050831, 4.29296875), (-5.596973096334428, 0.0390625), (2.7558653571593297, 2.7578125), (-3.892132552769292, 0.01171875), (4.3581470681986385, 4.3671875), (0.4975346429891001, 0.40234375), (-2.4034573135513826, -0.01171875), (-0.9277533456280986, -0.22265625), (-5.660163946254444, 0.04296875), (-4.508600682005232, -0.04296875), (2.0474929763235643, 2.0078125), (1.766274138891001, 1.6953125), (-256.0, 0.0), (255.99609375, 255.99609375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
