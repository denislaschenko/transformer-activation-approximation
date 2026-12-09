"""GELU unit as a PyTorch function, generated from gelu_20b_1022bd50ff.json.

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
    r_const = 16384  # constant 0.25, Q3.16
    r_x = r_x * r_const  # exact product
    r_x = _requant(r_x, 31, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q2.17
    r_const = -65536  # constant -1.0, Q3.16
    r_x = _add(r_x, 17, r_const, 16)  # exact add
    r_x = _requant(r_x, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_x2 = r_x << 1  # 2x, exact
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 33, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = -1746  # coefficient 5, Q3.16
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_acc = _sub(r_acc, 16, r_d2, 16)  # exact subtract
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 33, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = 2376  # coefficient 4, Q3.16
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_acc = _sub(r_acc, 16, r_d2, 16)  # exact subtract
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 33, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = -1315  # coefficient 3, Q3.16
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_acc = _sub(r_acc, 16, r_d2, 16)  # exact subtract
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 33, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = -1065  # coefficient 2, Q3.16
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_acc = _sub(r_acc, 16, r_d2, 16)  # exact subtract
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 33, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = 265636  # coefficient 1, Q3.16
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_acc = _sub(r_acc, 16, r_d2, 16)  # exact subtract
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 33, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = 259887  # coefficient 0, Q3.16
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_acc = _sub(r_acc, 16, r_d2, 16)  # exact subtract
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_acc = _requant(r_acc, 16, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into output Q8.15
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


_SELFTEST = [(0.0, -0.02099609375), (1.0, 0.85345458984375), (-1.0, -0.14654541015625), (0.1234, 0.066009521484375), (-0.1234, -0.057403564453125), (3.99, 4.00811767578125), (-3.99, 0.01812744140625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.533966064453125), (-2.7625594348335563, -0.0162353515625), (-5.508317712765663, -0.00836181640625), (-5.801668373657651, -0.0108642578125), (3.75924287040327, 3.777252197265625), (4.95306692733266, 4.954864501953125), (1.2796293092061584, 1.143646240234375), (2.7539587318079803, 2.7371826171875), (0.523499897585074, 0.394866943359375), (5.220869085453218, 5.217132568359375), (3.790242649458385, 3.80841064453125), (-5.967137997958223, -0.0111083984375), (4.288851319050831, 4.303985595703125), (-5.596973096334428, -0.009368896484375), (2.7558653571593297, 2.73919677734375), (-3.892132552769292, 0.01837158203125), (4.3581470681986385, 4.372222900390625), (0.4975346429891001, 0.37164306640625), (-2.4034573135513826, -0.04254150390625), (-0.9277533456280986, -0.147216796875), (-5.660163946254444, -0.00994873046875), (-4.508600682005232, 0.0113525390625), (2.0474929763235643, 1.973968505859375), (1.766274138891001, 1.66729736328125), (-256.0, 0.0), (255.99996948242188, 255.99996948242188)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
