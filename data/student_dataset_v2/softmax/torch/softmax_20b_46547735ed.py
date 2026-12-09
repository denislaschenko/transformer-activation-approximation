"""Softmax unit as a PyTorch function, generated from softmax_20b_46547735ed.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``softmax(x)``: (..., 128) -> (..., 128); the unit is built for rows of exactly 128. The logits
are rounded into the input register (Q6.25, truncate, saturate).
For a masked position pass -LOGIT_RANGE (not -inf / -1e9): it then comes out as exactly 0.
Run this file to self-test.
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


def _divide(a, b, exponent, lo, hi, rounding, overflow):
    """Correctly rounded a / b * 2**exponent on codes; a zero divisor saturates by the sign of a."""
    like = a if isinstance(a, torch.Tensor) else b
    a, b = torch.broadcast_tensors(_i(a, like), _i(b, like))
    num, den = (a << exponent, b) if exponent >= 0 else (a, b << -exponent)
    neg = den < 0
    num, den = torch.where(neg, -num, num), torch.where(neg, -den, den)
    zero = den == 0
    safe = torch.where(zero, torch.ones_like(den), den)
    q = torch.div(num, safe, rounding_mode="floor")
    r = num - q * safe
    if rounding == "truncate":
        rounded = q
    elif rounding == "round_nearest":
        rounded = q + (2 * r >= safe).to(I64)
    elif rounding == "round_half_even":
        rounded = q + (2 * r > safe).to(I64) + ((2 * r == safe) & ((q & 1) == 1)).to(I64)
    else:  # round_half_to_zero
        mag = num.abs()
        qa = torch.div(mag, safe, rounding_mode="floor")
        away = qa + (2 * (mag - qa * safe) > safe).to(I64)
        rounded = torch.where(num >= 0, away, -away)
    out = _overflow(rounded, lo, hi, overflow)
    sat = torch.where(a > 0, torch.full_like(a, hi), torch.where(a < 0, torch.full_like(a, lo), torch.zeros_like(a)))
    return torch.where(zero, sat, out)


def _leading_one(a, frac):
    """floor(log2(value)) of a positive code (frexp of an exact float64)."""
    return torch.frexp(_i(a).clamp(min=0).to(torch.float64))[1].to(I64) - 1 - frac


def _shift_pow2(a, k, base, sign, lo, hi, rounding, overflow):
    """a * 2**(sign*k) re-expressed with `base` extra fraction bits; per-element amount k."""
    a, k = torch.broadcast_tensors(_i(a), _i(k))
    e = sign * k + base
    left_amt = e.clamp(0, 62)
    fits = a.abs() < (torch.ones_like(a) << (62 - left_amt))
    if overflow != "saturate" and bool(((e >= 0) & ~fits).any()):
        raise ValueError("a left shift overflows int64 under wrap overflow")
    sat = torch.where(a > 0, torch.full_like(a, hi), torch.full_like(a, lo))
    left = torch.where(fits, a << left_amt, sat)
    right = _round_shift(a, (-e).clamp(1, 62), rounding)
    tiny = torch.where(a < 0, -torch.ones_like(a), torch.zeros_like(a)) if rounding == "truncate" else torch.zeros_like(a)
    out = torch.where(e >= 0, left, torch.where(-e > 62, tiny, right))
    return _overflow(out, lo, hi, overflow)

LENGTH = 128
LOGIT_RANGE = 32.0
S6_SEG_SCALE7 = [4128, 4128, 4128, 4128]  # per-segment scale, Q3.16
S6_SEG_OFFSET10 = [-69664, -200736, -331808, -462880]  # per-segment offset, Q3.16
S6_COEFF8 = [687, 0, 0, 0]  # coefficient 8 of each segment, Q3.16
S6_COEFF7 = [-1460, 0, 0, 0]  # coefficient 7 of each segment, Q3.16
S6_COEFF6 = [2418, 0, 0, 0]  # coefficient 6 of each segment, Q3.16
S6_COEFF5 = [-3680, 0, 0, 0]  # coefficient 5 of each segment, Q3.16
S6_COEFF4 = [5406, 2, 0, 0]  # coefficient 4 of each segment, Q3.16
S6_COEFF3 = [-7812, -13, -2, 0]  # coefficient 3 of each segment, Q3.16
S6_COEFF2 = [11203, 80, 17, 6]  # coefficient 2 of each segment, Q3.16
S6_COEFF1 = [-16006, -479, -166, -84]  # coefficient 1 of each segment, Q3.16
S6_COEFF0 = [11412, 1426, 832, 590]  # coefficient 0 of each segment, Q3.16


def _stage3_exp(r_x):
    """Input codes (Q3.16) -> result codes (Q0.19)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_const = 87381  # constant 0.3333333333333333, Q1.18
    r_x = r_x * r_const  # exact product
    r_x = _requant(r_x, 34, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into mapped_input Q1.18
    r_const = 262144  # constant 1.0, Q1.18
    r_x = _add(r_x, 18, r_const, 18)  # exact add
    r_x = _requant(r_x, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into mapped_input Q1.18
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_x2 = r_x << 1  # 2x, exact
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 36, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = 21  # coefficient 8, Q1.18
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_acc = _sub(r_acc, 18, r_d2, 18)  # exact subtract
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 36, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = 117  # coefficient 7, Q1.18
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_acc = _sub(r_acc, 18, r_d2, 18)  # exact subtract
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 36, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = 566  # coefficient 6, Q1.18
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_acc = _sub(r_acc, 18, r_d2, 18)  # exact subtract
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 36, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = 2381  # coefficient 5, Q1.18
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_acc = _sub(r_acc, 18, r_d2, 18)  # exact subtract
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 36, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = 8502  # coefficient 4, Q1.18
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_acc = _sub(r_acc, 18, r_d2, 18)  # exact subtract
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 36, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = 25052  # coefficient 3, Q1.18
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_acc = _sub(r_acc, 18, r_d2, 18)  # exact subtract
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 36, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = 58606  # coefficient 2, Q1.18
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_acc = _sub(r_acc, 18, r_d2, 18)  # exact subtract
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 36, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = 103194  # coefficient 1, Q1.18
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_acc = _sub(r_acc, 18, r_d2, 18)  # exact subtract
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 36, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = 63701  # coefficient 0, Q1.18
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_acc = _sub(r_acc, 18, r_d2, 18)  # exact subtract
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q1.18
    r_acc = _requant(r_acc, 18, 19, -524288, 524287, 'truncate', 'saturate')  # round/overflow into output Q0.19
    r_bound = -393216  # bound -6.0, Q3.16
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q0.19
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def _stage6_recip(r_x):
    """Input codes (Q7.12) -> result codes (Q0.19)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_bound = 134141  # bound 32.7495002746582, Q7.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = 264187  # bound 64.49901580810547, Q7.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = 394233  # bound 96.24853134155273, Q7.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(S6_SEG_SCALE7, dev)[seg]  # load per-segment scale
    r_x = r_x * r_const  # exact product
    r_x = _requant(r_x, 28, 15, -524288, 524287, 'truncate', 'saturate')  # round/overflow into mapped_input Q4.15
    r_const = _tab(S6_SEG_OFFSET10, dev)[seg]  # load per-segment offset
    r_x = _add(r_x, 15, r_const, 16)  # exact add
    r_x = _requant(r_x, 16, 15, -524288, 524287, 'truncate', 'saturate')  # round/overflow into mapped_input Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_x2 = r_x << 1  # 2x, exact
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(S6_COEFF8, dev)[seg]  # load coefficient 8 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _sub(r_acc, 17, r_d2, 17)  # exact subtract
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(S6_COEFF7, dev)[seg]  # load coefficient 7 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _sub(r_acc, 17, r_d2, 17)  # exact subtract
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(S6_COEFF6, dev)[seg]  # load coefficient 6 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _sub(r_acc, 17, r_d2, 17)  # exact subtract
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(S6_COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _sub(r_acc, 17, r_d2, 17)  # exact subtract
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(S6_COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _sub(r_acc, 17, r_d2, 17)  # exact subtract
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(S6_COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _sub(r_acc, 17, r_d2, 17)  # exact subtract
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(S6_COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _sub(r_acc, 17, r_d2, 17)  # exact subtract
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x2  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(S6_COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _sub(r_acc, 17, r_d2, 17)  # exact subtract
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(S6_COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _sub(r_acc, 17, r_d2, 17)  # exact subtract
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'truncate', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _requant(r_acc, 17, 19, -524288, 524287, 'truncate', 'saturate')  # round/overflow into output Q0.19
    return _like(r_acc, r_x)


def softmax(x):
    x = torch.as_tensor(x)
    if x.shape[-1] != LENGTH:
        raise ValueError(f"this unit is built for rows of {LENGTH}, got {x.shape[-1]}")
    r_xv = _encode(x, 25, -2147483648, 2147483647, 'truncate', 'saturate')
    r_m = r_xv.amax(dim=-1, keepdim=True)  # row max
    r_d = _sub(r_xv, 25, r_m, 25)  # exact subtract
    r_d = _requant(r_d, 25, 16, -524288, 524287, 'truncate', 'saturate')  # round/overflow into Q3.16
    r_e = _stage3_exp(r_d)  # stage 'exp'
    r_s = r_e.sum(dim=-1, keepdim=True, dtype=I64)  # row sum, exact
    r_s = _requant(r_s, 19, 12, -524288, 524287, 'truncate', 'saturate')  # round/overflow into Q7.12
    r_r = _stage6_recip(r_s)  # stage 'recip'
    r_p = r_e * r_r  # exact product
    r_p = _requant(r_p, 38, 19, -524288, 524287, 'truncate', 'saturate')  # round/overflow into Q0.19
    p = r_p.to(torch.float64) / 524288
    return p.to(x.dtype) if x.is_floating_point() else p


class Softmax(torch.nn.Module):
    """Drop-in for torch.nn.Softmax(dim=-1) on rows of LENGTH (inference only)."""

    def forward(self, x):
        return softmax(x)


def _selftest_row():
    return torch.tensor([((i * 37) % 17 - 8) * 0.5 for i in range(128)], dtype=torch.float64)


_SELFTEST_OUT = [0.0, 0.0, 0.0003871917724609375, 0.0017375946044921875, 0.0077877044677734375, 0.034908294677734375, 0.0, 0.0001430511474609375, 0.000637054443359375, 0.002864837646484375, 0.012842178344726562, 0.05755424499511719, 0.0, 0.0002346038818359375, 0.0010528564453125, 0.00472259521484375, 0.02117156982421875, 0.0, 0.0, 0.0003871917724609375, 0.0017375946044921875, 0.0077877044677734375, 0.034908294677734375, 0.0, 0.0001430511474609375, 0.000637054443359375, 0.002864837646484375, 0.012842178344726562, 0.05755424499511719, 0.0, 0.0002346038818359375, 0.0010528564453125, 0.00472259521484375, 0.02117156982421875, 0.0, 0.0, 0.0003871917724609375, 0.0017375946044921875, 0.0077877044677734375, 0.034908294677734375, 0.0, 0.0001430511474609375, 0.000637054443359375, 0.002864837646484375, 0.012842178344726562, 0.05755424499511719, 0.0, 0.0002346038818359375, 0.0010528564453125, 0.00472259521484375, 0.02117156982421875, 0.0, 0.0, 0.0003871917724609375, 0.0017375946044921875, 0.0077877044677734375, 0.034908294677734375, 0.0, 0.0001430511474609375, 0.000637054443359375, 0.002864837646484375, 0.012842178344726562, 0.05755424499511719, 0.0, 0.0002346038818359375, 0.0010528564453125, 0.00472259521484375, 0.02117156982421875, 0.0, 0.0, 0.0003871917724609375, 0.0017375946044921875, 0.0077877044677734375, 0.034908294677734375, 0.0, 0.0001430511474609375, 0.000637054443359375, 0.002864837646484375, 0.012842178344726562, 0.05755424499511719, 0.0, 0.0002346038818359375, 0.0010528564453125, 0.00472259521484375, 0.02117156982421875, 0.0, 0.0, 0.0003871917724609375, 0.0017375946044921875, 0.0077877044677734375, 0.034908294677734375, 0.0, 0.0001430511474609375, 0.000637054443359375, 0.002864837646484375, 0.012842178344726562, 0.05755424499511719, 0.0, 0.0002346038818359375, 0.0010528564453125, 0.00472259521484375, 0.02117156982421875, 0.0, 0.0, 0.0003871917724609375, 0.0017375946044921875, 0.0077877044677734375, 0.034908294677734375, 0.0, 0.0001430511474609375, 0.000637054443359375, 0.002864837646484375, 0.012842178344726562, 0.05755424499511719, 0.0, 0.0002346038818359375, 0.0010528564453125, 0.00472259521484375, 0.02117156982421875, 0.0, 0.0, 0.0003871917724609375, 0.0017375946044921875, 0.0077877044677734375, 0.034908294677734375, 0.0, 0.0001430511474609375, 0.000637054443359375]  # probabilities for _selftest_row()


if __name__ == "__main__":
    bad = int((softmax(_selftest_row()) != torch.tensor(_SELFTEST_OUT, dtype=torch.float64)).sum())
    print(f"{LENGTH} reference outputs, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
