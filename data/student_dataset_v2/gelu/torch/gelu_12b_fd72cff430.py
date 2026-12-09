"""GELU unit as a PyTorch function, generated from gelu_12b_fd72cff430.json.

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

SEG_START32 = [-512, -364, -243, -179, -126, -78, -33, 12, 56, 102, 153, 210, 288, 454, 576, 725]  # per-segment start, Q8.8
COEFF3 = [15, 51, 66, 62, 48, 28, 6, -18, -39, -56, -65, -63, -33, 0, 8, 0]  # coefficient 3 of each segment, Q2.9
COEFF2 = [-33, -5, 71, 122, 160, 187, 202, 205, 196, 174, 141, 96, 31, -27, -25, -3]  # coefficient 2 of each segment, Q2.9
COEFF1 = [-43, -66, -36, 12, 71, 136, 204, 274, 344, 411, 473, 527, 568, 568, 542, 518]  # coefficient 1 of each segment, Q2.9
COEFF0 = [-23, -56, -83, -87, -78, -59, -29, 12, 66, 134, 221, 334, 500, 873, 1137, 1447]  # coefficient 0 of each segment, Q2.9


def _unit(r_x):
    """Input codes (Q8.8) -> result codes (Q8.8)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 8, 8, -2048, 2047, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.8
    r_bound = -364  # bound -1.4230431026457595, Q8.8
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -243  # bound -0.9502372932402032, Q8.8
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -179  # bound -0.6984567620557656, Q8.8
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -126  # bound -0.4908013867908011, Q8.8
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -78  # bound -0.30391039168907946, Q8.8
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -33  # bound -0.1274303327942534, Q8.8
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = 12  # bound 0.04510769267204481, Q8.8
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = 56  # bound 0.21901537307791794, Q8.8
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 102  # bound 0.39998927181190763, Q8.8
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 153  # bound 0.596015156803623, Q8.8
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 210  # bound 0.8221147419307008, Q8.8
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 288  # bound 1.1241525695934684, Q8.8
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 454  # bound 1.7719334423946569, Q8.8
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 576  # bound 2.2490045424508596, Q8.8
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 725  # bound 2.8319794757656513, Q8.8
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START32, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 8, r_const, 8)  # exact subtract
    r_x = _requant(r_x, 8, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q2.9
    r_acc = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 17, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 17, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 17, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_acc = _requant(r_acc, 8, 8, -65536, 65535, 'round_nearest', 'saturate')  # round/overflow into output Q8.8
    r_bound = -512  # bound -2.0, Q8.8
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.8
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 1536  # bound 6.0, Q8.8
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


_SELFTEST = [(0.0, 0.00390625), (1.0, 0.84375), (-1.0, -0.15625), (0.1234, 0.06640625), (-0.1234, -0.0546875), (3.99, 3.9921875), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5625), (-2.7625594348335563, 0.0), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.76171875), (4.95306692733266, 4.95703125), (1.2796293092061584, 1.15234375), (2.7539587318079803, 2.74609375), (0.523499897585074, 0.3671875), (5.220869085453218, 5.2265625), (3.790242649458385, 3.79296875), (-5.967137997958223, 0.0), (4.288851319050831, 4.296875), (-5.596973096334428, 0.0), (2.7558653571593297, 2.75), (-3.892132552769292, 0.0), (4.3581470681986385, 4.36328125), (0.4975346429891001, 0.34375), (-2.4034573135513826, 0.0), (-0.9277533456280986, -0.16015625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0078125), (1.766274138891001, 1.69921875), (-256.0, 0.0), (255.99609375, 255.99609375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
