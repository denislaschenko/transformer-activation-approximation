"""GELU unit as a PyTorch function, generated from gelu_20b_5fd99af8bf.json.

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

SEG_START64 = [-327680, -313344, -299008, -284672, -270336, -256000, -241664, -227328, -212992, -198656, -184320, -169984, -155648, -141312, -126976, -112640, -98304, -83968, -69632, -55296, -40960, -26624, -12288, 2048, 16384, 30720, 45056, 59392, 73728, 88064, 102400, 116736]  # per-segment start, Q8.16
COEFF1 = [-3, -9, -23, -55, -128, -281, -586, -1161, -2176, -3861, -6470, -10219, -15161, -21028, -27055, -31873, -33533, -29734, -18267, 2405, 32584, 70997, 114829, 160177, 202824, 239110, 266630, 284578, 293656, 295656, 292868, 287528]  # coefficient 1 of each segment, Q1.18
COEFF0 = [0, -1, -3, -8, -20, -48, -109, -238, -492, -968, -1812, -3228, -5463, -8779, -13379, -19297, -26270, -33605, -40109, -44105, -43579, -36451, -20921, 4198, 39237, 83605, 135910, 194235, 256487, 320724, 385399, 449464]  # coefficient 0 of each segment, Q1.18


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -313344  # bound -4.78125, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -299008  # bound -4.5625, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -284672  # bound -4.34375, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -270336  # bound -4.125, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -256000  # bound -3.90625, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -241664  # bound -3.6875, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -227328  # bound -3.46875, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -212992  # bound -3.25, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -198656  # bound -3.03125, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -184320  # bound -2.8125, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -169984  # bound -2.59375, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -155648  # bound -2.375, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -141312  # bound -2.15625, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -126976  # bound -1.9375, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -112640  # bound -1.71875, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -98304  # bound -1.5, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -83968  # bound -1.28125, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -69632  # bound -1.0625, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -55296  # bound -0.84375, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -40960  # bound -0.625, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -26624  # bound -0.40625, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -12288  # bound -0.1875, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 2048  # bound 0.03125, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 16384  # bound 0.25, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 30720  # bound 0.46875, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 45056  # bound 0.6875, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 59392  # bound 0.90625, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 73728  # bound 1.125, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 88064  # bound 1.34375, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 102400  # bound 1.5625, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 116736  # bound 1.78125, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 34, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_acc = _requant(r_acc, 18, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -327680  # bound -5.0, Q8.16
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 131072  # bound 2.0, Q8.16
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


_SELFTEST = [(0.0, 0.0023193359375), (1.0, 0.8427276611328125), (-1.0, -0.1573638916015625), (0.1234, 0.07232666015625), (-0.1234, -0.051727294921875), (3.99, 3.9900054931640625), (-3.99, -0.0001373291015625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5607147216796875), (-2.7625594348335563, -0.008148193359375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759246826171875), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.151641845703125), (2.7539587318079803, 2.7539520263671875), (0.523499897585074, 0.368865966796875), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7902374267578125), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.755859375), (-3.892132552769292, -0.0001983642578125), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.345184326171875), (-2.4034573135513826, -0.0197296142578125), (-0.9277533456280986, -0.162384033203125), (-5.660163946254444, 0.0), (-4.508600682005232, -1.52587890625e-05), (2.0474929763235643, 2.0474853515625), (1.766274138891001, 1.697845458984375), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
