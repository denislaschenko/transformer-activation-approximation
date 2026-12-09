"""GELU unit as a PyTorch function, generated from gelu_20b_9a3aa9c3c3.json.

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

SEG_START64 = [-524288, -499712, -475136, -450560, -425984, -401408, -376832, -352256, -327680, -303104, -278528, -253952, -229376, -204800, -180224, -155648, -131072, -106496, -81920, -57344, -32768, -8192, 16384, 40960, 65536, 90112, 114688, 139264, 163840, 188416, 212992, 237568]  # per-segment start, Q8.16
COEFF1 = [0, 0, 0, 0, 0, 0, 0, 0, -3, -13, -56, -212, -686, -1893, -4420, -8620, -13678, -16578, -12190, 4428, 34249, 71988, 108032, 133723, 145884, 147211, 143102, 138119, 134468, 132447, 131544, 131211]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -6, -27, -107, -364, -1074, -2731, -5964, -11093, -17310, -21881, -20220, -7377, 19618, 60130, 110277, 164983, 220187, 273851, 325645, 376071, 425738, 475067]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -499712  # bound -7.625, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -475136  # bound -7.25, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -450560  # bound -6.875, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -425984  # bound -6.5, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -401408  # bound -6.125, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -376832  # bound -5.75, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -352256  # bound -5.375, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -327680  # bound -5.0, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -303104  # bound -4.625, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -278528  # bound -4.25, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -253952  # bound -3.875, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -229376  # bound -3.5, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -204800  # bound -3.125, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -180224  # bound -2.75, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -155648  # bound -2.375, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -131072  # bound -2.0, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -106496  # bound -1.625, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -81920  # bound -1.25, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -57344  # bound -0.875, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -32768  # bound -0.5, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -8192  # bound -0.125, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 16384  # bound 0.25, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 40960  # bound 0.625, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 65536  # bound 1.0, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 90112  # bound 1.375, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 114688  # bound 1.75, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 139264  # bound 2.125, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 163840  # bound 2.5, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 188416  # bound 2.875, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 212992  # bound 3.25, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 237568  # bound 3.625, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q4.15
    r_acc = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _requant(r_acc, 17, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -524288  # bound -8.0, Q8.16
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 262144  # bound 4.0, Q8.16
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


_SELFTEST = [(0.0, 0.0123748779296875), (1.0, 0.8413543701171875), (-1.0, -0.155303955078125), (0.1234, 0.0801544189453125), (-0.1234, -0.055389404296875), (3.99, 3.9898834228515625), (-3.99, -0.000152587890625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5603485107421875), (-2.7625594348335563, -0.0080108642578125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7588653564453125), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.152587890625), (2.7539587318079803, 2.745025634765625), (0.523499897585074, 0.3751068115234375), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7899017333984375), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7469635009765625), (-3.892132552769292, -0.0001983642578125), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.35369873046875), (-2.4034573135513826, -0.0198822021484375), (-0.9277533456280986, -0.1620330810546875), (-5.660163946254444, 0.0), (-4.508600682005232, -1.52587890625e-05), (2.0474929763235643, 2.0046844482421875), (1.766274138891001, 1.69769287109375), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
