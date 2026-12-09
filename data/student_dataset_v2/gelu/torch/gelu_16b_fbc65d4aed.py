"""GELU unit as a PyTorch function, generated from gelu_16b_fbc65d4aed.json.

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

SEG_START64 = [-12288, -11392, -10496, -9600, -8704, -7808, -6912, -6016, -5120, -4224, -3328, -2432, -1536, -640, 256, 1152, 2048, 2944, 3840, 4736, 5632, 6528, 7424, 8320, 9216, 10112, 11008, 11904, 12800, 13696, 14592, 15488]  # per-segment start, Q8.11
COEFF3 = [0, 0, 0, -1, -4, -14, -35, -62, -54, 57, 288, 502, 463, 100, -339, -527, -396, -145, 23, 67, 47, 21, 7, 2, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 3 of each segment, Q3.12
COEFF2 = [0, 0, 0, 0, -1, -5, -22, -69, -157, -241, -175, 217, 909, 1541, 1662, 1182, 466, -53, -230, -190, -100, -38, -11, -3, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 2 of each segment, Q3.12
COEFF1 = [0, 0, 0, 0, -1, -4, -17, -58, -154, -320, -493, -476, 1, 1054, 2450, 3705, 4440, 4626, 4501, 4314, 4186, 4125, 4104, 4098, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096]  # coefficient 1 of each segment, Q3.12
COEFF0 = [0, 0, 0, 0, 0, -1, -5, -20, -64, -165, -347, -572, -696, -483, 282, 1643, 3446, 5445, 7447, 9374, 11230, 13047, 14846, 16640, 18432, 20224, 22016, 23808, 25600, 27392, 29184, 30976]  # coefficient 0 of each segment, Q3.12


def _unit(r_x):
    """Input codes (Q8.11) -> result codes (Q8.11)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 11, 11, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.11
    r_bound = -11392  # bound -5.5625, Q8.11
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -10496  # bound -5.125, Q8.11
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -9600  # bound -4.6875, Q8.11
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -8704  # bound -4.25, Q8.11
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -7808  # bound -3.8125, Q8.11
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -6912  # bound -3.375, Q8.11
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -6016  # bound -2.9375, Q8.11
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -5120  # bound -2.5, Q8.11
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -4224  # bound -2.0625, Q8.11
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -3328  # bound -1.625, Q8.11
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -2432  # bound -1.1875, Q8.11
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -1536  # bound -0.75, Q8.11
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -640  # bound -0.3125, Q8.11
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 256  # bound 0.125, Q8.11
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 1152  # bound 0.5625, Q8.11
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 2048  # bound 1.0, Q8.11
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 2944  # bound 1.4375, Q8.11
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 3840  # bound 1.875, Q8.11
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 4736  # bound 2.3125, Q8.11
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 5632  # bound 2.75, Q8.11
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 6528  # bound 3.1875, Q8.11
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 7424  # bound 3.625, Q8.11
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 8320  # bound 4.0625, Q8.11
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 9216  # bound 4.5, Q8.11
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 10112  # bound 4.9375, Q8.11
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 11008  # bound 5.375, Q8.11
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 11904  # bound 5.8125, Q8.11
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 12800  # bound 6.25, Q8.11
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 13696  # bound 6.6875, Q8.11
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 14592  # bound 7.125, Q8.11
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 15488  # bound 7.5625, Q8.11
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 11, r_const, 11)  # exact subtract
    r_x = _requant(r_x, 11, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _requant(r_acc, 12, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 12)  # exact add
    r_acc = _requant(r_acc, 12, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 12)  # exact add
    r_acc = _requant(r_acc, 12, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 12)  # exact add
    r_acc = _requant(r_acc, 12, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_acc = _requant(r_acc, 11, 11, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into output Q8.11
    r_bound = -12288  # bound -6.0, Q8.11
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


_SELFTEST = [(0.0, 0.00048828125), (1.0, 0.84130859375), (-1.0, -0.15869140625), (0.1234, 0.068359375), (-0.1234, -0.0556640625), (3.99, 3.990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5615234375), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7587890625), (4.95306692733266, 4.953125), (1.2796293092061584, 1.1513671875), (2.7539587318079803, 2.74560546875), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.220703125), (3.790242649458385, 3.78955078125), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.74755859375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.35791015625), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00634765625), (1.766274138891001, 1.6982421875), (-256.0, 0.0), (255.99951171875, 255.99951171875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
