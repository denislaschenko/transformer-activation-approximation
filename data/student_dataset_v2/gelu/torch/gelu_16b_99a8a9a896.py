"""GELU unit as a PyTorch function, generated from gelu_16b_99a8a9a896.json.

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

SEG_START128 = [-4096, -3776, -3456, -3136, -2816, -2496, -2176, -1856, -1536, -1216, -896, -576, -256, 64, 384, 704, 1024, 1344, 1664, 1984, 2304, 2624, 2944, 3264, 3584, 3904, 4224, 4544, 4864, 5184, 5504, 5824, 6144, 6464, 6784, 7104, 7424, 7744, 8064, 8384, 8704, 9024, 9344, 9664, 9984, 10304, 10624, 10944, 11264, 11584, 11904, 12224, 12544, 12864, 13184, 13504, 13824, 14144, 14464, 14784, 15104, 15424, 15744, 16064]  # per-segment start, Q8.11
COEFF2 = [-218, -192, -131, -31, 113, 299, 519, 762, 1009, 1240, 1432, 1567, 1629, 1613, 1521, 1361, 1151, 911, 663, 427, 220, 50, -76, -160, -206, -221, -213, -191, -162, -131, -101, -75, -54, -37, -25, -16, -10, -6, -4, -2, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # coefficient 2 of each segment, Q3.12
COEFF1 = [-349, -418, -479, -521, -531, -497, -404, -242, -4, 312, 701, 1149, 1641, 2151, 2657, 3134, 3560, 3920, 4205, 4412, 4544, 4612, 4627, 4602, 4551, 4486, 4417, 4350, 4290, 4240, 4199, 4168, 4144, 4128, 4116, 4109, 4104, 4100, 4099, 4097, 4097, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096]  # coefficient 1 of each segment, Q3.12
COEFF0 = [-186, -246, -316, -394, -476, -556, -627, -677, -696, -672, -593, -448, -231, 66, 441, 893, 1416, 2000, 2635, 3308, 4008, 4723, 5445, 6166, 6881, 7587, 8283, 8968, 9643, 10309, 10968, 11622, 12271, 12918, 13562, 14204, 14846, 15487, 16127, 16768, 17408, 18048, 18688, 19328, 19968, 20608, 21248, 21888, 22528, 23168, 23808, 24448, 25088, 25728, 26368, 27008, 27648, 28288, 28928, 29568, 30208, 30848, 31488, 32128]  # coefficient 0 of each segment, Q3.12


def _unit(r_x):
    """Input codes (Q8.11) -> result codes (Q8.11)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 11, 11, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.11
    r_bound = -3776  # bound -1.84375, Q8.11
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -3456  # bound -1.6875, Q8.11
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -3136  # bound -1.53125, Q8.11
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -2816  # bound -1.375, Q8.11
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -2496  # bound -1.21875, Q8.11
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -2176  # bound -1.0625, Q8.11
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -1856  # bound -0.90625, Q8.11
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -1536  # bound -0.75, Q8.11
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -1216  # bound -0.59375, Q8.11
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -896  # bound -0.4375, Q8.11
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -576  # bound -0.28125, Q8.11
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -256  # bound -0.125, Q8.11
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 64  # bound 0.03125, Q8.11
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 384  # bound 0.1875, Q8.11
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 704  # bound 0.34375, Q8.11
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 1024  # bound 0.5, Q8.11
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 1344  # bound 0.65625, Q8.11
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 1664  # bound 0.8125, Q8.11
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 1984  # bound 0.96875, Q8.11
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 2304  # bound 1.125, Q8.11
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 2624  # bound 1.28125, Q8.11
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 2944  # bound 1.4375, Q8.11
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 3264  # bound 1.59375, Q8.11
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 3584  # bound 1.75, Q8.11
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 3904  # bound 1.90625, Q8.11
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 4224  # bound 2.0625, Q8.11
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 4544  # bound 2.21875, Q8.11
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 4864  # bound 2.375, Q8.11
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 5184  # bound 2.53125, Q8.11
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 5504  # bound 2.6875, Q8.11
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 5824  # bound 2.84375, Q8.11
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 6144  # bound 3.0, Q8.11
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 6464  # bound 3.15625, Q8.11
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 6784  # bound 3.3125, Q8.11
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 7104  # bound 3.46875, Q8.11
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 7424  # bound 3.625, Q8.11
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 7744  # bound 3.78125, Q8.11
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 8064  # bound 3.9375, Q8.11
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 8384  # bound 4.09375, Q8.11
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 8704  # bound 4.25, Q8.11
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 9024  # bound 4.40625, Q8.11
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 9344  # bound 4.5625, Q8.11
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 9664  # bound 4.71875, Q8.11
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 9984  # bound 4.875, Q8.11
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 10304  # bound 5.03125, Q8.11
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 10624  # bound 5.1875, Q8.11
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 10944  # bound 5.34375, Q8.11
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 11264  # bound 5.5, Q8.11
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 11584  # bound 5.65625, Q8.11
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 11904  # bound 5.8125, Q8.11
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 12224  # bound 5.96875, Q8.11
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 12544  # bound 6.125, Q8.11
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 12864  # bound 6.28125, Q8.11
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 13184  # bound 6.4375, Q8.11
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 13504  # bound 6.59375, Q8.11
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 13824  # bound 6.75, Q8.11
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 14144  # bound 6.90625, Q8.11
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 14464  # bound 7.0625, Q8.11
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 14784  # bound 7.21875, Q8.11
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 15104  # bound 7.375, Q8.11
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 15424  # bound 7.53125, Q8.11
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 15744  # bound 7.6875, Q8.11
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 16064  # bound 7.84375, Q8.11
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 11, r_const, 11)  # exact subtract
    r_x = _requant(r_x, 11, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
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
    r_bound = -4096  # bound -2.0, Q8.11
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.84130859375), (-1.0, -0.15869140625), (0.1234, 0.06787109375), (-0.1234, -0.0556640625), (3.99, 3.990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, 0.0), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7587890625), (4.95306692733266, 4.953125), (1.2796293092061584, 1.1513671875), (2.7539587318079803, 2.74560546875), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.220703125), (3.790242649458385, 3.7900390625), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.74755859375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.35791015625), (0.4975346429891001, 0.34375), (-2.4034573135513826, 0.0), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005859375), (1.766274138891001, 1.6982421875), (-256.0, 0.0), (255.99951171875, 255.99951171875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
