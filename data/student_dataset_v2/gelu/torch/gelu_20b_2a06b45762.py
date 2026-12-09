"""GELU unit as a PyTorch function, generated from gelu_20b_2a06b45762.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.17, round_nearest, saturate); the output is a multiple of
2**-17. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START128 = [-524288, -509952, -495616, -481280, -466944, -452608, -438272, -423936, -409600, -395264, -380928, -366592, -352256, -337920, -323584, -309248, -294912, -280576, -266240, -251904, -237568, -223232, -208896, -194560, -180224, -165888, -151552, -137216, -122880, -108544, -94208, -79872, -65536, -51200, -36864, -22528, -8192, 6144, 20480, 34816, 49152, 63488, 77824, 92160, 106496, 120832, 135168, 149504, 163840, 178176, 192512, 206848, 221184, 235520, 249856, 264192, 278528, 292864, 307200, 321536, 335872, 350208, 364544, 378880]  # per-segment start, Q8.17
COEFF4 = [-125, -163, -210, -263, -321, -383, -442, -492, -525, -530, -493, -400, -239, 3, 336, 761, 1275, 1862, 2498, 3144, 3755, 4275, 4644, 4803, 4702, 4302, 3585, 2556, 1249, -277, -1936, -3625, -5229, -6633, -7732, -8442, -8708, -8508, -7859, -6810, -5444, -3862, -2178, -508, 1042, 2385, 3457, 4219, 4664, 4806, 4680, 4338, 3836, 3235, 2590, 1951, 1355, 830, 391, 45, -210, -382, -483, -527]  # coefficient 4 of each segment, Q2.17
COEFF3 = [-139, -193, -264, -356, -471, -611, -779, -972, -1188, -1419, -1653, -1870, -2048, -2155, -2157, -2013, -1683, -1127, -313, 780, 2157, 3804, 5681, 7720, 9831, 11899, 13792, 15370, 16497, 17050, 16931, 16083, 14493, 12196, 9283, 5886, 2177, -1648, -5385, -8836, -11825, -14212, -15903, -16853, -17070, -16606, -15552, -14029, -12173, -10122, -8012, -5957, -4055, -2375, -959, 174, 1025, 1615, 1975, 2143, 2160, 2066, 1897, 1684]  # coefficient 3 of each segment, Q2.17
COEFF2 = [-123, -177, -253, -355, -490, -668, -896, -1184, -1538, -1966, -2469, -3047, -3689, -4377, -5083, -5765, -6369, -6828, -7062, -6984, -6500, -5521, -3965, -1767, 1111, 4673, 8884, 13663, 18885, 24383, 29952, 35363, 40375, 44751, 48273, 50762, 52086, 52176, 51027, 48699, 45315, 41050, 36115, 30746, 25185, 19663, 14389, 9536, 5237, 1579, -1398, -3692, -5337, -6395, -6944, -7074, -6879, -6447, -5859, -5184, -4478, -3785, -3135, -2548]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-66, -99, -145, -211, -303, -429, -599, -825, -1121, -1503, -1987, -2589, -3325, -4206, -5241, -6429, -7758, -9205, -10730, -12273, -13756, -15081, -16129, -16768, -16853, -16232, -14761, -12304, -8750, -4020, 1924, 9074, 17368, 26693, 36885, 47737, 59008, 70435, 81744, 92672, 102972, 112432, 120881, 128199, 134318, 139220, 142937, 145545, 147149, 147883, 147890, 147321, 146322, 145029, 143562, 142022, 140491, 139030, 137682, 136474, 135417, 134514, 133758, 133137]  # coefficient 1 of each segment, Q2.17
COEFF0 = [-17, -25, -39, -58, -86, -125, -181, -258, -364, -507, -697, -946, -1268, -1678, -2194, -2831, -3605, -4532, -5622, -6880, -8304, -9883, -11593, -13396, -15241, -17057, -18761, -20250, -21412, -22121, -22247, -21656, -20220, -17820, -14350, -9727, -3892, 3187, 11511, 21054, 31761, 43549, 56318, 69950, 84318, 99288, 114729, 130515, 146530, 162672, 178853, 195002, 211064, 226999, 242783, 258401, 273851, 289136, 304268, 319259, 334127, 348887, 363557, 378152]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.17) -> result codes (Q8.17)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 17, 17, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q2.17
    r_bound = -509952  # bound -3.890625, Q8.17
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -495616  # bound -3.78125, Q8.17
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -481280  # bound -3.671875, Q8.17
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -466944  # bound -3.5625, Q8.17
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -452608  # bound -3.453125, Q8.17
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -438272  # bound -3.34375, Q8.17
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -423936  # bound -3.234375, Q8.17
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -409600  # bound -3.125, Q8.17
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -395264  # bound -3.015625, Q8.17
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -380928  # bound -2.90625, Q8.17
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -366592  # bound -2.796875, Q8.17
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -352256  # bound -2.6875, Q8.17
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -337920  # bound -2.578125, Q8.17
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -323584  # bound -2.46875, Q8.17
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -309248  # bound -2.359375, Q8.17
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -294912  # bound -2.25, Q8.17
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -280576  # bound -2.140625, Q8.17
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -266240  # bound -2.03125, Q8.17
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -251904  # bound -1.921875, Q8.17
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -237568  # bound -1.8125, Q8.17
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -223232  # bound -1.703125, Q8.17
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -208896  # bound -1.59375, Q8.17
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -194560  # bound -1.484375, Q8.17
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -180224  # bound -1.375, Q8.17
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -165888  # bound -1.265625, Q8.17
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -151552  # bound -1.15625, Q8.17
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -137216  # bound -1.046875, Q8.17
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -122880  # bound -0.9375, Q8.17
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -108544  # bound -0.828125, Q8.17
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -94208  # bound -0.71875, Q8.17
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -79872  # bound -0.609375, Q8.17
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = -65536  # bound -0.5, Q8.17
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = -51200  # bound -0.390625, Q8.17
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = -36864  # bound -0.28125, Q8.17
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = -22528  # bound -0.171875, Q8.17
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = -8192  # bound -0.0625, Q8.17
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 6144  # bound 0.046875, Q8.17
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 20480  # bound 0.15625, Q8.17
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 34816  # bound 0.265625, Q8.17
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 49152  # bound 0.375, Q8.17
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 63488  # bound 0.484375, Q8.17
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 77824  # bound 0.59375, Q8.17
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 92160  # bound 0.703125, Q8.17
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 106496  # bound 0.8125, Q8.17
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 120832  # bound 0.921875, Q8.17
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 135168  # bound 1.03125, Q8.17
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 149504  # bound 1.140625, Q8.17
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 163840  # bound 1.25, Q8.17
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 178176  # bound 1.359375, Q8.17
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 192512  # bound 1.46875, Q8.17
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 206848  # bound 1.578125, Q8.17
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 221184  # bound 1.6875, Q8.17
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 235520  # bound 1.796875, Q8.17
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 249856  # bound 1.90625, Q8.17
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 264192  # bound 2.015625, Q8.17
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 278528  # bound 2.125, Q8.17
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 292864  # bound 2.234375, Q8.17
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 307200  # bound 2.34375, Q8.17
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 321536  # bound 2.453125, Q8.17
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 335872  # bound 2.5625, Q8.17
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 350208  # bound 2.671875, Q8.17
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 364544  # bound 2.78125, Q8.17
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 378880  # bound 2.890625, Q8.17
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 17, r_const, 17)  # exact subtract
    r_x = _requant(r_x, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 33, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 33, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 33, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 33, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _requant(r_acc, 17, 17, -33554432, 33554431, 'round_nearest', 'saturate')  # round/overflow into output Q8.17
    r_bound = -524288  # bound -4.0, Q8.17
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.17
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 393216  # bound 3.0, Q8.17
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 17, 17, -33554432, 33554431, 'round_nearest', 'saturate')  # round/overflow into output Q8.17
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 17, -33554432, 33554431, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 131072
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.8413467407226562), (-1.0, -0.15865325927734375), (0.1234, 0.06775665283203125), (-0.1234, -0.05564117431640625), (3.99, 3.9899978637695312), (-3.99, -0.0001373291015625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, -0.00792694091796875), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7592391967773438), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512374877929688), (2.7539587318079803, 2.7458572387695312), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7902450561523438), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7478103637695312), (-3.892132552769292, -0.0001983642578125), (4.3581470681986385, 4.358146667480469), (0.4975346429891001, 0.34360504150390625), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0059280395507812), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99999237060547, 255.99999237060547)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
