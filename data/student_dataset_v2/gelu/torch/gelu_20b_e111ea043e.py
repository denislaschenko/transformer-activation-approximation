"""GELU unit as a PyTorch function, generated from gelu_20b_e111ea043e.json.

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

SEG_START128 = [-524288, -509952, -495616, -481280, -466944, -452608, -438272, -423936, -409600, -395264, -380928, -366592, -352256, -337920, -323584, -309248, -294912, -280576, -266240, -251904, -237568, -223232, -208896, -194560, -180224, -165888, -151552, -137216, -122880, -108544, -94208, -79872, -65536, -51200, -36864, -22528, -8192, 6144, 20480, 34816, 49152, 63488, 77824, 92160, 106496, 120832, 135168, 149504, 163840, 178176, 192512, 206848, 221184, 235520, 249856, 264192, 278528, 292864, 307200, 321536, 335872, 350208, 364544, 378880]  # per-segment start, Q8.16
COEFF4 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -2, -4, -8, -17, -34, -61, -103, -159, -219, -261, -248, -125, 156, 619, 1226, 1856, 2309, 2355, 1819, 672, -908, -2557, -3827, -4345, -3954, -2772, -1150, 466, 1690, 2317, 2345, 1937, 1318, 699, 211, -96, -238, -264, -227, -167, -110, -66, -37, -19, -9, -4, -2, -1, 0, 0, 0]  # coefficient 4 of each segment, Q3.16
COEFF3 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -2, -5, -12, -26, -55, -107, -197, -336, -529, -764, -990, -1111, -987, -452, 625, 2269, 4324, 6428, 8057, 8664, 7859, 5581, 2172, -1691, -5195, -7635, -8626, -8182, -6659, -4595, -2521, -820, 328, 928, 1100, 1006, 792, 558, 360, 214, 118, 61, 30, 14, 6, 2, 1, 0, 0, 0]  # coefficient 3 of each segment, Q3.16
COEFF2 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -2, -4, -10, -22, -50, -104, -205, -380, -664, -1086, -1656, -2337, -3015, -3476, -3412, -2462, -310, 3195, 7919, 13376, 18777, 23181, 25738, 25922, 23694, 19513, 14196, 8687, 3812, 108, -2240, -3348, -3516, -3108, -2443, -1751, -1159, -714, -412, -223, -114, -55, -25, -11, -4, -2, -1, 0, 0, 0]  # coefficient 2 of each segment, Q3.16
COEFF1 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -2, -4, -11, -26, -58, -123, -248, -471, -849, -1444, -2316, -3491, -4926, -6461, -7786, -8441, -7857, -5460, -811, 6247, 15483, 26266, 37656, 48588, 58092, 65485, 70477, 73174, 73983, 73469, 72208, 70681, 69219, 68001, 67086, 66455, 66050, 65808, 65673, 65601, 65565, 65549, 65541, 65538, 65537, 65536, 65536, 65536, 65536]  # coefficient 1 of each segment, Q3.16
COEFF0 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -3, -6, -15, -34, -74, -150, -291, -537, -943, -1572, -2489, -3735, -5301, -7093, -8903, -10398, -11127, -10576, -8234, -3689, 3301, 12752, 24454, 38013, 52928, 68678, 84803, 100950, 116892, 132521, 147820, 162823, 177592, 192194, 206683, 221102, 235482, 249839, 264185, 278525, 292863, 307200, 321536, 335872, 350208, 364544, 378880]  # coefficient 0 of each segment, Q3.16


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -509952  # bound -7.78125, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -495616  # bound -7.5625, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -481280  # bound -7.34375, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -466944  # bound -7.125, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -452608  # bound -6.90625, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -438272  # bound -6.6875, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -423936  # bound -6.46875, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -409600  # bound -6.25, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -395264  # bound -6.03125, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -380928  # bound -5.8125, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -366592  # bound -5.59375, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -352256  # bound -5.375, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -337920  # bound -5.15625, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -323584  # bound -4.9375, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -309248  # bound -4.71875, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -294912  # bound -4.5, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -280576  # bound -4.28125, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -266240  # bound -4.0625, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -251904  # bound -3.84375, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -237568  # bound -3.625, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -223232  # bound -3.40625, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -208896  # bound -3.1875, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -194560  # bound -2.96875, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -180224  # bound -2.75, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -165888  # bound -2.53125, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -151552  # bound -2.3125, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -137216  # bound -2.09375, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -122880  # bound -1.875, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -108544  # bound -1.65625, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -94208  # bound -1.4375, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -79872  # bound -1.21875, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = -65536  # bound -1.0, Q8.16
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = -51200  # bound -0.78125, Q8.16
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = -36864  # bound -0.5625, Q8.16
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = -22528  # bound -0.34375, Q8.16
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = -8192  # bound -0.125, Q8.16
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 6144  # bound 0.09375, Q8.16
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 20480  # bound 0.3125, Q8.16
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 34816  # bound 0.53125, Q8.16
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 49152  # bound 0.75, Q8.16
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 63488  # bound 0.96875, Q8.16
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 77824  # bound 1.1875, Q8.16
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 92160  # bound 1.40625, Q8.16
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 106496  # bound 1.625, Q8.16
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 120832  # bound 1.84375, Q8.16
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 135168  # bound 2.0625, Q8.16
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 149504  # bound 2.28125, Q8.16
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 163840  # bound 2.5, Q8.16
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 178176  # bound 2.71875, Q8.16
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 192512  # bound 2.9375, Q8.16
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 206848  # bound 3.15625, Q8.16
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 221184  # bound 3.375, Q8.16
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 235520  # bound 3.59375, Q8.16
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 249856  # bound 3.8125, Q8.16
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 264192  # bound 4.03125, Q8.16
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 278528  # bound 4.25, Q8.16
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 292864  # bound 4.46875, Q8.16
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 307200  # bound 4.6875, Q8.16
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 321536  # bound 4.90625, Q8.16
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 335872  # bound 5.125, Q8.16
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 350208  # bound 5.34375, Q8.16
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 364544  # bound 5.5625, Q8.16
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 378880  # bound 5.78125, Q8.16
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q4.15
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 16)  # exact add
    r_acc = _requant(r_acc, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_acc = _requant(r_acc, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -524288  # bound -8.0, Q8.16
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 393216  # bound 6.0, Q8.16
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.8413543701171875), (-1.0, -0.158660888671875), (0.1234, 0.0677642822265625), (-0.1234, -0.055633544921875), (3.99, 3.989898681640625), (-3.99, -0.0001220703125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611572265625), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7589263916015625), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512298583984375), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.22088623046875), (3.790242649458385, 3.78997802734375), (-5.967137997958223, 0.0), (4.288851319050831, 4.2888031005859375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7477874755859375), (-3.892132552769292, -0.00018310546875), (4.3581470681986385, 4.358123779296875), (0.4975346429891001, 0.3435821533203125), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0), (-4.508600682005232, -1.52587890625e-05), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.697998046875), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
