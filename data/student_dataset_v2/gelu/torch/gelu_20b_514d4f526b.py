"""GELU unit as a PyTorch function, generated from gelu_20b_514d4f526b.json.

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

SEG_START128 = [-327680, -318464, -309248, -300032, -290816, -281600, -272384, -263168, -253952, -244736, -235520, -226304, -217088, -207872, -198656, -189440, -180224, -171008, -161792, -152576, -143360, -134144, -124928, -115712, -106496, -97280, -88064, -78848, -69632, -60416, -51200, -41984, -32768, -23552, -14336, -5120, 4096, 13312, 22528, 31744, 40960, 50176, 59392, 68608, 77824, 87040, 96256, 105472, 114688, 123904, 133120, 142336, 151552, 160768, 169984, 179200, 188416, 197632, 206848, 216064, 225280, 234496, 243712, 252928]  # per-segment start, Q8.16
COEFF4 = [-5, -8, -14, -23, -37, -57, -86, -125, -176, -239, -313, -391, -465, -518, -529, -472, -317, -36, 392, 972, 1689, 2498, 3325, 4066, 4601, 4804, 4567, 3821, 2555, 831, -1215, -3386, -5443, -7145, -8281, -8706, -8365, -7302, -5654, -3624, -1455, 616, 2384, 3705, 4510, 4802, 4643, 4138, 3413, 2590, 1775, 1045, 449, 4, -293, -460, -527, -522, -472, -400, -321, -247, -182, -130]  # coefficient 4 of each segment, Q2.17
COEFF3 = [-3, -6, -11, -18, -31, -52, -83, -131, -201, -299, -433, -609, -830, -1092, -1386, -1688, -1958, -2143, -2170, -1956, -1415, -468, 939, 2815, 5114, 7720, 10444, 13036, 15207, 16662, 17140, 16456, 14542, 11459, 7412, 2720, -2210, -6945, -11074, -14266, -16305, -17114, -16751, -15388, -13280, -10722, -8003, -5379, -3044, -1123, 332, 1326, 1907, 2153, 2149, 1979, 1716, 1417, 1122, 856, 631, 451, 313, 211]  # coefficient 3 of each segment, Q2.17
COEFF2 = [-2, -4, -8, -14, -25, -42, -71, -117, -187, -293, -448, -668, -972, -1378, -1900, -2547, -3314, -4176, -5082, -5947, -6653, -7044, -6940, -6145, -4472, -1767, 2059, 7002, 12947, 19655, 26770, 33843, 40372, 45850, 49830, 51971, 52088, 50170, 46384, 41054, 34618, 27580, 20444, 13668, 7621, 2556, -1399, -4227, -6010, -6894, -7066, -6719, -6040, -5185, -4278, -3407, -2627, -1966, -1429, -1011, -697, -468, -307, -196]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-1, -2, -3, -6, -12, -21, -36, -62, -104, -171, -273, -429, -657, -985, -1443, -2065, -2887, -3939, -5241, -6795, -8573, -10509, -12490, -14349, -15865, -16768, -16754, -15505, -12719, -8147, -1622, 6911, 17368, 29524, 43020, 57382, 72064, 86489, 100106, 112432, 123092, 131845, 138593, 143376, 146348, 147754, 147890, 147073, 145611, 143778, 141802, 139854, 138054, 136474, 135143, 134064, 133218, 132575, 132101, 131760, 131522, 131360, 131252, 131182]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, 0, -1, -1, -3, -5, -9, -16, -27, -46, -77, -125, -201, -315, -484, -728, -1074, -1551, -2194, -3037, -4115, -5456, -7073, -8963, -11093, -13396, -15766, -18051, -20055, -21544, -22254, -21906, -20220, -16941, -11854, -4801, 4300, 15455, 28587, 43549, 60130, 78079, 97118, 116966, 137357, 158053, 178853, 199602, 220187, 240538, 260618, 280421, 299959, 319259, 338354, 357280, 376071, 394757, 413365, 431917, 450428, 468911, 487375, 505827]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -318464  # bound -4.859375, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -309248  # bound -4.71875, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -300032  # bound -4.578125, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -290816  # bound -4.4375, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -281600  # bound -4.296875, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -272384  # bound -4.15625, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -263168  # bound -4.015625, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -253952  # bound -3.875, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -244736  # bound -3.734375, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -235520  # bound -3.59375, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -226304  # bound -3.453125, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -217088  # bound -3.3125, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -207872  # bound -3.171875, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -198656  # bound -3.03125, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -189440  # bound -2.890625, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -180224  # bound -2.75, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -171008  # bound -2.609375, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -161792  # bound -2.46875, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -152576  # bound -2.328125, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -143360  # bound -2.1875, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -134144  # bound -2.046875, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -124928  # bound -1.90625, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -115712  # bound -1.765625, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -106496  # bound -1.625, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -97280  # bound -1.484375, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -88064  # bound -1.34375, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -78848  # bound -1.203125, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -69632  # bound -1.0625, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -60416  # bound -0.921875, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -51200  # bound -0.78125, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -41984  # bound -0.640625, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = -32768  # bound -0.5, Q8.16
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = -23552  # bound -0.359375, Q8.16
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = -14336  # bound -0.21875, Q8.16
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = -5120  # bound -0.078125, Q8.16
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 4096  # bound 0.0625, Q8.16
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 13312  # bound 0.203125, Q8.16
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 22528  # bound 0.34375, Q8.16
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 31744  # bound 0.484375, Q8.16
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 40960  # bound 0.625, Q8.16
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 50176  # bound 0.765625, Q8.16
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 59392  # bound 0.90625, Q8.16
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 68608  # bound 1.046875, Q8.16
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 77824  # bound 1.1875, Q8.16
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 87040  # bound 1.328125, Q8.16
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 96256  # bound 1.46875, Q8.16
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 105472  # bound 1.609375, Q8.16
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 114688  # bound 1.75, Q8.16
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 123904  # bound 1.890625, Q8.16
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 133120  # bound 2.03125, Q8.16
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 142336  # bound 2.171875, Q8.16
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 151552  # bound 2.3125, Q8.16
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 160768  # bound 2.453125, Q8.16
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 169984  # bound 2.59375, Q8.16
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 179200  # bound 2.734375, Q8.16
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 188416  # bound 2.875, Q8.16
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 197632  # bound 3.015625, Q8.16
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 206848  # bound 3.15625, Q8.16
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 216064  # bound 3.296875, Q8.16
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 225280  # bound 3.4375, Q8.16
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 234496  # bound 3.578125, Q8.16
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 243712  # bound 3.71875, Q8.16
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 252928  # bound 3.859375, Q8.16
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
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
    r_acc = _requant(r_acc, 17, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -327680  # bound -5.0, Q8.16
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.8413543701171875), (-1.0, -0.158660888671875), (0.1234, 0.0677642822265625), (-0.1234, -0.055633544921875), (3.99, 3.9898681640625), (-3.99, -0.0001373291015625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7589263916015625), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.789947509765625), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, -0.0001983642578125), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0059051513671875), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
