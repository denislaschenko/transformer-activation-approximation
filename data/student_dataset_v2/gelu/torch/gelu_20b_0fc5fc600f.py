"""GELU unit as a PyTorch function, generated from gelu_20b_0fc5fc600f.json.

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

SEG_START64 = [-524288, -211995, -180571, -158752, -140529, -123433, -104512, -76936, -64041, -54089, -45517, -37770, -30566, -23736, -17164, -10764, -4466, 1791, 8065, 14414, 20903, 27611, 34638, 42127, 50301, 59563, 70851, 89172, 115892, 133209, 150697, 170582]  # per-segment start, Q8.16
COEFF2 = [-23, -2085, -4313, -6182, -7035, -5823, 1049, 12395, 20697, 27862, 34096, 39429, 43856, 47363, 49938, 51568, 52249, 51975, 50750, 48578, 45467, 41432, 36484, 30635, 23876, 16116, 6406, -3253, -6873, -6714, -5191, -3039]  # coefficient 2 of each segment, Q2.17
COEFF1 = [54, -670, -2736, -5654, -9142, -12920, -16886, -15345, -10362, -4029, 3290, 11373, 20059, 29215, 38727, 48493, 58416, 68404, 78367, 88212, 97846, 107169, 116074, 124439, 132119, 138938, 144775, 148485, 145439, 141746, 138118, 134913]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, -258, -1059, -2448, -4498, -7362, -11577, -18496, -21036, -22132, -22183, -21317, -19591, -17024, -13618, -9359, -4223, 1831, 8855, 16923, 26134, 36625, 48592, 62333, 78330, 97480, 121889, 162861, 222862, 260810, 298158, 339588]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -211995  # bound -3.234784680009801, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -180571  # bound -2.755296194193448, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -158752  # bound -2.422360438642508, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -140529  # bound -2.1443024152659795, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -123433  # bound -1.883442139595456, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -104512  # bound -1.5947274289461963, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -76936  # bound -1.1739577394479672, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -64041  # bound -0.9771804847632936, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -54089  # bound -0.8253331038014189, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -45517  # bound -0.6945321230935894, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -37770  # bound -0.5763174717558647, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -30566  # bound -0.4663993338362215, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -23736  # bound -0.3621821577856568, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -17164  # bound -0.261901170348882, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -10764  # bound -0.1642411316587779, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -4466  # bound -0.06813875502307855, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 1791  # bound 0.027335541561956903, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 8065  # bound 0.12306056094223797, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 14414  # bound 0.2199352272964309, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 20903  # bound 0.3189538996040184, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 27611  # bound 0.42130602876146617, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 34638  # bound 0.5285321499444356, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 42127  # bound 0.6428064455943834, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 50301  # bound 0.7675323919190201, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 59563  # bound 0.9088634452793702, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 70851  # bound 1.0811049024778239, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 89172  # bound 1.3606509856489946, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 115892  # bound 1.7683791439240422, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 133209  # bound 2.032602714190712, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 150697  # bound 2.299456433922381, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 170582  # bound 2.6028795721001465, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q4.15
    r_acc = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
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
    r_bound = 196608  # bound 3.0, Q8.16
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.84136962890625), (-1.0, -0.1586151123046875), (0.1234, 0.0677642822265625), (-0.1234, -0.0556182861328125), (3.99, 3.9900054931640625), (-3.99, -0.00115966796875), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, -0.0079345703125), (-5.508317712765663, -4.57763671875e-05), (-5.801668373657651, 6.103515625e-05), (3.75924287040327, 3.759246826171875), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1511688232421875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.366302490234375), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7902374267578125), (-5.967137997958223, 0.0001068115234375), (4.288851319050831, 4.288848876953125), (-5.596973096334428, -1.52587890625e-05), (2.7558653571593297, 2.747772216796875), (-3.892132552769292, -0.001251220703125), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.019500732421875), (-0.9277533456280986, -0.1640167236328125), (-5.660163946254444, 0.0), (-4.508600682005232, -0.0006866455078125), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.6979827880859375), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
