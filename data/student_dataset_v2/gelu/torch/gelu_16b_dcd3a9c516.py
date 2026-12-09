"""GELU unit as a PyTorch function, generated from gelu_16b_dcd3a9c516.json.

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

SEG_START64 = [-8192, -6281, -5399, -4744, -4176, -3615, -2737, -2180, -1824, -1530, -1269, -1030, -806, -591, -382, -178, 25, 228, 433, 643, 860, 1088, 1331, 1598, 1904, 2286, 3092, 3758, 4313, 4895, 5586, 6578]  # per-segment start, Q8.11
COEFF4 = [-19, -30, 9, 86, 184, 286, 264, 149, 23, -102, -220, -324, -411, -477, -522, -543, -540, -513, -463, -391, -300, -192, -72, 55, 179, 290, 260, 158, 64, -5, -33, 0]  # coefficient 4 of each segment, Q2.13
COEFF3 = [2, -84, -138, -128, -34, 162, 669, 952, 1054, 1066, 1013, 909, 766, 593, 398, 189, -27, -242, -448, -639, -806, -940, -1032, -1071, -1041, -914, -442, -106, 65, 136, 126, 5]  # coefficient 3 of each segment, Q2.13
COEFF2 = [-11, -109, -250, -375, -440, -382, 143, 803, 1327, 1783, 2179, 2515, 2790, 3004, 3156, 3244, 3268, 3228, 3124, 2958, 2728, 2438, 2087, 1676, 1205, 663, -147, -416, -434, -350, -216, -22]  # coefficient 2 of each segment, Q2.13
COEFF1 = [-4, -82, -233, -433, -664, -897, -1045, -798, -429, 17, 521, 1070, 1652, 2262, 2890, 3530, 4176, 4821, 5459, 6083, 6686, 7261, 7800, 8291, 8720, 9066, 9234, 9033, 8797, 8572, 8382, 8228]  # coefficient 1 of each segment, Q2.13
COEFF0 = [-1, -27, -91, -195, -346, -561, -993, -1252, -1361, -1392, -1359, -1267, -1118, -913, -651, -331, 51, 497, 1012, 1604, 2281, 3057, 3952, 5002, 6273, 7934, 11556, 14531, 16946, 19413, 22274, 26293]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.11) -> result codes (Q8.11)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 11, 11, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.11
    r_bound = -6281  # bound -3.0668902818414274, Q8.11
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -5399  # bound -2.636065399198263, Q8.11
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -4744  # bound -2.3165409530606045, Q8.11
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -4176  # bound -2.0389380772748646, Q8.11
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -3615  # bound -1.7649921901494243, Q8.11
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -2737  # bound -1.3363255763513036, Q8.11
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -2180  # bound -1.0644549601246918, Q8.11
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -1824  # bound -0.8904158627681333, Q8.11
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -1530  # bound -0.7468761540114849, Q8.11
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -1269  # bound -0.6198348623491143, Q8.11
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -1030  # bound -0.5031683858908047, Q8.11
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -806  # bound -0.3934552340751591, Q8.11
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -591  # bound -0.28848813049648, Q8.11
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -382  # bound -0.18668479684063877, Q8.11
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -178  # bound -0.08680417862881278, Q8.11
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 25  # bound 0.012213133212136438, Q8.11
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 228  # bound 0.11135078034674405, Q8.11
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 433  # bound 0.2116027782645862, Q8.11
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 643  # bound 0.3140621643655126, Q8.11
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 860  # bound 0.4200362548556609, Q8.11
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 1088  # bound 0.5312280036973548, Q8.11
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 1331  # bound 0.6500705981892375, Q8.11
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 1598  # bound 0.7804531368162998, Q8.11
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 1904  # bound 0.9296690667390158, Q8.11
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 2286  # bound 1.1160863743820901, Q8.11
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 3092  # bound 1.5095943408338537, Q8.11
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 3758  # bound 1.8348209494694552, Q8.11
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 4313  # bound 2.1057242665908085, Q8.11
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 4895  # bound 2.3899238414008948, Q8.11
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 5586  # bound 2.7276598613996192, Q8.11
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 6578  # bound 3.2117015236755515, Q8.11
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 11, r_const, 11)  # exact subtract
    r_x = _requant(r_x, 11, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 23, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 11, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 11, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.11
    r_acc = _requant(r_acc, 11, 11, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into output Q8.11
    r_bound = -8192  # bound -4.0, Q8.11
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.84130859375), (-1.0, -0.15869140625), (0.1234, 0.06787109375), (-0.1234, -0.0556640625), (3.99, 3.990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7587890625), (4.95306692733266, 4.9541015625), (1.2796293092061584, 1.1513671875), (2.7539587318079803, 2.74609375), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.22119140625), (3.790242649458385, 3.78955078125), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.748046875), (-3.892132552769292, 0.0), (4.3581470681986385, 4.35791015625), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005859375), (1.766274138891001, 1.69775390625), (-256.0, 0.0), (255.99951171875, 255.99951171875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
