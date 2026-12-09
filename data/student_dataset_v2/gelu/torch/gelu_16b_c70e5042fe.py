"""GELU unit as a PyTorch function, generated from gelu_16b_c70e5042fe.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.12, round_nearest, saturate); the output is a multiple of
2**-12. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START64 = [-24576, -13133, -11147, -9760, -8590, -7471, -6088, -4523, -3767, -3157, -2624, -2136, -1679, -1244, -822, -409, 0, 409, 822, 1244, 1679, 2136, 2624, 3157, 3767, 4523, 6088, 7471, 8590, 9760, 11147, 13133]  # per-segment start, Q8.12
COEFF5 = [-1, 2, 30, 60, 74, 52, -36, -128, -171, -191, -192, -178, -151, -115, -72, -24, 24, 72, 115, 151, 178, 192, 191, 171, 128, 36, -52, -74, -60, -30, -2, 1]  # coefficient 5 of each segment, Q2.13
COEFF4 = [6, -35, -29, 24, 112, 220, 321, 232, 110, -19, -144, -259, -359, -440, -499, -535, -547, -535, -499, -439, -358, -259, -143, -17, 113, 252, 308, 213, 109, 22, -30, -11]  # coefficient 4 of each segment, Q2.13
COEFF3 = [-10, -63, -123, -127, -50, 125, 476, 908, 1035, 1062, 1020, 924, 787, 617, 424, 216, 0, -216, -424, -617, -787, -924, -1020, -1063, -1036, -914, -482, -127, 51, 128, 126, 39]  # coefficient 3 of each segment, Q2.13
COEFF2 = [6, -79, -218, -352, -435, -411, -113, 693, 1236, 1707, 2116, 2465, 2752, 2977, 3138, 3236, 3268, 3236, 3138, 2977, 2752, 2465, 2116, 1707, 1236, 694, -113, -411, -435, -352, -218, -65]  # coefficient 2 of each segment, Q2.13
COEFF1 = [-1, -56, -193, -385, -613, -850, -1048, -858, -504, -66, 432, 978, 1561, 2171, 2802, 3446, 4096, 4746, 5390, 6021, 6631, 7214, 7760, 8258, 8696, 9050, 9240, 9042, 8805, 8577, 8385, 8246]  # coefficient 1 of each segment, Q2.13
COEFF0 = [0, -18, -72, -168, -309, -509, -835, -1219, -1348, -1392, -1369, -1286, -1145, -947, -691, -376, 0, 441, 953, 1540, 2214, 2986, 3878, 4923, 6186, 7827, 11341, 14433, 16871, 19352, 22222, 26249]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = -13133  # bound -3.206406371063253, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -11147  # bound -2.7215145933212668, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -9760  # bound -2.3827688393280884, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -8590  # bound -2.097211122149752, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -7471  # bound -1.8239543940760825, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -6088  # bound -1.486378855819164, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -4523  # bound -1.1042853715713983, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -3767  # bound -0.9196339880230202, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -3157  # bound -0.770872813612667, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -2624  # bound -0.6405275229208218, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -2136  # bound -0.5215143961055562, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -1679  # bound -0.41001914182376614, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -1244  # bound -0.3036382673612401, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -822  # bound -0.20067924847238572, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -409  # bound -0.09983386395174768, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 0  # bound 1.4684852693656186e-10, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 409  # bound 0.09983386424693581, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 822  # bound 0.2006792487721087, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 1244  # bound 0.3036382676689008, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 1679  # bound 0.4100191421437558, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 2136  # bound 0.52151439644385, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 2624  # bound 0.6405275232858556, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 3157  # bound 0.7708728140191905, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 3767  # bound 0.9196339885006265, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 4523  # bound 1.1042853722089379, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 6088  # bound 1.4863788573716143, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 7471  # bound 1.8239543948929717, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 8590  # bound 2.097211122944242, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 9760  # bound 2.382768840210925, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 11147  # bound 2.721514594443449, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 13133  # bound 3.2064063729208767, Q8.12
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 12, r_const, 12)  # exact subtract
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_acc = _requant(r_acc, 12, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into output Q8.12
    r_bound = -24576  # bound -6.0, Q8.12
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.12
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 24576  # bound 6.0, Q8.12
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 12, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into output Q8.12
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 12, -1048576, 1048575, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 4096
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.84130859375), (-1.0, -0.158447265625), (0.1234, 0.06787109375), (-0.1234, -0.055419921875), (3.99, 3.990234375), (-3.99, 0.0048828125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561279296875), (-2.7625594348335563, -0.008056640625), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.75927734375), (4.95306692733266, 4.95849609375), (1.2796293092061584, 1.1513671875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.228271484375), (3.790242649458385, 3.79052734375), (-5.967137997958223, 0.0), (4.288851319050831, 4.289794921875), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, 0.005615234375), (4.3581470681986385, 4.359130859375), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.163818359375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0009765625), (2.0474929763235643, 2.006103515625), (1.766274138891001, 1.6982421875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
