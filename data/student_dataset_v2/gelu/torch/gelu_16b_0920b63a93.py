"""GELU unit as a PyTorch function, generated from gelu_16b_0920b63a93.json.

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

SEG_START64 = [-20480, -19328, -18176, -17024, -15872, -14720, -13568, -12416, -11264, -10112, -8960, -7808, -6656, -5504, -4352, -3200, -2048, -896, 256, 1408, 2560, 3712, 4864, 6016, 7168, 8320, 9472, 10624, 11776, 12928, 14080, 15232]  # per-segment start, Q8.12
COEFF2 = [0, -1, -3, -7, -19, -42, -87, -160, -261, -371, -438, -380, -105, 443, 1231, 2113, 2858, 3238, 3126, 2560, 1723, 858, 166, -259, -427, -418, -324, -213, -124, -64, -30, -12]  # coefficient 2 of each segment, Q2.13
COEFF1 = [0, 0, -1, -2, -6, -16, -39, -86, -175, -323, -534, -787, -1009, -1078, -835, -142, 1055, 2679, 4518, 6290, 7735, 8701, 9175, 9258, 9105, 8860, 8623, 8441, 8322, 8254, 8219, 8203]  # coefficient 1 of each segment, Q2.13
COEFF0 = [0, 0, 0, -1, -2, -5, -13, -30, -67, -137, -257, -442, -693, -985, -1253, -1391, -1264, -741, 269, 1787, 3758, 6070, 8585, 11178, 13762, 16289, 18747, 21147, 23504, 25835, 28152, 30461]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = -19328  # bound -4.71875, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -18176  # bound -4.4375, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -17024  # bound -4.15625, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -15872  # bound -3.875, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -14720  # bound -3.59375, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -13568  # bound -3.3125, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -12416  # bound -3.03125, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -11264  # bound -2.75, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -10112  # bound -2.46875, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -8960  # bound -2.1875, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -7808  # bound -1.90625, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -6656  # bound -1.625, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -5504  # bound -1.34375, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -4352  # bound -1.0625, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -3200  # bound -0.78125, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -2048  # bound -0.5, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -896  # bound -0.21875, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 256  # bound 0.0625, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 1408  # bound 0.34375, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 2560  # bound 0.625, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 3712  # bound 0.90625, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 4864  # bound 1.1875, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 6016  # bound 1.46875, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 7168  # bound 1.75, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 8320  # bound 2.03125, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 9472  # bound 2.3125, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 10624  # bound 2.59375, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 11776  # bound 2.875, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 12928  # bound 3.15625, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 14080  # bound 3.4375, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 15232  # bound 3.71875, Q8.12
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 12, r_const, 12)  # exact subtract
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 25, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 13, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 25, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 13, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_acc = _requant(r_acc, 13, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into output Q8.12
    r_bound = -20480  # bound -5.0, Q8.12
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.12
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 16384  # bound 4.0, Q8.12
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841552734375), (-1.0, -0.15869140625), (0.1234, 0.06787109375), (-0.1234, -0.0556640625), (3.99, 3.989990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759033203125), (4.95306692733266, 4.953125), (1.2796293092061584, 1.1513671875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.220947265625), (3.790242649458385, 3.7900390625), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, -0.000244140625), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.163818359375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.006103515625), (1.766274138891001, 1.6982421875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
