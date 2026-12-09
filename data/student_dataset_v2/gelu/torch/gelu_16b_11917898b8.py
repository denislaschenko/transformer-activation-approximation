"""GELU unit as a PyTorch function, generated from gelu_16b_11917898b8.json.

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

SEG_START128 = [-20480, -14722, -13073, -11974, -11113, -10384, -9735, -9137, -8569, -8014, -7451, -6845, -6053, -5014, -4511, -4108, -3759, -3443, -3151, -2878, -2619, -2371, -2132, -1901, -1677, -1457, -1242, -1030, -821, -614, -408, -204, 0, 204, 408, 614, 821, 1030, 1242, 1457, 1677, 1901, 2132, 2371, 2619, 2878, 3151, 3443, 3759, 4108, 4511, 5014, 6053, 6845, 7451, 8014, 8569, 9137, 9735, 10384, 11113, 11974, 13073, 14722]  # per-segment start, Q8.12
COEFF2 = [-4, -50, -113, -183, -255, -323, -380, -422, -441, -429, -372, -225, 118, 540, 839, 1111, 1363, 1598, 1817, 2022, 2211, 2385, 2544, 2687, 2815, 2927, 3024, 3104, 3169, 3217, 3250, 3266, 3266, 3250, 3217, 3169, 3104, 3024, 2927, 2815, 2687, 2544, 2385, 2211, 2022, 1817, 1598, 1363, 1111, 839, 540, 118, -225, -372, -429, -441, -422, -380, -323, -255, -183, -113, -50, -4]  # coefficient 2 of each segment, Q2.13
COEFF1 = [3, -13, -55, -116, -194, -285, -388, -499, -617, -737, -856, -971, -1071, -993, -859, -693, -502, -292, -64, 179, 435, 703, 981, 1268, 1563, 1865, 2173, 2486, 2803, 3124, 3446, 3771, 4096, 4421, 4746, 5069, 5389, 5706, 6019, 6327, 6629, 6924, 7211, 7489, 7757, 8013, 8256, 8484, 8695, 8886, 9053, 9203, 9250, 9158, 9047, 8929, 8808, 8691, 8580, 8477, 8385, 8307, 8246, 8200]  # coefficient 1 of each segment, Q2.13
COEFF0 = [0, -5, -19, -41, -74, -117, -170, -235, -312, -404, -513, -648, -844, -1108, -1221, -1298, -1349, -1379, -1392, -1388, -1369, -1334, -1285, -1222, -1144, -1052, -946, -825, -690, -541, -376, -196, 0, 212, 441, 687, 951, 1234, 1538, 1862, 2209, 2581, 2980, 3408, 3869, 4368, 4911, 5507, 6169, 6919, 7800, 8919, 11263, 13042, 14389, 15625, 16827, 18039, 19300, 20651, 22152, 23907, 26128, 29440]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = -14722  # bound -3.5942674437908697, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -13073  # bound -3.1917026078062207, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -11974  # bound -2.9234150221963286, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -11113  # bound -2.713191083699091, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -10384  # bound -2.535079260934008, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -9735  # bound -2.3766749823091584, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -9137  # bound -2.2307182077888235, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -8569  # bound -2.0921463449793625, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -8014  # bound -1.9566182698672743, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -7451  # bound -1.8191726363461918, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -6845  # bound -1.6712146004161506, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -6053  # bound -1.4778800735929325, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -5014  # bound -1.2240447893214759, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -4511  # bound -1.1012830306655244, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -4108  # bound -1.0030170541706, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -3759  # bound -0.9176316167226468, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -3443  # bound -0.8405542732687076, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -3151  # bound -0.7693810351226392, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -2878  # bound -0.702648135734834, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -2619  # bound -0.6393787863317246, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -2371  # bound -0.5788780711298407, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -2132  # bound -0.5206273388532915, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -1901  # bound -0.46422441785689733, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -1677  # bound -0.40934747086138534, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -1457  # bound -0.35573170711494184, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -1242  # bound -0.3031539022487742, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -1030  # bound -0.25142148631321065, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -821  # bound -0.20036470548720536, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -614  # bound -0.14983072124121996, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -408  # bound -0.09967898434140436, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -204  # bound -0.049777573913364286, Q8.12
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 0  # bound 4.3025874746707715e-12, Q8.12
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 204  # bound 0.049777573921980706, Q8.12
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 408  # bound 0.09967898435005029, Q8.12
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 614  # bound 0.1498307212499223, Q8.12
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 821  # bound 0.2003647054959808, Q8.12
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 1030  # bound 0.2514214863220923, Q8.12
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 1242  # bound 0.30315390225778327, Q8.12
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 1457  # bound 0.35573170712410646, Q8.12
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 1677  # bound 0.40934747087075934, Q8.12
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 1901  # bound 0.4642244178665047, Q8.12
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 2132  # bound 0.5206273388632283, Q8.12
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 2371  # bound 0.5788780711400742, Q8.12
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 2619  # bound 0.6393787863423792, Q8.12
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 2878  # bound 0.7026481357460421, Q8.12
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 3151  # bound 0.7693810351345414, Q8.12
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 3443  # bound 0.8405542732813713, Q8.12
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 3759  # bound 0.9176316167365924, Q8.12
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 4108  # bound 1.0030170541863415, Q8.12
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 4511  # bound 1.1012830306839996, Q8.12
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 5014  # bound 1.2240447893467918, Q8.12
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 6053  # bound 1.4778800736021047, Q8.12
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 6845  # bound 1.6712146004217379, Q8.12
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 7451  # bound 1.8191726363512986, Q8.12
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 8014  # bound 1.956618269871748, Q8.12
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 8569  # bound 2.092146344983741, Q8.12
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 9137  # bound 2.2307182077938035, Q8.12
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 9735  # bound 2.376674982315318, Q8.12
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 10384  # bound 2.535079260939914, Q8.12
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 11113  # bound 2.713191083702629, Q8.12
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 11974  # bound 2.9234150222074566, Q8.12
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 13073  # bound 3.1917026078132467, Q8.12
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 14722  # bound 3.594267443827623, Q8.12
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 12, r_const, 12)  # exact subtract
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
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
    r_bound = -20480  # bound -5.0, Q8.12
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.12
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 20480  # bound 5.0, Q8.12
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841552734375), (-1.0, -0.15869140625), (0.1234, 0.06787109375), (-0.1234, -0.055419921875), (3.99, 3.98974609375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5615234375), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759033203125), (4.95306692733266, 4.952880859375), (1.2796293092061584, 1.151123046875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.366455078125), (5.220869085453218, 5.220947265625), (3.790242649458385, 3.7900390625), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.019287109375), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00634765625), (1.766274138891001, 1.697998046875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
