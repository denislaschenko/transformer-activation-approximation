"""GELU unit as a PyTorch function, generated from gelu_16b_8332595f2f.json.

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

SEG_START128 = [-24576, -14846, -13153, -12039, -11171, -10438, -9788, -9190, -8624, -8072, -7515, -6920, -6182, -5092, -4571, -4161, -3808, -3489, -3196, -2922, -2662, -2414, -2176, -1945, -1720, -1501, -1286, -1075, -867, -660, -456, -253, -50, 153, 356, 560, 765, 972, 1182, 1395, 1612, 1834, 2061, 2296, 2539, 2793, 3059, 3343, 3647, 3982, 4360, 4815, 5474, 6591, 7230, 7800, 8352, 8909, 9489, 10110, 10798, 11590, 12562, 13896]  # per-segment start, Q8.12
COEFF1 = [-1, -31, -81, -149, -232, -328, -434, -547, -665, -784, -899, -1004, -1048, -945, -799, -625, -429, -214, 18, 264, 522, 792, 1071, 1359, 1654, 1956, 2264, 2576, 2892, 3211, 3532, 3855, 4178, 4501, 4823, 5143, 5461, 5775, 6085, 6390, 6689, 6980, 7264, 7538, 7802, 8055, 8293, 8517, 8723, 8909, 9069, 9198, 9238, 9145, 9033, 8915, 8796, 8680, 8571, 8470, 8380, 8304, 8245, 8205]  # coefficient 1 of each segment, Q2.13
COEFF0 = [0, -3, -16, -39, -70, -112, -164, -227, -303, -393, -499, -629, -811, -1090, -1210, -1290, -1343, -1377, -1392, -1391, -1374, -1342, -1296, -1236, -1161, -1073, -970, -853, -722, -577, -416, -241, -50, 156, 379, 619, 877, 1153, 1449, 1766, 2104, 2466, 2854, 3270, 3718, 4201, 4725, 5299, 5932, 6644, 7467, 8473, 9955, 12475, 13900, 15157, 16358, 17555, 18784, 20084, 21506, 23127, 25099, 27784]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = -14846  # bound -3.6245342452814087, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -13153  # bound -3.2111164656515894, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -12039  # bound -2.939204041805939, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -11171  # bound -2.7273163214501297, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -10438  # bound -2.5483925228220015, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -9788  # bound -2.3896613767868806, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -9190  # bound -2.243726157479268, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -8624  # bound -2.1054958141893962, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -8072  # bound -1.9706938118741908, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -7515  # bound -1.8345948922073005, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -6920  # bound -1.6894603696992705, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -6182  # bound -1.5092274314320375, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -5092  # bound -1.2431615692476363, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -4571  # bound -1.1159416559959454, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -4161  # bound -1.0159080286061963, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -3808  # bound -0.9295661255178433, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -3489  # bound -0.8519090568489944, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -3196  # bound -0.7803690447187159, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -2922  # bound -0.713405028828547, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -2662  # bound -0.649998394414871, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -2414  # bound -0.5894294524583057, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -2176  # bound -0.5311640900672913, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -1945  # bound -0.47479001758459943, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -1720  # bound -0.4199786184240376, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -1501  # bound -0.36646051491086246, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -1286  # bound -0.3140094516386322, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -1075  # bound -0.262430935751404, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -867  # bound -0.21155408652805394, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -660  # bound -0.16122570302087727, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -456  # bound -0.11130543910986954, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -253  # bound -0.06166213448931427, Q8.12
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = -50  # bound -0.012170614015866603, Q8.12
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 153  # bound 0.037291083581479985, Q8.12
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 356  # bound 0.08684429994158867, Q8.12
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 560  # bound 0.13661228792553873, Q8.12
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 765  # bound 0.18672291258331658, Q8.12
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 972  # bound 0.23731155330635534, Q8.12
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 1182  # bound 0.2885245749015998, Q8.12
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 1395  # bound 0.3405235103198305, Q8.12
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 1612  # bound 0.39349031750347463, Q8.12
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 1834  # bound 0.4476344988089301, Q8.12
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 2061  # bound 0.5032024965325139, Q8.12
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 2296  # bound 0.5604913204916618, Q8.12
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 2539  # bound 0.6198683788349951, Q8.12
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 2793  # bound 0.6818018322314812, Q8.12
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 3059  # bound 0.7469097399125696, Q8.12
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 3343  # bound 0.8160444985199639, Q8.12
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 3647  # bound 0.8904509766272499, Q8.12
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 3982  # bound 0.972097082188166, Q8.12
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 4360  # bound 1.064495231788013, Q8.12
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 4815  # bound 1.1754349945699303, Q8.12
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 5474  # bound 1.3364090208380182, Q8.12
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 6591  # bound 1.6092528658614227, Q8.12
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 7230  # bound 1.7650625487379068, Q8.12
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 7800  # bound 1.9042393527476742, Q8.12
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 8352  # bound 2.0389964267431844, Q8.12
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 8909  # bound 2.175011031129102, Q8.12
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 9489  # bound 2.316596609896776, Q8.12
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 10110  # bound 2.4682942525439966, Q8.12
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 10798  # bound 2.6361246229756996, Q8.12
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 11590  # bound 2.8296368347332983, Q8.12
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 12562  # bound 3.066966985997014, Q8.12
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 13896  # bound 3.3926053685706945, Q8.12
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 12, r_const, 12)  # exact subtract
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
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


_SELFTEST = [(0.0, 0.000244140625), (1.0, 0.84130859375), (-1.0, -0.15869140625), (0.1234, 0.06787109375), (-0.1234, -0.055419921875), (3.99, 3.989990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561279296875), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759033203125), (4.95306692733266, 4.953125), (1.2796293092061584, 1.151123046875), (2.7539587318079803, 2.74560546875), (0.523499897585074, 0.366455078125), (5.220869085453218, 5.220947265625), (3.790242649458385, 3.7900390625), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.74755859375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.343505859375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.163818359375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.006103515625), (1.766274138891001, 1.6982421875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
