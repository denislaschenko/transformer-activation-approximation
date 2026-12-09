"""GELU unit as a PyTorch function, generated from gelu_12b_8e84c1ab74.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.8, round_nearest, saturate); the output is a multiple of
2**-8. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START128 = [-1280, -920, -817, -748, -694, -649, -608, -571, -535, -501, -465, -427, -378, -313, -282, -257, -235, -215, -197, -180, -163, -148, -133, -119, -105, -91, -77, -64, -51, -38, -25, -12, 0, 13, 26, 39, 52, 65, 78, 91, 105, 119, 134, 149, 164, 180, 198, 216, 236, 258, 283, 315, 381, 429, 467, 502, 537, 573, 610, 651, 697, 751, 821, 927]  # per-segment start, Q8.8
COEFF3 = [0, -3, -5, -7, -8, -8, -7, -5, -1, 5, 12, 24, 40, 53, 60, 63, 66, 66, 66, 65, 62, 59, 56, 51, 47, 41, 36, 29, 23, 17, 10, 3, -4, -10, -17, -23, -30, -36, -41, -47, -52, -56, -60, -63, -65, -66, -66, -66, -63, -59, -53, -40, -23, -12, -4, 1, 5, 7, 8, 8, 7, 5, 3, 0]  # coefficient 3 of each segment, Q2.9
COEFF2 = [0, -1, -5, -9, -14, -18, -22, -25, -27, -28, -26, -21, -8, 24, 44, 61, 78, 93, 107, 120, 133, 144, 154, 164, 172, 180, 186, 192, 196, 200, 202, 204, 204, 204, 202, 200, 196, 192, 186, 179, 172, 163, 154, 144, 132, 120, 106, 92, 77, 61, 43, 22, -8, -21, -26, -28, -27, -25, -22, -18, -13, -9, -5, 0]  # coefficient 2 of each segment, Q2.9
COEFF1 = [0, -1, -4, -7, -12, -18, -24, -31, -39, -46, -53, -60, -66, -62, -53, -43, -31, -18, -4, 12, 28, 44, 62, 80, 98, 117, 136, 156, 176, 196, 216, 236, 256, 277, 297, 317, 337, 357, 377, 396, 415, 433, 451, 469, 485, 501, 516, 531, 544, 555, 566, 574, 577, 572, 565, 558, 550, 543, 536, 530, 524, 519, 515, 513]  # coefficient 1 of each segment, Q2.9
COEFF0 = [0, 0, -1, -3, -5, -7, -11, -15, -20, -25, -32, -41, -53, -69, -76, -81, -84, -86, -87, -87, -86, -83, -80, -76, -71, -66, -59, -51, -43, -34, -23, -12, 0, 14, 28, 43, 60, 78, 97, 117, 139, 162, 187, 214, 243, 274, 308, 346, 387, 434, 490, 561, 710, 819, 903, 980, 1055, 1131, 1210, 1295, 1389, 1500, 1641, 1853]  # coefficient 0 of each segment, Q2.9


def _unit(r_x):
    """Input codes (Q8.8) -> result codes (Q8.8)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 8, 8, -2048, 2047, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.8
    r_bound = -920  # bound -3.5938576116980285, Q8.8
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -817  # bound -3.1912251321139578, Q8.8
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -748  # bound -2.9228837343268195, Q8.8
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -694  # bound -2.712609143964528, Q8.8
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -649  # bound -2.5344456005437914, Q8.8
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -608  # bound -2.375985565221439, Q8.8
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -571  # bound -2.229965422685867, Q8.8
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -535  # bound -2.091317577210823, Q8.8
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -501  # bound -1.9556913570987926, Q8.8
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -465  # bound -1.818103499075588, Q8.8
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -427  # bound -1.6698856084299238, Q8.8
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -378  # bound -1.4752730290847442, Q8.8
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -313  # bound -1.2226277071862044, Q8.8
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -282  # bound -1.100147038148742, Q8.8
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -257  # bound -1.0019878275307192, Q8.8
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -235  # bound -0.9166549037135227, Q8.8
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -215  # bound -0.8396047984688407, Q8.8
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -197  # bound -0.7684444606183979, Q8.8
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -180  # bound -0.7017152734480899, Q8.8
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -163  # bound -0.6384432491204595, Q8.8
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -148  # bound -0.5779351047102423, Q8.8
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -133  # bound -0.5196731772417156, Q8.8
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -119  # bound -0.4632559327215129, Q8.8
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -105  # bound -0.40836191392669413, Q8.8
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -91  # bound -0.3547266138401647, Q8.8
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -77  # bound -0.30212693467538115, Q8.8
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -64  # bound -0.2503703942568999, Q8.8
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -51  # bound -0.19928724284183688, Q8.8
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -38  # bound -0.14872455818049835, Q8.8
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -25  # bound -0.09854173500558394, Q8.8
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -12  # bound -0.04860668550521896, Q8.8
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 0  # bound 0.0012072764416379115, Q8.8
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 13  # bound 0.051024237319396794, Q8.8
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 26  # bound 0.10096834806640177, Q8.8
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 39  # bound 0.15116648881187453, Q8.8
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 52  # bound 0.2017510796763775, Q8.8
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 65  # bound 0.2528632381557308, Q8.8
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 78  # bound 0.3046565995051426, Q8.8
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 91  # bound 0.357301820445612, Q8.8
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 105  # bound 0.41099272101743567, Q8.8
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 119  # bound 0.46595410151786987, Q8.8
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 134  # bound 0.5224528520612987, Q8.8
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 149  # bound 0.5808136565683045, Q8.8
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 164  # bound 0.6414427664618232, Q8.8
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 180  # bound 0.7048646979671996, Q8.8
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 198  # bound 0.7717833843261778, Q8.8
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 216  # bound 0.8431905554557486, Q8.8
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 236  # bound 0.9205765660219332, Q8.8
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 258  # bound 1.0064001777872977, Q8.8
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 283  # bound 1.1053739632430517, Q8.8
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 315  # bound 1.229684724142523, Q8.8
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 381  # bound 1.488636683734964, Q8.8
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 429  # bound 1.677574327412043, Q8.8
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 467  # bound 1.8249253704313613, Q8.8
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 502  # bound 1.9622701432808927, Q8.8
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 537  # bound 2.0979397913882, Q8.8
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 573  # bound 2.2368438231257066, Q8.8
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 610  # bound 2.383339699077286, Q8.8
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 651  # bound 2.5425621402668814, Q8.8
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 697  # bound 2.721935970312565, Q8.8
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 751  # bound 2.934254548515252, Q8.8
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 821  # bound 3.206601790771309, Q8.8
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 927  # bound 3.620488569037011, Q8.8
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 8, r_const, 8)  # exact subtract
    r_x = _requant(r_x, 8, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.8
    r_acc = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 16, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 16, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 16, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 8, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 8, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.8
    r_acc = _requant(r_acc, 8, 8, -65536, 65535, 'round_nearest', 'saturate')  # round/overflow into output Q8.8
    r_bound = -1280  # bound -5.0, Q8.8
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.8
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 1536  # bound 6.0, Q8.8
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 8, 8, -65536, 65535, 'round_nearest', 'saturate')  # round/overflow into output Q8.8
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 8, -65536, 65535, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 256
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.83984375), (-1.0, -0.15625), (0.1234, 0.0703125), (-0.1234, -0.05859375), (3.99, 3.98828125), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5625), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7578125), (4.95306692733266, 4.95703125), (1.2796293092061584, 1.15625), (2.7539587318079803, 2.74609375), (0.523499897585074, 0.3671875), (5.220869085453218, 5.23046875), (3.790242649458385, 3.7890625), (-5.967137997958223, 0.0), (4.288851319050831, 4.29296875), (-5.596973096334428, 0.0), (2.7558653571593297, 2.75), (-3.892132552769292, 0.0), (4.3581470681986385, 4.36328125), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.015625), (-0.9277533456280986, -0.16015625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0078125), (1.766274138891001, 1.703125), (-256.0, 0.0), (255.99609375, 255.99609375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
