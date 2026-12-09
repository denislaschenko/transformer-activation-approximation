"""GELU unit as a PyTorch function, generated from gelu_12b_5b39d3302f.json.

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

SEG_START128 = [-512, -482, -451, -416, -365, -313, -286, -263, -243, -226, -209, -194, -179, -165, -152, -139, -126, -114, -101, -90, -78, -67, -55, -44, -33, -22, -11, 0, 11, 22, 33, 44, 56, 67, 79, 90, 102, 114, 126, 139, 152, 166, 180, 194, 210, 226, 244, 264, 287, 315, 370, 418, 452, 483, 513, 543, 574, 606, 641, 679, 722, 774, 840, 940]  # per-segment start, Q8.8
COEFF3 = [2, 8, 16, 27, 42, 53, 59, 62, 65, 66, 66, 66, 65, 63, 60, 57, 54, 50, 46, 41, 36, 31, 26, 20, 14, 9, 3, -3, -9, -15, -20, -26, -31, -36, -41, -46, -50, -54, -58, -61, -63, -65, -66, -66, -66, -65, -62, -58, -53, -41, -26, -15, -8, -2, 2, 5, 7, 8, 8, 8, 6, 4, 2, 0]  # coefficient 3 of each segment, Q2.9
COEFF2 = [-28, -27, -24, -18, -2, 24, 41, 57, 71, 85, 97, 110, 121, 132, 141, 151, 159, 167, 174, 180, 186, 191, 195, 198, 201, 203, 204, 204, 204, 203, 201, 198, 195, 191, 186, 180, 174, 167, 159, 150, 141, 131, 120, 109, 97, 84, 71, 56, 40, 22, -4, -18, -24, -27, -28, -27, -25, -22, -19, -15, -11, -7, -4, -1]  # coefficient 2 of each segment, Q2.9
COEFF1 = [-44, -50, -56, -62, -66, -62, -55, -46, -36, -25, -14, -1, 12, 26, 40, 55, 70, 86, 102, 119, 135, 152, 169, 186, 204, 221, 239, 256, 274, 291, 309, 326, 344, 361, 377, 394, 410, 426, 442, 457, 472, 487, 500, 514, 526, 538, 549, 558, 567, 574, 578, 574, 568, 562, 555, 549, 543, 537, 531, 526, 522, 518, 515, 513]  # coefficient 1 of each segment, Q2.9
COEFF0 = [-23, -29, -35, -43, -56, -69, -76, -80, -83, -85, -87, -87, -87, -86, -84, -82, -78, -75, -70, -65, -59, -53, -46, -38, -30, -20, -10, 0, 12, 24, 37, 51, 65, 81, 97, 115, 134, 153, 174, 196, 220, 245, 272, 302, 333, 367, 405, 448, 498, 560, 685, 793, 869, 938, 1003, 1068, 1134, 1202, 1274, 1353, 1441, 1546, 1679, 1880]  # coefficient 0 of each segment, Q2.9


def _unit(r_x):
    """Input codes (Q8.8) -> result codes (Q8.8)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 8, 8, -2048, 2047, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.8
    r_bound = -482  # bound -1.8823830369260466, Q8.8
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -451  # bound -1.7606924696706359, Q8.8
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -416  # bound -1.6263915218323528, Q8.8
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -365  # bound -1.4271842853165257, Q8.8
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -313  # bound -1.2237264731249837, Q8.8
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -286  # bound -1.1158201822501796, Q8.8
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -263  # bound -1.0279089199794553, Q8.8
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -243  # bound -0.9509983710638992, Q8.8
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -226  # bound -0.8813440616894485, Q8.8
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -209  # bound -0.8169274591341182, Q8.8
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -194  # bound -0.7565019243443748, Q8.8
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -179  # bound -0.699228200973224, Q8.8
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -165  # bound -0.6445062792254416, Q8.8
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -152  # bound -0.5918873236152205, Q8.8
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -139  # bound -0.5410234663151944, Q8.8
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -126  # bound -0.49163716938642193, Q8.8
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -114  # bound -0.4435014573586195, Q8.8
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -101  # bound -0.3964266628503874, Q8.8
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -90  # bound -0.3502512267293855, Q8.8
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -78  # bound -0.30483499429349986, Q8.8
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -67  # bound -0.26005437030876294, Q8.8
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -55  # bound -0.21579856427139474, Q8.8
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -44  # bound -0.17196668630250012, Q8.8
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -33  # bound -0.1284654116263874, Q8.8
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -22  # bound -0.08520706013127147, Q8.8
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -11  # bound -0.04210796950626541, Q8.8
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 0  # bound 0.0009129557804573587, Q8.8
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 11  # bound 0.04393557265102037, Q8.8
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 22  # bound 0.08703976081254844, Q8.8
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 33  # bound 0.130306700602934, Q8.8
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 44  # bound 0.17382020013352997, Q8.8
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 56  # bound 0.21766813319590653, Q8.8
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 67  # bound 0.26194410397663836, Q8.8
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 79  # bound 0.30674938035332494, Q8.8
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 90  # bound 0.3521952269997006, Q8.8
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 102  # bound 0.39840587327649807, Q8.8
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 114  # bound 0.44552224706759086, Q8.8
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 126  # bound 0.4937069702987041, Q8.8
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 139  # bound 0.5431510791325218, Q8.8
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 152  # bound 0.5940833784047472, Q8.8
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 166  # bound 0.6467839805805887, Q8.8
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 180  # bound 0.7016042604785386, Q8.8
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 194  # bound 0.7589982696864631, Q8.8
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 210  # bound 0.8195740708872007, Q8.8
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 226  # bound 0.8841838821244933, Q8.8
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 244  # bound 0.9540976903321079, Q8.8
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 264  # bound 1.0313809044858384, Q8.8
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 287  # bound 1.1198942263546834, Q8.8
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 315  # bound 1.2290669285732096, Q8.8
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 370  # bound 1.444680674223593, Q8.8
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 418  # bound 1.6325834964367196, Q8.8
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 452  # bound 1.7660232019657538, Q8.8
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 483  # bound 1.8874170736841689, Q8.8
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 513  # bound 2.0048377062291256, Q8.8
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 543  # bound 2.1223129574548265, Q8.8
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 574  # bound 2.2427806537729613, Q8.8
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 606  # bound 2.3690412999175767, Q8.8
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 641  # bound 2.504351537599798, Q8.8
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 679  # bound 2.6531139998152606, Q8.8
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 722  # bound 2.8220952460371693, Q8.8
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 774  # bound 3.0232060354913943, Q8.8
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 840  # bound 3.281645288850803, Q8.8
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 940  # bound 3.6715267862641916, Q8.8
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
    r_bound = -512  # bound -2.0, Q8.8
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.8
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 1280  # bound 5.0, Q8.8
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.84375), (-1.0, -0.16015625), (0.1234, 0.0703125), (-0.1234, -0.05859375), (3.99, 3.98828125), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5625), (-2.7625594348335563, 0.0), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7578125), (4.95306692733266, 4.95703125), (1.2796293092061584, 1.15234375), (2.7539587318079803, 2.75), (0.523499897585074, 0.3671875), (5.220869085453218, 5.22265625), (3.790242649458385, 3.7890625), (-5.967137997958223, 0.0), (4.288851319050831, 4.29296875), (-5.596973096334428, 0.0), (2.7558653571593297, 2.75390625), (-3.892132552769292, 0.0), (4.3581470681986385, 4.36328125), (0.4975346429891001, 0.34375), (-2.4034573135513826, 0.0), (-0.9277533456280986, -0.16015625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0078125), (1.766274138891001, 1.69921875), (-256.0, 0.0), (255.99609375, 255.99609375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
