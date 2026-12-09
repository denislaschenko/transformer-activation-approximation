"""GELU unit as a PyTorch function, generated from gelu_16b_ed9e792aa7.json.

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

SEG_START128 = [-20480, -14720, -13071, -11972, -11111, -10381, -9732, -9134, -8566, -8011, -7447, -6840, -6043, -5008, -4506, -4104, -3755, -3439, -3148, -2874, -2615, -2367, -2129, -1897, -1673, -1453, -1238, -1026, -816, -609, -404, -199, 5, 209, 414, 619, 826, 1036, 1248, 1464, 1683, 1909, 2140, 2379, 2627, 2887, 3161, 3454, 3771, 4122, 4528, 5037, 6097, 6871, 7475, 8037, 8593, 9162, 9762, 10414, 11149, 12019, 13134, 14830]  # per-segment start, Q8.12
COEFF3 = [-4, -44, -83, -114, -132, -133, -115, -76, -13, 77, 199, 380, 645, 854, 954, 1015, 1050, 1063, 1057, 1035, 999, 951, 891, 822, 745, 660, 568, 472, 371, 266, 160, 52, -57, -165, -271, -376, -476, -573, -664, -749, -826, -895, -954, -1001, -1037, -1058, -1063, -1049, -1013, -950, -848, -632, -368, -193, -72, 17, 78, 116, 133, 131, 113, 81, 42, 1]  # coefficient 3 of each segment, Q2.13
COEFF2 = [5, -24, -79, -148, -220, -291, -355, -406, -438, -445, -415, -332, -120, 386, 702, 984, 1244, 1487, 1715, 1926, 2123, 2305, 2471, 2622, 2757, 2877, 2981, 3070, 3142, 3198, 3238, 3262, 3270, 3261, 3237, 3196, 3139, 3066, 2977, 2872, 2751, 2615, 2463, 2296, 2114, 1916, 1704, 1476, 1232, 970, 686, 351, -129, -332, -416, -444, -437, -403, -352, -287, -216, -143, -74, -7]  # coefficient 2 of each segment, Q2.13
COEFF1 = [-1, -17, -58, -119, -196, -288, -390, -501, -618, -737, -855, -964, -1049, -985, -852, -686, -496, -286, -58, 185, 441, 709, 987, 1275, 1570, 1872, 2180, 2493, 2810, 3131, 3454, 3779, 4104, 4429, 4754, 5077, 5397, 5714, 6027, 6335, 6637, 6932, 7218, 7496, 7764, 8019, 8261, 8488, 8698, 8887, 9051, 9184, 9239, 9152, 9042, 8924, 8804, 8687, 8577, 8475, 8384, 8308, 8247, 8202]  # coefficient 1 of each segment, Q2.13
COEFF0 = [0, -5, -19, -42, -74, -117, -170, -235, -313, -405, -514, -649, -847, -1109, -1222, -1298, -1349, -1379, -1392, -1388, -1368, -1333, -1284, -1220, -1142, -1050, -944, -823, -687, -537, -372, -191, 5, 218, 447, 694, 959, 1242, 1547, 1872, 2220, 2593, 2993, 3423, 3885, 4386, 4931, 5529, 6194, 6949, 7837, 8971, 11362, 13101, 14441, 15675, 16878, 18092, 19357, 20714, 22226, 23997, 26251, 29655]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = -14720  # bound -3.5938576116980285, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -13071  # bound -3.1912251321139578, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -11972  # bound -2.9228837343268195, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -11111  # bound -2.712609143964528, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -10381  # bound -2.5344456005437914, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -9732  # bound -2.375985565221439, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -9134  # bound -2.229965422685867, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -8566  # bound -2.091317577210823, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -8011  # bound -1.9556913570987926, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -7447  # bound -1.818103499075588, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -6840  # bound -1.6698856084299238, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -6043  # bound -1.4752730290847442, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -5008  # bound -1.2226277071862044, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -4506  # bound -1.100147038148742, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -4104  # bound -1.0019878275307192, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -3755  # bound -0.9166549037135227, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -3439  # bound -0.8396047984688407, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -3148  # bound -0.7684444606183979, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -2874  # bound -0.7017152734480899, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -2615  # bound -0.6384432491204595, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -2367  # bound -0.5779351047102423, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -2129  # bound -0.5196731772417156, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -1897  # bound -0.4632559327215129, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -1673  # bound -0.40836191392669413, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -1453  # bound -0.3547266138401647, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -1238  # bound -0.30212693467538115, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -1026  # bound -0.2503703942568999, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -816  # bound -0.19928724284183688, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -609  # bound -0.14872455818049835, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -404  # bound -0.09854173500558394, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -199  # bound -0.04860668550521896, Q8.12
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 5  # bound 0.0012072764416379115, Q8.12
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 209  # bound 0.051024237319396794, Q8.12
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 414  # bound 0.10096834806640177, Q8.12
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 619  # bound 0.15116648881187453, Q8.12
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 826  # bound 0.2017510796763775, Q8.12
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 1036  # bound 0.2528632381557308, Q8.12
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 1248  # bound 0.3046565995051426, Q8.12
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 1464  # bound 0.357301820445612, Q8.12
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 1683  # bound 0.41099272101743567, Q8.12
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 1909  # bound 0.46595410151786987, Q8.12
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 2140  # bound 0.5224528520612987, Q8.12
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 2379  # bound 0.5808136565683045, Q8.12
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 2627  # bound 0.6414427664618232, Q8.12
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 2887  # bound 0.7048646979671996, Q8.12
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 3161  # bound 0.7717833843261778, Q8.12
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 3454  # bound 0.8431905554557486, Q8.12
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 3771  # bound 0.9205765660219332, Q8.12
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 4122  # bound 1.0064001777872977, Q8.12
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 4528  # bound 1.1053739632430517, Q8.12
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 5037  # bound 1.229684724142523, Q8.12
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 6097  # bound 1.488636683734964, Q8.12
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 6871  # bound 1.677574327412043, Q8.12
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 7475  # bound 1.8249253704313613, Q8.12
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 8037  # bound 1.9622701432808927, Q8.12
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 8593  # bound 2.0979397913882, Q8.12
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 9162  # bound 2.2368438231257066, Q8.12
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 9762  # bound 2.383339699077286, Q8.12
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 10414  # bound 2.5425621402668814, Q8.12
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 11149  # bound 2.721935970312565, Q8.12
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 12019  # bound 2.934254548515252, Q8.12
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 13134  # bound 3.206601790771309, Q8.12
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 14830  # bound 3.620488569037011, Q8.12
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 12, r_const, 12)  # exact subtract
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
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
    r_bound = -20480  # bound -5.0, Q8.12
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


_SELFTEST = [(0.0, 0.000244140625), (1.0, 0.84130859375), (-1.0, -0.15869140625), (0.1234, 0.06787109375), (-0.1234, -0.055419921875), (3.99, 3.98974609375), (-3.99, 0.000244140625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561279296875), (-2.7625594348335563, -0.008056640625), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759033203125), (4.95306692733266, 4.953369140625), (1.2796293092061584, 1.151123046875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.366455078125), (5.220869085453218, 5.2216796875), (3.790242649458385, 3.7900390625), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, 0.000244140625), (4.3581470681986385, 4.3583984375), (0.4975346429891001, 0.343505859375), (-2.4034573135513826, -0.019287109375), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00634765625), (1.766274138891001, 1.6982421875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
