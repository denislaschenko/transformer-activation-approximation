"""GELU unit as a PyTorch function, generated from gelu_20b_cc4d418b4d.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.15, round_nearest, saturate); the output is a multiple of
2**-15. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START128 = [-98304, -91211, -85296, -80095, -75353, -70901, -66609, -62348, -57951, -53067, -44597, -39064, -35430, -32428, -29785, -27382, -25154, -23058, -21067, -19160, -17322, -15541, -13808, -12115, -10454, -8821, -7210, -5616, -4036, -2464, -899, 664, 2229, 3799, 5378, 6970, 8578, 10208, 11864, 13552, 15279, 17052, 18880, 20776, 22753, 24832, 27038, 29412, 32013, 34949, 38457, 43420, 52238, 57264, 61703, 65971, 70250, 74670, 79360, 84478, 90264, 97131, 105961, 119407]  # per-segment start, Q8.15
COEFF5 = [79, 287, 524, 759, 965, 1117, 1186, 1143, 935, 315, -673, -1416, -1941, -2345, -2652, -2873, -3017, -3091, -3100, -3051, -2947, -2795, -2598, -2363, -2093, -1794, -1471, -1127, -769, -401, -28, 346, 715, 1075, 1420, 1747, 2050, 2324, 2565, 2768, 2927, 3039, 3097, 3096, 3033, 2899, 2690, 2397, 2009, 1505, 816, -191, -884, -1124, -1188, -1133, -992, -792, -560, -321, -107, 50, 111, 1]  # coefficient 5 of each segment, Q2.17
COEFF4 = [-552, -465, -203, 216, 768, 1428, 2165, 2943, 3723, 4524, 4857, 4242, 3444, 2548, 1598, 623, -357, -1324, -2264, -3168, -4024, -4826, -5565, -6237, -6836, -7358, -7800, -8158, -8430, -8614, -8710, -8717, -8634, -8463, -8204, -7859, -7429, -6919, -6331, -5670, -4940, -4147, -3298, -2401, -1465, -501, 478, 1457, 2414, 3326, 4165, 4893, 4515, 3822, 3053, 2274, 1530, 857, 287, -153, -438, -550, -474, -17]  # coefficient 4 of each segment, Q2.17
COEFF3 = [-1450, -1887, -2126, -2120, -1834, -1237, -296, 1030, 2813, 5220, 10083, 13163, 14867, 15965, 16633, 16958, 16995, 16780, 16344, 15712, 14905, 13944, 12845, 11626, 10301, 8887, 7396, 5845, 4245, 2611, 956, -706, -2363, -4001, -5607, -7167, -8667, -10094, -11433, -12669, -13787, -14771, -15601, -16261, -16728, -16978, -16982, -16703, -16091, -15067, -13477, -10795, -5689, -3130, -1266, 124, 1120, 1767, 2098, 2145, 1941, 1531, 976, 83]  # coefficient 3 of each segment, Q2.17
COEFF2 = [-2033, -3122, -4218, -5240, -6110, -6748, -7062, -6932, -6172, -4386, 1529, 7436, 12109, 16353, 20303, 24003, 27471, 30716, 33739, 36540, 39118, 41472, 43599, 45498, 47166, 48602, 49804, 50771, 51502, 51995, 52251, 52269, 52049, 51591, 50896, 49964, 48797, 47396, 45763, 43899, 41806, 39486, 36941, 34173, 31183, 27972, 24538, 20873, 16963, 12767, 8176, 2655, -3973, -5985, -6864, -7074, -6818, -6223, -5382, -4378, -3288, -2193, -1186, -187]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-1566, -2671, -3992, -5493, -7139, -8891, -10708, -12539, -14314, -15914, -16816, -15346, -13189, -10586, -7632, -4384, -883, 2839, 6757, 10848, 15092, 19473, 23973, 28579, 33277, 38052, 42893, 47786, 52721, 57685, 62668, 67656, 72640, 77608, 82548, 87448, 92298, 97084, 101794, 106414, 110932, 115331, 119597, 123712, 127657, 131410, 134946, 138234, 141236, 143896, 146129, 147738, 147198, 145641, 143883, 142056, 140233, 138468, 136804, 135279, 133929, 132789, 131899, 131259]  # coefficient 1 of each segment, Q2.17
COEFF0 = [-531, -981, -1576, -2325, -3236, -4323, -5606, -7117, -8921, -11180, -15476, -18220, -19812, -20907, -21646, -22090, -22271, -22211, -21921, -21411, -20685, -19747, -18599, -17242, -15675, -13898, -11909, -9704, -7280, -4633, -1759, 1350, 4701, 8300, 12159, 16288, 20700, 25410, 30436, 35799, 41527, 47649, 54205, 61244, 68830, 77050, 86020, 95916, 107012, 119794, 135326, 157601, 197368, 219831, 239445, 258068, 276499, 295294, 314987, 336234, 359996, 387936, 423585, 477565]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.15) -> result codes (Q8.15)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 15, 15, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.15
    r_bound = -91211  # bound -2.7835417277478625, Q8.15
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -85296  # bound -2.603026186861457, Q8.15
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -80095  # bound -2.4443097778820837, Q8.15
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -75353  # bound -2.299589515783844, Q8.15
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -70901  # bound -2.1637321905087528, Q8.15
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -66609  # bound -2.0327372057644295, Q8.15
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -62348  # bound -1.902717632144672, Q8.15
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -57951  # bound -1.768534762430451, Q8.15
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -53067  # bound -1.6194882968509532, Q8.15
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -44597  # bound -1.3610022391335779, Q8.15
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -39064  # bound -1.19213103516438, Q8.15
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -35430  # bound -1.081237532930357, Q8.15
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -32428  # bound -0.989622216714302, Q8.15
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -29785  # bound -0.9089720328094099, Q8.15
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -27382  # bound -0.8356452540945823, Q8.15
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -25154  # bound -0.7676310306158712, Q8.15
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -23058  # bound -0.7036686405179886, Q8.15
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -21067  # bound -0.6429003958850765, Q8.15
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -19160  # bound -0.5847075771892293, Q8.15
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -17322  # bound -0.5286238495968504, Q8.15
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -15541  # bound -0.47428476535960556, Q8.15
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -13808  # bound -0.4213971518144109, Q8.15
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -12115  # bound -0.36971893067478556, Q8.15
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -10454  # bound -0.3190455762724147, Q8.15
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -8821  # bound -0.26920056277461113, Q8.15
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -7210  # bound -0.22002844410875705, Q8.15
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -5616  # bound -0.1713895849275195, Q8.15
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -4036  # bound -0.12315618556636346, Q8.15
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -2464  # bound -0.07520893826368016, Q8.15
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -899  # bound -0.027434368625694587, Q8.15
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 664  # bound 0.020277604674265863, Q8.15
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 2229  # bound 0.0680358283027309, Q8.15
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 3799  # bound 0.11595004709952723, Q8.15
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 5378  # bound 0.16413310282196888, Q8.15
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 6970  # bound 0.2127032492653436, Q8.15
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 8578  # bound 0.2617868220104262, Q8.15
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 10208  # bound 0.3115214568272098, Q8.15
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 11864  # bound 0.3620598949206844, Q8.15
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 13552  # bound 0.4135751572884138, Q8.15
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 15279  # bound 0.466267028757926, Q8.15
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 17052  # bound 0.5203711713963971, Q8.15
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 18880  # bound 0.5761720813507456, Q8.15
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 20776  # bound 0.6340217942032595, Q8.15
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 22753  # bound 0.694368839844759, Q8.15
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 24832  # bound 0.7578047158993904, Q8.15
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 27038  # bound 0.825143426899676, Q8.15
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 29412  # bound 0.8975695148333058, Q8.15
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 32013  # bound 0.9769456983057516, Q8.15
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 34949  # bound 1.0665667433947552, Q8.15
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 38457  # bound 1.1736097467928357, Q8.15
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 43420  # bound 1.3250652377281584, Q8.15
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 52238  # bound 1.5941912399732134, Q8.15
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 57264  # bound 1.747554709226716, Q8.15
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 61703  # bound 1.8830225572284403, Q8.15
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 65971  # bound 2.0132801656265245, Q8.15
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 70250  # bound 2.1438704097578625, Q8.15
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 74670  # bound 2.278757426361054, Q8.15
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 79360  # bound 2.4218620393458186, Q8.15
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 84478  # bound 2.578072168776799, Q8.15
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 90264  # bound 2.754643100912269, Q8.15
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 97131  # bound 2.96421622705876, Q8.15
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 105961  # bound 3.2336716930803964, Q8.15
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 119407  # bound 3.644023188572787, Q8.15
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 15, r_const, 15)  # exact subtract
    r_x = _requant(r_x, 15, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_acc = _requant(r_acc, 15, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into output Q8.15
    r_bound = -98304  # bound -3.0, Q8.15
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.15
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 262144  # bound 8.0, Q8.15
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 15, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into output Q8.15
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 15, -8388608, 8388607, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 32768
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.841339111328125), (-1.0, -0.158660888671875), (0.1234, 0.067779541015625), (-0.1234, -0.055633544921875), (3.99, 3.989837646484375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561187744140625), (-2.7625594348335563, -0.007904052734375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7589111328125), (4.95306692733266, 4.953094482421875), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.745880126953125), (0.523499897585074, 0.36627197265625), (5.220869085453218, 5.22088623046875), (3.790242649458385, 3.789947509765625), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.019500732421875), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99996948242188, 255.99996948242188)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
