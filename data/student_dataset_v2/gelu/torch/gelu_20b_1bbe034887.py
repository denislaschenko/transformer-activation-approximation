"""GELU unit as a PyTorch function, generated from gelu_20b_1bbe034887.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.17, round_nearest, saturate); the output is a multiple of
2**-17. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START135 = [0, 2381, 4758, 7137, 9518, 11903, 14291, 16684, 19082, 21488, 23900, 26320, 28750, 31190, 33641, 36103, 38579, 41069, 43574, 46096, 48636, 51194, 53773, 56375, 58999, 61649, 64326, 67032, 69769, 72539, 75345, 78190, 81076, 84006, 86985, 90016, 93104, 96253, 99469, 102760, 106131, 109592, 113153, 116826, 120625, 124568, 128677, 132980, 137515, 142333, 147507, 153151, 159462, 166843, 176575, 195171, 205617, 214129, 221805, 229004, 235901, 242601, 249175, 255674]  # per-segment start, Q8.17
COEFF3 = [-633, -1898, -3159, -4416, -5669, -6914, -8152, -9380, -10598, -11802, -12993, -14169, -15327, -16467, -17587, -18685, -19761, -20811, -21835, -22831, -23798, -24733, -25636, -26503, -27334, -28127, -28879, -29590, -30256, -30876, -31448, -31969, -32438, -32851, -33207, -33503, -33735, -33902, -33999, -34023, -33970, -33836, -33617, -33305, -32897, -32382, -31754, -30999, -30104, -29047, -27800, -26315, -24501, -22108, -17987, -13769, -11124, -8980, -7125, -5484, -4019, -2707, -1531, -482]  # coefficient 3 of each segment, Q1.18
COEFF2 = [104588, 104553, 104450, 104278, 104037, 103728, 103350, 102903, 102388, 101805, 101153, 100433, 99645, 98789, 97866, 96874, 95815, 94689, 93496, 92235, 90908, 89514, 88054, 86528, 84936, 83278, 81554, 79766, 77912, 75993, 74010, 71963, 69851, 67675, 65435, 63130, 60763, 58331, 55834, 53273, 50648, 47956, 45198, 42371, 39474, 36505, 33458, 30329, 27109, 23787, 20343, 16746, 12935, 8767, 3666, -3823, -7089, -9246, -10818, -11988, -12851, -13465, -13871, -14097]  # coefficient 2 of each segment, Q1.18
COEFF1 = [131072, 134871, 138662, 142450, 146234, 150014, 153787, 157552, 161309, 165056, 168791, 172514, 176223, 179916, 183593, 187252, 190892, 194511, 198108, 201681, 205229, 208751, 212245, 215710, 219143, 222544, 225910, 229240, 232533, 235786, 238997, 242165, 245287, 248362, 251387, 254360, 257279, 260140, 262942, 265681, 268354, 270958, 273488, 275942, 278314, 280600, 282794, 284888, 286876, 288747, 290489, 292087, 293517, 294742, 295686, 295648, 294778, 293718, 292543, 291291, 289984, 288639, 287269, 285882]  # coefficient 1 of each segment, Q1.18
COEFF0 = [0, 2416, 4896, 7447, 10069, 12764, 15532, 18374, 21291, 24286, 27358, 30509, 33742, 37056, 40455, 43939, 47510, 51171, 54923, 58769, 62711, 66752, 70894, 75140, 79494, 83959, 88539, 93237, 98058, 103007, 108090, 113311, 118678, 124197, 129876, 135724, 141750, 147966, 154385, 161020, 167888, 175009, 182405, 190103, 198136, 206543, 215374, 224694, 234586, 245166, 256600, 269145, 283243, 299809, 321731, 363706, 387237, 406347, 423515, 439548, 454842, 469632, 484074, 498284]  # coefficient 0 of each segment, Q1.18


def _unit(r_x):
    """Input codes (Q8.17) -> result codes (Q8.17)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_bound = 0  # bound 0.0, Q8.17
    m_flip = r_x0 < r_bound  # fold: is the input on the mirrored side?
    r_const = 0  # constant 0.0, Q9.17
    r_x = _sub(r_const, 17, r_x0, 17)  # exact subtract
    r_x = _requant(r_x, 17, 17, -33554432, 33554431, 'round_nearest', 'saturate')  # round/overflow into input Q8.17
    r_x0 = _sel(m_flip, r_x, r_x0)  # select
    r_x = r_x0  # register shift
    r_x = _requant(r_x, 17, 17, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q2.17
    r_bound = 2381  # bound 0.018165946836151064, Q8.17
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = 4758  # bound 0.03630281371260904, Q8.17
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = 7137  # bound 0.05445163553845997, Q8.17
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = 9518  # bound 0.07261842585097016, Q8.17
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = 11903  # bound 0.09080924919677286, Q8.17
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = 14291  # bound 0.10903023762504363, Q8.17
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = 16684  # bound 0.12728760999148742, Q8.17
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = 19082  # bound 0.14558768975517258, Q8.17
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 21488  # bound 0.16393692490165357, Q8.17
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 23900  # bound 0.18234190870807213, Q8.17
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 26320  # bound 0.20080940160507577, Q8.17
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 28750  # bound 0.21934635439699773, Q8.17
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 31190  # bound 0.23795993357911197, Q8.17
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 33641  # bound 0.25665754781822314, Q8.17
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 36103  # bound 0.2754468789781752, Q8.17
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 38579  # bound 0.294335911296182, Q8.17
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 41069  # bound 0.31333296919560577, Q8.17
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 43574  # bound 0.3324467546102668, Q8.17
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 46096  # bound 0.3516863900677329, Q8.17
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 48636  # bound 0.3710614664075548, Q8.17
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 51194  # bound 0.3905820957504354, Q8.17
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 53773  # bound 0.41025897043322673, Q8.17
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 56375  # bound 0.43010343306299575, Q8.17
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 58999  # bound 0.45012754762359386, Q8.17
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 61649  # bound 0.47034419188336624, Q8.17
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 64326  # bound 0.49076715080674155, Q8.17
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 67032  # bound 0.5114112361023168, Q8.17
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 69769  # bound 0.5322924138015078, Q8.17
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 72539  # bound 0.5534279579672158, Q8.17
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 75345  # bound 0.5748366302942765, Q8.17
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 78190  # bound 0.5965388876203108, Q8.17
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 81076  # bound 0.6185571385797449, Q8.17
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 84006  # bound 0.6409160285195907, Q8.17
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 86985  # bound 0.6636428085148283, Q8.17
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 90016  # bound 0.6867677570468012, Q8.17
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 93104  # bound 0.7103247171714095, Q8.17
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 96253  # bound 0.734351746181911, Q8.17
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 99469  # bound 0.7588919313721476, Q8.17
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 102760  # bound 0.7839944266567284, Q8.17
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 106131  # bound 0.8097157699009037, Q8.17
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 109592  # bound 0.8361216118019092, Q8.17
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 113153  # bound 0.863288992447029, Q8.17
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 116826  # bound 0.8913094318326208, Q8.17
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 120625  # bound 0.9202931880424211, Q8.17
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 124568  # bound 0.9503753100011928, Q8.17
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 128677  # bound 0.9817245079494917, Q8.17
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 132980  # bound 1.0145566646868636, Q8.17
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 137515  # bound 1.049156383482202, Q8.17
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 142333  # bound 1.0859134282042442, Q8.17
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 147507  # bound 1.1253893423948245, Q8.17
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 153151  # bound 1.1684524960352811, Q8.17
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 159462  # bound 1.2165971885309166, Q8.17
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 166843  # bound 1.2729121639476193, Q8.17
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 176575  # bound 1.3471572954064317, Q8.17
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 195171  # bound 1.4890386691746926, Q8.17
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 205617  # bound 1.5687349476794727, Q8.17
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 214129  # bound 1.6336751367224502, Q8.17
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 221805  # bound 1.692239838055663, Q8.17
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 229004  # bound 1.747160760183436, Q8.17
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 235901  # bound 1.7997812907938675, Q8.17
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 242601  # bound 1.8509010106696075, Q8.17
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 249175  # bound 1.901056606555882, Q8.17
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 255674  # bound 1.9506414317423348, Q8.17
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START135, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 17, r_const, 17)  # exact subtract
    r_x = _requant(r_x, 17, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q1.18
    r_acc = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 36, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 36, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 36, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_acc = _requant(r_acc, 18, 17, -33554432, 33554431, 'round_nearest', 'saturate')  # round/overflow into output Q8.17
    r_bound = 262144  # bound 2.0, Q8.17
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 17, 17, -33554432, 33554431, 'round_nearest', 'saturate')  # round/overflow into output Q8.17
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_mir = r_x0  # register shift
    r_mir = _sub(r_acc, 17, r_mir, 17)  # exact subtract
    r_mir = _requant(r_mir, 17, 17, -33554432, 33554431, 'round_nearest', 'saturate')  # round/overflow into output Q8.17
    r_acc = _sel(m_flip, r_mir, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 17, -33554432, 33554431, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 131072
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.841339111328125), (-1.0, -0.158660888671875), (0.1234, 0.0677642822265625), (-0.1234, -0.055633544921875), (3.99, 3.9899978637695312), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, 0.0), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7592391967773438), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512374877929688), (2.7539587318079803, 2.7539596557617188), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7902450561523438), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7558670043945312), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358146667480469), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, 0.0), (-0.9277533456280986, -0.16399383544921875), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0474929809570312), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99999237060547, 255.99999237060547)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
