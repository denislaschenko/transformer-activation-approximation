"""GELU unit as a PyTorch function, generated from gelu_20b_15cbbf2983.json.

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

SEG_START128 = [-262144, -118641, -105068, -96139, -89179, -83299, -78079, -73276, -68722, -64273, -59767, -54931, -48706, -40250, -36185, -32945, -30135, -27600, -25260, -23067, -20989, -19002, -17089, -15237, -13436, -11676, -9950, -8252, -6576, -4917, -3271, -1634, 0, 1634, 3271, 4917, 6576, 8252, 9950, 11675, 13436, 15237, 17089, 19002, 20989, 23067, 25260, 27600, 30135, 32945, 36185, 40250, 48706, 54931, 59767, 64273, 68722, 73276, 78079, 83299, 89179, 96139, 105068, 118640]  # per-segment start, Q8.15
COEFF2 = [-3, -756, -1750, -2881, -4037, -5123, -6052, -6732, -7057, -6889, -5994, -3719, 1699, 8484, 13305, 17665, 21709, 25485, 29008, 32288, 35324, 38117, 40665, 42967, 45019, 46820, 48368, 49660, 50696, 51475, 51994, 52254, 52254, 51994, 51475, 50696, 49660, 48368, 46820, 45019, 42967, 40665, 38117, 35324, 32288, 29008, 25485, 21709, 17665, 13305, 8484, 1699, -3719, -5994, -6888, -7057, -6732, -6052, -5123, -4037, -2881, -1750, -756, -3]  # coefficient 2 of each segment, Q2.17
COEFF1 = [8, -193, -842, -1810, -3043, -4500, -6139, -7920, -9799, -11727, -13640, -15478, -17116, -15948, -13806, -11157, -8116, -4749, -1104, 2784, 6884, 11171, 15624, 20224, 24951, 29789, 34723, 39738, 44819, 49953, 55126, 60325, 65537, 70749, 75948, 81121, 86255, 91336, 96351, 101285, 106124, 110851, 115451, 119904, 124192, 128293, 132182, 135829, 139199, 142247, 144916, 147311, 147963, 146481, 144693, 142788, 140863, 138985, 137204, 135564, 134106, 132868, 131891, 131092]  # coefficient 1 of each segment, Q2.17
COEFF0 = [-2, -71, -283, -644, -1159, -1836, -2683, -3714, -4944, -6405, -8147, -10289, -13358, -17655, -19501, -20735, -21562, -22059, -22268, -22212, -21905, -21358, -20575, -19562, -18320, -16850, -15151, -13222, -11060, -8662, -6022, -3137, 0, 3397, 7063, 11008, 15244, 19784, 24647, 29852, 35422, 41386, 47781, 54650, 62050, 70057, 78772, 88339, 98976, 111046, 125239, 143339, 181459, 209433, 230922, 250685, 269942, 289390, 309632, 331359, 355557, 383914, 419991, 474532]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.15) -> result codes (Q8.15)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 15, 15, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.15
    r_bound = -118641  # bound -3.6206211161340534, Q8.15
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -105068  # bound -3.2064247231809815, Q8.15
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -96139  # bound -2.933937734959622, Q8.15
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -89179  # bound -2.7215239051323756, Q8.15
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -83299  # bound -2.5420713044240593, Q8.15
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -78079  # bound -2.382775155366319, Q8.15
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -73276  # bound -2.236203875897614, Q8.15
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -68722  # bound -2.097215996296186, Q8.15
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -64273  # bound -1.9614443229371195, Q8.15
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -59767  # bound -1.8239588154410267, Q8.15
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -54931  # bound -1.6763628183561976, Q8.15
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -48706  # bound -1.486388060509466, Q8.15
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -40250  # bound -1.2283330150330447, Q8.15
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -36185  # bound -1.1042920210122502, Q8.15
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -32945  # bound -1.0054159589701126, Q8.15
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -30135  # bound -0.9196382783514719, Q8.15
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -27600  # bound -0.8422744834292638, Q8.15
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -25260  # bound -0.7708760961291061, Q8.15
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -23067  # bound -0.703957647262496, Q8.15
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -20989  # bound -0.6405299745650904, Q8.15
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -19002  # bound -0.5798908766660663, Q8.15
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -17089  # bound -0.5215164074007704, Q8.15
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -15237  # bound -0.4650012154411922, Q8.15
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -13436  # bound -0.4100207425402968, Q8.15
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -11676  # bound -0.35630838885609606, Q8.15
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -9950  # bound -0.3036394823719119, Q8.15
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -8252  # bound -0.2518203083745706, Q8.15
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -6576  # bound -0.2006800994274299, Q8.15
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -4917  # bound -0.1500652314111933, Q8.15
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -3271  # bound -0.09983442926716984, Q8.15
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -1634  # bound -0.04985513067165404, Q8.15
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 0  # bound -2.500884215314147e-07, Q8.15
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 1634  # bound 0.04985462986892629, Q8.15
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 3271  # bound 0.09983392657971256, Q8.15
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 4917  # bound 0.15006472555875083, Q8.15
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 6576  # bound 0.20067958898994478, Q8.15
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 8252  # bound 0.2518197919262409, Q8.15
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 9950  # bound 0.3036389582488906, Q8.15
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 11675  # bound 0.3563078553949374, Q8.15
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 13436  # bound 0.4100201974811133, Q8.15
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 15237  # bound 0.46500065639068133, Q8.15
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 17089  # bound 0.5215158315953914, Q8.15
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 19002  # bound 0.5798902801141069, Q8.15
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 20989  # bound 0.6405293531674485, Q8.15
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 23067  # bound 0.7039569944542833, Q8.15
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 25260  # bound 0.7708754038614257, Q8.15
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 27600  # bound 0.8422737401217036, Q8.15
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 30135  # bound 0.9196374645118057, Q8.15
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 32945  # bound 1.005415043741298, Q8.15
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 36185  # bound 1.1042909354575594, Q8.15
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 40250  # bound 1.2283315444844822, Q8.15
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 48706  # bound 1.486385369561889, Q8.15
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 54931  # bound 1.6763612312736669, Q8.15
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 59767  # bound 1.8239574048214837, Q8.15
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 64273  # bound 1.9614429611770976, Q8.15
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 68722  # bound 2.0972146247085712, Q8.15
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 73276  # bound 2.236202450417413, Q8.15
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 78079  # bound 2.382773629956856, Q8.15
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 83299  # bound 2.542069619757091, Q8.15
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 89179  # bound 2.721521967748235, Q8.15
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 96139  # bound 2.9339353673133766, Q8.15
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 105068  # bound 3.2064215114424783, Q8.15
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 118640  # bound 3.620615494906389, Q8.15
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 15, r_const, 15)  # exact subtract
    r_x = _requant(r_x, 15, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q4.15
    r_acc = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 30, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 30, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_acc = _requant(r_acc, 15, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into output Q8.15
    r_bound = -262144  # bound -8.0, Q8.15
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841339111328125), (-1.0, -0.158660888671875), (0.1234, 0.067779541015625), (-0.1234, -0.055633544921875), (3.99, 3.989837646484375), (-3.99, -0.000244140625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611572265625), (-2.7625594348335563, -0.0079345703125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759063720703125), (4.95306692733266, 4.9530029296875), (1.2796293092061584, 1.151275634765625), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.36627197265625), (5.220869085453218, 5.220794677734375), (3.790242649458385, 3.790069580078125), (-5.967137997958223, 0.0), (4.288851319050831, 4.288726806640625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747772216796875), (-3.892132552769292, -0.000244140625), (4.3581470681986385, 4.3580322265625), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0), (-4.508600682005232, -9.1552734375e-05), (2.0474929763235643, 2.005889892578125), (1.766274138891001, 1.69793701171875), (-256.0, 0.0), (255.99996948242188, 255.99996948242188)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
