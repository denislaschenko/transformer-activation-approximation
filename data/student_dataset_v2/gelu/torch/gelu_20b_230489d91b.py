"""GELU unit as a PyTorch function, generated from gelu_20b_230489d91b.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.16, round_nearest, saturate); the output is a multiple of
2**-16. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START128 = [-196608, -182424, -170594, -160192, -150708, -141804, -133219, -124698, -115905, -106137, -89197, -78128, -70861, -64857, -59571, -54766, -50308, -46116, -42134, -38320, -34645, -31083, -27617, -24231, -20910, -17643, -14421, -11233, -8072, -4930, -1799, 1328, 4458, 7598, 10756, 13939, 17155, 20415, 23727, 27103, 30556, 34102, 37759, 41550, 45505, 49662, 54075, 58821, 64023, 69896, 76910, 86834, 104473, 114525, 123403, 131939, 140498, 149337, 158715, 168952, 180523, 194257, 211913, 238800]  # per-segment start, Q8.16
COEFF3 = [-1679, -2029, -2154, -2014, -1576, -810, 322, 1876, 3979, 7617, 11670, 14055, 15453, 16334, 16828, 17007, 16915, 16588, 16052, 15330, 14444, 13412, 12251, 10977, 9606, 8151, 6628, 5051, 3432, 1786, 125, -1536, -3186, -4809, -6394, -7926, -9392, -10777, -12066, -13245, -14298, -15207, -15954, -16520, -16880, -17009, -16874, -16431, -15614, -14308, -12166, -8201, -4362, -2152, -527, 664, 1483, 1968, 2150, 2063, 1744, 1244, 639, 18]  # coefficient 3 of each segment, Q2.17
COEFF2 = [-2003, -3107, -4216, -5250, -6133, -6784, -7114, -7004, -6282, -4777, 1363, 7374, 12075, 16335, 20294, 24001, 27475, 30723, 33749, 36553, 39134, 41489, 43618, 45518, 47188, 48625, 49827, 50795, 51526, 52020, 52276, 52293, 52073, 51615, 50920, 49988, 48820, 47418, 45784, 43918, 41823, 39501, 36954, 34183, 31190, 27974, 24534, 20860, 16937, 12717, 8052, 2223, -4097, -6066, -6923, -7117, -6848, -6240, -5386, -4368, -3262, -2146, -1104, -84]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-1567, -2672, -3992, -5493, -7138, -8890, -10707, -12537, -14310, -15894, -16810, -15345, -13189, -10586, -7632, -4384, -884, 2838, 6756, 10847, 15091, 19472, 23972, 28578, 33275, 38051, 42891, 47785, 52720, 57684, 62666, 67655, 72639, 77606, 82546, 87447, 92296, 97082, 101792, 106413, 110930, 115330, 119596, 123711, 127656, 131409, 134945, 138233, 141235, 143896, 146132, 147761, 147202, 145643, 143885, 142057, 140234, 138469, 136805, 135279, 133928, 132787, 131892, 131197]  # coefficient 1 of each segment, Q2.17
COEFF0 = [-531, -981, -1576, -2325, -3236, -4323, -5605, -7117, -8921, -11180, -15476, -18220, -19812, -20907, -21646, -22090, -22271, -22211, -21921, -21411, -20685, -19747, -18599, -17242, -15676, -13899, -11909, -9704, -7281, -4634, -1759, 1350, 4700, 8299, 12158, 16286, 20698, 25408, 30434, 35798, 41525, 47646, 54202, 61241, 68827, 77046, 86017, 95912, 107007, 119789, 135318, 157587, 197360, 219824, 239438, 258061, 276493, 295287, 314980, 336226, 359986, 387924, 423568, 477542]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -182424  # bound -2.7835714351882324, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -170594  # bound -2.6030530211453855, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -160192  # bound -2.4443350185647965, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -150708  # bound -2.2996139594289313, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -141804  # bound -2.1637564946588377, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -133219  # bound -2.032761979405288, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -124698  # bound -1.90274365747892, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -115905  # bound -1.7685634537513633, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -106137  # bound -1.6195236706656195, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -89197  # bound -1.3610318149458656, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -78128  # bound -1.1921452780800537, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -70861  # bound -1.0812494561297417, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -64857  # bound -0.9896332167117583, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -59571  # bound -0.9089824165438968, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -54766  # bound -0.835655413057386, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -50308  # bound -0.7676410162565165, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -46116  # bound -0.703678548510558, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -42134  # bound -0.64291028953209, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -38320  # bound -0.5847175634422331, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -34645  # bound -0.5286338967380039, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -31083  # bound -0.4742949335151486, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -27617  # bound -0.4214074746671747, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -24231  # bound -0.3697294405297005, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -20910  # bound -0.3190562880230283, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -17643  # bound -0.2692115094157935, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -14421  # bound -0.2200396286071423, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -11233  # bound -0.1714010477480256, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -8072  # bound -0.12316793277100592, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -4930  # bound -0.07522100720421956, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -1799  # bound -0.027446775467290775, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 1328  # bound 0.020264828243441894, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 4458  # bound 0.06802265159061804, Q8.16
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 7598  # bound 0.11593644347603814, Q8.16
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 10756  # bound 0.16411903180524653, Q8.16
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 13939  # bound 0.21268866004660747, Q8.16
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 17155  # bound 0.2617716864604466, Q8.16
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 20415  # bound 0.31150569843789266, Q8.16
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 23727  # bound 0.3620434831203097, Q8.16
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 27103  # bound 0.4135579852781412, Q8.16
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 30556  # bound 0.46624900087858984, Q8.16
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 34102  # bound 0.5203521936772741, Q8.16
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 37759  # bound 0.5761520251558355, Q8.16
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 41550  # bound 0.6340004672825511, Q8.16
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 45505  # bound 0.6943460643565896, Q8.16
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 49662  # bound 0.7577801352738419, Q8.16
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 54075  # bound 0.8251166575323824, Q8.16
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 58821  # bound 0.8975399546508095, Q8.16
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 64023  # bound 0.9769122388294289, Q8.16
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 69896  # bound 1.0665273776509456, Q8.16
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 76910  # bound 1.173559669500604, Q8.16
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 86834  # bound 1.324975763640432, Q8.16
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 104473  # bound 1.5941341221844587, Q8.16
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 114525  # bound 1.7475070482314565, Q8.16
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 123403  # bound 1.882977024052132, Q8.16
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 131939  # bound 2.0132342975043116, Q8.16
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 140498  # bound 2.1438226447815207, Q8.16
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 149337  # bound 2.278706358830313, Q8.16
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 158715  # bound 2.4218059825107545, Q8.16
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 168952  # bound 2.5780087572333783, Q8.16
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 180523  # bound 2.754568468823186, Q8.16
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 194257  # bound 2.96412303706315, Q8.16
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 211913  # bound 3.2335425408144425, Q8.16
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 238800  # bound 3.6437926212905585, Q8.16
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_acc = _requant(r_acc, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -196608  # bound -3.0, Q8.16
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 393216  # bound 6.0, Q8.16
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 16, -16777216, 16777215, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 65536
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 1.52587890625e-05), (1.0, 0.8413543701171875), (-1.0, -0.158660888671875), (0.1234, 0.0677642822265625), (-0.1234, -0.055633544921875), (3.99, 3.9898223876953125), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7589111328125), (4.95306692733266, 4.953094482421875), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.36627197265625), (5.220869085453218, 5.22088623046875), (3.790242649458385, 3.7899169921875), (-5.967137997958223, 0.0), (4.288851319050831, 4.2888031005859375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.3581085205078125), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.1639862060546875), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
