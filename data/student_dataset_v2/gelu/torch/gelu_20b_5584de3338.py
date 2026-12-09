"""GELU unit as a PyTorch function, generated from gelu_20b_5584de3338.json.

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

SEG_START128 = [-524288, -237309, -210168, -192314, -178397, -166640, -156204, -146602, -137499, -128607, -119606, -109950, -97574, -80596, -72447, -65960, -60335, -55263, -50583, -46197, -42040, -38067, -34242, -30539, -26937, -23418, -19968, -16574, -13224, -9909, -6619, -3346, -81, 3184, 6456, 9745, 13059, 16407, 19799, 23246, 26761, 30358, 34056, 37874, 41839, 45986, 50359, 55023, 60072, 65664, 72097, 80123, 96681, 109436, 119150, 128167, 137056, 146142, 155712, 166097, 177773, 191553, 209140, 235526]  # per-segment start, Q8.16
COEFF4 = [-2, -374, -524, -476, -237, 176, 738, 1418, 2182, 2989, 3788, 4513, 4758, 4056, 3194, 2240, 1239, 219, -798, -1794, -2756, -3671, -4530, -5325, -6048, -6692, -7254, -7729, -8114, -8405, -8601, -8701, -8703, -8608, -8417, -8130, -7751, -7280, -6722, -6081, -5363, -4571, -3715, -2803, -1843, -848, 168, 1189, 2192, 3148, 4016, 4744, 4546, 3826, 3029, 2221, 1455, 769, 201, -221, -469, -526, -386, -54]  # coefficient 4 of each segment, Q2.17
COEFF3 = [12, -367, -1018, -1602, -2014, -2188, -2078, -1647, -860, 323, 1962, 4186, 7651, 12555, 14565, 15824, 16590, 16970, 17030, 16813, 16356, 15685, 14826, 13800, 12628, 11327, 9916, 8412, 6830, 5187, 3497, 1778, 42, -1693, -3414, -5105, -6751, -8337, -9846, -11262, -12568, -13747, -14781, -15649, -16330, -16799, -17028, -16983, -16621, -15878, -14649, -12711, -7855, -4325, -2060, -394, 810, 1615, 2062, 2185, 2021, 1614, 1019, 223]  # coefficient 3 of each segment, Q2.17
COEFF2 = [-24, -419, -1267, -2331, -3478, -4604, -5618, -6432, -6949, -7054, -6577, -5210, -1872, 5983, 11039, 15550, 19721, 23616, 27256, 30653, 33807, 36721, 39391, 41817, 43995, 45924, 47601, 49025, 50193, 51105, 51759, 52154, 52290, 52167, 51785, 51144, 50245, 49089, 47678, 46014, 44097, 41931, 39518, 36860, 33959, 30816, 27432, 23804, 19923, 15766, 11276, 6263, -1556, -5115, -6539, -7050, -6970, -6470, -5668, -4661, -3538, -2388, -1310, -352]  # coefficient 2 of each segment, Q2.17
COEFF1 = [15, -250, -892, -1851, -3077, -4524, -6154, -7925, -9792, -11703, -13592, -15354, -16752, -15851, -13750, -11124, -8099, -4746, -1113, 2763, 6852, 11130, 15573, 20163, 24882, 29711, 34637, 39644, 44717, 49844, 55009, 60202, 65407, 70612, 75805, 80973, 86101, 91178, 96188, 101118, 105953, 110677, 115274, 119726, 124012, 128111, 131998, 135644, 139012, 142054, 144702, 146834, 147871, 146507, 144755, 142870, 140958, 139088, 137311, 135673, 134215, 132978, 132004, 131329]  # coefficient 1 of each segment, Q2.17
COEFF0 = [-1, -70, -282, -643, -1157, -1833, -2679, -3707, -4936, -6394, -8132, -10270, -13321, -17632, -19485, -20724, -21554, -22055, -22267, -22215, -21912, -21368, -20591, -19582, -18346, -16881, -15188, -13265, -11109, -8718, -6086, -3210, -81, 3307, 6963, 10897, 15121, 19650, 24499, 29689, 35243, 41190, 47565, 54413, 61788, 69766, 78447, 87973, 98558, 110555, 124635, 142500, 179811, 208482, 230073, 249861, 269109, 288521, 308698, 330323, 354359, 382443, 417983, 470977]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -237309  # bound -3.6210432680967917, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -210168  # bound -3.206914784222341, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -192314  # bound -2.934482272373742, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -178397  # bound -2.7221200416795712, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -166640  # bound -2.542720028481483, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -156204  # bound -2.383480741397917, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -146602  # bound -2.236973878852901, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -137499  # bound -2.0980631962333924, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -128607  # bound -1.9623909214990376, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -119606  # bound -1.825048662118215, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -109950  # bound -1.6777108245461991, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -97574  # bound -1.4888613136114035, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -80596  # bound -1.229801707749849, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -72447  # bound -1.1054588653545196, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -65960  # bound -1.0064706026634063, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -60335  # bound -0.9206381160234159, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -55263  # bound -0.8432458392586084, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -50583  # bound -0.7718340142568776, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -46197  # bound -0.7049115526552093, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -42040  # bound -0.6414866385901836, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -38067  # bound -0.5808550655512476, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -34242  # bound -0.522492107366451, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -30539  # bound -0.4659914832473378, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -26937  # bound -0.4110285087887016, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -23418  # bound -0.35733617680727814, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -19968  # bound -0.3046896834308876, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -16574  # bound -0.252895202404531, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -13224  # bound -0.20178202060786013, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -9909  # bound -0.1511965297664326, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -6619  # bound -0.1009975680575188, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -3346  # bound -0.051052719824158335, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = -81  # bound -0.001235098575938859, Q8.16
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 3184  # bound 0.04857945479041162, Q8.16
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 6456  # bound 0.09851503348380157, Q8.16
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 9745  # bound 0.14869832596262378, Q8.16
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 13059  # bound 0.19926140152433253, Q8.16
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 16407  # bound 0.2503449059286924, Q8.16
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 19799  # bound 0.3021017235685205, Q8.16
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 23246  # bound 0.354701589121504, Q8.16
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 26761  # bound 0.4083370284473369, Q8.16
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 30358  # bound 0.46323112853666354, Q8.16
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 34056  # bound 0.5196483120883607, Q8.16
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 37874  # bound 0.5779101260164116, Q8.16
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 41839  # bound 0.6384179964572813, Q8.16
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 45986  # bound 0.7016895480480597, Q8.16
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 50359  # bound 0.7684180713962917, Q8.16
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 55023  # bound 0.8395774190104729, Q8.16
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 60072  # bound 0.9166260278662403, Q8.16
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 65664  # bound 1.0019564862545938, Q8.16
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 72097  # bound 1.1001112917865414, Q8.16
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 80123  # bound 1.2225814864473417, Q8.16
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 96681  # bound 1.4752285901579933, Q8.16
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 109436  # bound 1.6698630684670865, Q8.16
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 119150  # bound 1.8180853822503258, Q8.16
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 128167  # bound 1.9556756180014552, Q8.16
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 137056  # bound 2.0913034688395764, Q8.16
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 146142  # bound 2.229952551707232, Q8.16
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 155712  # bound 2.3759737132113425, Q8.16
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 166097  # bound 2.534434644447921, Q8.16
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 177773  # bound 2.7125988973114445, Q8.16
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 191553  # bound 2.922874195221493, Q8.16
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 209140  # bound 3.191216042232625, Q8.16
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 235526  # bound 3.5938487324220767, Q8.16
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q4.15
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 16, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.16
    r_acc = _requant(r_acc, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -524288  # bound -8.0, Q8.16
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 327680  # bound 5.0, Q8.16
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


_SELFTEST = [(0.0, 1.52587890625e-05), (1.0, 0.841339111328125), (-1.0, -0.158660888671875), (0.1234, 0.067779541015625), (-0.1234, -0.055633544921875), (3.99, 3.9899139404296875), (-3.99, -0.00048828125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0001068115234375), (-5.801668373657651, 3.0517578125e-05), (3.75924287040327, 3.758941650390625), (4.95306692733266, 4.9530792236328125), (1.2796293092061584, 1.1512603759765625), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.78997802734375), (-5.967137997958223, 0.0), (4.288851319050831, 4.2888336181640625), (-5.596973096334428, 0.0001068115234375), (2.7558653571593297, 2.7478179931640625), (-3.892132552769292, -0.0005035400390625), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 3.0517578125e-05), (-4.508600682005232, 4.57763671875e-05), (2.0474929763235643, 2.0059356689453125), (1.766274138891001, 1.697998046875), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
