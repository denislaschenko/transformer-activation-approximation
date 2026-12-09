"""GELU unit as a PyTorch function, generated from gelu_20b_d8bb0396b7.json.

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

SEG_START128 = [-327680, -237059, -210926, -193539, -179946, -168460, -158278, -148937, -140122, -131577, -123041, -114144, -104012, -86299, -76606, -69657, -63819, -58641, -53912, -49513, -45367, -41421, -37638, -33988, -30448, -27000, -23628, -20321, -17065, -13852, -10672, -7517, -4380, -1253, 1872, 5000, 8140, 11300, 14485, 17706, 20971, 24291, 27676, 31141, 34701, 38375, 42188, 46170, 50362, 54820, 59626, 64914, 70922, 78200, 89342, 106213, 115961, 124745, 133259, 141838, 150736, 160215, 170611, 182435]  # per-segment start, Q8.16
COEFF4 = [-53, -371, -520, -490, -282, 88, 599, 1225, 1936, 2699, 3473, 4205, 4774, 4448, 3697, 2830, 1897, 930, -47, -1017, -1966, -2880, -3751, -4569, -5328, -6021, -6643, -7189, -7656, -8041, -8340, -8553, -8678, -8713, -8660, -8518, -8288, -7971, -7570, -7087, -6526, -5889, -5183, -4412, -3582, -2702, -1780, -827, 146, 1123, 2086, 3009, 3857, 4580, 4728, 4067, 3322, 2546, 1790, 1093, 488, 3, -336, -510]  # coefficient 4 of each segment, Q2.17
COEFF3 = [75, -375, -996, -1560, -1973, -2174, -2121, -1781, -1123, -115, 1290, 3172, 5766, 10962, 13584, 15147, 16151, 16748, 17014, 16999, 16739, 16264, 15597, 14760, 13771, 12648, 11408, 10065, 8635, 7132, 5570, 3963, 2324, 666, -997, -2652, -4286, -5885, -7436, -8926, -10340, -11663, -12882, -13979, -14940, -15745, -16376, -16811, -17024, -16987, -16661, -15992, -14894, -13194, -10021, -5175, -2758, -979, 343, 1279, 1871, 2151, 2149, 1899]  # coefficient 3 of each segment, Q2.17
COEFF2 = [-42, -423, -1232, -2244, -3339, -4425, -5422, -6253, -6836, -7074, -6840, -5927, -3847, 2920, 8365, 12933, 17114, 21011, 24665, 28089, 31290, 34269, 37028, 39563, 41874, 43959, 45815, 47440, 48833, 49993, 50917, 51605, 52057, 52271, 52248, 51986, 51488, 50753, 49782, 48576, 47137, 45466, 43565, 41435, 39080, 36500, 33698, 30674, 27430, 23961, 20261, 16312, 12068, 7395, 1459, -4408, -6181, -6936, -7063, -6748, -6109, -5239, -4217, -3122]  # coefficient 2 of each segment, Q2.17
COEFF1 = [4, -253, -863, -1766, -2915, -4274, -5805, -7473, -9240, -11062, -12887, -14638, -16181, -16620, -14979, -12729, -10057, -7046, -3751, -210, 3548, 7496, 11613, 15880, 20280, 24798, 29417, 34126, 38910, 43757, 48655, 53592, 58557, 63537, 68522, 73500, 78460, 83390, 88279, 93115, 97885, 102577, 107178, 111673, 116048, 120287, 124372, 128284, 132001, 135496, 138738, 141687, 144284, 146434, 147895, 146976, 145374, 143601, 141772, 139956, 138205, 136561, 135062, 133742]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, -71, -272, -609, -1086, -1711, -2490, -3433, -4555, -5878, -7438, -9310, -11700, -16216, -18572, -20050, -21070, -21750, -22143, -22278, -22175, -21844, -21294, -20530, -19554, -18369, -16976, -15373, -13559, -11533, -9292, -6831, -4147, -1234, 1914, 5304, 8945, 12846, 17019, 21477, 26235, 31313, 36732, 42518, 48704, 55331, 62450, 70127, 78453, 87553, 97613, 108930, 122045, 138197, 163246, 201264, 223014, 242382, 260919, 279358, 298240, 318108, 339648, 363890]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -237059  # bound -3.617226663988732, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -210926  # bound -3.2184691428011454, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -193539  # bound -2.953177994960374, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -179946  # bound -2.7457589845710193, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -168460  # bound -2.570492053805591, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -158278  # bound -2.4151354007584978, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -148937  # bound -2.272605077619833, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -140122  # bound -2.13809227236219, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -131577  # bound -2.007704853899277, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -123041  # bound -1.8774603397553158, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -114144  # bound -1.74169880068568, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -104012  # bound -1.5871004563036524, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -86299  # bound -1.3168197536750719, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -76606  # bound -1.168916640353312, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -69657  # bound -1.0628765674956937, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -63819  # bound -0.9738059940933043, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -58641  # bound -0.8947962388091117, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -53912  # bound -0.8226387945163773, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -49513  # bound -0.7555090199811794, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -45367  # bound -0.6922421765044453, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -41421  # bound -0.6320359055115968, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -37638  # bound -0.5743059686930753, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -33988  # bound -0.5186087498815947, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -30448  # bound -0.46459557906163473, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -27000  # bound -0.4119844692355452, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -23628  # bound -0.36054154214996914, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -20321  # bound -0.31006840127405777, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -17065  # bound -0.26039315933655516, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -13852  # bound -0.21136388193784092, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -10672  # bound -0.16284364415384142, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -7517  # bound -0.11470664651643515, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = -4380  # bound -0.06683509154466746, Q8.16
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = -1253  # bound -0.0191165119565463, Q8.16
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 1872  # bound 0.02855853649269675, Q8.16
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 5000  # bound 0.0762986516195472, Q8.16
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 8140  # bound 0.12421370628021729, Q8.16
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 11300  # bound 0.1724170208270745, Q8.16
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 14485  # bound 0.22102776425172502, Q8.16
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 17706  # bound 0.2701736633749014, Q8.16
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 20971  # bound 0.3199942836922233, Q8.16
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 24291  # bound 0.37064507198638247, Q8.16
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 27676  # bound 0.4223025738260402, Q8.16
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 31141  # bound 0.47517143678852114, Q8.16
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 34701  # bound 0.529493879513708, Q8.16
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 38375  # bound 0.5855633959153647, Q8.16
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 42188  # bound 0.6437447826286429, Q8.16
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 46170  # bound 0.7045051883724883, Q8.16
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 50362  # bound 0.7684643727023505, Q8.16
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 54820  # bound 0.8364820085882275, Q8.16
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 59626  # bound 0.909822226715742, Q8.16
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 64914  # bound 0.9905032971681801, Q8.16
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 70922  # bound 1.0821844025253327, Q8.16
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 78200  # bound 1.1932413931008847, Q8.16
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 89342  # bound 1.3632554546981546, Q8.16
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 106213  # bound 1.620676752360287, Q8.16
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 115961  # bound 1.769429420048895, Q8.16
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 124745  # bound 1.9034599757470643, Q8.16
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 133259  # bound 2.0333716765378007, Q8.16
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 141838  # bound 2.1642778813709422, Q8.16
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 150736  # bound 2.300054345601087, Q8.16
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 160215  # bound 2.4446944066589076, Q8.16
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 170611  # bound 2.6033240986354995, Q8.16
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 182435  # bound 2.7837360348035296, Q8.16
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 33, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 33, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 33, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 33, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _requant(r_acc, 17, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -327680  # bound -5.0, Q8.16
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 196608  # bound 3.0, Q8.16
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.841339111328125), (-1.0, -0.1586456298828125), (0.1234, 0.0677642822265625), (-0.1234, -0.055633544921875), (3.99, 3.9900054931640625), (-3.99, -0.0001220703125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759246826171875), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7902374267578125), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, -0.00018310546875), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.1639862060546875), (-5.660163946254444, 0.0), (-4.508600682005232, -1.52587890625e-05), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
