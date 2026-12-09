"""GELU unit as a PyTorch function, generated from gelu_20b_2c2684f207.json.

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

SEG_START135 = [0, 821, 1638, 2456, 3275, 4097, 4921, 5748, 6579, 7414, 8255, 9100, 9952, 10811, 11678, 12553, 13438, 14333, 15239, 16158, 17091, 18038, 19003, 19986, 20990, 22016, 23068, 24148, 25260, 26409, 27599, 28838, 30134, 31497, 32944, 34494, 36182, 38063, 40245, 43039, 48695, 52168, 54924, 57411, 59760, 62032, 64264, 66484, 68712, 70967, 73266, 75626, 78067, 80611, 83284, 86120, 89161, 92465, 96116, 100237, 105034, 110878, 118577, 130583]  # per-segment start, Q8.15
COEFF3 = [-437, -1307, -2171, -3031, -3884, -4729, -5563, -6385, -7193, -7984, -8757, -9510, -10240, -10946, -11626, -12276, -12896, -13483, -14035, -14549, -15022, -15452, -15837, -16173, -16458, -16688, -16859, -16968, -17011, -16982, -16877, -16688, -16408, -16027, -15532, -14905, -14117, -13117, -11779, -9346, -6696, -4985, -3652, -2534, -1576, -752, -49, 546, 1038, 1435, 1740, 1958, 2095, 2153, 2138, 2055, 1910, 1709, 1461, 1175, 866, 551, 255, 1]  # coefficient 3 of each segment, Q2.17
COEFF2 = [52297, 52264, 52166, 52003, 51776, 51484, 51127, 50706, 50220, 49670, 49056, 48377, 47636, 46830, 45962, 45030, 44036, 42979, 41860, 40679, 39437, 38133, 36768, 35342, 33856, 32309, 30702, 29035, 27306, 25517, 23665, 21750, 19770, 17720, 15596, 13388, 11081, 8644, 6006, 2864, -1868, -3973, -5222, -6049, -6591, -6916, -7068, -7076, -6964, -6748, -6445, -6068, -5629, -5140, -4612, -4055, -3481, -2902, -2328, -1774, -1254, -784, -384, -11]  # coefficient 2 of each segment, Q2.17
COEFF1 = [65536, 68156, 70759, 73359, 75955, 78543, 81124, 83695, 86254, 88800, 91332, 93846, 96343, 98819, 101273, 103703, 106107, 108484, 110830, 113145, 115425, 117669, 119874, 122037, 124157, 126229, 128251, 130220, 132133, 133984, 135771, 137488, 139130, 140690, 142161, 143533, 144794, 145926, 146904, 147676, 147835, 147215, 146442, 145587, 144681, 143745, 142792, 141834, 140880, 139936, 139011, 138110, 137238, 136402, 135606, 134856, 134157, 133512, 132929, 132412, 131968, 131602, 131322, 131099]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, 1675, 3406, 5205, 7072, 9009, 11017, 13097, 15252, 17484, 19793, 22183, 24655, 27213, 29859, 32597, 35429, 38359, 41392, 44533, 47786, 51157, 54654, 58283, 62053, 65975, 70059, 74319, 78772, 83436, 88337, 93502, 98972, 104794, 111038, 117799, 125227, 133569, 143322, 155884, 181413, 197051, 209401, 220487, 230890, 240888, 250650, 260291, 269903, 279563, 289346, 299326, 309581, 320203, 331298, 343001, 355483, 368978, 383818, 400504, 419853, 443354, 474238, 522314]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.15) -> result codes (Q8.15)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_bound = 0  # bound 0.0, Q8.15
    m_flip = r_x0 < r_bound  # fold: is the input on the mirrored side?
    r_const = 0  # constant 0.0, Q9.15
    r_x = _sub(r_const, 15, r_x0, 15)  # exact subtract
    r_x = _requant(r_x, 15, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into input Q8.15
    r_x0 = _sel(m_flip, r_x, r_x0)  # select
    r_x = r_x0  # register shift
    r_x = _requant(r_x, 15, 15, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.15
    r_bound = 821  # bound 0.025054882545432308, Q8.15
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = 1638  # bound 0.04998511367286752, Q8.15
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = 2456  # bound 0.07494647772855288, Q8.15
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = 3275  # bound 0.09995470268850232, Q8.15
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = 4097  # bound 0.12502576898677786, Q8.15
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = 4921  # bound 0.15017600324312722, Q8.15
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = 5748  # bound 0.17542215380706228, Q8.15
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = 6579  # bound 0.2007815240234465, Q8.15
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 7414  # bound 0.22627205024595975, Q8.15
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 8255  # bound 0.25191244391248024, Q8.15
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 9100  # bound 0.27772232920905, Q8.15
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 9952  # bound 0.3037223700514661, Q8.15
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 10811  # bound 0.32993446327075804, Q8.15
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 11678  # bound 0.3563819407772813, Q8.15
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 12553  # bound 0.3830897589244494, Q8.15
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 13438  # bound 0.4100848093238289, Q8.15
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 14333  # bound 0.43739619528864376, Q8.15
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 15239  # bound 0.46505558394995455, Q8.15
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 16158  # bound 0.4930977093183761, Q8.15
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 17091  # bound 0.5215608059169655, Q8.15
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 18038  # bound 0.5504873328429017, Q8.15
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 19003  # bound 0.5799247099091607, Q8.15
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 19986  # bound 0.6099263069504649, Q8.15
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 20990  # bound 0.6405526959529318, Q8.15
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 22016  # bound 0.6718732812193808, Q8.15
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 23068  # bound 0.703968196210539, Q8.15
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 24148  # bound 0.7369312210296216, Q8.15
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 25260  # bound 0.7708732756202574, Q8.15
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 26409  # bound 0.8059275027764699, Q8.15
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 27599  # bound 0.842256403590108, Q8.15
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 28838  # bound 0.8800620773229585, Q8.15
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 30134  # bound 0.9196020797455997, Q8.15
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 31497  # bound 0.9612139344286608, Q8.15
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 32944  # bound 1.005356668193036, Q8.15
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 34494  # bound 1.0526854190890067, Q8.15
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 36182  # bound 1.104199656637201, Q8.15
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 38063  # bound 1.1615825731277094, Q8.15
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 40245  # bound 1.2281781330549135, Q8.15
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 43039  # bound 1.3134441548664335, Q8.15
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 48695  # bound 1.4860632314987137, Q8.15
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 52168  # bound 1.592039350630192, Q8.15
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 54924  # bound 1.6761383422137648, Q8.15
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 57411  # bound 1.7520550411740854, Q8.15
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 59760  # bound 1.8237304489778785, Q8.15
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 62032  # bound 1.8930615383318126, Q8.15
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 64264  # bound 1.961196178834165, Q8.15
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 66484  # bound 2.0289420347935896, Q8.15
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 68712  # bound 2.0969381888843466, Q8.15
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 70967  # bound 2.1657427589765996, Q8.15
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 73266  # bound 2.2358862249018676, Q8.15
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 75626  # bound 2.3079105590872935, Q8.15
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 78067  # bound 2.3824044384401897, Q8.15
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 80611  # bound 2.460041370451419, Q8.15
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 83284  # bound 2.5416276649923475, Q8.15
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 86120  # bound 2.6281694949816568, Q8.15
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 89161  # bound 2.7209744185757008, Q8.15
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 92465  # bound 2.821815804143916, Q8.15
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 96116  # bound 2.933218774036715, Q8.15
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 100237  # bound 3.058998467895654, Q8.15
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 105034  # bound 3.2053843744895856, Q8.15
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 110878  # bound 3.383732928866234, Q8.15
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 118577  # bound 3.618688000944807, Q8.15
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 130583  # bound 3.98507755553658, Q8.15
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START135, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 15, r_const, 15)  # exact subtract
    r_x = _requant(r_x, 15, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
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
    r_bound = 262144  # bound 8.0, Q8.15
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 15, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into output Q8.15
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_mir = r_x0  # register shift
    r_mir = _sub(r_acc, 15, r_mir, 15)  # exact subtract
    r_mir = _requant(r_mir, 15, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into output Q8.15
    r_acc = _sel(m_flip, r_mir, r_acc)  # select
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.84136962890625), (-1.0, -0.15863037109375), (0.1234, 0.067779541015625), (-0.1234, -0.055633544921875), (3.99, 3.9898681640625), (-3.99, -0.0001220703125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611572265625), (-2.7625594348335563, -0.007904052734375), (-5.508317712765663, -3.0517578125e-05), (-5.801668373657651, 0.0), (3.75924287040327, 3.758941650390625), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.745880126953125), (0.523499897585074, 0.366302490234375), (5.220869085453218, 5.220855712890625), (3.790242649458385, 3.78997802734375), (-5.967137997958223, -6.103515625e-05), (4.288851319050831, 4.288787841796875), (-5.596973096334428, -3.0517578125e-05), (2.7558653571593297, 2.747802734375), (-3.892132552769292, -0.00018310546875), (4.3581470681986385, 4.35809326171875), (0.4975346429891001, 0.34356689453125), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, -3.0517578125e-05), (-4.508600682005232, -3.0517578125e-05), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99996948242188, 255.99996948242188)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
