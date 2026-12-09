"""GELU unit as a PyTorch function, generated from gelu_20b_6c4dda6604.json.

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

SEG_START128 = [-524288, -238880, -211959, -194289, -180550, -168975, -158735, -149355, -140514, -131956, -123419, -114542, -104494, -86860, -76925, -69907, -64033, -58830, -54083, -49669, -45511, -41556, -37764, -34107, -30561, -27108, -23732, -20419, -17160, -13943, -10760, -7602, -4462, -1332, 1795, 4926, 8069, 11230, 14417, 17640, 20907, 24228, 27615, 31081, 34642, 38317, 42131, 46114, 50306, 54763, 59568, 64854, 70858, 78125, 89189, 106132, 115901, 124695, 133216, 141801, 150705, 160189, 170591, 182422]  # per-segment start, Q8.16
COEFF1 = [-15, -474, -1225, -2246, -3497, -4941, -6541, -8262, -10064, -11899, -13707, -15396, -16692, -16003, -14025, -11560, -8719, -5567, -2149, 1500, 5352, 9386, 13579, 17915, 22376, 26947, 31615, 36365, 41184, 46061, 50984, 55940, 60917, 65906, 70893, 75869, 80820, 85737, 90606, 95416, 100155, 104809, 109365, 113808, 118124, 122295, 126303, 130127, 133743, 137124, 140233, 143023, 145425, 147319, 147692, 146231, 144516, 142699, 140865, 139073, 137367, 135788, 134371, 133151]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, -64, -259, -589, -1060, -1677, -2449, -3386, -4500, -5814, -7364, -9221, -11582, -16073, -18499, -20001, -21037, -21729, -22133, -22277, -22182, -21859, -21316, -20558, -19589, -18410, -17022, -15424, -13615, -11594, -9357, -6900, -4219, -1310, 1835, 5221, 8859, 12758, 16928, 21383, 26139, 31215, 36631, 42415, 48599, 55224, 62341, 70016, 78340, 87436, 97491, 108800, 121903, 138029, 162901, 201083, 222880, 242272, 260826, 279279, 298174, 318054, 339606, 363863]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -238880  # bound -3.645019773496758, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -211959  # bound -3.2342308359983116, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -194289  # bound -2.964620660588448, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -180550  # bound -2.7549679953926627, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -168975  # bound -2.5783490444857136, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -158735  # bound -2.4221074909620643, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -149355  # bound -2.278981732698142, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -140514  # bound -2.1440809371471468, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -131956  # bound -2.0134831596520764, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -123419  # bound -1.8832248750759433, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -114542  # bound -1.7477673358873618, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -104494  # bound -1.5944471771283368, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -86860  # bound -1.325372584470476, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -76925  # bound -1.1737814549003207, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -69907  # bound -1.0667013405772245, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -64033  # bound -0.9770601295962684, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -58830  # bound -0.8976704735290107, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -54083  # bound -0.8252345866246092, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -49669  # bound -0.7578882366795183, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -45511  # bound -0.6944461973631264, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -41556  # bound -0.6340940020534875, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -37764  # bound -0.5762399204756828, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -34107  # bound -0.5204352292842984, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -30561  # bound -0.4663277582862863, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -27108  # bound -0.41363293355786557, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -23732  # bound -0.3621150387027019, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -20419  # bound -0.31157421553412656, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -17160  # bound -0.2618374156281946, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -13943  # bound -0.21275185470951302, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -10760  # bound -0.16417988926157942, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -7602  # bound -0.11599515019854822, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = -4462  # bound -0.06807937050324891, Q8.16
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = -1332  # bound -0.020319696698928292, Q8.16
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 1795  # bound 0.027393627280035374, Q8.16
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 4926  # bound 0.07516945837798619, Q8.16
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 8069  # bound 0.12311788552736526, Q8.16
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 11230  # bound 0.17135238898176436, Q8.16
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 14417  # bound 0.2199922788852305, Q8.16
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 17640  # bound 0.26916535812432957, Q8.16
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 20907  # bound 0.31901127266102786, Q8.16
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 24228  # bound 0.3696854567306248, Q8.16
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 27615  # bound 0.4213644449635205, Q8.16
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 31081  # bound 0.47425275368210057, Q8.16
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 34642  # bound 0.5285924587985172, Q8.16
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 38317  # bound 0.5846767158411852, Q8.16
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 42131  # bound 0.6428699782773786, Q8.16
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 46114  # bound 0.7036385223424851, Q8.16
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 50306  # bound 0.7676010565969325, Q8.16
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 54763  # bound 0.8356151889162329, Q8.16
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 59568  # bound 0.9089415371636954, Q8.16
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 64854  # bound 0.989590674951988, Q8.16
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 70858  # bound 1.0812036691152282, Q8.16
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 78125  # bound 1.1920914385031214, Q8.16
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 89189  # bound 1.3609226671655719, Q8.16
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 106132  # bound 1.6194461362964172, Q8.16
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 115901  # bound 1.7685031452197417, Q8.16
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 124695  # bound 1.9026915342821284, Q8.16
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 133216  # bound 2.03271504133849, Q8.16
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 141801  # bound 2.163713296426478, Q8.16
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 150705  # bound 2.2995736291771167, Q8.16
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 160189  # bound 2.444296913834468, Q8.16
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 170591  # bound 2.60301662778862, Q8.16
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 182422  # bound 2.7835361708413484, Q8.16
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q4.15
    r_acc = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 32, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _requant(r_acc, 17, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -524288  # bound -8.0, Q8.16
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


_SELFTEST = [(0.0, 0.0002288818359375), (1.0, 0.8414306640625), (-1.0, -0.158477783203125), (0.1234, 0.0677642822265625), (-0.1234, -0.055511474609375), (3.99, 3.9900054931640625), (-3.99, -0.000457763671875), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, -0.0079498291015625), (-5.508317712765663, -0.000274658203125), (-5.801668373657651, -0.000244140625), (3.75924287040327, 3.759246826171875), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1514892578125), (2.7539587318079803, 2.7457275390625), (0.523499897585074, 0.3663787841796875), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7902374267578125), (-5.967137997958223, -0.0002288818359375), (4.288851319050831, 4.288848876953125), (-5.596973096334428, -0.000274658203125), (2.7558653571593297, 2.7476959228515625), (-3.892132552769292, -0.0004730224609375), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.3438262939453125), (-2.4034573135513826, -0.0196075439453125), (-0.9277533456280986, -0.1637725830078125), (-5.660163946254444, -0.0002593994140625), (-4.508600682005232, -0.000396728515625), (2.0474929763235643, 2.005828857421875), (1.766274138891001, 1.6979827880859375), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
