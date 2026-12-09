"""GELU unit as a PyTorch function, generated from gelu_20b_e3c1cda4a6.json.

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

SEG_START64 = [-131072, -115514, -94413, -73422, -62626, -53861, -46173, -39166, -32625, -26417, -20447, -14647, -8961, -3342, 2252, 7863, 13532, 19306, 25238, 31394, 37861, 44763, 52296, 60804, 71066, 86435, 112267, 128095, 143430, 159943, 179458, 206068]  # per-segment start, Q8.16
COEFF3 = [1304, 5572, 11587, 15414, 16740, 16978, 16407, 15194, 13462, 11313, 8840, 6125, 3249, 290, -2677, -5575, -8327, -10855, -13073, -14894, -16217, -16924, -16860, -15780, -12989, -7142, -1912, 600, 1866, 2127, 1575, 481]  # coefficient 3 of each segment, Q2.17
COEFF2 = [-7279, -6674, -1299, 10287, 17965, 24709, 30699, 35972, 40528, 44358, 47453, 49802, 51397, 52234, 52307, 51619, 50170, 47966, 45015, 41324, 36906, 31768, 25908, 19292, 11690, 1934, -5890, -7192, -6720, -5258, -3281, -1147]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-11162, -14350, -16839, -14065, -9417, -3712, 2785, 9911, 17543, 25582, 33942, 42547, 51324, 60206, 69127, 78022, 86825, 95469, 103882, 111991, 119710, 126944, 133575, 139453, 144350, 147776, 146054, 142892, 139634, 136605, 134029, 132082]  # coefficient 1 of each segment, Q2.17
COEFF0 = [-5964, -9007, -14133, -19279, -21247, -22146, -22214, -21545, -20182, -18145, -15438, -12056, -7986, -3206, 2314, 8614, 15746, 23779, 32805, 42949, 54388, 67387, 82372, 100113, 122363, 156688, 214801, 249705, 282753, 317541, 357808, 411794]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -115514  # bound -1.7626033323001908, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -94413  # bound -1.4406218360702723, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -73422  # bound -1.1203340051654753, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -62626  # bound -0.955599190119857, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -53861  # bound -0.8218517864827218, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -46173  # bound -0.7045425004238789, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -39166  # bound -0.5976245114111447, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -32625  # bound -0.49782210853231695, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -26417  # bound -0.40308410080138246, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -20447  # bound -0.3119929042770623, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -14647  # bound -0.22349007345951052, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -8961  # bound -0.1367306047539607, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -3342  # bound -0.0509959150049441, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 2252  # bound 0.034364301890681154, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 7863  # bound 0.11997641514554135, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 13532  # bound 0.2064828221380809, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 19306  # bound 0.29458483947785075, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 25238  # bound 0.3850972889983617, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 31394  # bound 0.47902796554061855, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 37861  # bound 0.577708670559384, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 44763  # bound 0.6830351129779948, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 52296  # bound 0.7979697400489242, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 60804  # bound 0.9277982437850663, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 71066  # bound 1.0843877985399673, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 86435  # bound 1.3188919544968478, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 112267  # bound 1.713065183346699, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 128095  # bound 1.9545793690822706, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 143430  # bound 2.1885606244825926, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 159943  # bound 2.4405379740100663, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 179458  # bound 2.738313355208223, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 206068  # bound 3.1443453738816287, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q2.17
    r_acc = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 34, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 34, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 34, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _requant(r_acc, 17, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -131072  # bound -2.0, Q8.16
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 262144  # bound 4.0, Q8.16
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.8413543701171875), (-1.0, -0.158660888671875), (0.1234, 0.0677642822265625), (-0.1234, -0.055633544921875), (3.99, 3.9898834228515625), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, 0.0), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7589263916015625), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.789947509765625), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.3435821533203125), (-2.4034573135513826, 0.0), (-0.9277533456280986, -0.1639862060546875), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.6979827880859375), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
