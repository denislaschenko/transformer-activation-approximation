"""GELU unit as a PyTorch function, generated from gelu_20b_88a6e7b27f.json.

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

SEG_START64 = [-393216, -210457, -178745, -156615, -137991, -120237, -98917, -73138, -60923, -51144, -42600, -34812, -27525, -20580, -13866, -7296, -799, 5690, 12236, 18908, 25787, 32977, 40623, 48949, 58356, 69762, 87581, 115673, 133626, 151818, 172759, 200993]  # per-segment start, Q8.16
COEFF1 = [-100, -1783, -4441, -7821, -11588, -15297, -16170, -11483, -5200, 2208, 10474, 19407, 28858, 38698, 48812, 59091, 69434, 79739, 89903, 99821, 109379, 118453, 126898, 134539, 141131, 146298, 147211, 143601, 139800, 136291, 133426, 131520]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, -278, -1141, -2641, -4863, -8002, -12979, -19339, -21480, -22256, -21968, -20723, -18565, -15507, -11542, -6649, -791, 6084, 14048, 23201, 33679, 45679, 59498, 75620, 94931, 119494, 159273, 222374, 261712, 300520, 344068, 401552]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -210457  # bound -3.211312370810465, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -178745  # bound -2.7274310658597116, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -156615  # bound -2.3897486957751117, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -137991  # bound -2.105571488680731, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -120237  # bound -1.8346693257098026, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -98917  # bound -1.509347389473758, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -73138  # bound -1.1159951303612663, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -60923  # bound -0.9296041691138386, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -51144  # bound -0.7803999986533534, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -42600  # bound -0.6500250013627528, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -34812  # bound -0.5311875990040203, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -27525  # bound -0.4199997796641534, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -20580  # bound -0.314028748448246, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -13866  # bound -0.21157185828603747, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -7296  # bound -0.11132194843701612, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -799  # bound -0.012186043923295376, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 5690  # bound 0.08682978860224215, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 12236  # bound 0.18670920089471016, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 18908  # bound 0.28851153597037565, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 25787  # bound 0.39347782680425025, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 32977  # bound 0.5031904016731163, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 40623  # bound 0.619856612676491, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 48949  # bound 0.7468979667140639, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 58356  # bound 0.8904389186475479, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 69762  # bound 1.0644813500652035, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 87581  # bound 1.336380840333373, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 115673  # bound 1.7650243771342027, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 133626  # bound 2.0389637295115586, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 151818  # bound 2.3165641411789792, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 172759  # bound 2.636088114457593, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 200993  # bound 3.066916779486337, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 33, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _requant(r_acc, 17, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -393216  # bound -6.0, Q8.16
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


_SELFTEST = [(0.0, 0.00042724609375), (1.0, 0.8422393798828125), (-1.0, -0.1576995849609375), (0.1234, 0.06866455078125), (-0.1234, -0.0552215576171875), (3.99, 3.9898529052734375), (-3.99, -0.00152587890625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5601348876953125), (-2.7625594348335563, -0.0082244873046875), (-5.508317712765663, -0.0003662109375), (-5.801668373657651, -0.000152587890625), (3.75924287040327, 3.75830078125), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1518096923828125), (2.7539587318079803, 2.7450103759765625), (0.523499897585074, 0.3668670654296875), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.789398193359375), (-5.967137997958223, -1.52587890625e-05), (4.288851319050831, 4.288848876953125), (-5.596973096334428, -0.00030517578125), (2.7558653571593297, 2.7469482421875), (-3.892132552769292, -0.0016021728515625), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.343780517578125), (-2.4034573135513826, -0.019683837890625), (-0.9277533456280986, -0.1639556884765625), (-5.660163946254444, -0.0002593994140625), (-4.508600682005232, -0.001129150390625), (2.0474929763235643, 2.0057830810546875), (1.766274138891001, 1.6979522705078125), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
