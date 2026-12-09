"""GELU unit as a PyTorch function, generated from gelu_20b_9872eeae6f.json.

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

SEG_START64 = [-524288, -210172, -178379, -156173, -137457, -119549, -97437, -72380, -60276, -50526, -41983, -34182, -26875, -19903, -13155, -6546, -3, 6540, 13149, 19897, 26868, 34175, 41975, 50517, 60266, 72367, 97406, 119532, 137441, 156156, 178356, 210134]  # per-segment start, Q8.16
COEFF1 = [-59, -1806, -4497, -7916, -11718, -15447, -16068, -11163, -4752, 2781, 11168, 20220, 29785, 39733, 49948, 60319, 70743, 81115, 91330, 101278, 110844, 119896, 128284, 135817, 142230, 147138, 146522, 142794, 138991, 135572, 132880, 131173]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, -282, -1158, -2682, -4942, -8144, -13356, -19500, -21561, -22268, -21906, -20576, -18322, -15153, -11062, -6025, -3, 7060, 15240, 24643, 35417, 47776, 62045, 78767, 98970, 125232, 181447, 230917, 269937, 309628, 355553, 419986]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -210172  # bound -3.206965442628311, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -178379  # bound -2.7218416625468542, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -156173  # bound -2.3830182732656073, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -137457  # bound -2.097428107300651, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -119549  # bound -1.824169877158647, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -97437  # bound -1.4867727092815333, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -72380  # bound -1.104436894471199, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -60276  # bound -0.9197434073633187, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -50526  # bound -0.7709623099157095, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -41983  # bound -0.6406044885853277, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -34182  # bound -0.52158275936013, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -26875  # bound -0.4100810067080539, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -19903  # bound -0.3036949642815721, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -13155  # bound -0.20073168791154655, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -6546  # bound -0.0998828666469199, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -3  # bound -4.6085512777624144e-05, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 6540  # bound 0.09979022597521682, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 13149  # bound 0.2006376668791733, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 19897  # bound 0.3035983890009177, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 26868  # bound 0.40998046303265556, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 34175  # bound 0.521476644993252, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 41975  # bound 0.6404899644518669, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 50517  # bound 0.7708347165457059, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 60266  # bound 0.9195934509878708, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 72367  # bound 1.1042368525362432, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 97406  # bound 1.4862942869791878, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 119532  # bound 1.8239176159309658, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 137441  # bound 2.0971826425746753, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 156156  # bound 2.3827453589188914, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 178356  # bound 2.7214948042490756, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 210134  # bound 3.2063902165095355, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q4.15
    r_acc = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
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


_SELFTEST = [(0.0, 1.52587890625e-05), (1.0, 0.84234619140625), (-1.0, -0.1576690673828125), (0.1234, 0.0684814453125), (-0.1234, -0.054931640625), (3.99, 3.9884796142578125), (-3.99, -0.00177001953125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5601348876953125), (-2.7625594348335563, -0.008270263671875), (-5.508317712765663, -0.0010986328125), (-5.801668373657651, -0.0009765625), (3.75924287040327, 3.7575225830078125), (4.95306692733266, 4.9522705078125), (1.2796293092061584, 1.1523590087890625), (2.7539587318079803, 2.745574951171875), (0.523499897585074, 0.3663787841796875), (5.220869085453218, 5.220306396484375), (3.790242649458385, 3.7885589599609375), (-5.967137997958223, -0.0009002685546875), (4.288851319050831, 4.28753662109375), (-5.596973096334428, -0.001068115234375), (2.7558653571593297, 2.74749755859375), (-3.892132552769292, -0.0018157958984375), (4.3581470681986385, 4.356903076171875), (0.4975346429891001, 0.3442535400390625), (-2.4034573135513826, -0.0197601318359375), (-0.9277533456280986, -0.163818359375), (-5.660163946254444, -0.00103759765625), (-4.508600682005232, -0.0015411376953125), (2.0474929763235643, 2.0053253173828125), (1.766274138891001, 1.6973419189453125), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
