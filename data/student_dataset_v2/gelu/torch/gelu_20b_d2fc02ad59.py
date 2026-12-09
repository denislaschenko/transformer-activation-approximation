"""GELU unit as a PyTorch function, generated from gelu_20b_d2fc02ad59.json.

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

BREAKPOINTS = [-319488, -311296, -303104, -294912, -286720, -278528, -270336, -262144, -253952, -245760, -237568, -229376, -221184, -212992, -204800, -196608, -188416, -180224, -172032, -163840, -155648, -147456, -139264, -131072, -122880, -114688, -106496, -98304, -90112, -81920, -73728, -65536, -57344, -49152, -40960, -32768, -24576, -16384, -8192, 0, 8192, 16384, 24576, 32768, 40960, 49152, 57344, 65536, 73728, 81920, 90112, 98304, 106496, 114688, 122880, 131072, 139264, 147456, 155648, 163840, 172032, 180224, 188416]  # interior segment boundaries as input codes (frac 16)
SEG_START = [-327680, -319488, -311296, -303104, -294912, -286720, -278528, -270336, -262144, -253952, -245760, -237568, -229376, -221184, -212992, -204800, -196608, -188416, -180224, -172032, -163840, -155648, -147456, -139264, -131072, -122880, -114688, -106496, -98304, -90112, -81920, -73728, -65536, -57344, -49152, -40960, -32768, -24576, -16384, -8192, 0, 8192, 16384, 24576, 32768, 40960, 49152, 57344, 65536, 73728, 81920, 90112, 98304, 106496, 114688, 122880, 131072, 139264, 147456, 155648, 163840, 172032, 180224, 188416]  # segment starts as input codes (frac 16)
COEFF4 = [-5, -8, -12, -19, -29, -44, -64, -91, -127, -173, -228, -291, -361, -429, -489, -526, -525, -466, -329, -93, 257, 728, 1315, 1996, 2730, 3457, 4103, 4579, 4799, 4683, 4174, 3251, 1933, 287, -1575, -3505, -5336, -6896, -8032, -8631, -8631, -8032, -6896, -5336, -3505, -1575, 287, 1933, 3251, 4174, 4683, 4799, 4579, 4103, 3457, 2730, 1996, 1315, 728, 257, -93, -329, -466, -525]  # coefficient 4 of each segment, Q2.17
COEFF3 = [-3, -6, -9, -15, -25, -39, -61, -93, -138, -202, -288, -401, -547, -727, -943, -1188, -1453, -1719, -1955, -2124, -2175, -2051, -1691, -1036, -39, 1327, 3060, 5120, 7421, 9835, 12192, 14295, 15935, 16912, 17062, 16274, 14514, 11832, 8366, 4327, -12, -4350, -8385, -11846, -14521, -16274, -17056, -16901, -15921, -14279, -12176, -9821, -7410, -5112, -3056, -1325, 38, 1033, 1687, 2046, 2170, 2120, 1952, 1716]  # coefficient 3 of each segment, Q2.17
COEFF2 = [-2, -4, -7, -12, -19, -31, -50, -79, -123, -187, -279, -408, -586, -826, -1139, -1538, -2033, -2627, -3315, -4078, -4881, -5671, -6369, -6877, -7075, -6831, -6006, -4472, -2122, 1111, 5235, 10195, 15855, 22004, 28365, 34608, 40374, 45310, 49096, 51477, 52291, 51480, 49100, 45316, 40382, 34616, 28373, 22011, 15860, 10199, 5238, 1111, -2123, -4474, -6009, -6834, -7078, -6880, -6371, -5673, -4883, -4079, -3315, -2627]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-1, -2, -3, -5, -9, -15, -25, -41, -66, -104, -162, -247, -370, -545, -789, -1121, -1566, -2146, -2887, -3810, -4930, -6250, -7758, -9419, -11172, -12921, -14539, -15865, -16708, -16853, -16077, -14164, -10920, -6195, 102, 7980, 17368, 28100, 39928, 52531, 65536, 78541, 91144, 102972, 113704, 123092, 130970, 137267, 141992, 145237, 147149, 147925, 147780, 146937, 145611, 143993, 142244, 140491, 138830, 137322, 136002, 134882, 133959, 133218]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, 0, -1, -1, -2, -3, -6, -10, -17, -27, -43, -69, -107, -163, -246, -364, -531, -761, -1074, -1491, -2035, -2731, -3605, -4677, -5964, -7470, -9189, -11093, -13135, -15241, -17310, -19213, -20795, -21881, -22278, -21790, -20220, -17391, -13150, -7377, 0, 9007, 19618, 31761, 45316, 60130, 76026, 92807, 110277, 128243, 146530, 164983, 183473, 201899, 220187, 238290, 256180, 273851, 291307, 308565, 325645, 342573, 359374, 376071]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    seg = torch.bucketize(r_x0, _tab(BREAKPOINTS, dev), right=True)  # segment index (bit slice of the input)
    t = r_x - _tab(SEG_START, dev)[seg]  # x minus the segment start
    r_x = _requant(t, 16, 16, -65536, 65535, 'truncate', 'wrap')  # low bits, Q0.16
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
    m_cmp = ~(r_x0 < r_bound)  # clamp: input above the upper bound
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.8413543701171875), (-1.0, -0.1586456298828125), (0.1234, 0.0677642822265625), (-0.1234, -0.055633544921875), (3.99, 3.9900054931640625), (-3.99, -0.0001373291015625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611419677734375), (-2.7625594348335563, -0.0079193115234375), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759246826171875), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662872314453125), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7902374267578125), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, -0.0001983642578125), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.0195159912109375), (-0.9277533456280986, -0.1639862060546875), (-5.660163946254444, 0.0), (-4.508600682005232, -1.52587890625e-05), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
