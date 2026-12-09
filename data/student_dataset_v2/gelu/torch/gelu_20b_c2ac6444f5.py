"""GELU unit as a PyTorch function, generated from gelu_20b_c2ac6444f5.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.17, round_nearest, saturate); the output is a multiple of
2**-17. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

BREAKPOINTS = [-253952, -245760, -237568, -229376, -221184, -212992, -204800, -196608, -188416, -180224, -172032, -163840, -155648, -147456, -139264, -131072, -122880, -114688, -106496, -98304, -90112, -81920, -73728, -65536, -57344, -49152, -40960, -32768, -24576, -16384, -8192, 0, 8192, 16384, 24576, 32768, 40960, 49152, 57344, 65536, 73728, 81920, 90112, 98304, 106496, 114688, 122880, 131072, 139264, 147456, 155648, 163840, 172032, 180224, 188416, 196608, 204800, 212992, 221184, 229376, 237568, 245760, 253952]  # interior segment boundaries as input codes (frac 17)
COEFF0 = [-6320, -7073, -7881, -8740, -9649, -10602, -11593, -12615, -13659, -14713, -15766, -16802, -17807, -18760, -19645, -20439, -21121, -21666, -22053, -22254, -22247, -22006, -21506, -20724, -19638, -18226, -16469, -14350, -11854, -8969, -5685, -1997, 2099, 6603, 11511, 16818, 22514, 28587, 35022, 41802, 48907, 56318, 64010, 71961, 80145, 88539, 97117, 105855, 114728, 123714, 132791, 141937, 151133, 160361, 169606, 178853, 188088, 197303, 206486, 215631, 224731, 233783, 242782, 251728]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.17) -> result codes (Q8.17)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 17, 17, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q2.17
    seg = torch.bucketize(r_x0, _tab(BREAKPOINTS, dev), right=True)  # segment index (bit slice of the input)
    r_acc = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _requant(r_acc, 17, 17, -33554432, 33554431, 'round_nearest', 'saturate')  # round/overflow into output Q8.17
    r_bound = -262144  # bound -2.0, Q8.17
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.17
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 262144  # bound 2.0, Q8.17
    m_cmp = ~(r_x0 < r_bound)  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 17, 17, -33554432, 33554431, 'round_nearest', 'saturate')  # round/overflow into output Q8.17
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 17, -33554432, 33554431, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 131072
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.01601409912109375), (1.0, 0.87530517578125), (-1.0, -0.16114044189453125), (0.1234, 0.05037689208984375), (-0.1234, -0.04337310791015625), (3.99, 3.9899978637695312), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5753631591796875), (-2.7625594348335563, 0.0), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7592391967773438), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1530532836914062), (2.7539587318079803, 2.7539596557617188), (0.523499897585074, 0.37313079833984375), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7902450561523438), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7558670043945312), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358146667480469), (0.4975346429891001, 0.3189239501953125), (-2.4034573135513826, 0.0), (-0.9277533456280986, -0.1652984619140625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0474929809570312), (1.766274138891001, 1.7145614624023438), (-256.0, 0.0), (255.99999237060547, 255.99999237060547)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
