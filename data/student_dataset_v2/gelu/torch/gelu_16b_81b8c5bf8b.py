"""GELU unit as a PyTorch function, generated from gelu_16b_81b8c5bf8b.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.12, round_nearest, saturate); the output is a multiple of
2**-12. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

BREAKPOINTS = [-8064, -7936, -7808, -7680, -7552, -7424, -7296, -7168, -7040, -6912, -6784, -6656, -6528, -6400, -6272, -6144, -6016, -5888, -5760, -5632, -5504, -5376, -5248, -5120, -4992, -4864, -4736, -4608, -4480, -4352, -4224, -4096, -3968, -3840, -3712, -3584, -3456, -3328, -3200, -3072, -2944, -2816, -2688, -2560, -2432, -2304, -2176, -2048, -1920, -1792, -1664, -1536, -1408, -1280, -1152, -1024, -896, -768, -640, -512, -384, -256, -128, 0, 128, 256, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048, 2176, 2304, 2432, 2560, 2688, 2816, 2944, 3072, 3200, 3328, 3456, 3584, 3712, 3840, 3968, 4096, 4224, 4352, 4480, 4608, 4736, 4864, 4992, 5120, 5248, 5376, 5504, 5632, 5760, 5888, 6016, 6144, 6272, 6400, 6528, 6656, 6784, 6912, 7040, 7168, 7296, 7424, 7552, 7680, 7808, 7936, 8064, 8192, 8320, 8448, 8576, 8704, 8832, 8960, 9088, 9216, 9344, 9472, 9600, 9728, 9856, 9984, 10112, 10240, 10368, 10496, 10624, 10752, 10880, 11008, 11136, 11264, 11392, 11520, 11648, 11776, 11904, 12032, 12160, 12288, 12416, 12544, 12672, 12800, 12928, 13056, 13184, 13312, 13440, 13568, 13696, 13824, 13952, 14080, 14208, 14336, 14464, 14592, 14720, 14848, 14976, 15104, 15232, 15360, 15488, 15616, 15744, 15872, 16000, 16128, 16256, 16384, 16512, 16640, 16768, 16896, 17024, 17152, 17280, 17408, 17536, 17664, 17792, 17920, 18048, 18176, 18304, 18432, 18560, 18688, 18816, 18944, 19072, 19200, 19328, 19456, 19584, 19712, 19840, 19968, 20096, 20224, 20352, 20480, 20608, 20736, 20864, 20992, 21120, 21248, 21376, 21504, 21632, 21760, 21888, 22016, 22144, 22272, 22400, 22528, 22656, 22784, 22912, 23040, 23168, 23296, 23424, 23552, 23680, 23808, 23936, 24064, 24192, 24320, 24448]  # interior segment boundaries as input codes (frac 12)
COEFF0 = [-192, -203, -215, -227, -240, -253, -266, -280, -294, -309, -324, -339, -354, -370, -386, -402, -419, -435, -451, -468, -484, -501, -517, -533, -549, -564, -579, -593, -607, -620, -633, -644, -655, -665, -673, -681, -687, -691, -694, -696, -696, -694, -690, -684, -677, -667, -655, -640, -623, -604, -582, -557, -529, -499, -466, -430, -391, -349, -304, -256, -205, -150, -93, -32, 32, 99, 170, 243, 320, 400, 483, 569, 658, 750, 845, 942, 1043, 1146, 1252, 1361, 1472, 1585, 1701, 1819, 1939, 2061, 2186, 2312, 2440, 2569, 2700, 2833, 2967, 3102, 3239, 3376, 3515, 3655, 3795, 3936, 4078, 4220, 4363, 4507, 4650, 4794, 4939, 5083, 5227, 5372, 5516, 5661, 5805, 5949, 6093, 6237, 6380, 6524, 6667, 6809, 6951, 7093, 7235, 7376, 7516, 7656, 7796, 7936, 8074, 8213, 8351, 8489, 8626, 8763, 8899, 9035, 9171, 9306, 9441, 9575, 9709, 9843, 9976, 10109, 10242, 10375, 10507, 10639, 10771, 10902, 11033, 11164, 11295, 11426, 11556, 11687, 11817, 11947, 12076, 12206, 12336, 12465, 12594, 12724, 12853, 12982, 13111, 13239, 13368, 13497, 13626, 13754, 13883, 14011, 14140, 14268, 14396, 14525, 14653, 14781, 14909, 15038, 15166, 15294, 15422, 15550, 15678, 15807, 15935, 16063, 16191, 16319, 16447, 16575, 16703, 16831, 16959, 17087, 17215, 17343, 17471, 17599, 17727, 17855, 17983, 18111, 18239, 18367, 18495, 18623, 18751, 18879, 19007, 19135, 19263, 19391, 19519, 19647, 19775, 19903, 20031, 20159, 20287, 20415, 20543, 20671, 20799, 20927, 21055, 21183, 21311, 21439, 21567, 21695, 21823, 21951, 22079, 22207, 22335, 22463, 22591, 22719, 22847, 22975, 23103, 23231, 23359, 23487, 23615, 23743, 23871, 23999, 24127, 24255, 24383, 24511]  # coefficient 0 of each segment, Q3.12


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    seg = torch.bucketize(r_x0, _tab(BREAKPOINTS, dev), right=True)  # segment index (bit slice of the input)
    r_acc = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _requant(r_acc, 12, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into output Q8.12
    r_bound = -8192  # bound -2.0, Q8.12
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.12
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 24576  # bound 6.0, Q8.12
    m_cmp = ~(r_x0 < r_bound)  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 12, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into output Q8.12
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 12, -1048576, 1048575, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 4096
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0078125), (1.0, 0.858154296875), (-1.0, -0.159912109375), (0.1234, 0.059326171875), (-0.1234, -0.050048828125), (3.99, 3.984130859375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5576171875), (-2.7625594348335563, 0.0), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.76513671875), (4.95306692733266, 4.952880859375), (1.2796293092061584, 1.13525390625), (2.7539587318079803, 2.757568359375), (0.523499897585074, 0.359375), (5.220869085453218, 5.234130859375), (3.790242649458385, 3.79638671875), (-5.967137997958223, 0.0), (4.288851319050831, 4.296630859375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.757568359375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.359130859375), (0.4975346429891001, 0.332275390625), (-2.4034573135513826, 0.0), (-0.9277533456280986, -0.164306640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005126953125), (1.766274138891001, 1.697021484375), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
