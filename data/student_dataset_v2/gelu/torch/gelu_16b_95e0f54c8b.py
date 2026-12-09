"""GELU unit as a PyTorch function, generated from gelu_16b_95e0f54c8b.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.11, round_nearest, saturate); the output is a multiple of
2**-11. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

BREAKPOINTS = [-6080, -6016, -5952, -5888, -5824, -5760, -5696, -5632, -5568, -5504, -5440, -5376, -5312, -5248, -5184, -5120, -5056, -4992, -4928, -4864, -4800, -4736, -4672, -4608, -4544, -4480, -4416, -4352, -4288, -4224, -4160, -4096, -4032, -3968, -3904, -3840, -3776, -3712, -3648, -3584, -3520, -3456, -3392, -3328, -3264, -3200, -3136, -3072, -3008, -2944, -2880, -2816, -2752, -2688, -2624, -2560, -2496, -2432, -2368, -2304, -2240, -2176, -2112, -2048, -1984, -1920, -1856, -1792, -1728, -1664, -1600, -1536, -1472, -1408, -1344, -1280, -1216, -1152, -1088, -1024, -960, -896, -832, -768, -704, -640, -576, -512, -448, -384, -320, -256, -192, -128, -64, 0, 64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1088, 1152, 1216, 1280, 1344, 1408, 1472, 1536, 1600, 1664, 1728, 1792, 1856, 1920, 1984, 2048, 2112, 2176, 2240, 2304, 2368, 2432, 2496, 2560, 2624, 2688, 2752, 2816, 2880, 2944, 3008, 3072, 3136, 3200, 3264, 3328, 3392, 3456, 3520, 3584, 3648, 3712, 3776, 3840, 3904, 3968, 4032, 4096, 4160, 4224, 4288, 4352, 4416, 4480, 4544, 4608, 4672, 4736, 4800, 4864, 4928, 4992, 5056, 5120, 5184, 5248, 5312, 5376, 5440, 5504, 5568, 5632, 5696, 5760, 5824, 5888, 5952, 6016, 6080, 6144, 6208, 6272, 6336, 6400, 6464, 6528, 6592, 6656, 6720, 6784, 6848, 6912, 6976, 7040, 7104, 7168, 7232, 7296, 7360, 7424, 7488, 7552, 7616, 7680, 7744, 7808, 7872, 7936, 8000, 8064, 8128, 8192, 8256, 8320, 8384, 8448, 8512, 8576, 8640, 8704, 8768, 8832, 8896, 8960, 9024, 9088, 9152, 9216, 9280, 9344, 9408, 9472, 9536, 9600, 9664, 9728, 9792, 9856, 9920, 9984, 10048, 10112, 10176, 10240, 10304, 10368, 10432, 10496, 10560, 10624, 10688, 10752, 10816, 10880, 10944, 11008, 11072, 11136, 11200, 11264, 11328, 11392, 11456, 11520, 11584, 11648, 11712, 11776, 11840, 11904, 11968, 12032, 12096, 12160, 12224, 12288, 12352, 12416, 12480, 12544, 12608, 12672, 12736, 12800, 12864, 12928, 12992, 13056, 13120, 13184, 13248, 13312, 13376, 13440, 13504, 13568, 13632, 13696, 13760, 13824, 13888, 13952, 14016, 14080, 14144, 14208, 14272, 14336, 14400, 14464, 14528, 14592, 14656, 14720, 14784, 14848, 14912, 14976, 15040, 15104, 15168, 15232, 15296, 15360, 15424, 15488, 15552, 15616, 15680, 15744, 15808, 15872, 15936, 16000, 16064, 16128, 16192, 16256, 16320]  # interior segment boundaries as input codes (frac 11)
COEFF0 = [-9, -10, -10, -11, -12, -14, -15, -16, -17, -19, -21, -22, -24, -26, -28, -31, -33, -36, -38, -41, -44, -47, -51, -54, -58, -62, -66, -71, -75, -80, -85, -90, -96, -102, -107, -114, -120, -126, -133, -140, -147, -154, -162, -169, -177, -185, -193, -201, -209, -217, -226, -234, -242, -250, -258, -266, -274, -282, -289, -297, -304, -310, -316, -322, -327, -332, -337, -340, -343, -346, -347, -348, -348, -347, -345, -342, -338, -333, -327, -320, -312, -302, -291, -278, -265, -250, -233, -215, -196, -175, -152, -128, -102, -75, -46, -16, 16, 50, 85, 122, 160, 200, 241, 284, 329, 375, 422, 471, 521, 573, 626, 680, 736, 792, 850, 909, 969, 1030, 1093, 1156, 1220, 1284, 1350, 1416, 1483, 1551, 1619, 1688, 1757, 1827, 1897, 1968, 2039, 2110, 2181, 2253, 2325, 2397, 2469, 2541, 2613, 2686, 2758, 2830, 2902, 2974, 3046, 3118, 3190, 3262, 3333, 3404, 3475, 3546, 3617, 3688, 3758, 3828, 3898, 3968, 4037, 4106, 4175, 4244, 4313, 4381, 4449, 4517, 4585, 4653, 4720, 4787, 4854, 4921, 4988, 5054, 5121, 5187, 5253, 5319, 5385, 5451, 5516, 5582, 5647, 5713, 5778, 5843, 5908, 5973, 6038, 6103, 6168, 6232, 6297, 6362, 6426, 6491, 6555, 6619, 6684, 6748, 6813, 6877, 6941, 7005, 7070, 7134, 7198, 7262, 7326, 7390, 7454, 7519, 7583, 7647, 7711, 7775, 7839, 7903, 7967, 8031, 8095, 8159, 8223, 8287, 8351, 8415, 8479, 8543, 8607, 8671, 8735, 8799, 8863, 8927, 8991, 9055, 9119, 9183, 9247, 9311, 9375, 9439, 9503, 9567, 9631, 9695, 9759, 9823, 9887, 9951, 10015, 10079, 10143, 10207, 10271, 10335, 10399, 10463, 10527, 10591, 10655, 10719, 10783, 10847, 10911, 10975, 11039, 11103, 11167, 11231, 11295, 11359, 11423, 11487, 11551, 11615, 11679, 11743, 11807, 11871, 11935, 11999, 12063, 12127, 12191, 12255, 12319, 12383, 12447, 12511, 12575, 12639, 12703, 12767, 12831, 12895, 12959, 13023, 13087, 13151, 13215, 13279, 13343, 13407, 13471, 13535, 13599, 13663, 13727, 13791, 13855, 13919, 13983, 14047, 14111, 14175, 14239, 14303, 14367, 14431, 14495, 14559, 14623, 14687, 14751, 14815, 14879, 14943, 15007, 15071, 15135, 15199, 15263, 15327, 15391, 15455, 15519, 15583, 15647, 15711, 15775, 15839, 15903, 15967, 16031, 16095, 16159, 16223, 16287, 16351]  # coefficient 0 of each segment, Q4.11


def _unit(r_x):
    """Input codes (Q8.11) -> result codes (Q8.11)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 11, 11, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.11
    seg = torch.bucketize(r_x0, _tab(BREAKPOINTS, dev), right=True)  # segment index (bit slice of the input)
    r_acc = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _requant(r_acc, 11, 11, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into output Q8.11
    r_bound = -6144  # bound -3.0, Q8.11
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.11
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 16384  # bound 8.0, Q8.11
    m_cmp = ~(r_x0 < r_bound)  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 11, 11, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into output Q8.11
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 11, -524288, 524287, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 2048
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0078125), (1.0, 0.85791015625), (-1.0, -0.15966796875), (0.1234, 0.0595703125), (-0.1234, -0.0498046875), (3.99, 3.98388671875), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5576171875), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.76513671875), (4.95306692733266, 4.95263671875), (1.2796293092061584, 1.13525390625), (2.7539587318079803, 2.75732421875), (0.523499897585074, 0.359375), (5.220869085453218, 5.23388671875), (3.790242649458385, 3.79638671875), (-5.967137997958223, 0.0), (4.288851319050831, 4.29638671875), (-5.596973096334428, 0.0), (2.7558653571593297, 2.75732421875), (-3.892132552769292, 0.0), (4.3581470681986385, 4.35888671875), (0.4975346429891001, 0.33203125), (-2.4034573135513826, -0.02001953125), (-0.9277533456280986, -0.16455078125), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0048828125), (1.766274138891001, 1.69677734375), (-256.0, 0.0), (255.99951171875, 255.99951171875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
