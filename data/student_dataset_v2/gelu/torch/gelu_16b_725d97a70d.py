"""GELU unit as a PyTorch function, generated from gelu_16b_725d97a70d.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.13, round_nearest, saturate); the output is a multiple of
2**-13. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

BREAKPOINTS = [128, 256, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048, 2176, 2304, 2432, 2560, 2688, 2816, 2944, 3072, 3200, 3328, 3456, 3584, 3712, 3840, 3968, 4096, 4224, 4352, 4480, 4608, 4736, 4864, 4992, 5120, 5248, 5376, 5504, 5632, 5760, 5888, 6016, 6144, 6272, 6400, 6528, 6656, 6784, 6912, 7040, 7168, 7296, 7424, 7552, 7680, 7808, 7936, 8064, 8192, 8320, 8448, 8576, 8704, 8832, 8960, 9088, 9216, 9344, 9472, 9600, 9728, 9856, 9984, 10112, 10240, 10368, 10496, 10624, 10752, 10880, 11008, 11136, 11264, 11392, 11520, 11648, 11776, 11904, 12032, 12160, 12288, 12416, 12544, 12672, 12800, 12928, 13056, 13184, 13312, 13440, 13568, 13696, 13824, 13952, 14080, 14208, 14336, 14464, 14592, 14720, 14848, 14976, 15104, 15232, 15360, 15488, 15616, 15744, 15872, 16000, 16128, 16256, 16384, 16512, 16640, 16768, 16896, 17024, 17152, 17280, 17408, 17536, 17664, 17792, 17920, 18048, 18176, 18304, 18432, 18560, 18688, 18816, 18944, 19072, 19200, 19328, 19456, 19584, 19712, 19840, 19968, 20096, 20224, 20352, 20480, 20608, 20736, 20864, 20992, 21120, 21248, 21376, 21504, 21632, 21760, 21888, 22016, 22144, 22272, 22400, 22528, 22656, 22784, 22912, 23040, 23168, 23296, 23424, 23552, 23680, 23808, 23936, 24064, 24192, 24320, 24448]  # interior segment boundaries as input codes (frac 13)
SEG_START = [0, 128, 256, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048, 2176, 2304, 2432, 2560, 2688, 2816, 2944, 3072, 3200, 3328, 3456, 3584, 3712, 3840, 3968, 4096, 4224, 4352, 4480, 4608, 4736, 4864, 4992, 5120, 5248, 5376, 5504, 5632, 5760, 5888, 6016, 6144, 6272, 6400, 6528, 6656, 6784, 6912, 7040, 7168, 7296, 7424, 7552, 7680, 7808, 7936, 8064, 8192, 8320, 8448, 8576, 8704, 8832, 8960, 9088, 9216, 9344, 9472, 9600, 9728, 9856, 9984, 10112, 10240, 10368, 10496, 10624, 10752, 10880, 11008, 11136, 11264, 11392, 11520, 11648, 11776, 11904, 12032, 12160, 12288, 12416, 12544, 12672, 12800, 12928, 13056, 13184, 13312, 13440, 13568, 13696, 13824, 13952, 14080, 14208, 14336, 14464, 14592, 14720, 14848, 14976, 15104, 15232, 15360, 15488, 15616, 15744, 15872, 16000, 16128, 16256, 16384, 16512, 16640, 16768, 16896, 17024, 17152, 17280, 17408, 17536, 17664, 17792, 17920, 18048, 18176, 18304, 18432, 18560, 18688, 18816, 18944, 19072, 19200, 19328, 19456, 19584, 19712, 19840, 19968, 20096, 20224, 20352, 20480, 20608, 20736, 20864, 20992, 21120, 21248, 21376, 21504, 21632, 21760, 21888, 22016, 22144, 22272, 22400, 22528, 22656, 22784, 22912, 23040, 23168, 23296, 23424, 23552, 23680, 23808, 23936, 24064, 24192, 24320, 24448]  # segment starts as input codes (frac 13)
COEFF1 = [65, 131, 199, 269, 340, 413, 487, 563, 640, 719, 800, 882, 966, 1051, 1138, 1226, 1316, 1407, 1500, 1594, 1690, 1787, 1885, 1985, 2086, 2189, 2293, 2398, 2505, 2613, 2722, 2832, 2944, 3057, 3171, 3286, 3402, 3520, 3638, 3758, 3879, 4001, 4123, 4247, 4372, 4497, 4624, 4752, 4880, 5009, 5139, 5270, 5401, 5534, 5667, 5800, 5935, 6070, 6205, 6342, 6479, 6616, 6754, 6892, 7031, 7171, 7310, 7451, 7591, 7732, 7874, 8015, 8157, 8299, 8442, 8585, 8728, 8871, 9015, 9158, 9302, 9446, 9590, 9734, 9878, 10023, 10167, 10311, 10456, 10600, 10745, 10889, 11034, 11178, 11323, 11467, 11611, 11756, 11900, 12044, 12188, 12331, 12475, 12619, 12762, 12905, 13049, 13192, 13334, 13477, 13619, 13762, 13904, 14046, 14187, 14329, 14470, 14611, 14752, 14893, 15034, 15174, 15314, 15454, 15594, 15733, 15872, 16011, 16150, 16289, 16427, 16565, 16703, 16841, 16978, 17116, 17253, 17390, 17526, 17663, 17799, 17935, 18071, 18207, 18342, 18477, 18613, 18747, 18882, 19017, 19151, 19285, 19419, 19553, 19687, 19820, 19954, 20087, 20220, 20353, 20486, 20618, 20751, 20883, 21015, 21147, 21279, 21411, 21543, 21674, 21805, 21937, 22068, 22199, 22330, 22461, 22592, 22722, 22853, 22983, 23114, 23244, 23374, 23504, 23634, 23764, 23894, 24024, 24154, 24284, 24413, 24543]  # coefficient 1 of each segment, Q2.13
COEFF0 = [0, 65, 131, 199, 269, 340, 413, 487, 563, 640, 719, 800, 882, 966, 1051, 1138, 1226, 1316, 1407, 1500, 1594, 1690, 1787, 1885, 1985, 2086, 2189, 2293, 2398, 2505, 2613, 2722, 2832, 2944, 3057, 3171, 3286, 3402, 3520, 3638, 3758, 3879, 4001, 4123, 4247, 4372, 4497, 4624, 4752, 4880, 5009, 5139, 5270, 5401, 5534, 5667, 5800, 5935, 6070, 6205, 6342, 6479, 6616, 6754, 6892, 7031, 7171, 7310, 7451, 7591, 7732, 7874, 8015, 8157, 8299, 8442, 8585, 8728, 8871, 9015, 9158, 9302, 9446, 9590, 9734, 9878, 10023, 10167, 10311, 10456, 10600, 10745, 10889, 11034, 11178, 11323, 11467, 11611, 11756, 11900, 12044, 12188, 12331, 12475, 12619, 12762, 12905, 13049, 13192, 13334, 13477, 13619, 13762, 13904, 14046, 14187, 14329, 14470, 14611, 14752, 14893, 15034, 15174, 15314, 15454, 15594, 15733, 15872, 16011, 16150, 16289, 16427, 16565, 16703, 16841, 16978, 17116, 17253, 17390, 17526, 17663, 17799, 17935, 18071, 18207, 18342, 18477, 18613, 18747, 18882, 19017, 19151, 19285, 19419, 19553, 19687, 19820, 19954, 20087, 20220, 20353, 20486, 20618, 20751, 20883, 21015, 21147, 21279, 21411, 21543, 21674, 21805, 21937, 22068, 22199, 22330, 22461, 22592, 22722, 22853, 22983, 23114, 23244, 23374, 23504, 23634, 23764, 23894, 24024, 24154, 24284, 24413]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.13) -> result codes (Q8.13)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_bound = 0  # bound 0.0, Q8.13
    m_flip = r_x0 < r_bound  # fold: is the input on the mirrored side?
    r_const = 0  # constant 0.0, Q9.13
    r_x = _sub(r_const, 13, r_x0, 13)  # exact subtract
    r_x = _requant(r_x, 13, 13, -2097152, 2097151, 'round_nearest', 'saturate')  # round/overflow into input Q8.13
    r_x0 = _sel(m_flip, r_x, r_x0)  # select
    r_x = r_x0  # register shift
    r_x = _requant(r_x, 13, 13, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q2.13
    seg = torch.bucketize(r_x0, _tab(BREAKPOINTS, dev), right=True)  # segment index (bit slice of the input)
    t = r_x - _tab(SEG_START, dev)[seg]  # x minus the segment start
    t = t * 64  # exact scale by 2**6
    r_x = _requant(t, 13, 7, -128, 127, 'truncate', 'wrap')  # local_unit, Q0.7
    r_acc = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _sub(r_acc, 13, r_coeff, 13)  # exact subtract
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 20, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 20, 13, -2097152, 2097151, 'round_nearest', 'saturate')  # round/overflow into output Q8.13
    r_bound = 24576  # bound 3.0, Q8.13
    m_cmp = ~(r_x0 < r_bound)  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 13, 13, -2097152, 2097151, 'round_nearest', 'saturate')  # round/overflow into output Q8.13
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_mir = r_x0  # register shift
    r_mir = _sub(r_acc, 13, r_mir, 13)  # exact subtract
    r_mir = _requant(r_mir, 13, 13, -2097152, 2097151, 'round_nearest', 'saturate')  # round/overflow into output Q8.13
    r_acc = _sel(m_flip, r_mir, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 13, -2097152, 2097151, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 8192
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.84130859375), (-1.0, -0.15869140625), (0.1234, 0.0677490234375), (-0.1234, -0.0556640625), (3.99, 3.989990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611572265625), (-2.7625594348335563, -0.0079345703125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.75927734375), (4.95306692733266, 4.953125), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3663330078125), (5.220869085453218, 5.2208251953125), (3.790242649458385, 3.790283203125), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.3436279296875), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005859375), (1.766274138891001, 1.697998046875), (-256.0, 0.0), (255.9998779296875, 255.9998779296875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
