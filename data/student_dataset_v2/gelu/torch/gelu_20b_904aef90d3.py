"""GELU unit as a PyTorch function, generated from gelu_20b_904aef90d3.json.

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

BREAKPOINTS = [2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384, 18432, 20480, 22528, 24576, 26624, 28672, 30720, 32768, 34816, 36864, 38912, 40960, 43008, 45056, 47104, 49152, 51200, 53248, 55296, 57344, 59392, 61440, 63488, 65536, 67584, 69632, 71680, 73728, 75776, 77824, 79872, 81920, 83968, 86016, 88064, 90112, 92160, 94208, 96256, 98304, 100352, 102400, 104448, 106496, 108544, 110592, 112640, 114688, 116736, 118784, 120832, 122880, 124928, 126976, 129024, 131072, 133120, 135168, 137216, 139264, 141312, 143360, 145408, 147456, 149504, 151552, 153600, 155648, 157696, 159744, 161792, 163840, 165888, 167936, 169984, 172032, 174080, 176128, 178176, 180224, 182272, 184320, 186368, 188416, 190464, 192512, 194560, 196608, 198656, 200704, 202752, 204800, 206848, 208896, 210944, 212992, 215040, 217088, 219136, 221184, 223232, 225280, 227328, 229376, 231424, 233472, 235520, 237568, 239616, 241664, 243712, 245760, 247808, 249856, 251904, 253952, 256000, 258048, 260096, 262144, 264192, 266240, 268288, 270336, 272384, 274432, 276480, 278528, 280576, 282624, 284672, 286720, 288768, 290816, 292864, 294912, 296960, 299008, 301056, 303104, 305152, 307200, 309248, 311296, 313344, 315392, 317440, 319488, 321536, 323584, 325632, 327680, 329728, 331776, 333824, 335872, 337920, 339968, 342016, 344064, 346112, 348160, 350208, 352256, 354304, 356352, 358400, 360448, 362496, 364544, 366592, 368640, 370688, 372736, 374784, 376832, 378880, 380928, 382976, 385024, 387072, 389120, 391168]  # interior segment boundaries as input codes (frac 17)
COEFF0 = [515, 1564, 2640, 3740, 4866, 6017, 7194, 8396, 9623, 10876, 12153, 13455, 14782, 16133, 17509, 18909, 20333, 21781, 23253, 24748, 26266, 27808, 29372, 30958, 32567, 34198, 35851, 37525, 39220, 40936, 42673, 44429, 46206, 48002, 49818, 51652, 53505, 55376, 57264, 59170, 61094, 63034, 64990, 66962, 68950, 70953, 72971, 75004, 77050, 79110, 81183, 83270, 85368, 87479, 89602, 91735, 93880, 96036, 98201, 100376, 102561, 104755, 106957, 109168, 111386, 113613, 115846, 118086, 120333, 122586, 124845, 127109, 129378, 131652, 133931, 136214, 138500, 140790, 143084, 145381, 147680, 149981, 152285, 154591, 156898, 159207, 161516, 163827, 166138, 168450, 170762, 173074, 175386, 177697, 180008, 182318, 184627, 186935, 189242, 191547, 193850, 196152, 198452, 200750, 203046, 205340, 207631, 209920, 212206, 214490, 216771, 219049, 221324, 223596, 225865, 228132, 230394, 232654, 234911, 237164, 239414, 241660, 243903, 246143, 248380, 250612, 252842, 255068, 257290, 259510, 261725, 263937, 266146, 268352, 270554, 272752, 274947, 277139, 279328, 281513, 283695, 285873, 288049, 290221, 292391, 294557, 296720, 298880, 301037, 303191, 305342, 307491, 309637, 311779, 313920, 316057, 318192, 320325, 322454, 324582, 326707, 328830, 330950, 333068, 335184, 337298, 339409, 341519, 343626, 345732, 347836, 349937, 352037, 354135, 356232, 358327, 360420, 362511, 364601, 366690, 368777, 370862, 372946, 375029, 377111, 379191, 381270, 383348, 385425, 387500, 389575, 391648]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.17) -> result codes (Q8.17)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_bound = 0  # bound 0.0, Q8.17
    m_flip = r_x0 < r_bound  # fold: is the input on the mirrored side?
    r_const = 0  # constant 0.0, Q9.17
    r_x = _sub(r_const, 17, r_x0, 17)  # exact subtract
    r_x = _requant(r_x, 17, 17, -33554432, 33554431, 'round_nearest', 'saturate')  # round/overflow into input Q8.17
    r_x0 = _sel(m_flip, r_x, r_x0)  # select
    r_x = r_x0  # register shift
    r_x = _requant(r_x, 17, 17, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q2.17
    seg = torch.bucketize(r_x0, _tab(BREAKPOINTS, dev), right=True)  # segment index (bit slice of the input)
    r_acc = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _requant(r_acc, 17, 17, -33554432, 33554431, 'round_nearest', 'saturate')  # round/overflow into output Q8.17
    r_bound = 393216  # bound 3.0, Q8.17
    m_cmp = ~(r_x0 < r_bound)  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 17, 17, -33554432, 33554431, 'round_nearest', 'saturate')  # round/overflow into output Q8.17
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_mir = r_x0  # register shift
    r_mir = _sub(r_acc, 17, r_mir, 17)  # exact subtract
    r_mir = _requant(r_mir, 17, 17, -33554432, 33554431, 'round_nearest', 'saturate')  # round/overflow into output Q8.17
    r_acc = _sel(m_flip, r_mir, r_acc)  # select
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


_SELFTEST = [(0.0, 0.00392913818359375), (1.0, 0.8498077392578125), (-1.0, -0.1501922607421875), (0.1234, 0.064056396484375), (-0.1234, -0.0593414306640625), (3.99, 3.9899978637695312), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.566619873046875), (-2.7625594348335563, -0.0127716064453125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7592391967773438), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1442642211914062), (2.7539587318079803, 2.749786376953125), (0.523499897585074, 0.3662261962890625), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7902450561523438), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.749786376953125), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358146667480469), (0.4975346429891001, 0.33896636962890625), (-2.4034573135513826, -0.02477264404296875), (-0.9277533456280986, -0.1619415283203125), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0136795043945312), (1.766274138891001, 1.705902099609375), (-256.0, 0.0), (255.99999237060547, 255.99999237060547)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
