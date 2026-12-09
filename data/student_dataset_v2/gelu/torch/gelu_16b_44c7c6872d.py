"""GELU unit as a PyTorch function, generated from gelu_16b_44c7c6872d.json.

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

SEG_START64 = [-32768, -25317, -21850, -19288, -17083, -14958, -12408, -9242, -7747, -6553, -5513, -4566, -3681, -2840, -2029, -1238, -458, 318, 1097, 1885, 2692, 3527, 4402, 5336, 6357, 7516, 8936, 11360, 14560, 16703, 18874, 21346]  # per-segment start, Q8.13
COEFF2 = [-36, -164, -301, -406, -438, -314, 184, 884, 1383, 1816, 2193, 2514, 2779, 2988, 3139, 3232, 3267, 3243, 3160, 3019, 2821, 2566, 2254, 1888, 1465, 980, 359, -224, -431, -418, -323, -189]  # coefficient 2 of each segment, Q2.13
COEFF1 = [6, -68, -211, -402, -623, -860, -1086, -905, -577, -172, 292, 800, 1344, 1915, 2508, 3115, 3731, 4350, 4967, 5577, 6172, 6748, 7298, 7814, 8286, 8705, 9066, 9279, 9083, 8854, 8629, 8431]  # coefficient 1 of each segment, Q2.13
COEFF0 = [-1, -25, -84, -179, -316, -508, -806, -1198, -1334, -1388, -1381, -1318, -1202, -1035, -816, -544, -219, 164, 607, 1114, 1693, 2351, 3102, 3963, 4966, 6168, 7705, 10419, 14010, 16357, 18674, 21248]  # coefficient 0 of each segment, Q2.13


def _unit(r_x):
    """Input codes (Q8.13) -> result codes (Q8.13)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 13, 13, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q2.13
    r_bound = -25317  # bound -3.090454993112022, Q8.13
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -21850  # bound -2.6672006779169637, Q8.13
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -19288  # bound -2.354533138146903, Q8.13
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -17083  # bound -2.0853846504918794, Q8.13
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -14958  # bound -1.8259180611423471, Q8.13
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -12408  # bound -1.5146861833184122, Q8.13
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -9242  # bound -1.128131514910999, Q8.13
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -7747  # bound -0.9456535104275396, Q8.13
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -6553  # bound -0.7999863654212056, Q8.13
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -5513  # bound -0.6729307311727609, Q8.13
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -4566  # bound -0.557322029382138, Q8.13
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -3681  # bound -0.44936230946154554, Q8.13
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -2840  # bound -0.34669142619558946, Q8.13
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -2029  # bound -0.24767390961081415, Q8.13
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -1238  # bound -0.151072286542603, Q8.13
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -458  # bound -0.055872968211070295, Q8.13
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 318  # bound 0.03882055186726375, Q8.13
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 1097  # bound 0.13386477917727838, Q8.13
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 1885  # bound 0.23014383839201485, Q8.13
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 2692  # bound 0.32864358101307345, Q8.13
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 3527  # bound 0.43055097798054254, Q8.13
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 4402  # bound 0.5374120418562444, Q8.13
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 5336  # bound 0.6514203187617281, Q8.13
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 6357  # bound 0.7760284676254539, Q8.13
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 7516  # bound 0.9175279722099562, Q8.13
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 8936  # bound 1.0907635009052798, Q8.13
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 11360  # bound 1.3866718567175693, Q8.13
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 14560  # bound 1.7773224206143774, Q8.13
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 16703  # bound 2.0389111097993435, Q8.13
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 18874  # bound 2.3040079657729584, Q8.13
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 21346  # bound 2.605666957055226, Q8.13
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 13, r_const, 13)  # exact subtract
    r_x = _requant(r_x, 13, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 25, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 13, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 25, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 13, r_coeff, 13)  # exact add
    r_acc = _requant(r_acc, 13, 13, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.13
    r_acc = _requant(r_acc, 13, 13, -2097152, 2097151, 'round_nearest', 'saturate')  # round/overflow into output Q8.13
    r_bound = -32768  # bound -4.0, Q8.13
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.13
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 24576  # bound 3.0, Q8.13
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 13, 13, -2097152, 2097151, 'round_nearest', 'saturate')  # round/overflow into output Q8.13
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.8414306640625), (-1.0, -0.15869140625), (0.1234, 0.06787109375), (-0.1234, -0.0555419921875), (3.99, 3.989990234375), (-3.99, -0.0001220703125), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5609130859375), (-2.7625594348335563, -0.0079345703125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.75927734375), (4.95306692733266, 4.953125), (1.2796293092061584, 1.1512451171875), (2.7539587318079803, 2.7457275390625), (0.523499897585074, 0.3663330078125), (5.220869085453218, 5.2208251953125), (3.790242649458385, 3.790283203125), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, -0.0001220703125), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.0196533203125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0059814453125), (1.766274138891001, 1.6978759765625), (-256.0, 0.0), (255.9998779296875, 255.9998779296875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
