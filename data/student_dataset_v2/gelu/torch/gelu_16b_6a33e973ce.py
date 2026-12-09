"""GELU unit as a PyTorch function, generated from gelu_16b_6a33e973ce.json.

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

SEG_START71 = [0, 640, 1280, 1920, 2560, 3200, 3840, 4480, 5120, 5760, 6400, 7040, 7680, 8320, 8960, 9600, 10240, 10880, 11520, 12160, 12800, 13440, 14080, 14720, 15360, 16000, 16640, 17280, 17920, 18560, 19200, 19840]  # per-segment start, Q8.12
COEFF4 = [-268, -239, -186, -117, -42, 29, 87, 127, 147, 148, 135, 111, 82, 54, 29, 10, -4, -12, -16, -17, -15, -13, -10, -7, -5, -4, -2, -1, -1, -1, 0, 0]  # coefficient 4 of each segment, Q3.12
COEFF3 = [-1, -170, -320, -437, -510, -536, -517, -461, -381, -288, -194, -110, -41, 11, 44, 62, 68, 65, 58, 47, 37, 28, 20, 14, 9, 6, 4, 2, 1, 1, 0, 0]  # coefficient 3 of each segment, Q3.12
COEFF2 = [1634, 1595, 1480, 1303, 1082, 837, 590, 361, 164, 7, -106, -178, -214, -221, -208, -183, -153, -121, -93, -68, -48, -33, -22, -14, -9, -5, -3, -2, -1, -1, 0, 0]  # coefficient 2 of each segment, Q3.12
COEFF1 = [2048, 2555, 3037, 3473, 3847, 4147, 4369, 4517, 4598, 4624, 4607, 4562, 4500, 4431, 4364, 4303, 4250, 4207, 4174, 4149, 4131, 4119, 4110, 4105, 4101, 4099, 4098, 4097, 4096, 4096, 4096, 4096]  # coefficient 1 of each segment, Q3.12
COEFF0 = [0, 360, 797, 1306, 1879, 2505, 3171, 3866, 4579, 5300, 6022, 6738, 7447, 8144, 8831, 9508, 10176, 10837, 11492, 12142, 12789, 13433, 14076, 14718, 15359, 15999, 16640, 17280, 17920, 18560, 19200, 19840]  # coefficient 0 of each segment, Q3.12


def _unit(r_x):
    """Input codes (Q8.12) -> result codes (Q8.12)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_bound = 0  # bound 0.0, Q8.12
    m_flip = r_x0 < r_bound  # fold: is the input on the mirrored side?
    r_const = 0  # constant 0.0, Q9.12
    r_x = _sub(r_const, 12, r_x0, 12)  # exact subtract
    r_x = _requant(r_x, 12, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into input Q8.12
    r_x0 = _sel(m_flip, r_x, r_x0)  # select
    r_x = r_x0  # register shift
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.12
    r_bound = 640  # bound 0.15625, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = 1280  # bound 0.3125, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = 1920  # bound 0.46875, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = 2560  # bound 0.625, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = 3200  # bound 0.78125, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = 3840  # bound 0.9375, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = 4480  # bound 1.09375, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = 5120  # bound 1.25, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 5760  # bound 1.40625, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 6400  # bound 1.5625, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 7040  # bound 1.71875, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 7680  # bound 1.875, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 8320  # bound 2.03125, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 8960  # bound 2.1875, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 9600  # bound 2.34375, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 10240  # bound 2.5, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 10880  # bound 2.65625, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 11520  # bound 2.8125, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 12160  # bound 2.96875, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 12800  # bound 3.125, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 13440  # bound 3.28125, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 14080  # bound 3.4375, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 14720  # bound 3.59375, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 15360  # bound 3.75, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 16000  # bound 3.90625, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 16640  # bound 4.0625, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 17280  # bound 4.21875, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 17920  # bound 4.375, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 18560  # bound 4.53125, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 19200  # bound 4.6875, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 19840  # bound 4.84375, Q8.12
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START71, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 12, r_const, 12)  # exact subtract
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 12)  # exact add
    r_acc = _requant(r_acc, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 12)  # exact add
    r_acc = _requant(r_acc, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 12)  # exact add
    r_acc = _requant(r_acc, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 24, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 12, r_coeff, 12)  # exact add
    r_acc = _requant(r_acc, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into accumulator Q3.12
    r_acc = _requant(r_acc, 12, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into output Q8.12
    r_bound = 20480  # bound 5.0, Q8.12
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 12, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into output Q8.12
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_mir = r_x0  # register shift
    r_mir = _sub(r_acc, 12, r_mir, 12)  # exact subtract
    r_mir = _requant(r_mir, 12, 12, -1048576, 1048575, 'round_nearest', 'saturate')  # round/overflow into output Q8.12
    r_acc = _sel(m_flip, r_mir, r_acc)  # select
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


_SELFTEST = [(0.0, 0.0), (1.0, 0.84130859375), (-1.0, -0.15869140625), (0.1234, 0.067626953125), (-0.1234, -0.0556640625), (3.99, 3.98974609375), (-3.99, -0.000244140625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561279296875), (-2.7625594348335563, -0.0078125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759033203125), (4.95306692733266, 4.953125), (1.2796293092061584, 1.151123046875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.220947265625), (3.790242649458385, 3.7900390625), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.343505859375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.163818359375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005859375), (1.766274138891001, 1.697998046875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
