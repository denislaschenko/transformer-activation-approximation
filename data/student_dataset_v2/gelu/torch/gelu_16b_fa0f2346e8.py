"""GELU unit as a PyTorch function, generated from gelu_16b_fa0f2346e8.json.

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

SEG_START135 = [0, 320, 640, 960, 1280, 1600, 1920, 2240, 2560, 2880, 3200, 3520, 3840, 4160, 4480, 4800, 5120, 5440, 5760, 6080, 6400, 6720, 7040, 7360, 7680, 8000, 8320, 8640, 8960, 9280, 9600, 9920, 10240, 10560, 10880, 11200, 11520, 11840, 12160, 12480, 12800, 13120, 13440, 13760, 14080, 14400, 14720, 15040, 15360, 15680, 16000, 16320, 16640, 16960, 17280, 17600, 17920, 18240, 18560, 18880, 19200, 19520, 19840, 20160]  # per-segment start, Q8.12
COEFF1 = [2176, 2429, 2678, 2920, 3151, 3369, 3573, 3759, 3928, 4078, 4209, 4321, 4413, 4487, 4543, 4584, 4609, 4622, 4623, 4614, 4598, 4575, 4547, 4516, 4483, 4449, 4414, 4380, 4348, 4317, 4289, 4262, 4238, 4217, 4198, 4182, 4167, 4155, 4144, 4135, 4127, 4121, 4116, 4112, 4108, 4106, 4104, 4102, 4100, 4099, 4099, 4098, 4097, 4097, 4097, 4097, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096]  # coefficient 1 of each segment, Q3.12
COEFF0 = [-1, 169, 359, 568, 796, 1042, 1305, 1585, 1878, 2185, 2504, 2833, 3170, 3515, 3866, 4221, 4579, 4939, 5300, 5661, 6022, 6381, 6739, 7094, 7447, 7797, 8144, 8489, 8832, 9171, 9508, 9844, 10177, 10508, 10837, 11165, 11492, 11817, 12142, 12466, 12789, 13111, 13433, 13755, 14076, 14397, 14718, 15038, 15359, 15679, 15999, 16319, 16640, 16960, 17280, 17600, 17920, 18240, 18560, 18880, 19200, 19520, 19840, 20160]  # coefficient 0 of each segment, Q3.12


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
    r_bound = 320  # bound 0.078125, Q8.12
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = 640  # bound 0.15625, Q8.12
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = 960  # bound 0.234375, Q8.12
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = 1280  # bound 0.3125, Q8.12
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = 1600  # bound 0.390625, Q8.12
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = 1920  # bound 0.46875, Q8.12
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = 2240  # bound 0.546875, Q8.12
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = 2560  # bound 0.625, Q8.12
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 2880  # bound 0.703125, Q8.12
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 3200  # bound 0.78125, Q8.12
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 3520  # bound 0.859375, Q8.12
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 3840  # bound 0.9375, Q8.12
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 4160  # bound 1.015625, Q8.12
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 4480  # bound 1.09375, Q8.12
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 4800  # bound 1.171875, Q8.12
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 5120  # bound 1.25, Q8.12
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 5440  # bound 1.328125, Q8.12
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 5760  # bound 1.40625, Q8.12
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 6080  # bound 1.484375, Q8.12
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 6400  # bound 1.5625, Q8.12
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 6720  # bound 1.640625, Q8.12
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 7040  # bound 1.71875, Q8.12
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 7360  # bound 1.796875, Q8.12
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 7680  # bound 1.875, Q8.12
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 8000  # bound 1.953125, Q8.12
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 8320  # bound 2.03125, Q8.12
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 8640  # bound 2.109375, Q8.12
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 8960  # bound 2.1875, Q8.12
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 9280  # bound 2.265625, Q8.12
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 9600  # bound 2.34375, Q8.12
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 9920  # bound 2.421875, Q8.12
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 10240  # bound 2.5, Q8.12
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 10560  # bound 2.578125, Q8.12
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 10880  # bound 2.65625, Q8.12
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 11200  # bound 2.734375, Q8.12
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 11520  # bound 2.8125, Q8.12
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 11840  # bound 2.890625, Q8.12
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 12160  # bound 2.96875, Q8.12
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 12480  # bound 3.046875, Q8.12
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 12800  # bound 3.125, Q8.12
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 13120  # bound 3.203125, Q8.12
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 13440  # bound 3.28125, Q8.12
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 13760  # bound 3.359375, Q8.12
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 14080  # bound 3.4375, Q8.12
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 14400  # bound 3.515625, Q8.12
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 14720  # bound 3.59375, Q8.12
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 15040  # bound 3.671875, Q8.12
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 15360  # bound 3.75, Q8.12
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 15680  # bound 3.828125, Q8.12
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 16000  # bound 3.90625, Q8.12
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 16320  # bound 3.984375, Q8.12
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 16640  # bound 4.0625, Q8.12
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 16960  # bound 4.140625, Q8.12
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 17280  # bound 4.21875, Q8.12
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 17600  # bound 4.296875, Q8.12
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 17920  # bound 4.375, Q8.12
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 18240  # bound 4.453125, Q8.12
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 18560  # bound 4.53125, Q8.12
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 18880  # bound 4.609375, Q8.12
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 19200  # bound 4.6875, Q8.12
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 19520  # bound 4.765625, Q8.12
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 19840  # bound 4.84375, Q8.12
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 20160  # bound 4.921875, Q8.12
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START135, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 12, r_const, 12)  # exact subtract
    r_x = _requant(r_x, 12, 12, -32768, 32767, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.12
    r_acc = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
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


_SELFTEST = [(0.0, -0.000244140625), (1.0, 0.84130859375), (-1.0, -0.15869140625), (0.1234, 0.068115234375), (-0.1234, -0.05517578125), (3.99, 3.98974609375), (-3.99, -0.000244140625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.56103515625), (-2.7625594348335563, -0.008056640625), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759033203125), (4.95306692733266, 4.953125), (1.2796293092061584, 1.151123046875), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.3662109375), (5.220869085453218, 5.220947265625), (3.790242649458385, 3.7900390625), (-5.967137997958223, 0.0), (4.288851319050831, 4.288818359375), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, -0.000244140625), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005859375), (1.766274138891001, 1.697998046875), (-256.0, 0.0), (255.999755859375, 255.999755859375)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
