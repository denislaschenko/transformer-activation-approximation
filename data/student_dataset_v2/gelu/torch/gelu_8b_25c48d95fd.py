"""GELU unit as a PyTorch function, generated from gelu_8b_25c48d95fd.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.5, round_nearest, saturate); the output is a multiple of
2**-5. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START128 = [-96, -89, -84, -79, -74, -70, -66, -62, -58, -54, -49, -40, -36, -33, -31, -28, -26, -24, -22, -20, -19, -17, -15, -14, -12, -10, -9, -7, -6, -4, -3, -1, 0, 1, 3, 4, 6, 7, 9, 10, 12, 14, 15, 17, 19, 20, 22, 24, 26, 28, 31, 33, 36, 40, 49, 54, 58, 62, 66, 70, 74, 79, 84, 89]  # per-segment start, Q8.5
COEFF1 = [0, -1, -1, -1, -2, -2, -3, -3, -4, -4, -4, -4, -3, -3, -2, -1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30, 31, 32, 32, 33, 34, 35, 35, 36, 36, 36, 36, 35, 35, 34, 34, 33, 33, 33, 32]  # coefficient 1 of each segment, Q2.5
COEFF0 = [0, 0, 0, -1, -1, -1, -1, -2, -2, -2, -3, -4, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -4, -4, -3, -3, -3, -2, -1, -1, 0, 1, 2, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 15, 17, 19, 21, 23, 25, 28, 32, 36, 45, 51, 56, 61, 65, 69, 74, 78, 83, 89]  # coefficient 0 of each segment, Q2.5


def _unit(r_x):
    """Input codes (Q8.5) -> result codes (Q8.5)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 5, 5, -128, 127, 'round_nearest', 'wrap')  # round/overflow into live_input Q2.5
    r_bound = -89  # bound -2.792339783432267, Q8.5
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -84  # bound -2.6181301171199127, Q8.5
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -79  # bound -2.4646193804893155, Q8.5
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -74  # bound -2.32463787168091, Q8.5
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -70  # bound -2.1934698755725828, Q8.5
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -66  # bound -2.0675122795872056, Q8.5
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -62  # bound -1.9434434781663448, Q8.5
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -58  # bound -1.8173056286406433, Q8.5
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -54  # bound -1.6823546787977353, Q8.5
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -49  # bound -1.516704741400244, Q8.5
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -40  # bound -1.2605734773452453, Q8.5
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -36  # bound -1.137170006497266, Q8.5
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -33  # bound -1.0409852432644575, Q8.5
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -31  # bound -0.95823052552522, Q8.5
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -28  # bound -0.8839474587454188, Q8.5
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -26  # bound -0.8156247683434992, Q8.5
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -24  # bound -0.7517661900982754, Q8.5
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -22  # bound -0.6913879645854293, Q8.5
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -20  # bound -0.6337982486907032, Q8.5
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -19  # bound -0.5784857506903984, Q8.5
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -17  # bound -0.5250578125347097, Q8.5
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -15  # bound -0.4732031378516105, Q8.5
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -14  # bound -0.4226683638199777, Q8.5
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -12  # bound -0.37324237048649384, Q8.5
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -10  # bound -0.32474552728237227, Q8.5
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -9  # bound -0.2770219676807091, Q8.5
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -7  # bound -0.22993394557316657, Q8.5
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -6  # bound -0.18335750606190115, Q8.5
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -4  # bound -0.13717914136738935, Q8.5
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -3  # bound -0.09129306914878133, Q8.5
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -1  # bound -0.04559896757371329, Q8.5
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 0  # bound -6.977927540256432e-12, Q8.5
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 1  # bound 0.04559896755974183, Q8.5
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 3  # bound 0.09129306913476033, Q8.5
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 4  # bound 0.13717914135330148, Q8.5
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 6  # bound 0.18335750604771045, Q8.5
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 7  # bound 0.22993394555882582, Q8.5
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 9  # bound 0.27702196766618725, Q8.5
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 10  # bound 0.3247455272676363, Q8.5
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 12  # bound 0.3732423704714901, Q8.5
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 14  # bound 0.4226683638046613, Q8.5
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 15  # bound 0.4732031378359616, Q8.5
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 17  # bound 0.525057812518599, Q8.5
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 19  # bound 0.5784857506737792, Q8.5
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 20  # bound 0.6337982486734719, Q8.5
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 22  # bound 0.6913879645674732, Q8.5
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 24  # bound 0.7517661900792448, Q8.5
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 26  # bound 0.8156247683233214, Q8.5
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 28  # bound 0.8839474587238192, Q8.5
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 31  # bound 0.9582305255013985, Q8.5
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 33  # bound 1.0409852432375708, Q8.5
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 36  # bound 1.1371700064642942, Q8.5
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 40  # bound 1.2605734772978785, Q8.5
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 49  # bound 1.516704741387454, Q8.5
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 54  # bound 1.682354678784878, Q8.5
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 58  # bound 1.8173056286317064, Q8.5
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 62  # bound 1.9434434781568455, Q8.5
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 66  # bound 2.0675122795779033, Q8.5
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 70  # bound 2.193469875562953, Q8.5
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 74  # bound 2.3246378716693905, Q8.5
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 79  # bound 2.464619380478892, Q8.5
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 84  # bound 2.6181301171069484, Q8.5
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 89  # bound 2.792339783417121, Q8.5
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 5, r_const, 5)  # exact subtract
    r_x = _requant(r_x, 5, 5, -128, 127, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q2.5
    r_acc = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 10, 5, -128, 127, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.5
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 5, r_coeff, 5)  # exact add
    r_acc = _requant(r_acc, 5, 5, -128, 127, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.5
    r_acc = _requant(r_acc, 5, 5, -8192, 8191, 'round_nearest', 'saturate')  # round/overflow into output Q8.5
    r_bound = -96  # bound -3.0, Q8.5
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.5
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 96  # bound 3.0, Q8.5
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 5, 5, -8192, 8191, 'round_nearest', 'saturate')  # round/overflow into output Q8.5
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 5, -8192, 8191, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 32
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.8125), (-1.0, -0.15625), (0.1234, 0.0625), (-0.1234, -0.0625), (3.99, 4.0), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5625), (-2.7625594348335563, 0.0), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.75), (4.95306692733266, 4.9375), (1.2796293092061584, 1.15625), (2.7539587318079803, 2.71875), (0.523499897585074, 0.375), (5.220869085453218, 5.21875), (3.790242649458385, 3.78125), (-5.967137997958223, 0.0), (4.288851319050831, 4.28125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.71875), (-3.892132552769292, 0.0), (4.3581470681986385, 4.34375), (0.4975346429891001, 0.34375), (-2.4034573135513826, -0.03125), (-0.9277533456280986, -0.15625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.03125), (1.766274138891001, 1.6875), (-256.0, 0.0), (255.96875, 255.96875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
