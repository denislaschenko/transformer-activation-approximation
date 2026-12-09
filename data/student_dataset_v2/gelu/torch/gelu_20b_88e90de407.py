"""GELU unit as a PyTorch function, generated from gelu_20b_88e90de407.json.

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

SEG_START128 = [-327680, -320512, -313344, -306176, -299008, -291840, -284672, -277504, -270336, -263168, -256000, -248832, -241664, -234496, -227328, -220160, -212992, -205824, -198656, -191488, -184320, -177152, -169984, -162816, -155648, -148480, -141312, -134144, -126976, -119808, -112640, -105472, -98304, -91136, -83968, -76800, -69632, -62464, -55296, -48128, -40960, -33792, -26624, -19456, -12288, -5120, 2048, 9216, 16384, 23552, 30720, 37888, 45056, 52224, 59392, 66560, 73728, 80896, 88064, 95232, 102400, 109568, 116736, 123904]  # per-segment start, Q8.16
COEFF1 = [-2, -4, -7, -11, -18, -28, -43, -67, -102, -153, -228, -334, -483, -690, -971, -1350, -1850, -2502, -3336, -4386, -5683, -7257, -9129, -11309, -13788, -16535, -19492, -22564, -25620, -28489, -30960, -32786, -33689, -33376, -31548, -27919, -22236, -14297, -3973, 8782, 23911, 41256, 60553, 81442, 103483, 126176, 148985, 171369, 192810, 212838, 231057, 247162, 260947, 272313, 281263, 287892, 292373, 294940, 295866, 295447, 293981, 291755, 289028, 286029]  # coefficient 1 of each segment, Q1.18
COEFF0 = [0, -1, -1, -2, -3, -5, -8, -13, -20, -31, -48, -73, -109, -162, -238, -344, -492, -694, -968, -1332, -1812, -2434, -3228, -4226, -5463, -6971, -8779, -10911, -13379, -16181, -19297, -22684, -26270, -29954, -33605, -37056, -40109, -42541, -44105, -44540, -43579, -40964, -36451, -29828, -20921, -9602, 4198, 20493, 39237, 60325, 83605, 108876, 135910, 164451, 194235, 224998, 256487, 288465, 320724, 353084, 385399, 417553, 449464, 481076]  # coefficient 0 of each segment, Q1.18


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = -320512  # bound -4.890625, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -313344  # bound -4.78125, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -306176  # bound -4.671875, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -299008  # bound -4.5625, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -291840  # bound -4.453125, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -284672  # bound -4.34375, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -277504  # bound -4.234375, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -270336  # bound -4.125, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -263168  # bound -4.015625, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -256000  # bound -3.90625, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -248832  # bound -3.796875, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -241664  # bound -3.6875, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -234496  # bound -3.578125, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -227328  # bound -3.46875, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -220160  # bound -3.359375, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = -212992  # bound -3.25, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = -205824  # bound -3.140625, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = -198656  # bound -3.03125, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = -191488  # bound -2.921875, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = -184320  # bound -2.8125, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = -177152  # bound -2.703125, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = -169984  # bound -2.59375, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = -162816  # bound -2.484375, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = -155648  # bound -2.375, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = -148480  # bound -2.265625, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = -141312  # bound -2.15625, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = -134144  # bound -2.046875, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = -126976  # bound -1.9375, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = -119808  # bound -1.828125, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = -112640  # bound -1.71875, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = -105472  # bound -1.609375, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = -98304  # bound -1.5, Q8.16
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = -91136  # bound -1.390625, Q8.16
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = -83968  # bound -1.28125, Q8.16
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = -76800  # bound -1.171875, Q8.16
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = -69632  # bound -1.0625, Q8.16
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = -62464  # bound -0.953125, Q8.16
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = -55296  # bound -0.84375, Q8.16
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = -48128  # bound -0.734375, Q8.16
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = -40960  # bound -0.625, Q8.16
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = -33792  # bound -0.515625, Q8.16
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = -26624  # bound -0.40625, Q8.16
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = -19456  # bound -0.296875, Q8.16
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = -12288  # bound -0.1875, Q8.16
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = -5120  # bound -0.078125, Q8.16
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 2048  # bound 0.03125, Q8.16
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 9216  # bound 0.140625, Q8.16
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 16384  # bound 0.25, Q8.16
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 23552  # bound 0.359375, Q8.16
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 30720  # bound 0.46875, Q8.16
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 37888  # bound 0.578125, Q8.16
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 45056  # bound 0.6875, Q8.16
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 52224  # bound 0.796875, Q8.16
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 59392  # bound 0.90625, Q8.16
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 66560  # bound 1.015625, Q8.16
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 73728  # bound 1.125, Q8.16
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 80896  # bound 1.234375, Q8.16
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 88064  # bound 1.34375, Q8.16
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 95232  # bound 1.453125, Q8.16
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 102400  # bound 1.5625, Q8.16
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 109568  # bound 1.671875, Q8.16
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 116736  # bound 1.78125, Q8.16
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 123904  # bound 1.890625, Q8.16
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START128, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 34, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 18, r_coeff, 18)  # exact add
    r_acc = _requant(r_acc, 18, 18, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q1.18
    r_acc = _requant(r_acc, 18, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = -327680  # bound -5.0, Q8.16
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 131072  # bound 2.0, Q8.16
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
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


_SELFTEST = [(0.0, 0.0009765625), (1.0, 0.8415374755859375), (-1.0, -0.1583099365234375), (0.1234, 0.068389892578125), (-0.1234, -0.05450439453125), (3.99, 3.9900054931640625), (-3.99, -0.0001373291015625), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561065673828125), (-2.7625594348335563, -0.00799560546875), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759246826171875), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1513214111328125), (2.7539587318079803, 2.7539520263671875), (0.523499897585074, 0.3671875), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7902374267578125), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.755859375), (-3.892132552769292, -0.0001983642578125), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.34429931640625), (-2.4034573135513826, -0.0196075439453125), (-0.9277533456280986, -0.163665771484375), (-5.660163946254444, 0.0), (-4.508600682005232, -1.52587890625e-05), (2.0474929763235643, 2.0474853515625), (1.766274138891001, 1.697906494140625), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
