"""GELU unit as a PyTorch function, generated from gelu_12b_6581f1b7c4.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.9, round_nearest, saturate); the output is a multiple of
2**-9. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START64 = [-1024, -908, -761, -586, -502, -434, -375, -321, -271, -224, -179, -135, -92, -49, -7, 35, 77, 119, 163, 208, 254, 303, 355, 412, 476, 553, 664, 863, 983, 1098, 1219, 1358]  # per-segment start, Q8.9
COEFF5 = [5, 3, -2, -7, -10, -11, -12, -12, -11, -10, -8, -6, -4, -2, 1, 3, 6, 8, 10, 11, 12, 12, 12, 10, 8, 4, -1, -4, -5, -4, -2, -1]  # coefficient 5 of each segment, Q2.9
COEFF4 = [9, 15, 20, 16, 10, 3, -3, -10, -16, -21, -25, -29, -32, -33, -34, -34, -32, -30, -27, -23, -18, -12, -6, 1, 7, 14, 20, 16, 11, 6, 2, -1]  # coefficient 4 of each segment, Q2.9
COEFF3 = [0, 11, 30, 54, 63, 66, 66, 63, 58, 52, 43, 34, 24, 13, 2, -9, -20, -30, -40, -49, -56, -62, -65, -66, -64, -58, -44, -16, -3, 4, 8, 8]  # coefficient 3 of each segment, Q2.9
COEFF2 = [-28, -24, -7, 37, 66, 91, 114, 135, 153, 168, 180, 190, 198, 202, 204, 203, 200, 193, 184, 173, 158, 141, 122, 100, 75, 47, 14, -21, -27, -27, -22, -15]  # coefficient 2 of each segment, Q2.9
COEFF1 = [-44, -56, -65, -57, -40, -19, 4, 31, 59, 88, 119, 151, 184, 217, 250, 283, 317, 350, 382, 413, 443, 472, 499, 523, 545, 563, 576, 572, 560, 548, 536, 526]  # coefficient 1 of each segment, Q2.9
COEFF0 = [-23, -35, -52, -74, -82, -86, -87, -85, -81, -74, -65, -53, -39, -23, -4, 18, 43, 71, 102, 137, 175, 219, 269, 326, 392, 476, 599, 823, 957, 1080, 1208, 1352]  # coefficient 0 of each segment, Q2.9


def _unit(r_x):
    """Input codes (Q8.9) -> result codes (Q8.9)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 9, 9, -2048, 2047, 'round_nearest', 'wrap')  # round/overflow into live_input Q2.9
    r_bound = -908  # bound -1.7728037159257088, Q8.9
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -761  # bound -1.4860181680680948, Q8.9
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -586  # bound -1.1444496946130631, Q8.9
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -502  # bound -0.979815537866453, Q8.9
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -434  # bound -0.8476011963359228, Q8.9
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -375  # bound -0.7322165180965173, Q8.9
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -321  # bound -0.627408443212496, Q8.9
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -271  # bound -0.5298483950003048, Q8.9
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -224  # bound -0.43747813061417457, Q8.9
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -179  # bound -0.348891782971952, Q8.9
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -135  # bound -0.2630535053564461, Q8.9
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -92  # bound -0.1791494172296648, Q8.9
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -49  # bound -0.09650118253503875, Q8.9
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -7  # bound -0.014510092817914004, Q8.9
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 35  # bound 0.0673833186180534, Q8.9
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 77  # bound 0.14973282850196673, Q8.9
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 119  # bound 0.23311910493799312, Q8.9
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 163  # bound 0.3181868747790502, Q8.9
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 208  # bound 0.4056940995166152, Q8.9
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 254  # bound 0.4965851012754962, Q8.9
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 303  # bound 0.5921115502469313, Q8.9
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 355  # bound 0.6940538792441117, Q8.9
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 412  # bound 0.8051809705969973, Q8.9
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 476  # bound 0.9303821628173723, Q8.9
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 553  # bound 1.080390535824705, Q8.9
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 664  # bound 1.2970678287231896, Q8.9
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 863  # bound 1.6855766851605796, Q8.9
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 983  # bound 1.9207717621740983, Q8.9
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 1098  # bound 2.144333681159398, Q8.9
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 1219  # bound 2.3805673976810247, Q8.9
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 1358  # bound 2.6517287044844715, Q8.9
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 9, r_const, 9)  # exact subtract
    r_x = _requant(r_x, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q2.9
    r_acc = _tab(COEFF5, dev)[seg]  # load coefficient 5 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_coeff = _tab(COEFF4, dev)[seg]  # load coefficient 4 of the selected segment
    r_acc = _add(r_acc, 9, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_coeff = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _add(r_acc, 9, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 9, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 9, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 18, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 9, r_coeff, 9)  # exact add
    r_acc = _requant(r_acc, 9, 9, -2048, 2047, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.9
    r_acc = _requant(r_acc, 9, 9, -131072, 131071, 'round_nearest', 'saturate')  # round/overflow into output Q8.9
    r_bound = -1024  # bound -2.0, Q8.9
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.9
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 1536  # bound 3.0, Q8.9
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 9, 9, -131072, 131071, 'round_nearest', 'saturate')  # round/overflow into output Q8.9
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 9, -131072, 131071, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 512
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, -0.001953125), (1.0, 0.841796875), (-1.0, -0.158203125), (0.1234, 0.06640625), (-0.1234, -0.0546875), (3.99, 3.990234375), (-3.99, 0.0), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.55859375), (-2.7625594348335563, 0.0), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.759765625), (4.95306692733266, 4.953125), (1.2796293092061584, 1.15234375), (2.7539587318079803, 2.744140625), (0.523499897585074, 0.365234375), (5.220869085453218, 5.220703125), (3.790242649458385, 3.791015625), (-5.967137997958223, 0.0), (4.288851319050831, 4.2890625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.74609375), (-3.892132552769292, 0.0), (4.3581470681986385, 4.357421875), (0.4975346429891001, 0.34375), (-2.4034573135513826, 0.0), (-0.9277533456280986, -0.1640625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.0078125), (1.766274138891001, 1.697265625), (-256.0, 0.0), (255.998046875, 255.998046875)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
