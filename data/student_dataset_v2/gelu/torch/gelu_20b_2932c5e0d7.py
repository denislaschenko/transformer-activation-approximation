"""GELU unit as a PyTorch function, generated from gelu_20b_2932c5e0d7.json.

Bit-exact against the exported fixed-point design. Needs only torch. Inference only.
``gelu(x)``: tensor of any shape/device/dtype -> same. The input is rounded into the input
register (Q8.15, round_nearest, saturate); the output is a multiple of
2**-15. Each line of ``_unit`` is one datapath operation. Run this file to self-test.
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

SEG_START64 = [-163840, -104569, -88886, -77855, -68527, -59574, -48337, -36048, -30035, -25179, -20919, -17027, -13380, -9898, -6529, -3227, 42, 3311, 6613, 9985, 13470, 17123, 21022, 25294, 30170, 36228, 48796, 59808, 68755, 78108, 89206, 105098]  # per-segment start, Q8.15
COEFF3 = [-154, -1552, -2138, -1565, 480, 4798, 11445, 15746, 16922, 16762, 15625, 13731, 11250, 8329, 5100, 1690, -1778, -5185, -8407, -11319, -13787, -15664, -16779, -16910, -15693, -11265, -4617, -406, 1596, 2136, 1525, 13]  # coefficient 3 of each segment, Q2.17
COEFF2 = [230, -1173, -3518, -5754, -7182, -7105, -2333, 11156, 19897, 27454, 34010, 39588, 44181, 47772, 50344, 51887, 52393, 51859, 50288, 47688, 44069, 39447, 33836, 27241, 19616, 10264, -2466, -6829, -7071, -5627, -3338, -128]  # coefficient 2 of each segment, Q2.17
COEFF1 = [-76, -944, -3144, -6235, -9877, -13652, -16753, -13626, -7939, -926, 7061, 15798, 25119, 34885, 44972, 55268, 65667, 76065, 86357, 96437, 106193, 115502, 124223, 132189, 139177, 144872, 147854, 144672, 140867, 137224, 134136, 131439]  # coefficient 1 of each segment, Q2.17
COEFF0 = [0, -296, -1187, -2726, -5003, -8228, -13552, -19559, -21586, -22271, -21890, -20546, -18278, -15097, -10995, -5948, 83, 7154, 15342, 24752, 35534, 47899, 62177, 78908, 99128, 125427, 181867, 231103, 270084, 309754, 355669, 420110]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.15) -> result codes (Q8.15)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_x = _requant(r_x, 15, 15, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q4.15
    r_bound = -104569  # bound -3.191192424369538, Q8.15
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = -88886  # bound -2.712575200425553, Q8.15
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = -77855  # bound -2.3759470807321446, Q8.15
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = -68527  # bound -2.091272073508008, Q8.15
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = -59574  # bound -1.8180450667780232, Q8.15
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = -48337  # bound -1.4751267618123032, Q8.15
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = -36048  # bound -1.1000940251021993, Q8.15
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = -30035  # bound -0.9166089341289055, Q8.15
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = -25179  # bound -0.7683998625578589, Q8.15
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = -20919  # bound -0.63839837560369, Q8.15
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = -17027  # bound -0.519627072332326, Q8.15
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = -13380  # bound -0.40831406048215374, Q8.15
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = -9898  # bound -0.3020768281085479, Q8.15
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = -6529  # bound -0.19923438062859042, Q8.15
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = -3227  # bound -0.09848575009641543, Q8.15
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 42  # bound 0.0012668990137153823, Q8.15
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 3311  # bound 0.10103222282247047, Q8.15
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 6613  # bound 0.20181994266337425, Q8.15
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 9985  # bound 0.3047313499467506, Q8.15
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 13470  # bound 0.4110748538305107, Q8.15
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 17123  # bound 0.5225440045733999, Q8.15
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 21022  # bound 0.6415461053061291, Q8.15
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 25294  # bound 0.7719038901374814, Q8.15
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 30170  # bound 0.9207241821626801, Q8.15
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 36228  # bound 1.1055797615843201, Q8.15
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 48796  # bound 1.4891349588318736, Q8.15
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 59808  # bound 1.8252038133475088, Q8.15
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 68755  # bound 2.098221865042476, Q8.15
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 78108  # bound 2.383665376564495, Q8.15
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 89206  # bound 2.722364766624152, Q8.15
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 105098  # bound 3.2073361698179133, Q8.15
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START64, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 15, r_const, 15)  # exact subtract
    r_x = _requant(r_x, 15, 16, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q3.16
    r_acc = _tab(COEFF3, dev)[seg]  # load coefficient 3 of the selected segment
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF2, dev)[seg]  # load coefficient 2 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 31, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 15, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 15, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q4.15
    r_acc = _requant(r_acc, 15, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into output Q8.15
    r_bound = -163840  # bound -5.0, Q8.15
    m_cmp = r_x0 < r_bound  # clamp: input below the lower bound
    r_clip = 0  # clip value 0.0, Q8.15
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_bound = 262144  # bound 8.0, Q8.15
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 15, 15, -8388608, 8388607, 'round_nearest', 'saturate')  # round/overflow into output Q8.15
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    return _like(r_acc, r_x)


def gelu(x):
    x = torch.as_tensor(x)
    codes = _encode(x, 15, -8388608, 8388607, 'round_nearest', 'saturate')
    y = _unit(codes).to(torch.float64) / 32768
    return y.to(x.dtype) if x.is_floating_point() else y


class GELU(torch.nn.Module):
    """Drop-in for torch.nn.GELU (inference only)."""

    def forward(self, x):
        return gelu(x)


_SELFTEST = [(0.0, 0.0), (1.0, 0.841339111328125), (-1.0, -0.158660888671875), (0.1234, 0.067779541015625), (-0.1234, -0.055633544921875), (3.99, 3.989501953125), (-3.99, 3.0517578125e-05), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.5611572265625), (-2.7625594348335563, -0.0079345703125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.75836181640625), (4.95306692733266, 4.953338623046875), (1.2796293092061584, 1.151214599609375), (2.7539587318079803, 2.745849609375), (0.523499897585074, 0.36627197265625), (5.220869085453218, 5.22119140625), (3.790242649458385, 3.789459228515625), (-5.967137997958223, 0.0), (4.288851319050831, 4.288726806640625), (-5.596973096334428, 0.0), (2.7558653571593297, 2.747802734375), (-3.892132552769292, -3.0517578125e-05), (4.3581470681986385, 4.35809326171875), (0.4975346429891001, 0.343597412109375), (-2.4034573135513826, -0.01953125), (-0.9277533456280986, -0.16400146484375), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.00592041015625), (1.766274138891001, 1.697967529296875), (-256.0, 0.0), (255.99996948242188, 255.99996948242188)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
