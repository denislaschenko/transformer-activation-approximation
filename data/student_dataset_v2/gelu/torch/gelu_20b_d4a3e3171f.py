"""GELU unit as a PyTorch function, generated from gelu_20b_d4a3e3171f.json.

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

SEG_START135 = [0, 1613, 3222, 4833, 6447, 8065, 9687, 11316, 12952, 14596, 16250, 17914, 19590, 21279, 22983, 24703, 26440, 28198, 29977, 31780, 33608, 35466, 37355, 39278, 41240, 43244, 45296, 47400, 49563, 51794, 54100, 56494, 58990, 61607, 64368, 67309, 70478, 73954, 77876, 82548, 89159, 100329, 106422, 111616, 116404, 120971, 125415, 129801, 134174, 138573, 143033, 147585, 152265, 157111, 162166, 167482, 173125, 179181, 185766, 193046, 201273, 210855, 222545, 237975]  # per-segment start, Q8.16
COEFF1 = [66823, 69392, 71954, 74513, 77067, 79614, 82152, 84679, 87196, 89698, 92186, 94657, 97110, 99542, 101953, 104339, 106701, 109035, 111339, 113612, 115851, 118054, 120219, 122344, 124425, 126461, 128448, 130383, 132262, 134082, 135840, 137529, 139146, 140683, 142134, 143489, 144738, 145864, 146843, 147637, 147911, 147320, 146568, 145732, 144846, 143927, 142990, 142046, 141104, 140171, 139254, 138359, 137491, 136656, 135858, 135104, 134396, 133741, 133143, 132607, 132138, 131744, 131430, 131205]  # coefficient 1 of each segment, Q2.17
COEFF0 = [-4, 1640, 3344, 5113, 6948, 8851, 10822, 12864, 14977, 17165, 19428, 21769, 24189, 26692, 29280, 31956, 34722, 37584, 40544, 43606, 46777, 50060, 53462, 56991, 60653, 64458, 68417, 72541, 76845, 81346, 86064, 91027, 96265, 101820, 107748, 114125, 121064, 128740, 137468, 147937, 162833, 188041, 201736, 213353, 224000, 234094, 243854, 253423, 262902, 272373, 281911, 291584, 301465, 311631, 322171, 333192, 344826, 357245, 370684, 385475, 402120, 421442, 444942, 475887]  # coefficient 0 of each segment, Q2.17


def _unit(r_x):
    """Input codes (Q8.16) -> result codes (Q8.16)."""
    dev = r_x.device
    r_x0 = r_x
    r_acc = r_d1 = r_d2 = torch.zeros_like(r_x)
    r_bound = 0  # bound 0.0, Q8.16
    m_flip = r_x0 < r_bound  # fold: is the input on the mirrored side?
    r_const = 0  # constant 0.0, Q9.16
    r_x = _sub(r_const, 16, r_x0, 16)  # exact subtract
    r_x = _requant(r_x, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into input Q8.16
    r_x0 = _sel(m_flip, r_x, r_x0)  # select
    r_x = r_x0  # register shift
    r_x = _requant(r_x, 16, 16, -524288, 524287, 'round_nearest', 'wrap')  # round/overflow into live_input Q3.16
    r_bound = 1613  # bound 0.024607869561053167, Q8.16
    m_bp0 = r_x0 < r_bound  # input below breakpoint 1
    r_bound = 3222  # bound 0.049160460408294096, Q8.16
    m_bp1 = r_x0 < r_bound  # input below breakpoint 2
    r_bound = 4833  # bound 0.07374274674813223, Q8.16
    m_bp2 = r_x0 < r_bound  # input below breakpoint 3
    r_bound = 6447  # bound 0.09836974804746863, Q8.16
    m_bp3 = r_x0 < r_bound  # input below breakpoint 4
    r_bound = 8065  # bound 0.12305671319373933, Q8.16
    m_bp4 = r_x0 < r_bound  # input below breakpoint 5
    r_bound = 9687  # bound 0.14781920922646039, Q8.16
    m_bp5 = r_x0 < r_bound  # input below breakpoint 6
    r_bound = 11316  # bound 0.17267320441562672, Q8.16
    m_bp6 = r_x0 < r_bound  # input below breakpoint 7
    r_bound = 12952  # bound 0.19763516339038464, Q8.16
    m_bp7 = r_x0 < r_bound  # input below breakpoint 8
    r_bound = 14596  # bound 0.2227221479898498, Q8.16
    m_bp8 = r_x0 < r_bound  # input below breakpoint 9
    r_bound = 16250  # bound 0.24795193190163042, Q8.16
    m_bp9 = r_x0 < r_bound  # input below breakpoint 10
    r_bound = 17914  # bound 0.27334311774666764, Q8.16
    m_bp10 = r_x0 < r_bound  # input below breakpoint 11
    r_bound = 19590  # bound 0.2989152795840717, Q8.16
    m_bp11 = r_x0 < r_bound  # input below breakpoint 12
    r_bound = 21279  # bound 0.32468911594619115, Q8.16
    m_bp12 = r_x0 < r_bound  # input below breakpoint 13
    r_bound = 22983  # bound 0.35068662930216693, Q8.16
    m_bp13 = r_x0 < r_bound  # input below breakpoint 14
    r_bound = 24703  # bound 0.37693132710331007, Q8.16
    m_bp14 = r_x0 < r_bound  # input below breakpoint 15
    r_bound = 26440  # bound 0.4034484585002168, Q8.16
    m_bp15 = r_x0 < r_bound  # input below breakpoint 16
    r_bound = 28198  # bound 0.4302652887038497, Q8.16
    m_bp16 = r_x0 < r_bound  # input below breakpoint 17
    r_bound = 29977  # bound 0.45741143440212845, Q8.16
    m_bp17 = r_x0 < r_bound  # input below breakpoint 18
    r_bound = 31780  # bound 0.4849192249811822, Q8.16
    m_bp18 = r_x0 < r_bound  # input below breakpoint 19
    r_bound = 33608  # bound 0.5128241907688338, Q8.16
    m_bp19 = r_x0 < r_bound  # input below breakpoint 20
    r_bound = 35466  # bound 0.541165619009456, Q8.16
    m_bp20 = r_x0 < r_bound  # input below breakpoint 21
    r_bound = 37355  # bound 0.5699872226094189, Q8.16
    m_bp21 = r_x0 < r_bound  # input below breakpoint 22
    r_bound = 39278  # bound 0.599338014409475, Q8.16
    m_bp22 = r_x0 < r_bound  # input below breakpoint 23
    r_bound = 41240  # bound 0.6292733459586092, Q8.16
    m_bp23 = r_x0 < r_bound  # input below breakpoint 24
    r_bound = 43244  # bound 0.6598562740294505, Q8.16
    m_bp24 = r_x0 < r_bound  # input below breakpoint 25
    r_bound = 45296  # bound 0.6911592637659263, Q8.16
    m_bp25 = r_x0 < r_bound  # input below breakpoint 26
    r_bound = 47400  # bound 0.7232664646567648, Q8.16
    m_bp26 = r_x0 < r_bound  # input below breakpoint 27
    r_bound = 49563  # bound 0.7562767232104344, Q8.16
    m_bp27 = r_x0 < r_bound  # input below breakpoint 28
    r_bound = 51794  # bound 0.7903076374039061, Q8.16
    m_bp28 = r_x0 < r_bound  # input below breakpoint 29
    r_bound = 54100  # bound 0.8255012470774581, Q8.16
    m_bp29 = r_x0 < r_bound  # input below breakpoint 30
    r_bound = 56494  # bound 0.8620321089659206, Q8.16
    m_bp30 = r_x0 < r_bound  # input below breakpoint 31
    r_bound = 58990  # bound 0.9001193091398909, Q8.16
    m_bp31 = r_x0 < r_bound  # input below breakpoint 32
    r_bound = 61607  # bound 0.9400448035074808, Q8.16
    m_bp32 = r_x0 < r_bound  # input below breakpoint 33
    r_bound = 64368  # bound 0.9821831812953276, Q8.16
    m_bp33 = r_x0 < r_bound  # input below breakpoint 34
    r_bound = 67309  # bound 1.0270525764023177, Q8.16
    m_bp34 = r_x0 < r_bound  # input below breakpoint 35
    r_bound = 70478  # bound 1.0754098579808866, Q8.16
    m_bp35 = r_x0 < r_bound  # input below breakpoint 36
    r_bound = 73954  # bound 1.1284488156631312, Q8.16
    m_bp36 = r_x0 < r_bound  # input below breakpoint 37
    r_bound = 77876  # bound 1.1882896644501098, Q8.16
    m_bp37 = r_x0 < r_bound  # input below breakpoint 38
    r_bound = 82548  # bound 1.2595885850626347, Q8.16
    m_bp38 = r_x0 < r_bound  # input below breakpoint 39
    r_bound = 89159  # bound 1.3604627962891274, Q8.16
    m_bp39 = r_x0 < r_bound  # input below breakpoint 40
    r_bound = 100329  # bound 1.5309017830405192, Q8.16
    m_bp40 = r_x0 < r_bound  # input below breakpoint 41
    r_bound = 106422  # bound 1.6238634446377564, Q8.16
    m_bp41 = r_x0 < r_bound  # input below breakpoint 42
    r_bound = 111616  # bound 1.7031266791818709, Q8.16
    m_bp42 = r_x0 < r_bound  # input below breakpoint 43
    r_bound = 116404  # bound 1.7761865081510317, Q8.16
    m_bp43 = r_x0 < r_bound  # input below breakpoint 44
    r_bound = 120971  # bound 1.845871282301896, Q8.16
    m_bp44 = r_x0 < r_bound  # input below breakpoint 45
    r_bound = 125415  # bound 1.913688102419491, Q8.16
    m_bp45 = r_x0 < r_bound  # input below breakpoint 46
    r_bound = 129801  # bound 1.9806059221317294, Q8.16
    m_bp46 = r_x0 < r_bound  # input below breakpoint 47
    r_bound = 134174  # bound 2.047336517169518, Q8.16
    m_bp47 = r_x0 < r_bound  # input below breakpoint 48
    r_bound = 138573  # bound 2.114462101844065, Q8.16
    m_bp48 = r_x0 < r_bound  # input below breakpoint 49
    r_bound = 143033  # bound 2.1825045609592415, Q8.16
    m_bp49 = r_x0 < r_bound  # input below breakpoint 50
    r_bound = 147585  # bound 2.251970043310869, Q8.16
    m_bp50 = r_x0 < r_bound  # input below breakpoint 51
    r_bound = 152265  # bound 2.3233835836041905, Q8.16
    m_bp51 = r_x0 < r_bound  # input below breakpoint 52
    r_bound = 157111  # bound 2.397321784883817, Q8.16
    m_bp52 = r_x0 < r_bound  # input below breakpoint 53
    r_bound = 162166  # bound 2.4744495033420555, Q8.16
    m_bp53 = r_x0 < r_bound  # input below breakpoint 54
    r_bound = 167482  # bound 2.555567039750146, Q8.16
    m_bp54 = r_x0 < r_bound  # input below breakpoint 55
    r_bound = 173125  # bound 2.6416768211980344, Q8.16
    m_bp55 = r_x0 < r_bound  # input below breakpoint 56
    r_bound = 179181  # bound 2.734085039506463, Q8.16
    m_bp56 = r_x0 < r_bound  # input below breakpoint 57
    r_bound = 185766  # bound 2.834566779277692, Q8.16
    m_bp57 = r_x0 < r_bound  # input below breakpoint 58
    r_bound = 193046  # bound 2.945653594266634, Q8.16
    m_bp58 = r_x0 < r_bound  # input below breakpoint 59
    r_bound = 201273  # bound 3.071176008395809, Q8.16
    m_bp59 = r_x0 < r_bound  # input below breakpoint 60
    r_bound = 210855  # bound 3.2173989473367612, Q8.16
    m_bp60 = r_x0 < r_bound  # input below breakpoint 61
    r_bound = 222545  # bound 3.395767632089986, Q8.16
    m_bp61 = r_x0 < r_bound  # input below breakpoint 62
    r_bound = 237975  # bound 3.6312027084320957, Q8.16
    m_bp62 = r_x0 < r_bound  # input below breakpoint 63
    seg = (~m_bp0).to(I64) + (~m_bp1).to(I64) + (~m_bp2).to(I64) + (~m_bp3).to(I64) + (~m_bp4).to(I64) + (~m_bp5).to(I64) + (~m_bp6).to(I64) + (~m_bp7).to(I64) + (~m_bp8).to(I64) + (~m_bp9).to(I64) + (~m_bp10).to(I64) + (~m_bp11).to(I64) + (~m_bp12).to(I64) + (~m_bp13).to(I64) + (~m_bp14).to(I64) + (~m_bp15).to(I64) + (~m_bp16).to(I64) + (~m_bp17).to(I64) + (~m_bp18).to(I64) + (~m_bp19).to(I64) + (~m_bp20).to(I64) + (~m_bp21).to(I64) + (~m_bp22).to(I64) + (~m_bp23).to(I64) + (~m_bp24).to(I64) + (~m_bp25).to(I64) + (~m_bp26).to(I64) + (~m_bp27).to(I64) + (~m_bp28).to(I64) + (~m_bp29).to(I64) + (~m_bp30).to(I64) + (~m_bp31).to(I64) + (~m_bp32).to(I64) + (~m_bp33).to(I64) + (~m_bp34).to(I64) + (~m_bp35).to(I64) + (~m_bp36).to(I64) + (~m_bp37).to(I64) + (~m_bp38).to(I64) + (~m_bp39).to(I64) + (~m_bp40).to(I64) + (~m_bp41).to(I64) + (~m_bp42).to(I64) + (~m_bp43).to(I64) + (~m_bp44).to(I64) + (~m_bp45).to(I64) + (~m_bp46).to(I64) + (~m_bp47).to(I64) + (~m_bp48).to(I64) + (~m_bp49).to(I64) + (~m_bp50).to(I64) + (~m_bp51).to(I64) + (~m_bp52).to(I64) + (~m_bp53).to(I64) + (~m_bp54).to(I64) + (~m_bp55).to(I64) + (~m_bp56).to(I64) + (~m_bp57).to(I64) + (~m_bp58).to(I64) + (~m_bp59).to(I64) + (~m_bp60).to(I64) + (~m_bp61).to(I64) + (~m_bp62).to(I64)  # segment index = number of boundaries the input is not below
    r_const = _tab(SEG_START135, dev)[seg]  # load per-segment start
    r_x = _sub(r_x, 16, r_const, 16)  # exact subtract
    r_x = _requant(r_x, 16, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into mapped_input Q2.17
    r_acc = _tab(COEFF1, dev)[seg]  # load coefficient 1 of the selected segment
    r_d2 = r_d1  # register shift
    r_d1 = r_acc  # register shift
    r_acc = r_d1 * r_x  # exact product
    r_acc = _requant(r_acc, 34, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_coeff = _tab(COEFF0, dev)[seg]  # load coefficient 0 of the selected segment
    r_acc = _add(r_acc, 17, r_coeff, 17)  # exact add
    r_acc = _requant(r_acc, 17, 17, -524288, 524287, 'round_nearest', 'saturate')  # round/overflow into accumulator Q2.17
    r_acc = _requant(r_acc, 17, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_bound = 262144  # bound 4.0, Q8.16
    m_cmp = r_bound < r_x0  # clamp: input above the upper bound
    r_clip = _requant(r_x0, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_acc = _sel(m_cmp, r_clip, r_acc)  # select
    r_mir = r_x0  # register shift
    r_mir = _sub(r_acc, 16, r_mir, 16)  # exact subtract
    r_mir = _requant(r_mir, 16, 16, -16777216, 16777215, 'round_nearest', 'saturate')  # round/overflow into output Q8.16
    r_acc = _sel(m_flip, r_mir, r_acc)  # select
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


_SELFTEST = [(0.0, -3.0517578125e-05), (1.0, 0.8413848876953125), (-1.0, -0.1586151123046875), (0.1234, 0.0677337646484375), (-0.1234, -0.0556640625), (3.99, 3.989898681640625), (-3.99, -0.0001068115234375), (100.0, 100.0), (-100.0, 0.0), (1.6435402478574517, 1.561126708984375), (-2.7625594348335563, -0.0079345703125), (-5.508317712765663, 0.0), (-5.801668373657651, 0.0), (3.75924287040327, 3.7588958740234375), (4.95306692733266, 4.95306396484375), (1.2796293092061584, 1.1512603759765625), (2.7539587318079803, 2.7458343505859375), (0.523499897585074, 0.3663177490234375), (5.220869085453218, 5.2208709716796875), (3.790242649458385, 3.7899169921875), (-5.967137997958223, 0.0), (4.288851319050831, 4.288848876953125), (-5.596973096334428, 0.0), (2.7558653571593297, 2.7477874755859375), (-3.892132552769292, -0.000213623046875), (4.3581470681986385, 4.358154296875), (0.4975346429891001, 0.3436126708984375), (-2.4034573135513826, -0.019500732421875), (-0.9277533456280986, -0.163970947265625), (-5.660163946254444, 0.0), (-4.508600682005232, 0.0), (2.0474929763235643, 2.005950927734375), (1.766274138891001, 1.6979827880859375), (-256.0, 0.0), (255.99998474121094, 255.99998474121094)]


if __name__ == "__main__":
    x = torch.tensor([a for a, _ in _SELFTEST], dtype=torch.float64)
    want = torch.tensor([b for _, b in _SELFTEST], dtype=torch.float64)
    bad = int((gelu(x) != want).sum())
    print(f"{len(_SELFTEST)} reference vectors, {bad} mismatches")
    raise SystemExit(1 if bad else 0)
