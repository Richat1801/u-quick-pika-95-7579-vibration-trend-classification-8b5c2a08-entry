#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Classifies a single vibration amplitude series into one of:
  sustained_rise, step_stable, spike_recovery, no_change, insufficient_data
and estimates the onset time of a confirmed change.

Method (stdlib only, deterministic, no network):
  * Floor readings are separated from active readings by the largest
    log-gap split in the value distribution (a floor cluster is a distinct
    low cluster; glitch gaps are rejected by requiring >=5 readings above).
  * Rules A/B (fewer than 15 active readings, or active span < 14 days)
    and rule C (a clear departure only in the last 2-5 elevated readings,
    less than 7 days old) take precedence -> insufficient_data.
  * Isolated sensor glitches are removed (a point deviating from both
    neighbours while the neighbours agree); a rolling median smooths the
    log series.  A spike is a single elevated run that returns to baseline
    and stands out from any other elevated run.  A step is found by a
    two-constant grid search; a rise by a hinge (constant then linear)
    fitted in value space and in log space and averaged (the two shapes
    bracket the true onset for linear, exponential, accelerating and
    two-stage rises).  A change is accepted only when its model beats
    both a constant and a single linear model by >10 BIC points (a
    two-line model for a rise, the two-constant model for a step, which
    must also be locally sharp); otherwise the series is no_change.
    All fits are O(N) via prefix sums, so a 30,000-reading series runs
    in well under the 1.2 s case cap.
"""

import json
import math
import os
import sys


def median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _percentile(ss, p):
    if not ss:
        return 0.0
    i = int(p * (len(ss) - 1))
    return ss[max(0, min(len(ss) - 1, i))]


def detect_floor(t, v):
    """Return a list flagging floor (inactive) readings.

    The floor is a low cluster separated from the active values by a log
    gap > ln(1.5).  Among such gaps take the largest whose lower cluster
    is time-interleaved with the upper cluster (the low regime co-occurs
    with active readings) or whose gap > ln(6).  A gap whose upper side
    has fewer than 5 readings is an outlier/glitch gap, not a floor.
    """
    n = len(v)
    if n < 3:
        return [False] * n
    order = sorted(range(n), key=lambda i: math.log(v[i]))
    lv = [math.log(v[i]) for i in order]
    span = max(t) - min(t) if n > 1 else 0.0
    best = None
    for i in range(1, n):
        gap = lv[i] - lv[i - 1]
        if gap <= math.log(1.5) or i < 2 or n - i < 5:
            continue
        lt = [t[k] for k in order[:i]]
        ut = [t[k] for k in order[i:]]
        interleaved = (max(lt) > min(ut) + 0.1 * span) and (min(lt) < max(ut))
        if interleaved or gap > math.log(6.0):
            if best is None or gap > best[0]:
                best = (gap, i)
    if best is None:
        return [False] * n
    gap, i = best
    low = set(order[:i])
    return [k in low for k in range(n)]


def smooth(ct, cy):
    """Rolling median over +-4 index and +-3 days."""
    n = len(cy)
    out = []
    for i in range(n):
        lo = max(0, i - 4)
        hi = min(n, i + 5)
        while lo < i and ct[i] - ct[lo] > 3.0:
            lo += 1
        while hi - 1 > i and ct[hi - 1] - ct[i] > 3.0:
            hi -= 1
        out.append(median(cy[lo:hi]))
    return out


def _sigma_succ(cy):
    """Noise scale from successive differences of the smoothed log series."""
    if len(cy) < 3:
        return 0.01
    d = [cy[i + 1] - cy[i] for i in range(len(cy) - 1)]
    m = median(d)
    mad = median([abs(x - m) for x in d])
    return max(0.01, 1.4826 * mad / math.sqrt(2.0))


def _bic(n, sse, k):
    if n < 3 or sse <= 0:
        return float("inf") if sse <= 0 else 0.0
    return n * math.log(sse / n) + k * math.log(n)


def _lin_sse(ct, z):
    n = len(z)
    sx = sum(ct)
    sy = sum(z)
    sxx = sum(x * x for x in ct)
    sxy = sum(a * b for a, b in zip(ct, z))
    den = n * sxx - sx * sx
    if abs(den) < 1e-12:
        mu = sy / n
        return sum((y - mu) ** 2 for y in z)
    b = (n * sxy - sx * sy) / den
    a = (sy - b * sx) / n
    return sum((y - (a + b * x)) ** 2 for x, y in zip(ct, z))


def _grid_step(ct, z):
    """Two-constant grid search. Returns (sse, j) or None."""
    n = len(z)
    if n < 12:
        return None
    ps = [0.0] * (n + 1)
    ps2 = [0.0] * (n + 1)
    for i in range(n):
        ps[i + 1] = ps[i] + z[i]
        ps2[i + 1] = ps2[i] + z[i] * z[i]
    best = None
    for j in range(6, n - 6):
        sse = (ps2[j] - ps[j] * ps[j] / j) + (
            (ps2[n] - ps2[j]) - (ps[n] - ps[j]) ** 2 / (n - j)
        )
        if best is None or sse < best[0]:
            best = (sse, j)
    return best


def _hinge(ct, z, l0):
    """Constant l0 then linear, O(N) via prefix sums. Returns (sse, j, b).

    The post-segment slope and SSE for every candidate breakpoint are
    recovered from five prefix sums (t, t^2, z, z^2, t*z), so the whole
    grid costs one linear pass instead of one quadratic pass.
    """
    n = len(z)
    if n < 12:
        return None
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    pz = [0.0] * (n + 1)
    pz2 = [0.0] * (n + 1)
    ptz = [0.0] * (n + 1)
    for i in range(n):
        pt[i + 1] = pt[i] + ct[i]
        pt2[i + 1] = pt2[i] + ct[i] * ct[i]
        pz[i + 1] = pz[i] + z[i]
        pz2[i + 1] = pz2[i] + z[i] * z[i]
        ptz[i + 1] = ptz[i] + ct[i] * z[i]
    best = None
    for j in range(6, n - 6):
        tau = ct[j]
        sse_pre = pz2[j] - 2 * l0 * pz[j] + l0 * l0 * j
        np_ = n - j
        st = pt[n] - pt[j]
        st2 = pt2[n] - pt2[j]
        sz = pz[n] - pz[j]
        szz = pz2[n] - pz2[j]
        stz = ptz[n] - ptz[j]
        num = stz - tau * sz - l0 * st + l0 * tau * np_
        den = st2 - 2 * tau * st + tau * tau * np_
        b = num / den if den > 0 else 0.0
        if b < 0:
            b = 0.0
        sse_post = (szz - 2 * l0 * sz + l0 * l0 * np_) - b * num
        sse = sse_pre + sse_post
        if best is None or sse < best[0]:
            best = (sse, j, b)
    return best


def _two_line_breakpoint(ct, s):
    """Best single breakpoint for two independent lines."""
    n = len(s)
    if n < 12:
        return 0.0, max(0, n // 2)
    ps = [0.0] * (n + 1)
    ps2 = [0.0] * (n + 1)
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    pts = [0.0] * (n + 1)
    for i in range(n):
        ps[i + 1] = ps[i] + s[i]
        ps2[i + 1] = ps2[i] + s[i] * s[i]
        pt[i + 1] = pt[i] + ct[i]
        pt2[i + 1] = pt2[i] + ct[i] * ct[i]
        pts[i + 1] = pts[i] + ct[i] * s[i]

    def seg_sse(a, b):
        m = b - a
        if m < 2:
            return 0.0
        st = pt[b] - pt[a]
        st2 = pt2[b] - pt2[a]
        ss = ps[b] - ps[a]
        sts = pts[b] - pts[a]
        ss2 = ps2[b] - ps2[a]
        den = m * st2 - st * st
        if abs(den) < 1e-12:
            return ss2 - ss * ss / m
        sl = (m * sts - st * ss) / den
        ic = (ss - sl * st) / m
        return ss2 - 2 * ic * ss - 2 * sl * sts + m * ic * ic + 2 * ic * sl * st + sl * sl * st2

    best = None
    for j in range(6, n - 6):
        sse = seg_sse(0, j) + seg_sse(j, n)
        if best is None or sse < best[0]:
            best = (sse, j)
    return best


def classify(t, v):
    """Return (label, onset_time or None)."""
    n = len(t)
    if n < 15:
        return "insufficient_data", None
    fl = detect_floor(t, v)
    act_t = [t[i] for i in range(n) if not fl[i]]
    act_v = [v[i] for i in range(n) if not fl[i]]
    m = len(act_t)
    if m < 15:
        return "insufficient_data", None
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None

    cy_all = [math.log(x) for x in act_v]
    keep = [True] * m
    for i in range(1, m - 1):
        lo, hi = cy_all[i - 1], cy_all[i + 1]
        if abs(lo - hi) < math.log(1.8) and abs(cy_all[i] - (lo + hi) / 2) > math.log(2.5):
            keep[i] = False
    ct = [act_t[i] for i in range(m) if keep[i]]
    cv = [act_v[i] for i in range(m) if keep[i]]
    cy = [cy_all[i] for i in range(m) if keep[i]]
    N = len(cy)
    if N < 15:
        return "insufficient_data", None
    s = smooth(ct, cy)
    ss = sorted(s)
    B = _percentile(ss, 0.2)
    P95 = _percentile(ss, 0.95)
    delta = P95 - B
    sig_s = _sigma_succ(s)

    # ---- Rule C: a clear departure only in the last 2-5 readings ----
    tail_n = 0
    for i in range(N - 1, -1, -1):
        if cy[i] > B + 0.30:
            tail_n += 1
        else:
            break
    if 2 <= tail_n <= 5:
        first_tail_t = ct[N - tail_n]
        # last pre-departure active timestamp (raw, before glitch removal)
        pre_t = [x for x in act_t if x < first_tail_t]
        mid = (pre_t[-1] + first_tail_t) / 2.0 if pre_t else first_tail_t
        age = act_t[-1] - mid
        # is there an earlier confirmed change in the pre-tail series?
        pre_idx = [i for i in range(N) if ct[i] < first_tail_t]
        earlier = False
        if len(pre_idx) >= 12:
            pz = [cy[i] for i in pre_idx]
            pt_ = [ct[i] for i in pre_idx]
            gs = _grid_step(pt_, pz)
            if gs is not None:
                sse1, _j = gs
                mu = sum(pz) / len(pz)
                sse0 = sum((x - mu) ** 2 for x in pz)
                if _bic(len(pz), sse0, 1) - _bic(len(pz), sse1, 3) > 10:
                    earlier = True
        if age < 7.0 and not earlier:
            return "insufficient_data", None

    if delta < 0.12:
        return "no_change", None

    # ---- Spike check ----
    thr = B + 0.5 * delta
    runs = []
    i = 0
    while i < N:
        if s[i] > thr:
            j = i
            while j + 1 < N and s[j + 1] > thr and ct[j + 1] - ct[j] <= 7.0:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    big_runs = [(a, b) for a, b in runs if b - a + 1 >= 3]
    for a, b in big_runs:
        run_peak_s = math.exp(max(s[a : b + 1]) - B)
        run_peak_raw = math.exp(max(cy[a : b + 1]) - B)
        run_med_s = math.exp(median(s[a : b + 1]) - B)
        if run_peak_s < 1.8 or run_peak_raw < 2.2 or run_med_s < 1.4:
            continue
        # must stand out from other elevated runs (not recurring levels)
        other_peak = 0.0
        for a2, b2 in big_runs:
            if (a2, b2) == (a, b):
                continue
            other_peak = max(other_peak, math.exp(max(s[a2 : b2 + 1]) - B))
        if other_peak > 0 and run_peak_s < 1.25 * other_peak:
            continue
        # transient guard: a SHORT decaying run right after a gap/floor
        # block (or at the series start) is a restart transient, not a
        # spike.  A long run after a gap can be a genuine spike.
        start_i = a
        if start_i == 0:
            continue
        if ct[start_i] - ct[start_i - 1] > 7.0 and ct[b] - ct[a] < 5.0:
            continue
        # onset: steepest 2-step rise inside the run (the spike's fast
        # rise), then walk back to the last dip below half the spike height.
        pk = max(cy[a : b + 1])
        dip_thr = B + 0.5 * (pk - B)
        p = max(range(a, b + 1), key=lambda i: s[i])
        m = a + 2
        best_slope = -1e18
        for i in range(a + 2, p + 1):
            dt = ct[i] - ct[i - 2]
            if dt <= 0:
                continue
            sl = (s[i] - s[i - 2]) / dt
            if sl > best_slope:
                best_slope = sl
                m = i
        k = m - 2
        while k - 1 >= a and cy[k - 1] > dip_thr:
            k -= 1
        onset_steep = ct[k]
        # default to the run start (a clean spike rises at the run start);
        # use the steepest-rise onset only when the run's early portion is
        # a moderate elevation well below the peak (a merged run).
        peak_s = max(s[a : b + 1])
        early_max = max(s[a : m + 1]) if m > a else peak_s
        if onset_steep > ct[a] + 1.0 and early_max < B + 0.6 * (peak_s - B):
            onset = onset_steep
        else:
            onset = ct[a]
        # confirmation: enough pre readings/spans and a returning tail
        pre = [x for x in ct if x < onset]
        post = [x for x in ct if x >= onset]
        if len(pre) < 6 or (pre[-1] - pre[0] if len(pre) > 1 else 0) < 10:
            continue
        if len(post) < 5:
            continue
        # post-onset group: at least 5 readings after the run, spanning >=5d,
        # with a tail median back below B+0.5 (recovery)
        after = [i for i in range(b + 1, N)]
        if len(after) < 5 or ct[after[-1]] - ct[after[0]] < 5:
            continue
        tail = [cy[i] for i in after[-3:]]
        if median(tail) > B + 0.5:
            continue
        return "spike_recovery", onset

    # ---- Shape: rising or flat-step ----
    _sse_bp, jb = _two_line_breakpoint(ct, s)
    pre_seg = s[:jb]
    post_seg = s[jb:]
    early_post = s[jb : jb + max(2, int(0.3 * len(post_seg)))]
    late_post = s[max(jb, N - max(2, int(0.25 * N))) :]
    rising = False
    if len(early_post) >= 2 and len(late_post) >= 2:
        rising = median(late_post) - median(early_post) > 0.25

    k30 = max(6, int(0.30 * N))
    L0v = median(cv[:k30])
    L0l = median(cy[:k30])

    # model BICs (raw deglitched log series)
    mu = sum(cy) / N
    sse_const = sum((x - mu) ** 2 for x in cy)
    bic_const = _bic(N, sse_const, 1)
    sse_lin = _lin_sse(ct, cy)
    bic_lin = _bic(N, sse_lin, 2)

    if rising:
        hv = _hinge(ct, cv, L0v)
        hl = _hinge(ct, cy, L0l)
        if hv is None or hl is None:
            return "no_change", None
        tau = (ct[hv[1]] + ct[hl[1]]) / 2.0
        # A genuine rise beats both a constant and a single linear model
        # with a two-line fit; a slow drift does not, because one line
        # already fits it.  This is the drift guard: without it a steady
        # drift would be reported as a rise.
        sse_tl, _jt = _two_line_breakpoint(ct, cy)
        bic_tl = _bic(N, sse_tl, 5)
        if bic_const - bic_tl < 10 or bic_lin - bic_tl < 10:
            return "no_change", None
        onset = tau
        label = "sustained_rise"
    else:
        gs = _grid_step(ct, cy)
        if gs is None:
            return "no_change", None
        sse1, j = gs
        bic_step = _bic(N, sse1, 3)
        if bic_const - bic_step < 10 or bic_lin - bic_step < 10:
            return "no_change", None
        # sharpness: the level change across +-4 readings around the
        # breakpoint must be at least half the full step and > 0.08 log.
        step_size = abs(median(cy[j:]) - median(cy[:j]))
        short = abs(median(cy[j : j + 4]) - median(cy[max(0, j - 4) : j]))
        if short < 0.5 * step_size or short < 0.08:
            return "no_change", None
        onset = ct[j]
        label = "step_stable"

    # ---- Confirmation check ----
    pre = [x for x in ct if x < onset]
    post = [x for x in ct if x >= onset]
    if len(pre) < 6 or (pre[-1] - pre[0] if len(pre) > 1 else 0) < 10:
        return "insufficient_data", None
    if len(post) < 7 or (post[-1] - post[0] if len(post) > 1 else 0) < 14:
        return "insufficient_data", None
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(in_dir):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.readline())
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
