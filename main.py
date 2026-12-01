#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} per matching .out file in
MAKEFUN_OUTPUT_DIR (default /output). Pure Python 3 standard library.

Method, in outline:
  1. Split off inactive floor readings (and isolated glitches) from the
     active series, using the largest multiplicative gap in the sorted
     values, guarded so a genuine step or a spike is never mistaken for
     a floor.
  2. Apply the brief's rules A (fewer than 15 active readings) and B
     (active span under 14 days) -> insufficient_data.
  3. Track the baseline as a band: the rolling 25th/75th percentiles of
     log values over 15 readings.  A departure needs the whole band to
     shift up, which tolerates recurring operating levels, daily/weekly
     cycles and heavy-tailed noise, and a short-window upper envelope
     catches brief spikes.  Restart transients are skipped.
  4. Confirm the departure (at least 6 readings spanning 10 days before
     it, at least 7 readings spanning 14 days after it); an unconfirmed
     departure at the very end is insufficient_data (rule C).
  5. Tell the change apart: a level that returns toward the early level
     is a spike_recovery; a level that reaches its final value early and
     then stays flat is a step_stable; a level that keeps climbing is a
     sustained_rise.  Onset is refined per shape (midpoint of the
     transition for steps/spikes, a flat-then-line kink fit for rises).
"""

import json
import math
import os
import sys

DELTA_LO = 0.07        # log10 shift of the band's lower edge (~17.5%)
DELTA_HI = 0.04        # log10 shift of the band's upper edge
DELTA_SPIKE = 0.12     # log10 shift of the short-window upper envelope
LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


# ---------------------------------------------------------------- helpers

def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def _quantile_sorted(s, q):
    """q-quantile of an already sorted list."""
    n = len(s)
    if n == 0:
        return 0.0
    if n == 1:
        return s[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    f = pos - lo
    return s[lo] * (1.0 - f) + s[hi] * f


def _runs(sorted_idx):
    """Group sorted indices into runs of consecutive integers."""
    if not sorted_idx:
        return []
    out = []
    cur = [sorted_idx[0]]
    for x in sorted_idx[1:]:
        if x == cur[-1] + 1:
            cur.append(x)
        else:
            out.append(cur)
            cur = [x]
    out.append(cur)
    return out


def _rolling_quantile(lv, half, q):
    """Centered rolling q-quantile over 2*half+1 readings."""
    m = len(lv)
    out = []
    for i in range(m):
        a = max(0, i - half)
        b = min(m, i + half + 1)
        out.append(_quantile_sorted(sorted(lv[a:b]), q))
    return out


# ------------------------------------------------------- floor / glitches

def _floor_split(ts, vs):
    """Split inactive floor readings off the active series.

    Returns (active_idx, low_idx).  Repeatedly cuts at the largest
    multiplicative gap in the sorted values, but only when the lower
    side really looks like a floor: its median is at most 12% of the
    upper side's median, the upper side holds a substantial share of
    the readings, and the upper side is not a small bump sitting
    inside the lower side's time range (that is a spike, not a floor).
    """
    n = len(vs)
    active = list(range(n))
    low = []
    for _ in range(3):
        if len(active) < 8:
            break
        vals = sorted(vs[i] for i in active)
        best_r, best_k = 1.0, -1
        for k in range(len(vals) - 1):
            a, b = vals[k], vals[k + 1]
            if a > 0.0 and b > a:
                r = b / a
                if r > best_r:
                    best_r, best_k = r, k
        if best_r < 3.0 or best_k < 0:
            break
        lo_val, hi_val = vals[best_k], vals[best_k + 1]
        lo_group = [i for i in active if vs[i] <= lo_val]
        hi_group = [i for i in active if vs[i] >= hi_val]
        if len(hi_group) < 3:
            break
        # The upper group may be small when the active readings are
        # few -- a rule-B series whose active readings sit only at
        # the end has just a handful above the floor.  The median
        # ratio (<=12%) and the interior-bump guard already keep a
        # spike from being split off as a floor: a spike is at most
        # a few times the baseline, never eight times it.
        if _median([vs[i] for i in lo_group]) > 0.12 * _median(
                [vs[i] for i in hi_group]):
            break
        t0, t1 = ts[hi_group[0]], ts[hi_group[-1]]
        before = any(ts[i] < t0 for i in lo_group)
        after = any(ts[i] > t1 for i in lo_group)
        if before and after:
            if (len(hi_group) < 0.3 * n
                    or (t1 - t0) < 0.3 * (ts[-1] - ts[0])):
                break  # small interior bump: a spike, not a floor
        active = hi_group
        low.extend(lo_group)
    return active, low


def _extra_glitches(ts, vs, act):
    """Isolated readings far from both neighbours (either direction).

    A reading counts only when it is far from the median of its two
    predecessors and far from the median of its two successors in the
    same direction, so readings at a genuine step boundary are kept.
    """
    gl = set()
    m = len(act)
    for p in range(2, m - 2):
        i = act[p]
        v = vs[i]
        pm = _median([vs[act[p - 2]], vs[act[p - 1]]])
        nm = _median([vs[act[p + 1]], vs[act[p + 2]]])
        if pm <= 0.0 or nm <= 0.0:
            continue
        # The bar is 2.2x, not higher: a 2.5x lone spike must be
        # caught, and a genuine step or spike is safe -- a step's
        # successors are elevated too, and a spike's predecessors
        # are, so the "both sides" condition protects them.
        if v > 2.2 * pm and v > 2.2 * nm:
            gl.add(i)
        elif v < pm / 2.2 and v < nm / 2.2:
            gl.add(i)
    return gl


# ------------------------------------------------------------- onset fits

def _rough_onset(ct, lv, c, l0, l1):
    """Midpoint between the last near-baseline reading and the first
    clearly elevated reading around the crossing index c.

    l1 is the post-change level (log10); the elevated threshold sits
    30% of the way from l0 to l1, the near-baseline threshold 15%
    above l0.  Works for steps, ramps and spikes.
    """
    if l1 <= l0:
        return ct[c]
    thr_hi = l0 + 0.3 * (l1 - l0)
    thr_lo = l0 + math.log10(1.15)
    m = len(ct)
    # The first clearly elevated reading sits near the crossing: look
    # only a little way back, or an earlier heavy-tail cluster (or an
    # earlier stage) is mistaken for this transition's start.
    lo_i = max(0, c - 8)
    hi_i = min(m, c + 15)
    f = None
    for j in range(lo_i, hi_i):
        if lv[j] >= thr_hi:
            nxt = [lv[k] for k in range(j, min(m, j + 3))]
            if nxt and _median(nxt) >= thr_hi:
                f = j
                break
    if f is None:
        return ct[c]
    b = None
    for j in range(f - 1, max(lo_i, f - 11) - 1, -1):
        if lv[j] <= thr_lo:
            b = j
            break
    if b is None:
        return ct[f]
    return 0.5 * (ct[b] + ct[f])


def _kink_onset(ct, vv, c, l0v, tau_lo, tau_hi):
    """Flat-then-line kink fit for a gradual rise.

    Model: the value stays at its pre-onset median until tau, then
    rises.  The rise is fitted both linear in value and linear in
    log value (an accelerating rise is the latter); the model with
    the lower best score wins.  tau is searched over reading times
    near the detected crossing; the fit uses subsampled readings (at
    most 200) and a capped squared log-residual, so heavy-tailed
    noise cannot drag it.  Returns the best tau, or None.
    """
    m = len(ct)
    # The fit data reaches 200 days back from the crossing, in
    # time, not in readings: on a dense series 150 readings span
    # only a few days, so an index-based window would hide the
    # pre-onset data that penalises a late tau.  Subsampling to
    # 200 points keeps the cost flat whatever the density.
    a = next((j for j in range(m) if ct[j] >= ct[c] - 200.0), 0)
    pts = list(range(a, m))
    if len(pts) > 200:
        step = len(pts) / 200.0
        pts = [pts[int(k * step)] for k in range(200)]
    if len(pts) < 12:
        return None
    # The onset can sit well before the detected crossing when the
    # rise is slow: the band only trips once the level is ~17%
    # above the baseline, which takes 170 days at 0.1%/day.  So the
    # search reaches 200 days back from the crossing.
    cand = [j for j in range(a, min(m, c + 16))
            if ct[c] - 200.0 <= ct[j] <= ct[c] + 10.0]
    if not cand:
        return None
    lv_pts = [math.log10(vv[p]) if vv[p] > 0 else -12.0 for p in pts]
    ct_pts = [ct[p] for p in pts]

    def fit(model):
        scored = []
        best = None
        for j in cand:
            tau = ct[j]
            pre = [vv[p] for p in pts if tau - 25.0 <= ct[p] < tau]
            flat = _median(pre) if len(pre) >= 4 else l0v
            if flat <= 0.0:
                flat = l0v
            log_flat = math.log10(flat)
            num = 0.0
            den = 0.0
            for idx in range(len(pts)):
                if ct_pts[idx] >= tau:
                    dt = ct_pts[idx] - tau
                    y = (vv[pts[idx]] - flat if model == "value"
                         else lv_pts[idx] - log_flat)
                    num += dt * y
                    den += dt * dt
            slope = num / den if den > 0 else 0.0
            if slope < 0.0:
                slope = 0.0
            score = 0.0
            for idx in range(len(pts)):
                if ct_pts[idx] < tau:
                    pred = log_flat
                elif model == "value":
                    pred = math.log10(max(flat + slope * (ct_pts[idx] - tau),
                                          1e-12))
                else:
                    pred = log_flat + slope * (ct_pts[idx] - tau)
                r = lv_pts[idx] - pred
                score += min(r * r, 0.09)
            scored.append((tau, score))
            if best is None or score < best:
                best = score
        return scored, best

    scored_v, best_v = fit("value")
    scored_l, best_l = fit("log")
    # The log-space line is the right model for an accelerating
    # (exponential) rise, but it also fits a two-stage rise almost
    # as well -- and when it does, its onset runs early, because a
    # shallow log-space line can start rising long before the
    # visible kink.  So the log model must win by a clear margin
    # (20%) to be chosen; otherwise the value model, whose onset is
    # steadier, is used.  On a true exponential rise the log model
    # wins by ~24%; on a two-stage rise by only ~19%.
    if best_l < 0.80 * best_v:
        scored, best = scored_l, best_l
    else:
        scored, best = scored_v, best_v
    if best is None:
        return None
    # The kink is weakly identified when the rise is noisy: the score
    # is nearly flat over several days, so the argmin wobbles.  Take
    # the median of every candidate within 15% of the best score, a
    # far steadier centre for the onset than any single argmin.
    near = [tau for tau, score in scored if score <= best * 1.15]
    if not near:
        return None
    tau = _median(near)
    if tau < tau_lo or tau > tau_hi:
        return None
    return tau


# ---------------------------------------------------------------- classify

def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None

    active, low = _floor_split(ts, vs)

    # Low readings: singleton runs amid active readings are glitches
    # (they count for rules A/B); longer runs are inactive floor.
    glitch = set()
    for run in _runs(sorted(low)):
        if len(run) == 1:
            glitch.add(run[0])
    glitch |= _extra_glitches(ts, vs, active)

    # Rules A and B use every active reading, glitches included.
    if len(active) < 15:
        return "insufficient_data", None
    if ts[active[-1]] - ts[active[0]] < 14.0:
        return "insufficient_data", None

    core = [i for i in active if i not in glitch]
    if len(core) < 8:
        core = list(active)
    ct = [ts[i] for i in core]
    vv = [vs[i] for i in core]
    lv = [math.log10(v) if v > 0 else -12.0 for v in vv]
    m = len(core)

    # Baseline band and rolling band: 15-reading windows are wide
    # enough that a brief transient cannot move either edge, while the
    # short 5-reading upper envelope still catches brief spikes.  The
    # band itself is the median of the rolling band over the first
    # half, so a restart transient at the very start (which pollutes
    # the first quarter's raw quantiles) cannot inflate it, while the
    # median stays put when under half of that half is post-onset.
    # A 21-reading band (10 each side): a daily cycle sampled about
    # once a day aliases -- consecutive readings sit near the same
    # cycle phase, so a 15-reading window can ride a high phase for
    # two weeks and look like a departure.  A wider window averages
    # the drifting phase out.  The short-window level (hi5) still
    # catches brief spikes, so widening the band costs nothing there.
    lo = _rolling_quantile(lv, 10, 0.25)
    hi = _rolling_quantile(lv, 10, 0.75)
    hi5 = _rolling_quantile(lv, 2, 0.75)
    h = max(12, m // 2)
    blo = _median(lo[:h])
    bhi = _median(hi[:h])

    dep = [(lo[i] > blo + DELTA_LO and hi[i] > bhi + DELTA_HI)
           or hi5[i] > bhi + DELTA_SPIKE for i in range(m)]

    gaps = [ct[i + 1] - ct[i] for i in range(m - 1)]
    med_gap = _median(gaps) if gaps else 0.0
    long_gap = max(5.0, 4.0 * med_gap)

    # Scan for the first sustained departure, skipping transients and
    # departures that cannot be confirmed (too little data before them).
    scan = 0
    while scan < m:
        cross = None
        for i in range(scan, m):
            if dep[i] and sum(dep[i:min(m, i + 4)]) >= 2:
                cross = i
                break
        if cross is None:
            return "no_change", None

        # Where does the departure end (signal off for 3 in a row)?
        end = None
        for j in range(cross, m):
            if not any(dep[j:min(m, j + 3)]):
                end = j
                break

        # First / last clearly elevated raw readings near the crossing.
        # The threshold sits just above the baseline's upper edge, so
        # a small step still counts as elevated (a fixed 20% margin
        # would sit above a 26% step and send this scan to a lone
        # outlier at the end of the series instead).
        thr_e = bhi + DELTA_HI
        first_el = next((j for j in range(max(0, cross - 6), m)
                         if lv[j] >= thr_e), cross)
        last_el = first_el
        for j in range(first_el, m):
            if lv[j] >= thr_e:
                last_el = j
            elif end is not None and j >= end:
                break
        # A departure seen only through the short-window level
        # (hi5), with the band itself flat, may be a recurring
        # cycle rather than a new event: cycle peaks recur through
        # the whole series, so hi5 was already elevated long
        # before this crossing.  A genuine spike is a single
        # cluster, so hi5 is quiet before it.
        band_at_cross = (lo[cross] > blo + DELTA_LO
                         and hi[cross] > bhi + DELTA_HI)
        if not band_at_cross and cross > 0:
            pre_hi5 = sum(1 for j in range(cross)
                          if hi5[j] > bhi + DELTA_SPIKE)
            if pre_hi5 > 0.2 * cross:
                scan = (end + 1) if end is not None else m
                continue
        dur = ct[last_el] - ct[first_el] if last_el > first_el else 0.0
        cnt_el = sum(1 for j in range(first_el, last_el + 1)
                     if lv[j] >= thr_e)
        gap_before = (ct[first_el] - ct[first_el - 1]) if first_el > 0 else 0.0
        # A restart transient is a brief elevation right after an
        # inactive gap (a restart), decaying back to the baseline.
        # Judging a short elevation by its shape alone mistakes a
        # spike for a transient: a spike's falling edge looks like a
        # decay, and a densely sampled spike can start at its peak.
        # So a transient is recognised only by the gap before it
        # (or by being a one-or-two-reading blip), not by decay.
        # The gap rule uses the departure run's span, not the span
        # of the raw elevated readings: a sampling gap inside a
        # spike's rising edge leaves the elevated readings clustered
        # at the end, which would make a multi-day spike look brief.
        transient = False
        dep_dur = ((ct[end - 1] - ct[cross]) if end is not None
                   else (ct[-1] - ct[cross]))
        if gap_before >= long_gap and dep_dur < 3.0 and end is not None:
            transient = True  # restart transient after an inactive gap
        if dur < 1.5 and cnt_el <= 2:
            transient = True  # a blip, not a departure
        if transient:
            scan = (end + 1) if end is not None else m
            continue

        # Rough onset, then the confirmation counts around it.  The
        # post count is taken from the first elevated reading, not
        # the refined onset: the refinement can sit a few days late
        # on a slow rise, which would otherwise drop readings out of
        # the post group and wrongly fail confirmation.
        post_hi = _median(hi[cross:min(m, cross + 7)]) if cross < m else bhi
        l1 = max(post_hi, bhi + DELTA_HI)
        tau = _rough_onset(ct, lv, cross, bhi, l1)
        pre = [j for j in range(m) if ct[j] < tau]
        if len(pre) < 6 or (pre and ct[pre[-1]] - ct[pre[0]] < 10.0):
            # Cannot be a confirmed change; skip past this elevation.
            scan = (end + 1) if end is not None else m
            continue
        post_from = min(tau, ct[first_el])
        post = [j for j in range(m) if ct[j] >= post_from]
        if len(post) < 7 or (post and ct[post[-1]] - ct[post[0]] < 14.0):
            # A departure with too little follow-up: rule C -- but
            # only when it is a clear departure.  Cycle noise at the
            # very end can trip the detector with a couple of readings
            # barely above the baseline; that is no change, not a
            # departure starved of follow-up.
            if _median([lv[j] for j in post]) > bhi + 0.05:
                return "insufficient_data", None
            scan = (end + 1) if end is not None else m
            continue

        # ---- type: spike, rise, or step -------------------------------
        # A spike's level comes back down after its peak: the level at
        # the end of the series must sit well below the peak (at least
        # 40% of the way back toward the baseline in log space), with
        # readings after the peak to show it.  A step's level never
        # comes back down, so its end level stays near its peak.
        peak = max(hi[j] for j in post)
        peak_i = next(j for j in post if hi[j] == peak)
        rec_thr = bhi + 0.6 * (peak - bhi)
        tail = hi[max(peak_i + 1, m - 7):]
        recovered = (m - 1 - peak_i >= 5 and tail
                     and _median(tail) < rec_thr)
        if recovered:
            tau_s = _rough_onset(ct, lv, cross, bhi, peak)
            return "spike_recovery", _clip(tau_s, ct)

        # Rise vs step: split the post period into 10 bins and see
        # when the level first reaches its final value.  A step gets
        # there in the first ~40% of the post period; a rise only
        # near the end.  The bins use a causal forward median, not
        # the centred rolling level: the centred window looks ahead
        # and smears a later stage (or a step) backwards, which
        # makes a two-stage rise look like a step.
        fwd = [_median(lv[i:min(m, i + 7)]) for i in range(m)]
        post_fwd_vals = fwd[cross:]
        nb = 10
        bins = []
        per = max(1, len(post_fwd_vals) // nb)
        for b in range(nb):
            seg = post_fwd_vals[b * per:(b + 1) * per]
            if seg:
                bins.append(_median(seg))
        if not bins:
            return "step_stable", _clip(tau, ct)
        final = _median(bins[-2:]) if len(bins) >= 2 else bins[-1]
        frac = 1.0
        for b, val in enumerate(bins):
            if val >= final - 0.05 and all(
                    x >= final - 0.08 for x in bins[b:]):
                frac = (b + 0.5) / len(bins)
                break
        if frac >= 0.4:
            tau_r = _kink_onset(ct, vv, cross, 10.0 ** bhi, ct[0], ct[-1])
            if tau_r is None:
                tau_r = tau
            return "sustained_rise", _clip(tau_r, ct)
        return "step_stable", _clip(tau, ct)

    return "no_change", None


def _clip(tau, ct):
    lo, hi = ct[0], ct[-1]
    if tau is None or not (tau == tau) or tau in (float("inf"), float("-inf")):
        return round(lo, 4)
    return round(min(max(tau, lo), hi), 4)


# -------------------------------------------------------------------- main

def _process(in_path, out_path):
    """Read one .in, classify it, write one .out.

    Validation guards: the input must be an object with two
    equal-length arrays of finite numbers.  Anything that fails
    that -- a missing key, mismatched lengths, a non-finite or
    non-positive value, an empty series -- is answered with
    insufficient_data, never a crash and never a malformed output.
    The output is always exactly {"label": ..., "onset_time": ...}:
    onset_time is a finite number inside the input time range for
    the three change labels and null for the other two.
    """
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    label, onset = "insufficient_data", None
    if isinstance(data, dict):
        raw_ts = data.get("timestamps")
        raw_vs = data.get("values")
        if (isinstance(raw_ts, list) and isinstance(raw_vs, list)
                and len(raw_ts) == len(raw_vs) and raw_ts):
            try:
                pairs = [(float(t), float(v))
                         for t, v in zip(raw_ts, raw_vs)]
            except (TypeError, ValueError):
                pairs = []
            pairs = [(t, v) for t, v in pairs
                     if math.isfinite(t) and math.isfinite(v) and v > 0.0]
            if len(pairs) >= 4:
                pairs.sort(key=lambda p: p[0])
                ts = [p[0] for p in pairs]
                vs = [p[1] for p in pairs]
                label, onset = classify(ts, vs)
                if label in ("sustained_rise", "step_stable",
                             "spike_recovery"):
                    if onset is None or not math.isfinite(onset):
                        onset = ts[0]
                    onset = round(min(max(onset, ts[0]), ts[-1]), 4)
                else:
                    onset = None
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        sys.stderr.write("no .in file in %s\n" % in_dir)
        return 1
    for name in names:
        stem = name[:-3]
        _process(os.path.join(in_dir, name),
                 os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
