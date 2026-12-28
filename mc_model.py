"""Monte Carlo model of the sensor-based approval of post-tensioning.

One simulation goes over all the pours of data/pours.csv. For each pour it:
  1. draws, independently of the other pours,
       - the laboratory batch whose strength development the pour follows (equal probabilities),
       - the casting time (uniform, 07:00-15:00),
       - the time on the potential date at which the estimate reaches the threshold T (uniform over the day),
       - the pour offset b ~ N(0, tau), constant over the life of the pour,
       - the time-varying error w(t): a first-order autoregressive process with a value every half day
         (standard deviation sigma_w, correlation rho over one day), linear in between;
  2. scales the strength curve of the batch so that the estimate (strength + b + w) equals T at the drawn time;
  3. reads the estimate every 30 minutes; the notification is the first reading that reaches T + k*sigma;
  4. moves the approval to a working day. Post-tensioning is on the actual date of the pour, or on the approval
     day if this is later. An approval later than the conventional date (casting + 4 or 5 days, next working day)
     is replaced by cube tests on that date;
  5. records the true strength at notification and at post-tensioning, the delay of the notification caused by
     the margin, and the working days gained against the 4- and 5-day rules.

tau and sigma_w come from a one-way analysis of variance of the laboratory errors (estimate - cube) by batch:
tau^2 = (MSB - MSW)/n0 and sigma_w^2 = total variance - tau^2.
"""
import csv
import datetime as dt
from math import sqrt

import numpy as np
from scipy.interpolate import PchipInterpolator

# ---------------------------------------------------------------------------------------------- settings
AGE_GRID = np.arange(0.5, 21.0, 1 / 48)             # concrete age (days), one reading every 30 minutes
K_GRID = np.round(np.union1d(np.arange(0, 2.01, 0.1), [1.645]), 3)   # margin factors k (margin = k * sigma)
MAX_SHIFT = 25                                      # longest shift of the approval day considered (days)
CAST_FROM, CAST_TO = 7 / 24, 15 / 24                # casting time as a fraction of the day (07:00-15:00)
PT_TIME = 0.42                                      # post-tensioning time as a fraction of the day (about 10:00)
ONE_DAY = dt.timedelta(days=1)

# Working week of the site: Sunday-Thursday. Fridays, Saturdays and these public holidays (2022) are not worked.
HOLIDAYS = {dt.date(2022, 9, 26), dt.date(2022, 9, 27), dt.date(2022, 10, 5), dt.date(2022, 10, 10),
            dt.date(2022, 10, 17)}
EXTRA_WORKING = {dt.date(2022, 9, 23)}              # the one Friday with post-tensioning, counted as worked


# ---------------------------------------------------------------------------------------------- data
def load_lab(path):
    """Laboratory comparison: rows of (batch, age in hours, cube strength in MPa, sensor estimate in MPa)."""
    with open(path, encoding="utf-8") as f:
        return [(int(r["batch"]), float(r["age_h"]), float(r["cube_strength_MPa"]), float(r["estimate_MPa"]))
                for r in csv.DictReader(f)]


def load_pours(path):
    """Pours: rows of (name, casting date, potential date = threshold reached, actual post-tensioning date)."""
    day = dt.date.fromisoformat
    with open(path, encoding="utf-8") as f:
        return [(r["pour"], day(r["casting_date"]), day(r["potential_date"]), day(r["post_tensioning_date"]))
                for r in csv.DictReader(f)]


# ---------------------------------------------------------------------------------------------- calendar
def nonworking(d):
    if d in EXTRA_WORKING:
        return False
    return d.weekday() in (4, 5) or d in HOLIDAYS   # weekdays 4, 5 = Friday, Saturday


def next_working(d):
    while nonworking(d):
        d += ONE_DAY
    return d


def working_days(a, b):
    """Working days after a, up to and including b."""
    n, d = 0, a + ONE_DAY
    while d <= b:
        n += 0 if nonworking(d) else 1
        d += ONE_DAY
    return n


def gain(post_tensioning, conventional):
    """Working days gained against the conventional date. Post-tensioning on or after that date counts 0."""
    return working_days(post_tensioning, conventional) if post_tensioning < conventional else 0


def net_gain(post_tensioning, conventional):
    """As gain(), but post-tensioning after the conventional date counts as a loss."""
    if post_tensioning > conventional:
        return -working_days(conventional, post_tensioning)
    return gain(post_tensioning, conventional)


def calendar_tables(pours):
    """For each pour and each shift of the approval day (0, 1, ... days after the potential date): the age at
    post-tensioning (days from the casting date) and the working days gained against the 4- and 5-day rules, first
    gross (gain), then net of late pours (net_gain)."""
    tables = []
    for name, cast, potential, actual in pours:
        conv4, conv5 = next_working(cast + 4 * ONE_DAY), next_working(cast + 5 * ONE_DAY)
        rows = []
        for shift in range(MAX_SHIFT + 1):
            day = potential + shift * ONE_DAY
            approval = next_working(day)
            in_time = day <= actual                                     # approval no later than the actual date
            pt = actual if in_time else approval                        # sensor-based post-tensioning
            pt4 = actual if in_time else max(actual, min(approval, conv4))   # cube tests on the conventional
            pt5 = actual if in_time else max(actual, min(approval, conv5))   # date as a fallback
            rows.append(((pt - cast).days, gain(pt4, conv4), gain(pt5, conv5),
                         net_gain(pt4, conv4), net_gain(pt5, conv5)))
        tables.append(dict(name=name, potential_age=(potential - cast).days, same_day=(actual == potential),
                           table=np.array(rows, dtype=float),
                           gain4_actual=gain(actual, conv4), gain5_actual=gain(actual, conv5),
                           net4_actual=net_gain(actual, conv4), net5_actual=net_gain(actual, conv5),
                           gain4_potential=gain(next_working(potential), conv4),
                           gain5_potential=gain(next_working(potential), conv5)))
    return tables


# ---------------------------------------------------------------------------------------------- laboratory inputs
def lab_inputs(lab):
    """Strength curves of the batches on AGE_GRID and the error components estimated from the laboratory data."""
    batches = sorted({row[0] for row in lab})
    rows = {b: np.array([(h, cube, est) for bb, h, cube, est in lab if bb == b]) for b in batches}

    curves = []
    for b in batches:
        t, f = rows[b][:, 0] / 24, rows[b][:, 1]
        order = np.argsort(t)
        t, f = t[order], np.maximum.accumulate(f[order])                # monotone: strength cannot fall
        g = PchipInterpolator(np.log(t), f, extrapolate=True)(np.log(AGE_GRID))
        g = np.maximum(g, 0.5)
        g[AGE_GRID > t[-1]] = f[-1]                                     # constant after the last test
        curves.append(g)

    err = {b: rows[b][:, 2] - rows[b][:, 1] for b in batches}           # error = estimate - cube strength
    all_err = np.concatenate([err[b] for b in batches])
    n_b = np.array([len(err[b]) for b in batches])
    mean_b = np.array([err[b].mean() for b in batches])
    N, G = len(all_err), len(batches)
    msw = sum(((err[b] - err[b].mean()) ** 2).sum() for b in batches) / (N - G)      # within batches
    msb = (n_b * (mean_b - all_err.mean()) ** 2).sum() / (G - 1)                     # between batches
    n0 = (N - (n_b ** 2).sum() / N) / (G - 1)
    tau = sqrt(max((msb - msw) / n0, 0.0))
    sigma = all_err.std(ddof=1)
    sigma_w = sqrt(max(sigma ** 2 - tau ** 2, 0.0))

    cube = np.concatenate([rows[b][:, 1] for b in batches])
    slope, intercept = np.polyfit(cube, all_err, 1)                     # error against strength
    return dict(batches=batches, curves=np.array(curves), sigma=float(sigma), tau=tau, sigma_w=sigma_w,
                sigma_w_anova=sqrt(msw), batch_means={b: float(err[b].mean()) for b in batches},
                error_vs_strength=(float(intercept), float(slope)))


# ---------------------------------------------------------------------------------------------- error processes
def ar1_half_day(rng, n, sd, rho_day, knot=0.5):
    """AR(1) with a value every half day (correlation rho_day over one day), linear between the values."""
    knots = np.arange(AGE_GRID[0], AGE_GRID[-1] + knot, knot)
    phi = rho_day ** knot
    x = np.empty((n, len(knots)))
    x[:, 0] = rng.normal(0, sd, n)
    for j in range(1, len(knots)):
        x[:, j] = phi * x[:, j - 1] + rng.normal(0, sd * np.sqrt(1 - phi ** 2), n)
    pos = (AGE_GRID - knots[0]) / knot
    i = np.floor(pos).astype(int)
    frac = pos - i
    return x[:, i] * (1 - frac) + x[:, np.minimum(i + 1, len(knots) - 1)] * frac


def ar1_30_min(rng, n, sd, corr_hours):
    """AR(1) with a value at every 30-minute reading and a correlation time of corr_hours (stress case)."""
    phi = np.exp(-0.5 / corr_hours)
    x = np.empty((n, len(AGE_GRID)))
    x[:, 0] = rng.normal(0, sd, n)
    eps = rng.normal(0, sd * np.sqrt(1 - phi ** 2), (n, len(AGE_GRID) - 1))
    for j in range(1, len(AGE_GRID)):
        x[:, j] = phi * x[:, j - 1] + eps[:, j - 1]
    return x


# ---------------------------------------------------------------------------------------------- simulation
def simulate(lab, calendar, T, n, seed=7, tau=None, sigma_w=None, error_scale=1.0, rho_day=0.5, corr_hours=None,
             noise=0.0, bias=(0.0, 0.0), batches=None, margin_sigma=None, cutoff_hour=None):
    """Runs n simulations of all the pours for a threshold T (MPa) and every margin factor in K_GRID.

    Options (the defaults give the base case):
      tau, sigma_w   standard deviations of the pour offset and of the time-varying error (default: laboratory)
      error_scale    multiplies both error components
      rho_day        correlation of the time-varying error over one day
      corr_hours     if given, the time-varying error is an AR(1) at 30-min steps with this correlation time
      noise          standard deviation of an independent noise added to every reading (MPa)
      bias           (a, c): systematic error a + c * strength added to the estimate
      batches        indices of the laboratory batches to draw the strength curve from (default: all)
      margin_sigma   sigma used in the margin k * sigma (default: laboratory sigma)
      cutoff_hour    post-tensioning on the day of the notification only if it came before this hour

    Returns a dict with one entry per margin factor:
      below_notification, below_pt   share of the pours with the true strength below T
      delay                          delay of the notification caused by the margin (days), all pours
      ratio                          true strength / T at post-tensioning, all pours
      gain4, gain5                   working days gained in each simulation (sum over the pours)
      net4, net5                     the same, with late pours counted as losses
    """
    tau = (lab["tau"] if tau is None else tau) * error_scale
    sigma_w = (lab["sigma_w"] if sigma_w is None else sigma_w) * error_scale
    sigma = lab["sigma"] if margin_sigma is None else margin_sigma
    cutoff = None if cutoff_hour is None else cutoff_hour / 24
    batches = list(range(len(lab["curves"]))) if batches is None else batches
    a, c = bias
    rng = np.random.default_rng(seed)
    nk, row = len(K_GRID), np.arange(n)
    last = len(AGE_GRID) - 1
    out = dict(below_notification=np.zeros(nk), below_pt=np.zeros(nk), delay=[[] for _ in K_GRID],
               ratio=[[] for _ in K_GRID], gain4=np.zeros((nk, n)), gain5=np.zeros((nk, n)),
               net4=np.zeros((nk, n)), net5=np.zeros((nk, n)))

    for pour in calendar:
        # 1. random quantities of the pour
        latest = cutoff if (cutoff is not None and pour["same_day"]) else 1
        u = rng.uniform(0, latest, n)                                   # time of day the estimate reaches T
        cast_time = rng.uniform(CAST_FROM, CAST_TO, n)
        shape = lab["curves"][rng.choice(batches, n)]                   # strength curve of the drawn batch
        offset = rng.normal(0, tau, n)[:, None]
        if corr_hours is None:
            varying = ar1_half_day(rng, n, sigma_w, rho_day)
        else:
            varying = ar1_30_min(rng, n, sigma_w, corr_hours)
        error = offset + varying
        if noise:
            error = error + rng.normal(0, noise, error.shape)

        # 2. true strength, scaled so that the estimate equals T at the drawn time
        age_cross = pour["potential_age"] + u - cast_time
        j0 = np.clip(np.searchsorted(AGE_GRID, age_cross), 0, last)
        scale = (T - error[row, j0] - a) / ((1 + c) * shape[row, j0])
        strength = scale[:, None] * shape
        estimate = strength * (1 + c) + a + error

        # 3.-5. notification, post-tensioning and working days for every margin factor
        reached = estimate >= T
        t0 = AGE_GRID[np.where(reached.any(1), reached.argmax(1), last)]     # notification without a margin
        for ik, k in enumerate(K_GRID):
            reached = estimate >= T + k * sigma
            i_notif = np.where(reached.any(1), reached.argmax(1), last)
            t_notif = AGE_GRID[i_notif]
            delay = np.maximum(t_notif - t0, 0)
            s = u + delay                                               # days after the start of the potential date
            shift = np.floor(s).astype(int)
            if cutoff is not None:
                shift = shift + ((s - np.floor(s)) > cutoff)            # after the cut-off: next day
            tab = pour["table"][np.minimum(shift, MAX_SHIFT)]
            age_pt = np.maximum(tab[:, 0] + PT_TIME - cast_time, t_notif)
            i_pt = np.clip(np.searchsorted(AGE_GRID, age_pt), 0, last)
            out["below_notification"][ik] += (strength[row, i_notif] < T).sum()
            out["below_pt"][ik] += (strength[row, i_pt] < T).sum()
            out["delay"][ik].append(delay)
            out["ratio"][ik].append(strength[row, i_pt] / T)
            out["gain4"][ik] += tab[:, 1]
            out["gain5"][ik] += tab[:, 2]
            out["net4"][ik] += tab[:, 3]
            out["net5"][ik] += tab[:, 4]

    total = n * len(calendar)
    out["below_notification"] /= total
    out["below_pt"] /= total
    out["delay"] = [np.concatenate(x) for x in out["delay"]]
    out["ratio"] = [np.concatenate(x) for x in out["ratio"]]
    return out


def summary(result, k):
    """Main numbers of one result at the margin factor k."""
    i = int(np.argmin(abs(K_GRID - k)))
    q = np.percentile
    delay = result["delay"][i]
    return dict(k=float(K_GRID[i]),
                below_notification=100 * result["below_notification"][i],          # %
                below_pt=100 * result["below_pt"][i],                              # %
                delay_median=float(np.median(delay)), delay_q25=float(q(delay, 25)), delay_q75=float(q(delay, 75)),
                ratio_p5=float(q(result["ratio"][i], 5)),
                gain4=[float(q(result["gain4"][i], p)) for p in (10, 50, 90)],
                gain5=[float(q(result["gain5"][i], p)) for p in (10, 50, 90)],
                net4=float(np.median(result["net4"][i])), net5=float(np.median(result["net5"][i])))
