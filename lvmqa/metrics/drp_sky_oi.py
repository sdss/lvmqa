"""
qa_sky_oi - [OI]6300 sky-line subtraction quality (v1.16).

The sky [OI]6300 airglow line varies strongly with time and position, and science fields can
emit nebular [OI]6300 at almost the same wavelength (Galactic velocities: within +-0.6 A of the sky
line, LSF FWHM ~1.6 A). A sky-subtraction error is an ADDITIVE residual common to all fibers,
nebular [OI] varies from fiber to fiber and follows the other nebular lines. Per good science fiber:

    R = integrated FLUX residual in LINE (6299-6302 A), linear continuum from CONT
        (6289.5-6296 / 6316-6319.5 A: avoids OH 6287.5, 6297.5-6298.5, 6306.9, 6321 A and [SIII]6312)
    S = the same integral of the SKY extension (sky [OI] line flux)
    H = Halpha flux (+-4 A around the median Halpha centroid; v = 0 if the median Halpha
        peak has S/N < min_ha_snr), errors from IVAR.

1. Robust weighted fit R/S = a + b H/S (Huber IRLS, bootstrap error): the intercept a is the
   residual where the nebular emission vanishes, as a fraction of the sky line. b is the nebular
   [OI]/Halpha ratio inside the sky window (diagnostic). Combined and per spectrograph.
2. floor = median R/S of the faintest-Halpha 20% of the fibers (check of the extrapolation).
3. Sky telescopes: SkyE / SkyW fiber residuals, weighted with the header weights SKYEW / SKYWW
   (wE R_E/S_E + wW R_W/S_W). They contain no science signal and follow the science residual
   (test on DRP 1.2.0 / 1.3.2: correlation 0.99, scatter 0.02-0.03).
4. beta / gamma: shift [A] and width [A^2] terms of the median residual profile of the faint
   fibers (alpha S + beta S' + gamma S''): diagnostics only (biased by offset nebular [OI]).

Classification (per spectrograph, exposure = worst spectrograph; v1.16c):
    gate      |a| > nsig x e_a (significance)
    severity  |a| / per-fiber noise of R (a_noise) > warn_noise (2) / major_noise (5) -> WARNING /
              MAJOR: the bias of a single-fiber nebular [OI] measurement in units of its statistical
              error (the residual is systematic and does not average down when binning). The
              fraction of the sky line (a_rel) is kept as a value (sky-model accuracy, DRP comparison).
    caps      MAJOR -> WARNING if the residual is positive, not confirmed by the sky telescopes
              (sky-fiber estimate missing or off by more than consist_tol + 10% of the residual)
              AND nebular [OI] is present (neb_p90 >= neb_frac x residual): possibly a nebular
              [OI] background; or if intercept and faint-fiber floor differ by > consist_tol
              (extrapolation to Halpha = 0 uncertain). A negative residual cannot be nebular.
              In DRP 1.4 the sky fibers stay at ~0 (not independent of the sky model), so the
              sky-fiber check alone no longer caps (v1.16b).
    broken    |a| > absurd_rel x the sky line -> MAJOR without gate or caps.
Values in units of the sky [OI] line (a_rel), of the error of a (a_snr), of the per-fiber
noise (a_noise), in the DAP flux unit 1e-16 erg/s/cm2 per fiber (a_flux, noise_flux) and of the
nebular [OI] at the Halpha p90 (a_neb). Classification shared with recalc (classify_sp / classify_exposure).
"""

from __future__ import annotations

import warnings

import numpy as np

from ..bitmask import FLAG_LABELS, QAFlag
from ..registry import GROUP_DRP, Metric, ValueSpec, register
from ._halpha import C_KMS, HA, READ_HA, halpha_flux, halpha_velocity, integ  # noqa: F401 (shared, v1.16)

LINE = (6299.0, 6302.0)
CONT = ((6289.5, 6296.0), (6316.0, 6319.5))
READ = (6280.0, 6330.0)
SPECS = (1, 2, 3)
_SEV = {QAFlag.GOOD: 0, QAFlag.UNDEFINED: 1, QAFlag.WARNING: 2, QAFlag.MAJOR: 3}


# ----------------------------------------------------------------------------- measurements
def huber_fit(x, y, w, n_iter=30, k=1.5):
    """Robust weighted line y = a + b x (IRLS with Huber weights)."""
    ww = w.copy()
    a = b = 0.0
    for _ in range(n_iter):
        sw = np.sqrt(ww)
        A = np.vstack([np.ones_like(x), x]).T * sw[:, None]
        a, b = np.linalg.lstsq(A, y * sw, rcond=None)[0]
        r = (y - a - b * x) * np.sqrt(w)
        s = 1.4826 * np.median(np.abs(r - np.median(r))) or 1.0
        u = np.abs(r) / s
        ww = w * np.where(u <= k, 1.0, k / np.maximum(u, 1e-12))
    return float(a), float(b)


def fit_intercept(x, y, e, rng, nboot=100, faint_frac=0.2, min_n=30):
    """x = H/S, y = R/S, e = sigma(R)/S per fiber -> dict(a, e_a, b, floor, e_floor, noise, x_p90, n)."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(e) & (e > 0)
    x, y, e = x[ok], y[ok], e[ok]
    out = dict(n=int(x.size))
    if x.size < min_n:
        return out
    w = 1.0 / e ** 2
    a, b = huber_fit(x, y, w)
    boots = np.empty(nboot)
    for i in range(nboot):
        j = rng.integers(0, x.size, x.size)
        boots[i] = huber_fit(x[j], y[j], w[j], n_iter=12)[0]
    q = x <= np.percentile(x, 100 * faint_frac)
    fl = float(np.median(y[q]))
    efl = 1.2533 * 1.4826 * float(np.median(np.abs(y[q] - fl))) / np.sqrt(q.sum())
    out.update(a=a, e_a=float(np.std(boots)), b=b, floor=fl, e_floor=efl, noise=float(np.median(e)),
               x_p90=float(np.percentile(x, 90)))
    return out


def profile_terms(wave, res, sky):
    """Least-squares alpha S + beta S' + gamma S'' over LINE -> (beta [A], gamma [A^2]), with S
    normalised so that alpha is the fraction of the sky line."""
    dl = float(np.median(np.diff(wave)))
    m = (wave >= LINE[0] - 0.01) & (wave <= LINE[1] + 0.01)
    dS = np.gradient(sky, dl)
    d2S = np.gradient(dS, dl)
    A = np.vstack([sky[m], dS[m], d2S[m]]).T
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(res[m]))) or m.sum() < 4:
        return np.nan, np.nan
    coef = np.linalg.lstsq(A, res[m], rcond=None)[0]
    return float(coef[1]), float(coef[2])


# ----------------------------------------------------------------------------- classification
def passes_gates(p, snr, noise=None) -> bool:
    """Significant: |a| > nsig x e_a (v1.16c: the per-fiber noise is the severity scale, not a gate)."""
    return bool(np.isfinite(snr) and abs(snr) > p["nsig"])


def classify_sp(p, rel, snr, noise):
    """Flag of one spectrograph from a/S (rel), a/e_a (snr) and a/per-fiber noise (noise)."""
    if not np.isfinite(rel):
        return QAFlag.UNDEFINED
    if abs(rel) > p.get("absurd_rel", np.inf):
        return QAFlag.MAJOR                   # broken exposure / sky model: no gate applies
    if not np.isfinite(noise):
        return QAFlag.UNDEFINED
    if not passes_gates(p, snr):
        return QAFlag.GOOD                    # not significant
    if abs(noise) > p["major_noise"]:
        return QAFlag.MAJOR
    if abs(noise) > p["warn_noise"]:
        return QAFlag.WARNING
    return QAFlag.GOOD


def derived_values(a_rel, a_noise, sky_flux, neb_p90):
    """Residual and per-fiber noise in the DAP flux unit (1e-16 erg/s/cm2 per fiber) and residual /
    nebular [OI] at the Halpha p90 (v1.16c). Shared with recalc (old runs: from the stored values)."""
    a_flux = a_rel * sky_flux * 1e16 if np.isfinite(a_rel) and np.isfinite(sky_flux) else np.nan
    noise_flux = abs(a_flux / a_noise) if np.isfinite(a_flux) and np.isfinite(a_noise) and a_noise != 0 else np.nan
    a_neb = a_rel / neb_p90 if np.isfinite(a_rel) and np.isfinite(neb_p90) and neb_p90 > 0 else np.nan
    return dict(a_flux=a_flux, noise_flux=noise_flux, a_neb=a_neb)


def classify_exposure(p, sp, a_rel, floor_rel, skyfib_rel, neb_p90=np.nan):
    """sp: {s: (rel, snr, noise)} -> (flag, note, cause, worst_spec, max_abs_noise, max_abs_rel, {s: flag}).

    Severity (v1.16c): |a| / per-fiber noise of the [OI] integral = bias of a single-fiber nebular
    [OI] measurement in units of its statistical error (warn_noise / major_noise), for spectrographs
    with a significant intercept.
    cause of a WARNING / MAJOR:
      sky        the sky telescopes show the same residual (same sign, >= half of it, within
                 consist_tol + 10% of the sky line; DRP <= 1.3; in DRP 1.4 the sky fibers are not
                 independent of the sky model and stay at ~0)
      nebular?   positive residual not confirmed by the sky fibers AND nebular [OI] present in the
                 field (neb_p90 >= neb_frac x residual): a smooth nebular [OI] background can mimic
                 an intercept -> MAJOR capped at WARNING
      uncertain  not confirmed by the sky fibers (or none), no nebular [OI]: not capped (normal
                 case in DRP 1.4)
      broken     |a| > absurd_rel x the sky line: MAJOR, no gate, no caps
    plus ', extrapolation' (MAJOR capped) if intercept and faint-fiber floor differ by > consist_tol."""
    flags = {s: classify_sp(p, *sp[s]) for s in sp}
    defined = {s: f for s, f in flags.items() if f != QAFlag.UNDEFINED}
    if not defined:
        return QAFlag.UNDEFINED, "no spectrograph evaluable", "", -1, np.nan, np.nan, flags
    absurd = p.get("absurd_rel", np.inf)
    sig = [s for s in defined if abs(sp[s][0]) > absurd or passes_gates(p, sp[s][1])]
    max_noise = max((abs(sp[s][2]) for s in sig if np.isfinite(sp[s][2])), default=0.0)
    max_rel = max((abs(sp[s][0]) for s in sig), default=0.0)

    def key(s):
        r, _, q = sp[s]
        return (_SEV[defined[s]], abs(r) > absurd, abs(q) if np.isfinite(q) else 0.0)
    worst = max(defined, key=key)
    flag = defined[worst]
    rel, _, qn = sp[worst]
    cause = ""
    note = ""
    if flag in (QAFlag.WARNING, QAFlag.MAJOR):
        kind = "under" if rel > 0 else "over"
        if abs(rel) > absurd:
            cause = "broken"
            note = f"[OI]6300 residual {rel:+.3g} x the sky line (sp{worst}): broken exposure or sky model"
            return flag, note, cause, int(worst), float(max_noise), float(max_rel), flags
        # the sky fibers measure the common residual: compare with the combined intercept
        ref = a_rel if np.isfinite(a_rel) else rel
        # confirmed: the sky fibers show the residual themselves (same sign, >= half of it) and agree
        # within the tolerance (DRP 1.4: sky fibers at ~0 -> never confirmed)
        sky_ok = bool(np.isfinite(skyfib_rel) and skyfib_rel * ref > 0 and abs(skyfib_rel) >= 0.5 * abs(ref)
                      and abs(ref - skyfib_rel) <= p["consist_tol"] + 0.1 * abs(ref))
        floor_ok = (not np.isfinite(floor_rel)) or not np.isfinite(a_rel) or abs(a_rel - floor_rel) <= p["consist_tol"]
        nebular = bool(ref > 0 and np.isfinite(neb_p90) and neb_p90 >= p.get("neb_frac", 0.5) * ref)
        cause = "sky" if sky_ok else ("nebular?" if nebular else "uncertain")
        if flag == QAFlag.MAJOR and rel > 0 and cause == "nebular?":
            flag = QAFlag.WARNING
        if flag == QAFlag.MAJOR and not floor_ok:
            flag = QAFlag.WARNING
            cause = (cause + ", extrapolation").strip(", ")
        note = (f"[OI]6300 {kind}-subtracted: {abs(qn):.1f} sigma per fiber (sp{worst}; {abs(rel):.1%} of the "
                f"sky line); sky fibers {skyfib_rel:+.2f}, floor {floor_rel:+.2f}, nebular {neb_p90:+.3f}"
                + (f"; {cause}" if cause != "sky" else ""))
    return flag, note, cause, int(worst), float(max_noise), float(max_rel), flags


def measure(ctx, p):
    """Per-fiber quantities shared by the metric and the diagnostics page: FLUX / SKY windows around
    6300 A for all fibers, R, sigma(R), S per fiber, the Halpha velocity and H per science fiber."""
    sm = ctx.slitmap
    tel = np.char.strip(np.asarray(sm["telescope"]).astype(str))
    good = np.asarray(sm["fibstatus"]) == 0
    sci = ctx.good_sci_index
    specid = np.asarray(sm["spectrographid"])[sci]
    w, fl = ctx.sframe_window("FLUX", *READ)
    _, iv = ctx.sframe_window("IVAR", *READ)
    _, sk = ctx.sframe_window("SKY", *READ)
    _, mk = ctx.sframe_window("MASK", *READ)
    var = np.where((iv > 0) & (mk == 0), 1.0 / np.where(iv > 0, iv, 1.0), np.nan)
    fl = np.where(np.isfinite(var), fl, np.nan)
    R, eR = integ(w, fl, var, LINE, CONT)
    S, _ = integ(w, sk, var, LINE, CONT)

    wh, flh = ctx.sframe_window("FLUX", *READ_HA, rows=sci)
    _, ivh = ctx.sframe_window("IVAR", *READ_HA, rows=sci)
    varh = np.where(ivh > 0, 1.0 / np.where(ivh > 0, ivh, 1.0), np.nan)
    v = halpha_velocity(wh, flh, p["min_ha_snr"])
    H, _ = halpha_flux(wh, flh, varh, v)
    Ssci = S[sci]
    smed = float(np.nanmedian(Ssci)) if np.isfinite(Ssci).any() else np.nan
    return dict(slitmap=sm, tel=tel, good=good, sci=sci, specid=specid, w=w, fl=fl, sk=sk, var=var,
                R=R, eR=eR, S=S, H=H, v=float(v), smed=smed)


def _values():
    v = [ValueSpec("n_fibers", "i8", "", "Good science fibers used"),
         ValueSpec("v_halpha", "f8", "km/s", "Velocity of the median Halpha peak (0 if faint) used for the Halpha window"),
         ValueSpec("sky_flux", "f8", "", "Median integrated sky [OI]6300 line flux (SKY, science fibers)"),
         ValueSpec("a_rel", "f8", "", "Residual at Halpha = 0 (intercept a) / sky line, all spectrographs"),
         ValueSpec("e_a_rel", "f8", "", "Bootstrap error of a_rel"),
         ValueSpec("a_snr", "f8", "", "a / e_a (significance)"),
         ValueSpec("a_noise", "f8", "", "a / per-fiber noise of the [OI] integral (bias of one fiber in sigma)"),
         ValueSpec("a_flux", "f8", "1e-16 erg/s/cm2", "Residual a per fiber in the DAP flux unit (a_rel x sky_flux)"),
         ValueSpec("noise_flux", "f8", "1e-16 erg/s/cm2", "Per-fiber noise of the [OI] integral (median, DAP flux unit)"),
         ValueSpec("a_neb", "f8", "", "a / nebular [OI] at the Halpha p90 (a_rel / neb_p90; neb_p90 > 0)"),
         ValueSpec("b", "f8", "", "Slope of R vs Halpha: nebular [OI]/Halpha inside the sky window"),
         ValueSpec("neb_p90", "f8", "", "Nebular [OI] at the 90th percentile of Halpha (b x H_p90) / sky line"),
         ValueSpec("floor_rel", "f8", "", "Median residual / sky line of the faintest-Halpha 20% fibers"),
         ValueSpec("e_floor_rel", "f8", "", "Error of floor_rel"),
         ValueSpec("skye_rel", "f8", "", "Median SkyE fiber residual / SkyE sky line"),
         ValueSpec("skyw_rel", "f8", "", "Median SkyW fiber residual / SkyW sky line"),
         ValueSpec("skyfib_rel", "f8", "", "Sky-telescope residual weighted with SKYEW / SKYWW (no science signal)")]
    for s in SPECS:
        v += [ValueSpec(f"a_rel_sp{s}", "f8", "", f"Intercept / sky line, spectrograph {s}"),
              ValueSpec(f"a_snr_sp{s}", "f8", "", f"Significance of the intercept, spectrograph {s}"),
              ValueSpec(f"a_noise_sp{s}", "f8", "", f"Intercept / per-fiber noise, spectrograph {s} (flag scale)"),
              ValueSpec(f"flag_sp{s}", "U11", "", f"Flag of spectrograph {s}")]
    v += [ValueSpec("beta", "f8", "A", "Shift term of the faint-fiber residual profile (diagnostic)"),
          ValueSpec("gamma", "f8", "A2", "Width term of the faint-fiber residual profile (diagnostic)"),
          ValueSpec("worst_spec", "i8", "", "Spectrograph driving the flag"),
          ValueSpec("max_abs_noise", "f8", "", "Largest |intercept / per-fiber noise| over the significant spectrographs"),
          ValueSpec("max_abs_rel", "f8", "", "Largest |intercept / sky line| over the significant spectrographs"),
          ValueSpec("cause", "U24", "", "sky (confirmed by the sky telescopes) / nebular? / uncertain / broken")]
    return tuple(v)


@register
class SkyOI(Metric):
    name = "qa_sky_oi"
    slot = 27
    group = GROUP_DRP
    title = "[OI]6300 sky-line subtraction"
    description = ("Residual of the sky [OI]6300 line where the nebular emission vanishes (intercept of "
                   "the residual vs Halpha over the science fibers), checked with the faintest fibers and "
                   "the sky-telescope fibers; flagged by the bias it causes in a single-fiber nebular [OI] "
                   "measurement (residual / per-fiber noise), for significant residuals")
    requires = ("sframe_data",)
    defaults = dict(
        warn_noise=2.0,      # |a| / per-fiber noise above -> WARNING (v1.16c; before: a/S > 0.05 / 0.30)
        major_noise=5.0,     # ... -> MAJOR
        nsig=5.0,            # significance gate |a| > nsig x e_a
        consist_tol=0.10,    # sky-fiber / floor consistency [fraction of the sky line]
        neb_frac=0.5,        # 'nebular?' (MAJOR capped) only if neb_p90 >= neb_frac x residual
        absurd_rel=10.0,     # |a| / sky line above -> MAJOR 'broken' without gates or caps
        faint_frac=0.2,      # faintest-Halpha fraction for the floor
        min_fibers=30,       # per spectrograph
        min_ha_snr=10.0,     # median Halpha peak S/N to use its velocity (else v = 0)
        nboot=100,
    )
    values = _values()
    main_value = "a_noise"

    @property
    def criteria(self):  # type: ignore[override]
        p = self.params
        sig = (f"|a| > {p['nsig']:g} x its error; a = [OI]6300 residual at Halpha = 0 per spectrograph, "
               "in units of the per-fiber noise of the [OI] flux")
        return {
            "GOOD": f"|a| <= {p['warn_noise']:g} sigma per fiber, or not significant ({sig})",
            "WARNING": (f"|a| > {p['warn_noise']:g} sigma per fiber ({sig}): faint nebular [OI] biased; or a "
                        "positive MAJOR not confirmed by the sky telescopes while nebular [OI] is present "
                        f"(b x H_p90 >= {p['neb_frac']:g} x a: possible nebular background), or not "
                        "confirmed by the faint-fiber floor"),
            "MAJOR ISSUE": (f"|a| > {p['major_noise']:g} sigma per fiber: faint-fiber nebular [OI] dominated by the "
                            f"residual (consistent with the faint-fiber floor within {p['consist_tol']:g} of the sky "
                            "line, not explained by nebular [OI], see WARNING); or |a| > "
                            f"{p['absurd_rel']:g} x the sky line (broken, no gate)"),
            "UNDEFINED": "SFrame missing, too few good fibers or no sky [OI] line",
        }

    def compute(self, ctx):
        p = self.params
        if not ctx.has_sframe:
            return self.result(QAFlag.UNDEFINED, note="SFrame missing")
        rng = np.random.default_rng(ctx.expnum)          # reproducible bootstrap
        d = measure(ctx, p)
        sm, tel, good, sci, specid = d["slitmap"], d["tel"], d["good"], d["sci"], d["specid"]
        w, fl, sk, R, S, H, v, smed = d["w"], d["fl"], d["sk"], d["R"], d["S"], d["H"], d["v"], d["smed"]
        eR = d["eR"]
        vals = {"n_fibers": int(sci.size), "v_halpha": float(v), "sky_flux": smed}
        if not (np.isfinite(smed) and smed > 0):
            return self.result(QAFlag.UNDEFINED, note="no sky [OI]6300 line in the sky model", **vals)
        x, y, e = H / smed, R[sci] / smed, eR[sci] / smed

        res = fit_intercept(x, y, e, rng, nboot=p["nboot"], faint_frac=p["faint_frac"], min_n=p["min_fibers"])
        if "a" in res:
            vals.update(a_rel=res["a"], e_a_rel=res["e_a"], a_snr=res["a"] / res["e_a"] if res["e_a"] > 0 else np.nan,
                        a_noise=res["a"] / res["noise"], b=res["b"], neb_p90=res["b"] * res["x_p90"],
                        floor_rel=res["floor"], e_floor_rel=res["e_floor"])
        sp = {}
        for s in SPECS:
            m = specid == s
            r = fit_intercept(x[m], y[m], e[m], rng, nboot=max(p["nboot"] // 2, 20), faint_frac=p["faint_frac"],
                              min_n=p["min_fibers"])
            if "a" not in r:
                sp[s] = (np.nan, np.nan, np.nan)
                continue
            snr = r["a"] / r["e_a"] if r["e_a"] > 0 else np.nan
            sp[s] = (r["a"], snr, r["a"] / r["noise"])
            vals.update({f"a_rel_sp{s}": r["a"], f"a_snr_sp{s}": snr, f"a_noise_sp{s}": r["a"] / r["noise"]})

        # sky telescopes (no science signal), weighted as in the DRP sky model
        rels = {}
        for t in ("SkyE", "SkyW"):
            rows = np.where((tel == t) & good)[0]
            st = np.nanmedian(S[rows]) if rows.size else np.nan
            rels[t] = float(np.nanmedian(R[rows]) / st) if rows.size and np.isfinite(st) and st > 0 else np.nan
        vals.update(skye_rel=rels["SkyE"], skyw_rel=rels["SkyW"])
        we, wwt = ctx.header.get("SKYEW"), ctx.header.get("SKYWW")
        try:
            we, wwt = float(we), float(wwt)
            if np.isfinite(rels["SkyE"]) and np.isfinite(rels["SkyW"]):
                vals["skyfib_rel"] = (we * rels["SkyE"] + wwt * rels["SkyW"]) / (we + wwt)
        except (TypeError, ValueError):
            pass

        # profile terms of the faintest-Halpha fibers (diagnostic)
        okx = np.isfinite(x)
        if okx.sum() >= p["min_fibers"]:
            fa = sci[okx][x[okx] <= np.percentile(x[okx], 100 * p["faint_frac"])]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mf = np.nanmedian(fl[fa], axis=0)
                ms = np.nanmedian(sk[fa], axis=0)
            mc = np.zeros(w.size, bool)
            for a0, a1 in CONT:
                mc |= (w >= a0) & (w <= a1)
            if np.isfinite(mf[mc]).sum() > 4 and np.isfinite(ms[mc]).sum() > 4:
                mf = mf - np.interp(w, w[mc & np.isfinite(mf)], mf[mc & np.isfinite(mf)])
                ms = ms - np.interp(w, w[mc & np.isfinite(ms)], ms[mc & np.isfinite(ms)])
                vals["beta"], vals["gamma"] = profile_terms(w, mf, ms)

        vals.update(derived_values(vals.get("a_rel", np.nan), vals.get("a_noise", np.nan), smed,
                                   vals.get("neb_p90", np.nan)))
        flag, note, cause, worst, maxnoise, maxrel, flags = classify_exposure(
            p, sp, vals.get("a_rel", np.nan), vals.get("floor_rel", np.nan), vals.get("skyfib_rel", np.nan),
            vals.get("neb_p90", np.nan))
        vals.update({f"flag_sp{s}": FLAG_LABELS[flags[s]] for s in SPECS})
        vals.update(worst_spec=worst, max_abs_noise=maxnoise, max_abs_rel=maxrel, cause=cause)
        return self.result(flag, note=note, **vals)
