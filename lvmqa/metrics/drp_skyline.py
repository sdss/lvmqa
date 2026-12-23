"""
qa_skyline_sub - sky emission-line subtraction quality, per spectrograph.

DR20 definition (scripts/drp_qa_sky_aj.ipynb): for each sky line / band, median
spectra of FLUX (sky-subtracted) and SKY (sky model) are built from the good science
fibers; a local continuum (median of the side bands) is subtracted from both and

    r = median_pix( (FLUX_line - cont_FLUX) / (SKY_line - cont_SKY) )

is the residual relative to the sky-line flux. Here this is done separately for each
spectrograph (1, 2, 3); the exposure flag is the worst spectrograph.
[OI]6300 is not used here (nebular emission): see qa_sky_oi.

v1.16 noise gates. For each line and spectrograph also the integrated residual of the median
spectrum F_res = sum(median FLUX - continuum) dlambda over the line window, the per-fiber noise
sigma_1 = median over fibers of the integrated error in the window (IVAR), and the error of the
median sigma_med = 1.2533 sigma_1 / sqrt(N) are measured:
    z = F_res / sigma_med   (significance)    q = F_res / sigma_1   (relevance: per-fiber noise units)
A line enters the |r| criteria only if |z| > nsig (5) AND |q| > relevance (1): a residual that is
not significant, or smaller than the noise of a single fiber, is not flagged. The severity is
still the fraction of the sky line, r. Runs without z / q (before v1.16): no gates (recalc).
"""

from __future__ import annotations

import warnings

import numpy as np

from ..bitmask import FLAG_LABELS, QAFlag
from ..registry import GROUP_DRP, Metric, ValueSpec, register

# name: (line window, continuum window) [Angstrom], DR20 values
SKY_LINES = {
    "OI5577": ((5575.0, 5580.0), (5571.0, 5583.0)),
    "OH6865": ((6861.0, 6866.0), (6853.0, 6868.0)),
    "NaD": ((5887.0, 5898.0), (5880.0, 5901.0)),
    "O2": ((8610.0, 8710.0), (8600.0, 8724.0)),
}
READ_WINDOWS = ((5565.0, 5910.0), (6845.0, 6875.0), (8590.0, 8730.0))
SPECS = (1, 2, 3)
_SEV = {QAFlag.GOOD: 0, QAFlag.UNDEFINED: 1, QAFlag.WARNING: 2, QAFlag.MAJOR: 3}


def line_ratio(wave, flux, sky, line, cont):
    """DR20 line_stats -> (resid_med, sky_med, resid/sky)."""
    wl = (wave >= line[0]) & (wave <= line[1])
    wc = ((wave >= cont[0]) & (wave < line[0])) | ((wave > line[1]) & (wave <= cont[1]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        nf = flux[wl] - np.nanmedian(flux[wc])
        ns = sky[wl] - np.nanmedian(sky[wc])
        return float(np.nanmedian(nf)), float(np.nanmedian(ns)), float(np.nanmedian(nf / ns))


def _values():
    v = []
    for name in SKY_LINES:
        for s in SPECS:
            v.append(ValueSpec(f"{name}_sp{s}", "f8", "", f"{name}: residual / sky-line flux, spectrograph {s}"))
        v.append(ValueSpec(f"{name}_all", "f8", "", f"{name}: residual / sky-line flux, all spectrographs"))
        for s in SPECS:
            v.append(ValueSpec(f"{name}_z_sp{s}", "f8", "",
                               f"{name}: integrated residual / error of the median (significance), sp{s}"))
            v.append(ValueSpec(f"{name}_q_sp{s}", "f8", "",
                               f"{name}: integrated residual / per-fiber noise (relevance), sp{s}"))
    for s in SPECS:
        v.append(ValueSpec(f"flag_sp{s}", "U11", "", f"Flag of spectrograph {s}"))
    v += [ValueSpec("worst_spec", "i8", "", "Spectrograph with the worst flag / largest residual"),
          ValueSpec("max_abs_resid", "f8", "", "Largest |residual/sky| over spectrographs and lines except 5577")]
    return tuple(v)


@register
class SkyLineSub(Metric):
    name = "qa_skyline_sub"
    slot = 6
    group = GROUP_DRP
    title = "Sky emission-line subtraction"
    description = ("Sky emission line subtraction quality per spectrograph: residual / sky-line "
                   "flux for [OI]5577, OH6865, NaD, O2 band (median of good science fibers)")
    requires = ("sframe_data",)
    defaults = dict(
        bad_all_lines=0.10,      # |r| > this in ALL lines -> MAJOR
        bad_any=0.30,            # |r| > this in any line except 5577 -> MAJOR
        warn_any=0.10,           # |r| > this in any line except 5577 -> WARNING
        min_fibers=20,           # good science fibers per spectrograph
        nsig=5.0,                # significance gate: |F_res| > nsig x error of the median (v1.16)
        relevance=1.0,           # relevance gate: |F_res| > relevance x per-fiber noise (v1.16)
    )
    values = _values()
    main_value = "max_abs_resid"

    @property
    def criteria(self):  # type: ignore[override]
        p = self.params
        return {
            "GOOD": "No spectrograph triggers WARNING / MAJOR ISSUE",
            "WARNING": (f"In any spectrograph: |residual/sky| > {p['warn_any']:g} in any of OH6865, "
                        f"NaD, O2 (only lines with a residual > {p['nsig']:g} sigma of the median and "
                        f"> {p['relevance']:g} x the per-fiber noise count)"),
            "MAJOR ISSUE": (f"In any spectrograph: |residual/sky| > {p['bad_all_lines']:g} in all of "
                            f"OI5577, OH6865, NaD, O2, OR > {p['bad_any']:g} in any of OH6865, NaD, O2 "
                            f"(same gates)"),
            "UNDEFINED": "SFrame missing or too few good science fibers",
        }

    def gated(self, z, q) -> bool:
        """Line counts for the flag: significant and above the per-fiber noise (True if z / q unknown)."""
        p = self.params
        if z is None or q is None or not (np.isfinite(z) and np.isfinite(q)):
            return True
        return abs(z) > p["nsig"] and abs(q) > p["relevance"]

    def classify(self, r, z=None, q=None):
        """r: {line: residual/sky}; z, q: {line: significance / relevance} (None = no gates)."""
        p = self.params
        if any(not np.isfinite(r[k]) for k in SKY_LINES):
            return QAFlag.UNDEFINED
        a = {k: (abs(v) if self.gated((z or {}).get(k) if z else None, (q or {}).get(k) if q else None) else 0.0)
             for k, v in r.items()}
        others = [a[k] for k in SKY_LINES if k != "OI5577"]
        if all(x > p["bad_all_lines"] for x in a.values()) or any(x > p["bad_any"] for x in others):
            return QAFlag.MAJOR
        if any(x > p["warn_any"] for x in others):
            return QAFlag.WARNING
        return QAFlag.GOOD

    def compute(self, ctx):
        p = self.params
        if not ctx.has_sframe:
            return self.result(QAFlag.UNDEFINED, note="SFrame missing")
        rows = ctx.good_sci_index
        specid = np.asarray(ctx.slitmap["spectrographid"])[rows]
        data = [(ctx.sframe_window("FLUX", *w, rows=rows), ctx.sframe_window("SKY", *w, rows=rows),
                 ctx.sframe_window("IVAR", *w, rows=rows)) for w in READ_WINDOWS]

        def ratios(sel, gates=None):
            """{line: r}; with gates (dict) also fills gates[line] = (z, q)."""
            out = {}
            for name, (line, cont) in SKY_LINES.items():
                for (wave, f), (_, sk), (_, iv) in data:
                    if wave[0] <= cont[0] and wave[-1] >= cont[1]:
                        with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
                            warnings.simplefilter("ignore", RuntimeWarning)
                            mf = np.nanmedian(f[sel], axis=0)
                            ms = np.nanmedian(sk[sel], axis=0)
                            out[name] = line_ratio(wave, mf, ms, line, cont)[2]
                            if gates is not None:
                                wl = (wave >= line[0]) & (wave <= line[1])
                                wc = ((wave >= cont[0]) & (wave < line[0])) | ((wave > line[1]) & (wave <= cont[1]))
                                dl = float(np.median(np.diff(wave)))
                                fres = float(np.nansum(mf[wl] - np.nanmedian(mf[wc]))) * dl
                                v = np.where(iv[sel][:, wl] > 0, 1.0 / iv[sel][:, wl], np.nan)
                                s1 = np.sqrt(np.nansum(v, axis=1)) * dl
                                s1 = s1[np.isfinite(v).sum(axis=1) >= 0.5 * wl.sum()]
                                sig1 = float(np.median(s1)) if s1.size else np.nan
                                emed = 1.2533 * sig1 / np.sqrt(max(s1.size, 1))
                                gates[name] = (fres / emed if emed > 0 else np.nan,
                                               fres / sig1 if sig1 > 0 else np.nan)
                        break
            return out

        vals = {}
        flags = {}
        r_all = ratios(np.ones(len(rows), dtype=bool))
        for name, v in r_all.items():
            vals[f"{name}_all"] = v
        maxabs = {}
        for s in SPECS:
            sel = specid == s
            if sel.sum() < p["min_fibers"]:
                flags[s] = QAFlag.UNDEFINED
                continue
            g = {}
            r = ratios(sel, g)
            for name, v in r.items():
                vals[f"{name}_sp{s}"] = v
            for name, (zz, qq) in g.items():
                vals[f"{name}_z_sp{s}"], vals[f"{name}_q_sp{s}"] = zz, qq
            z = {k: g[k][0] for k in g}
            q = {k: g[k][1] for k in g}
            flags[s] = self.classify(r, z, q)
            maxabs[s] = max((abs(r[k]) if self.gated(z.get(k), q.get(k)) else 0.0)
                            for k in SKY_LINES if k != "OI5577")
        for s in SPECS:
            vals[f"flag_sp{s}"] = FLAG_LABELS[flags[s]]
        defined = {s: f for s, f in flags.items() if f != QAFlag.UNDEFINED}
        if not defined:
            return self.result(QAFlag.UNDEFINED, note="no spectrograph evaluable", **vals)
        worst = max(defined, key=lambda s: (_SEV[defined[s]], maxabs.get(s, 0)))
        vals.update(worst_spec=int(worst), max_abs_resid=float(max(maxabs.values())))
        flag = defined[worst]
        note = "" if flag == QAFlag.GOOD else f"sp{worst}: " + ", ".join(
            f"{k}={vals.get(f'{k}_sp{worst}', np.nan):+.2f}" for k in SKY_LINES)
        return self.result(flag, note=note, **vals)
