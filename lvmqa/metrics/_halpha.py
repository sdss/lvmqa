"""
Halpha (and generic emission-line) fluxes per fiber from the SFrame alone (v1.16).

Shared by qa_sky_oi (Halpha as tracer of the nebular emission) and by qa_fluxmap / qa_gradient
when explicitly requested (--set qa_fluxmap.halpha_source=sframe; the default is always the DAP):

    velocity  centroid of the median Halpha peak of the science fibers (6556-6571 A), used only if
              its S/N >= min_snr against the scatter of the continuum windows, otherwise v = 0
    flux      integral of FLUX over Halpha +- 4 A (at that velocity) minus a straight line through
              the medians of the continuum windows 6538-6543 / 6590-6597 A (velocity-shifted;
              free of [NII]6548/6583), error from IVAR (line pixels + continuum medians)

Compared with the DAP non-parametric Halpha flux this has no [NII] deblending (the window avoids
[NII] for velocity offsets < ~150 km/s from the median) and no correction for stellar Halpha
absorption. Maps for qa_fluxmap / qa_gradient therefore keep only fibers whose Halpha emission
equivalent width is >= ew_min (50 A; stellar absorption 2-8 A -> bias < ~0.04 dex); the others are
set to NaN (faint fields with a stellar continuum -> UNDEFINED instead of biased offsets).
Test (local DRP 1.2.0 Orion / 1.3.2): bright fibers agree with the DAP flux within 0.003 dex (NMAD);
in faint fields with stars (IC1613, tile 1056679) the SFrame flux was 0.1-1.5 dex lower before the
equivalent-width cut. DRP 1.2.0 7333: the DAP Halpha of sp1 is x35 too high (corrupted spectra
absorbed by the stellar fit), the SFrame Halpha is consistent with sp2 / sp3.
"""

from __future__ import annotations

import warnings

import numpy as np

HA = 6562.80
C_KMS = 299792.458
READ_HA = (6530.0, 6610.0)


def integ(wave, flux, var, line, cont, return_cont=False):
    """Integrated flux in ``line`` minus a linear continuum through the medians of the two
    ``cont`` windows, per fiber (rows), and its error (line pixels + continuum medians);
    with return_cont also the continuum per A at the line centre."""
    dl = float(np.median(np.diff(wave)))
    ml = (wave >= line[0]) & (wave <= line[1])
    m0 = (wave >= cont[0][0]) & (wave <= cont[0][1])
    m1 = (wave >= cont[1][0]) & (wave <= cont[1][1])
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        c0 = np.nanmedian(flux[:, m0], axis=1)
        c1 = np.nanmedian(flux[:, m1], axis=1)
        x0, x1 = np.mean(cont[0]), np.mean(cont[1])
        cl = c0[:, None] + (c1 - c0)[:, None] * (wave[ml] - x0) / (x1 - x0)
        f = np.nansum(flux[:, ml] - cl, axis=1) * dl
        f[np.isfinite(flux[:, ml]).sum(axis=1) < 0.7 * ml.sum()] = np.nan
        e = np.sqrt(np.nansum(var[:, ml], axis=1)) * dl
        nc = max(min(m0.sum(), m1.sum()), 1)
        ec = np.sqrt(np.nanmedian(var[:, m0 | m1], axis=1) * 1.57 / nc) * ml.sum() * dl
    if return_cont:
        return f, np.hypot(e, ec), 0.5 * (c0 + c1)
    return f, np.hypot(e, ec)


def halpha_velocity(wave, flux, min_snr=10.0) -> float:
    """Velocity [km/s] of the median Halpha peak of ``flux`` (fibers x pixels); 0 if too faint."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(flux, axis=0)
    pk = (wave >= 6556.0) & (wave <= 6571.0)
    bg = ((wave >= 6532.0) & (wave <= 6543.0)) | ((wave >= 6592.0) & (wave <= 6605.0))
    if not (pk.any() and bg.sum() > 5 and np.isfinite(med[pk]).any()):
        return 0.0
    base = np.nanmedian(med[bg])
    noise = 1.4826 * np.nanmedian(np.abs(med[bg] - base)) or np.nan
    k = int(np.nanargmax(np.where(pk, med, -np.inf)))
    if not (np.isfinite(noise) and (med[k] - base) / noise >= min_snr):
        return 0.0
    sl = slice(max(k - 2, 0), k + 3)
    wt = np.clip(med[sl] - base, 0, None)
    if wt.sum() <= 0:
        return 0.0
    return float(C_KMS * (float(np.sum(wave[sl] * wt) / wt.sum()) / HA - 1.0))


def halpha_flux(wave, flux, var, v=0.0, return_cont=False):
    """Per-fiber Halpha flux and error at velocity v (see module docstring); with return_cont also
    the continuum per A under the line."""
    z = 1.0 + v / C_KMS
    return integ(wave, flux, var, (HA * z - 4.0, HA * z + 4.0), ((6538.0 * z, 6543.0 * z), (6590.0 * z, 6597.0 * z)),
                 return_cont=return_cont)


def sframe_halpha(path, min_snr=10.0, scale=1e16, ew_min=50.0) -> dict:
    """Halpha map of an exposure from its SFrame file: good science fibers (SLITMAP telescope 'Sci',
    fibstatus 0) with ra, dec (SLITMAP), flux, eflux (x scale: 1e-16 erg/s/cm2 per fiber, the unit
    of the DAP fluxes), fiberid, spec (spectrograph id), and the velocity used. Same keys as the
    DAP-based maps of qa_fluxmap (+ fiberid, spec)."""
    from astropy.io import fits
    with fits.open(path, memmap=True) as h:
        wave = np.asarray(h["WAVE"].data, float)
        sm = h["SLITMAP"].data
        tel = np.char.strip(np.asarray(sm["telescope"]).astype(str))
        rows = np.where((tel == "Sci") & (np.asarray(sm["fibstatus"]) == 0))[0]
        i0, i1 = np.searchsorted(wave, READ_HA)
        i1 = min(i1 + 1, wave.size)
        w = wave[i0:i1]
        fl = np.array(h["FLUX"].data[rows, i0:i1], dtype=float)
        iv = np.array(h["IVAR"].data[rows, i0:i1], dtype=float)
        mk = np.array(h["MASK"].data[rows, i0:i1]) if "MASK" in h else np.zeros(fl.shape, int)
        ra = np.asarray(sm["ra"], float)[rows]
        dec = np.asarray(sm["dec"], float)[rows]
        fib = np.asarray(sm["fiberid"]).astype(int)[rows]
        spec = np.asarray(sm["spectrographid"]).astype(int)[rows]
    var = np.where((iv > 0) & (mk == 0), 1.0 / np.where(iv > 0, iv, 1.0), np.nan)
    fl = np.where(np.isfinite(var), fl, np.nan)
    v = halpha_velocity(w, fl, min_snr)
    f, e, c = halpha_flux(w, fl, var, v, return_cont=True)
    with np.errstate(invalid="ignore"):
        weak = (c > 0) & ~(f >= ew_min * c)      # emission EW < ew_min over a positive continuum
    f, e = np.where(weak, np.nan, f) * scale, np.where(weak, np.nan, e) * scale
    return dict(ra=ra.astype(np.float32), dec=dec.astype(np.float32), flux=f.astype(np.float32),
                eflux=e.astype(np.float32), fiberid=fib.astype(np.int32), spec=spec.astype(np.int16),
                v_halpha=float(v), frac_ew_cut=float(np.mean(weak)) if weak.size else np.nan)
