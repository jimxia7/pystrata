# The MIT License (MIT)
#
# Copyright (c) 2016-2021 Albert Kottke
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
import collections.abc
import copy

import matplotlib.pyplot as plt
import numpy as np
import scipy.integrate
from matplotlib.colors import LogNorm, TwoSlopeNorm
from scipy.interpolate import interp1d
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    pd = None

import pykooh

from .motion import GRAVITY, TimeSeriesMotion, WaveField, _compute_fourier_spectrum


def plot_amplification_evolv(
    calc,
    metric="accel_tf",
    depths=None,
    freqs=None,
    normalized=False,
    wave_field_out="within",
    diverging_cmap=True,
    include_vs_profile=False,
    ax=None,
    **kwds,
):
    # Default plotting kwds. Combine both set of plot keywords and prefer the provided
    kwds = {
        "cmap": "RdBu" if diverging_cmap else "magma_r",
        "shading": "gouraud",
        "norm": TwoSlopeNorm(vmin=0, vcenter=1) if diverging_cmap else LogNorm(),
    } | kwds

    if freqs is None:
        freqs = np.logspace(-1, 2, num=301)

    osc_damping = 0.05 if "osc_damping" not in kwds else kwds["osc_damping"]

    ln_freqs = np.log(freqs)
    ln_freqs_mot = np.log(calc.motion.freqs)

    def get_amp(metric, depth):
        loc_output = calc.profile.location(wave_field_out, depth=depth)
        if metric == "accel_tf":
            y = np.abs(calc.calc_accel_tf(calc.loc_input, loc_output))
            # Interpolate the specific frequencies
            y = np.interp(ln_freqs, ln_freqs_mot, y)
        elif metric == "site_amp":
            if get_amp.in_ars is None:
                get_amp.in_ars = calc.motion.calc_osc_accels(freqs, osc_damping)

            out_ars = calc.motion.calc_osc_accels(
                freqs, osc_damping, calc.calc_accel_tf(calc.loc_input, loc_output)
            )
            y = out_ars / get_amp.in_ars
        else:
            raise NotImplementedError

        return y

    # Initialize static variable
    get_amp.in_ars = None

    if depths is None:
        depths = np.linspace(0, calc.profile[-1].depth)

    if ax is None:
        fig, ax = plt.subplots()

    amps = np.array([get_amp(metric, d) for d in depths])
    if normalized:
        amps /= amps[-1, :]

    cf = ax.pcolormesh(freqs, depths, amps, **kwds)

    cb = plt.colorbar(cf, ax=ax)
    cb.set_label("|TF|" if metric == "accel_tf" else "Site Ampl.")

    ax.set(
        xlabel="Frequency (Hz)",
        xscale="log",
        ylabel="Depth (m)",
        yscale="linear",
        ylim=(depths[0], 0),
    )

    return ax


class OutputCollection(collections.abc.Collection):
    def __init__(self, outputs):
        super().__init__()
        self.outputs = outputs

    def __iter__(self):
        return iter(self.outputs)

    def __contains__(self, value):
        return value in self.outputs

    def __len__(self):
        return len(self.outputs)

    def __getitem__(self, key):
        return self.outputs[key]

    def __call__(self, calc, name=None):
        # Save results
        for o in self:
            o(calc, name=name)

    def reset(self):
        for o in self:
            o.reset()

    def empty_copy(self):
        """Copy with the same settings but no results."""
        return OutputCollection([o.empty_copy() for o in self])

    def merge(self, other):
        """Append the results of ``other``, a filled :meth:`empty_copy`."""
        for o, other_o in zip(self, other):
            o.merge(other_o)

    def to_excel(self,filepath):
        if not pd:
            raise RuntimeError("Install `pandas` library.")
        FilePath = Path(filepath)
        sheet_names = [o.sheet_name for o in self]
        duplicates = sorted({s for s in sheet_names if sheet_names.count(s) > 1})
        if duplicates:
            raise ValueError(f"Outputs share sheet names {duplicates}; give them different locations")
        with pd.ExcelWriter(FilePath) as writer:
        
            for o in self:
                df = o.to_dataframe()
                df.to_excel(writer, sheet_name=o.sheet_name)


def append_arrays(many, single):
    """Append an array to another padding with NaNs for constant length.

    Parameters
    ----------
    many : array_like of rank (j, k)
        values appended to a copy of this array. This may be a 1-D or 2-D
        array.
    single : array_like of rank l
        values to append. This should be a 1-D array.

    Returns
    -------
    append : :class:`numpy.ndarray`
        2-D array with rank (j + 1, max(k, l)) with missing values padded
        with :class:`numpy.nan`
    """
    assert np.ndim(single) == 1

    # Check if the values need to be padded to for equal length
    diff = single.shape[0] - many.shape[0]
    if diff < 0:
        single = np.pad(single, (0, -diff), "constant", constant_values=np.nan)
    elif diff > 0:
        # Need different padding based on if many is 1d or 2d.
        padding = ((0, diff), (0, 0)) if len(many.shape) > 1 else (0, diff)
        many = np.pad(many, padding, "constant", constant_values=np.nan)
    else:
        # No padding needed
        pass
    return np.c_[many, single]


# Level names for tuple column names: (motion, profile, calculator[, iteration])
COLUMN_LEVELS = ("motion", "profile", "calculator", "iteration")


def _make_columns(names):
    if names and isinstance(names[0], tuple):
        levels = list(COLUMN_LEVELS[: len(names[0])])
        return pd.MultiIndex.from_tuples(names, names=levels)
    return names


class Output:
    _const_ref = False
    abbrev = ""

    xscale = "log"
    yscale = "log"
    drawstyle = "default"

    def __init__(self, refs=None):
        self._refs = np.asarray([] if refs is None else refs)
        self._values = None
        self._names = []

    def __call__(self, calc, name=None):
        if name is None:
            if self.values is None:
                i = 1
            elif len(self.values.shape) == 1:
                i = 2
            else:
                i = self.values.shape[1] + 1
            name = "r%d" % i
        self._names.append(name)

    @property
    def refs(self):
        return self._refs

    @property
    def values(self):
        return self._values

    @property
    def names(self):
        return self._names

    def reset_all(self):
        self._values = None
        self._names = []
        if not self._const_ref:
            self._refs = np.array([])

    def reset_values(self):
        self._values = None
    
    def reset_name(self):
        self._names = []

    def reset_refs(self):
        if not self._const_ref:
            self._refs = np.array([])

    def empty_copy(self):
        """Copy with the same settings but no results."""
        other = copy.copy(self)
        other.reset_all()
        return other

    def merge(self, other):
        """Append the results of ``other``, a filled :meth:`empty_copy`.

        The columns are added one at a time, so the result matches calling
        this output directly with the same calculators.
        """
        n = len(other.names)
        if n == 0:
            return
        self._names.extend(other.names)

        values = np.asarray(other.values)
        for v in [values] if n == 1 else values.T:
            self._add_values(v)

        if self._const_ref:
            self._refs = other.refs
        else:
            refs = np.asarray(other.refs)
            for r in [refs] if n == 1 else refs.T:
                self._add_refs(r)

    @property
    def sheet_name(self):
        """Name used for the Excel sheet (max 31 characters)."""
        return self.abbrev[:31]

    def iter_results(self):
        shared_ref = len(self.refs.shape) == 1
        for i, name in enumerate(self.names):
            refs = self.refs if shared_ref else self.refs[:, i]
            values = self.values if len(self.values.shape) == 1 else self.values[:, i]
            yield name, refs, values

    def _add_refs(self, refs):
        refs = np.asarray(refs)
        if len(self._refs) == 0:
            self._refs = np.array(refs)
        else:
            self._refs = append_arrays(self._refs, refs)

    def _add_values(self, values):
        values = np.asarray(values)
        if self._values is None:
            self._values = values
        else:
            self._values = append_arrays(self._values, values)

    def calc_stats(self, as_dataframe=False):
        ln_values = np.log(self.values)
        median = np.exp(np.nanmean(ln_values, axis=1))
        ln_std = np.nanstd(ln_values, axis=1)

        stats = {"ref": self.refs, "median": median, "ln_std": ln_std}
        if as_dataframe and pd:
            stats = pd.DataFrame(stats).set_index("ref")
            stats.index.name = self.ref_name

        return stats

    def to_dataframe(self):
        if not pd:
            raise RuntimeError("Install `pandas` library.")

        columns = _make_columns(self.names)
        
        df = pd.DataFrame(self.values, index=self.refs, columns=columns)
        df.index.name = getattr(self, "ref_name", None)
        return df

    @staticmethod
    def _get_xy(refs, values):
        return refs, values

    def plot(self, ax=None, style="indiv"):
        assert style in ["stats", "indiv"]

        if ax is None:
            fig, ax = plt.subplots()

        if style == "stats" and len(self.values.shape) > 1 and self.values.shape[1] < 3:
            raise RuntimeError("Unable to plot stats for less than 3 values.")

        if style == "stats":
            kwds = {"color": "C0", "alpha": 0.6, "lw": 0.8, "drawstyle": self.drawstyle}
        elif style == "indiv":
            kwds = {"lw": 1.0, "drawstyle": self.drawstyle}
        else:
            raise NotImplementedError("Valid options are: stats, indiv.")

        # Add the data
        x, y = self._get_xy(self.refs, self.values)
        lines = ax.plot(x, y, **kwds)

        if style == "stats":
            lines[0].set_label("Realization")
        else:
            for layer, name in zip(lines, self.names):
                if isinstance(name, tuple):
                    name = "_".join(map(str, name))
                layer.set_label(name)

        if style == "stats":
            stats = self.calc_stats()

            ax.plot(
                *self._get_xy(stats["ref"], stats["median"]),
                color="C1",
                lw=2,
                label="Median",
            )

        ax.set(
            xlabel=self.xlabel,
            xscale=self.xscale,
            ylabel=self.ylabel,
            yscale=self.yscale,
        )

        if len(lines) > 1:
            ax.legend()

        return ax

class OutputLocation:
    def __init__(self, wave_field, depth=None, index=None):
        self._depth = depth
        self._index = index
        if not isinstance(wave_field, WaveField):
            wave_field = WaveField[wave_field]
        self._wave_field = wave_field

    @property
    def depth(self):
        return self._depth

    @property
    def index(self):
        return self._index

    @property
    def wave_field(self):
        return self._wave_field

    @property
    def label(self):
        """Short name of the location: 'Layer {index}' or 'Depth {depth}m'."""
        if self._index is not None:
            return f"Layer {self._index}"
        return f"Depth {self._depth:g}m"

    def __call__(self, profile):
        """Lookup the location with the profile."""
        return profile.location(self.wave_field, depth=self.depth, index=self.index)


class LocationBasedOutput(Output):
    def __init__(self, ref, location):
        super().__init__(ref)
        self._location = location

    @property
    def location(self):
        return self._location

    @property
    def sheet_name(self):
        return f"{self.location.label} {self.abbrev}"[:31]

    def __call__(self, calc, name=None):
        raise NotImplementedError

    def _get_location(self, calc):
        """Locate location within the profile."""
        return self._location(calc.profile)

    
class TimeSeriesOutput(LocationBasedOutput):
    xlabel = "Time (sec)"
    xscale = "linear"
    ylabel = NotImplemented
    yscale = "linear"

    ref_name = "time"
    abbrev = "TS"

    def __init__(self, location):
        super().__init__(None, location)

    @property
    def times(self):
        return self.refs

    def __call__(self, calc, name=None):
        if not isinstance(calc.motion, TimeSeriesMotion):
            raise NotImplementedError
        Output.__call__(self, calc, name)
        # Compute the response
        loc = self._get_location(calc)
        tf = self._get_trans_func(calc, loc)
        if hasattr(calc,"kappa_correction"):
            tf = calc.kappa_correction(calc.motion.freqs)*tf
        values = calc.motion.calc_time_series(tf)
        values = self._modify_values(calc, loc, values)
        self._add_values(values)
        # Add the reference
        refs = calc.motion.time_step * np.arange(len(values))
        self._add_refs(refs)

    def _get_trans_func(self, calc, location):
        raise NotImplementedError

    def _modify_values(self, calc, location, values):
        return values

    def to_dataframe(self):
        raise NotImplementedError


class AccelerationTSOutput(TimeSeriesOutput):
    abbrev = "Acc TS"
    ylabel = "Acceleration (g)"

    def _get_trans_func(self, calc, location):
        return calc.calc_accel_tf(calc.loc_input, location)


class AriasIntensityTSOutput(AccelerationTSOutput):
    abbrev = 'IA'
    ylabel = "Arias Intensity (m/s)"

    def _modify_values(self, calc, location, values):
        time_step = calc.motion.time_step
        values = scipy.integrate.cumulative_trapezoid(values**2, dx=time_step)
        values *= GRAVITY * np.pi / 2
        return values


class StrainTSOutput(TimeSeriesOutput):
    abbrev = 'Strain TS'

    def __init__(self, location, in_percent=False):
        super().__init__(location)  
        self._in_percent = in_percent
        assert self.location.wave_field == WaveField.within

    def _get_trans_func(self, calc, location):
        return calc.calc_strain_tf(calc.loc_input, location)

    def _modify_values(self, calc, location, values):
        if self._in_percent:
            # Convert to percent
            values *= 100.0
        return values

    @property
    def ylabel(self):
        suffix = "(%)" if self._in_percent else "(dec)"
        return "Shear Strain " + suffix


class StressTSOutput(TimeSeriesOutput):
    abbrev = 'Stress TS'

    def __init__(self, location, damped=False, normalized=False):
        super().__init__(location)
        self._damped = damped
        self._normalized = normalized
        assert self.location.wave_field == WaveField.within

    @property
    def damped(self):
        return self._damped

    @property
    def ylabel(self):
        if self._normalized:
            ylabel = "Stress Ratio (τ/σ`ᵥ)"
        else:
            ylabel = "Stress (τ)"

        return ylabel

    def _get_trans_func(self, calc, location):
        tf = calc.calc_stress_tf(calc.loc_input, location, self.damped)

        if self._normalized:
            # Correct by effective stress at depth
            tf /= location.stress_vert(effective=True)

        return tf


class FourierAmplitudeSpectrumOutput(LocationBasedOutput):

    abbrev = 'FAS'

    _const_ref = True
    xlabel = "Frequency (Hz)"
    ylabel = "Fourier Ampl. (cm/s)"

    ref_name = "freq"
    # Make None the default, so that the default will be not applying smoothing. 
    # This is to make calling this output "cleaner". 
    def __init__(self, freqs, location, ko_bandwidth=None):
        super().__init__(freqs, location)
        self._ko_bandwidth = ko_bandwidth

    @property
    def freqs(self):
        return self._refs

    @property
    def ko_bandwidth(self):
        return self._ko_bandwidth

    def __call__(self, calc, name=None):
        Output.__call__(self, calc, name)
        loc = self._get_location(calc)
        tf = calc.calc_accel_tf(calc.loc_input, loc)

        # Only return the absolute value
        fas = np.abs(tf * calc.motion.fourier_amps)

        # Interpolate to the specified frequencies
        if self._ko_bandwidth is None:
            fas = np.interp(self.freqs, calc.motion.freqs, fas)
        else:
            fas = pykooh.smooth(
                self.freqs,
                calc.motion.freqs,
                fas,
                self.ko_bandwidth,
            )
        if hasattr(calc, "kappa_correction"):
            fas = calc.kappa_correction(self.freqs)*fas

        values = self._modify_values(fas)

        self._add_values(values)

    def _modify_values(self, values):
        return values

class FourierComplexSpectrumOutput(LocationBasedOutput):
    abbrev = 'FCS'
    _const_ref = True
    xlabel = "Frequency (Hz)"
    ylabel = "Fourier Ampl. (cm/s)"

    ref_name = "freq"
    # Make None the default, so that the default will be not applying smoothing. 
    # This is to make calling this output "cleaner". 
    def __init__(self, freqs, location):
        super().__init__(freqs, location)

    @property
    def freqs(self):
        return self._refs

    def __call__(self, calc, name=None):
        Output.__call__(self, calc, name)
        self._refs = calc.motion.freqs
        loc = self._get_location(calc)
        tf = calc.calc_accel_tf(calc.loc_input, loc)

        # Only return the absolute value
        fcs = tf * calc.motion.fourier_amps

        values = self._modify_values(fcs)

        self._add_values(values)

    def _modify_values(self, values):
        return values

def _fit_kappa(freqs, amps):
    """Fit kappa to the log of the Fourier amplitudes.

    Parameters
    ----------
    freqs : array_like
        frequencies (Hz) over which the fit is performed
    amps : array_like
        Fourier amplitudes at *freqs*. Complex amplitudes are reduced to their
        magnitude prior to the fit.

    Returns
    -------
    kappa : float
        fit kappa (sec)
    intercept : float
        intercept of the fit in log-space
    """
    slope, intercept = np.polyfit(freqs, np.log(np.abs(amps)), 1)

    return -slope / np.pi, intercept


class KappaCorrectionMixin(Output):
    """Parameters and math shared by the kappa corrected outputs.

    The mixin is listed *before* the output that it modifies -- that is,
    ``class Foo(KappaCorrectionMixin, BarOutput)`` -- so that its initializer
    and correction hooks take precedence in the method resolution order. The
    two kappa arguments are inserted after the references and the remaining
    arguments are passed through to the output. :class:`Output` is only a base
    so that the attributes provided by that output are resolvable; the mixin is
    not used on its own.
    """

    # Provided by the output that the mixin is combined with
    freqs: np.ndarray
    ko_bandwidth: float | None

    def __init__(self, refs, freqs_range_for_kappa, kappa_target, *args, **kwargs):
        super().__init__(refs, *args, **kwargs)
        self._freqs_range = freqs_range_for_kappa
        self._kappa_target = kappa_target

    @property
    def freqs_range(self):
        """Frequencies (Hz) over which kappa is fit."""
        return self._freqs_range

    @property
    def kappa_target(self):
        """Target kappa (sec) of the corrected output."""
        return self._kappa_target

    def _calc_correction(self, freqs, amps):
        """Factor that shifts the fit kappa onto the target kappa.

        Parameters
        ----------
        freqs : array_like
            frequencies (Hz) at which the correction is computed
        amps : array_like
            Fourier amplitudes at :attr:`freqs_range` used for the kappa fit
        """
        kappa, _ = _fit_kappa(self.freqs_range, amps)
        delta_kappa = self.kappa_target - kappa

        return np.exp(-np.pi * delta_kappa * freqs)


class SpectrumKappaCorrectionMixin(KappaCorrectionMixin):
    """Kappa correction of outputs whose values are a Fourier spectrum."""

    def _modify_values(self, values):
        amps = np.interp(self.freqs_range, self.freqs, values)

        return self._calc_correction(self.freqs, amps) * values


class TransferFuncKappaCorrectionMixin(KappaCorrectionMixin):
    """Kappa correction of outputs computed from an acceleration transfer function.

    Kappa is fit to the Fourier amplitudes of the output motion -- the transfer
    function scaled by the Fourier amplitudes of the input motion -- and the
    correction is applied to the transfer function.
    """

    def _modify_tf(self, calc, values):
        freqs = self._tf_freqs(calc)
        tf = np.interp(self.freqs_range, freqs, values)
        amps = np.abs(tf * self._calc_input_amps(calc))

        return self._calc_correction(freqs, amps) * values

    def _tf_freqs(self, calc):
        """Frequencies (Hz) at which the transfer function is provided."""
        return calc.motion.freqs

    def _calc_input_amps(self, calc):
        """Fourier amplitudes of the input motion at :attr:`freqs_range`."""
        if not hasattr(calc.motion, "time_step"):
            return np.interp(
                self.freqs_range, calc.motion.freqs, calc.motion.fourier_amps
            )

        _, amps = _compute_fourier_spectrum(
            calc.motion.time_step,
            calc.motion._accels,
            freqs=self.freqs_range,
            ko_bandwidth=self.ko_bandwidth,
        )

        return amps


class KappaOutput(FourierAmplitudeSpectrumOutput):
    abbrev = 'Kappa'
    ylabel = "Kappa"

    def __init__(self, freqs_range, location, ko_bandwidth=None):
        super().__init__(np.array(['Kappa']), location, ko_bandwidth)
        self._freqs_range = freqs_range

    @property
    def freqs(self):
        return self._freqs_range

    def _modify_values(self, values):
        kappa, _ = _fit_kappa(self.freqs, values)

        return np.array([kappa])

class KappaFittedLineOutput(FourierAmplitudeSpectrumOutput):
    abbrev = 'Kappa Line'
    ylabel = "Kappa"

    def __init__(self, freqs_range, location, ko_bandwidth=None):
        super().__init__(freqs_range, location, ko_bandwidth)

    def _modify_values(self, values):
        kappa, intercept = _fit_kappa(self.freqs, values)

        return np.exp(-np.pi * kappa * self.freqs + intercept)

class KappaCorrectedFourierAmplitudeSpectrumOutput(
    SpectrumKappaCorrectionMixin, FourierAmplitudeSpectrumOutput
):
    """Kappa corrected Fourier amplitude spectrum.

    Created with ``(freqs, freqs_range_for_kappa, kappa_target, location,
    ko_bandwidth=None)``.
    """

class KappaCorrectedFourierComplexSpectrumOutput(
    SpectrumKappaCorrectionMixin, FourierComplexSpectrumOutput
):
    """Kappa corrected complex Fourier spectrum.

    Created with ``(freqs, freqs_range_for_kappa, kappa_target, location)``.
    """


class ResponseSpectrumOutput(LocationBasedOutput):
    abbrev = 'RS'
    _const_ref = True
    xlabel = "Frequency (Hz)"

    ref_name = "freq"

    def __init__(self, freqs, location, osc_damping = 0.05):
        super().__init__(freqs, location)
        self._osc_damping = osc_damping

    @property
    def freqs(self):
        return self._refs

    @property
    def periods(self):
        return 1.0 / np.asarray(self._refs)

    @property
    def osc_damping(self):
        return self._osc_damping

    @property
    def ylabel(self):
        return f"{100 * self.osc_damping:g}%-Damped, Spec. Accel. (g)"

    def __call__(self, calc, name=None):
        Output.__call__(self, calc, name)
        loc = self._get_location(calc)
        tf = calc.calc_accel_tf(calc.loc_input, loc)
        if hasattr(calc,"kappa_correction"):
            tf = calc.kappa_correction(calc.motion.freqs)*tf
        tf = self._modify_tf(calc,tf)
        ars = calc.motion.calc_osc_accels(self.freqs, self.osc_damping, tf)
        self._add_values(ars)

    def _modify_tf(self,calc,values):
        return values

class KappaCorrectedResponseSpectrumOutput(ResponseSpectrumOutput):
    abbrev = 'K Cor RS'

    def __init__(self, freqs, freqs_range_for_kappa, kappa_target, location, osc_damping = 0.05,ko_bandwidth = None):
        super().__init__(freqs, location, osc_damping)
        self._freqs_range = freqs_range_for_kappa
        self._kappa_target = kappa_target
        self._ko_bandwidth = ko_bandwidth

    @property
    def freqs_range(self):
        return self._freqs_range

    @property
    def kappa_target(self):
        return self._kappa_target

    @property
    def ko_bandwidth(self):
        return self._ko_bandwidth

    def _modify_tf(self, calc, values):
        if not hasattr(calc.motion, "time_step"):
            fas = np.interp(self.freqs_range, calc.motion.freqs,
                            np.abs(values * calc.motion.fourier_amps))
        else:
            _, fas_in = _compute_fourier_spectrum(calc.motion.time_step, calc.motion._accels,
                                                freqs=self.freqs_range, ko_bandwidth=self.ko_bandwidth)
            fas = np.interp(self.freqs_range, calc.motion.freqs, np.abs(values)) * np.abs(fas_in)

        kappa, _ = _fit_kappa(self.freqs_range, fas)
        delta_kappa = self.kappa_target - kappa
        return np.exp(-np.pi * delta_kappa * calc.motion.freqs) * values

class RatioBasedOutput(Output):
    _const_ref = True

    def __init__(self, refs, location_in, location_out):
        super().__init__(refs)
        self._location_in = location_in
        self._location_out = location_out

    @property
    def location_in(self):
        return self._location_in

    @property
    def location_out(self):
        return self._location_out

    @property
    def sheet_name(self):
        # "/" is not allowed in Excel sheet names
        return f"{self.abbrev} {self.location_in.label}-{self.location_out.label}"[:31]

    def __call__(self, calc, name=None):
        raise NotImplementedError

    def _get_locations(self, calc):
        """Locate locations within the profile."""
        return (self._location_in(calc.profile), self._location_out(calc.profile))


class AccelTransferFunctionOutput(RatioBasedOutput):
    abbrev = 'Acc TF'
    xlabel = "Frequency (Hz)"
    ylabel = "Accel. Transfer Func."

    ref_name = "freq"

    def __init__(
        self, 
        refs, 
        location_in, 
        location_out, 
        ko_bandwidth=None, 
        absolute=True
    ):
        super().__init__(refs, location_in, location_out)
        self._ko_bandwidth = ko_bandwidth
        self._absolute = absolute

    def __call__(self, calc, name=None):
        Output.__call__(self, calc, name)
        # Locate position within the profile
        loc_in, loc_out = self._get_locations(calc)
        # Compute the response
        if self._absolute:
            tf = np.abs(calc.calc_accel_tf(loc_in, loc_out))
        else:
            tf = calc.calc_accel_tf(loc_in, loc_out)

        if self._ko_bandwidth is None:
            tf = np.interp(self.freqs, calc.motion.freqs, tf)
        else:
            tf = pykooh.smooth(self.freqs, calc.motion.freqs, tf, self._ko_bandwidth)

        if hasattr(calc,"kappa_correction"):
            tf = calc.kappa_correction(self.freqs)*tf
        values = self._modify_tf(calc, tf)

        self._add_values(values)

    @property
    def freqs(self):
        return self._refs
    
    @property
    def ko_bandwidth(self):
        return self._ko_bandwidth
    
    def _modify_tf(self, calc, values):
        return values

class StrainTransferFunctionOutput(RatioBasedOutput):
    abbrev = 'Strain TF'
    xlabel = "Frequency (Hz)"
    ylabel = "Strain Transfer Func."

    ref_name = "freq"

    def __init__(
        self, 
        refs, 
        location_in, 
        location_out, 
        ko_bandwidth=None, 
        absolute=True
    ):
        super().__init__(refs, location_in, location_out)
        self._ko_bandwidth = ko_bandwidth
        self._absolute = absolute

    def __call__(self, calc, name=None):
        Output.__call__(self, calc, name)
        # Locate position within the profile
        loc_in, loc_out = self._get_locations(calc)
        # Compute the response
        if self._absolute:
            tf = np.abs(calc.calc_strain_tf(loc_in, loc_out))
        else:
            tf = calc.calc_strain_tf(loc_in, loc_out)

        if self._ko_bandwidth is None:
            tf = np.interp(self.freqs, calc.motion.freqs, tf)
        else:
            tf = pykooh.smooth(self.freqs, calc.motion.freqs, tf, self._ko_bandwidth)

        if hasattr(calc,"kappa_correction"):
            tf = calc.kappa_correction(self.freqs)*tf
        values = self._modify_tf(calc, tf)

        self._add_values(values)

    @property
    def freqs(self):
        return self._refs
    
    @property
    def ko_bandwidth(self):
        return self._ko_bandwidth
    
    def _modify_tf(self, calc, values):
        return values

class KappaCorrectedAccelTransferFunctionOutput(AccelTransferFunctionOutput):
    abbrev = 'k cor TF'
    def __init__(
        self, 
        refs,
        freqs_range_for_kappa,
        kappa_target,
        location_in,
        location_out,
        ko_bandwidth=None, 
        absolute=True
    ):
        super().__init__(refs,
                         location_in,
                         location_out,        
                         ko_bandwidth, 
                         absolute)
        self._freqs_range = freqs_range_for_kappa
        self._kappa_target = kappa_target

    @property
    def freqs_range(self):
        return self._freqs_range

    @property
    def kappa_target(self):
        return self._kappa_target

    def _modify_tf(self, calc, values):
        # values = FAS(loc_out) / FAS(loc_in). Kappa is fit to the actual FAS at
        # loc_out and the correction is applied to the numerator only.
        _, loc_out = self._get_locations(calc)
        tf_out = np.abs(calc.calc_accel_tf(calc.loc_input, loc_out))

        if not hasattr(calc.motion, "time_step"):
            fas = tf_out * np.abs(calc.motion.fourier_amps)

        else:
            _, fas_in = _compute_fourier_spectrum(
                calc.motion.time_step,
                calc.motion._accels,
                freqs=self.freqs_range,
                ko_bandwidth=self.ko_bandwidth,
            )
            fas = np.interp(self.freqs_range, calc.motion.freqs, tf_out) * np.abs(fas_in)

        if self.ko_bandwidth is None:
            fas = np.interp(self.freqs_range, calc.motion.freqs, fas)
        else:
            fas = pykooh.smooth(
                self.freqs_range, calc.motion.freqs, fas, self.ko_bandwidth
            )

        kappa, _ = _fit_kappa(self.freqs_range, fas)
        delta_kappa = self.kappa_target - kappa

        return np.exp(-np.pi * delta_kappa * self.freqs) * values

class ResponseSpectrumRatioOutput(RatioBasedOutput):
    abbrev = 'RS Ratio'
    xlabel = "Frequency (Hz)"

    ref_name = "freq"

    def __init__(self, freqs, location_in, location_out, osc_damping, ko_bandwidth = None):
        super().__init__(freqs, location_in, location_out)
        self._osc_damping = osc_damping
        self._ko_bandwidth = ko_bandwidth

    @property
    def ko_bandwidth(self):
        return self._ko_bandwidth
    
    @property
    def freqs(self):
        return self._refs

    @property
    def periods(self):
        return 1.0 / np.asarray(self._refs)

    @property
    def osc_damping(self):
        return self._osc_damping

    @property
    def ylabel(self):
        return f"{100 * self.osc_damping:g}%-Damped, Resp. Spectral Ratio"

    def __call__(self, calc, name=None):
        Output.__call__(self, calc, name)
        loc_in, loc_out = self._get_locations(calc)

        in_tf =  calc.calc_accel_tf(calc.loc_input, loc_in)
        in_ars = calc.motion.calc_osc_accels(
            self.freqs, self.osc_damping, in_tf
        )
        
        out_tf = calc.calc_accel_tf(calc.loc_input, loc_out)
        if hasattr(calc,"kappa_correction"):
            out_tf = calc.kappa_correction(calc.motion.freqs)*out_tf
        out_tf = self._modify_tf(calc,out_tf)
        out_ars = calc.motion.calc_osc_accels(
            self.freqs, self.osc_damping, out_tf
        )
        ratio = out_ars / in_ars
        self._add_values(ratio)

    def _modify_tf(self,calc,values):
        return values

class KappaCorrectedResponseSpectrumRatioOutput(ResponseSpectrumRatioOutput):
    abbrev = 'k cor RS Ratio'
    def __init__(self, freqs, freqs_range_for_kappa, kappa_target, location_in, location_out, osc_damping, ko_bandwidth = None):
        super().__init__(freqs, location_in, location_out, osc_damping,ko_bandwidth)
        self._freqs_range = freqs_range_for_kappa
        self._kappa_target = kappa_target

    @property
    def freqs_range(self):
        return self._freqs_range

    @property
    def kappa_target(self):
        return self._kappa_target

    def _modify_tf(self, calc, values):

        values_for_kappa = np.interp(self.freqs_range,calc.motion.freqs,values)

        if not hasattr(calc.motion, "time_step"):
            fas = np.interp(self.freqs_range,calc.motion.freqs,calc.motion.fourier_amps)
        else:
            _, fas = _compute_fourier_spectrum(
                calc.motion.time_step,
                calc.motion._accels,
                freqs=self.freqs_range,
                ko_bandwidth=self.ko_bandwidth)

        fas = np.abs(values_for_kappa * fas)

        kappa = -np.polyfit(self.freqs_range,np.log(fas),1)[0]/np.pi

        delta_kappa = self.kappa_target - kappa
        kappa_corrected_values = np.exp(-np.pi*delta_kappa*calc.motion.freqs)*values

        return kappa_corrected_values


class ProfileBasedOutput(Output):
    """Output with one value per soil layer, referenced to the layer mid-depth.

    Each realization stores ``refs = profile.depth_mid[:-1]`` and one value
    per soil layer. The value applies over the full thickness of the layer.
    Layers are contiguous from the surface, so the layer boundaries follow
    from the mid-depths: ``base_k = 2 * mid_k - top_k`` with ``top_0 = 0``.
    """

    ylabel = "Depth (m)"
    yscale = "linear"
    # Steps are built explicitly in _get_xy
    drawstyle = "default"

    ref_name = "depth"
    ref_decimals = 6

    def __init__(self):
        super().__init__()

    def __call__(self, calc, name=None):
        Output.__call__(self, calc, name)
        self._add_refs(calc.profile.depth_mid[:-1])

    @staticmethod
    def _bases_from_mids(mids):
        """Layer base depths from contiguous layer mid-depths."""
        bases = np.empty_like(mids, dtype=float)
        top = 0.0
        for k, mid in enumerate(mids):
            bases[k] = 2 * mid - top
            top = bases[k]
        return bases

    def _column(self, i):
        """The (mids, values) of realization ``i``, without padding."""
        assert self.values is not None
        _ref = self.refs[:, i] if self.refs.ndim > 1 else self.refs
        _val = self.values[:, i] if self.values.ndim > 1 else self.values
        # Only the refs are masked: a NaN value (e.g., no effective strain)
        # still occupies its layer, so the boundaries stay correct.
        mask = np.isfinite(_ref)
        return (
            np.asarray(_ref[mask], dtype=float),
            np.asarray(_val[mask], dtype=float),
        )

    def _columns(self):
        assert self.values is not None
        n =self.values.shape[1] if self.values.ndim > 1 else 1
        return (self._column(i) for i in range(n))

    def _default_ref(self):
        """Midpoints of every interval between layer boundaries.

        The union of the boundaries over all realizations splits the profile
        into intervals within which every realization is constant. One point
        per interval is enough to describe all of them.
        """
        edges = [0.0]
        for mids, _ in self._columns():
            edges.extend(self._bases_from_mids(mids))
        # Round to merge boundaries that differ only by floating-point error
        # (e.g. 4.999999999999999 from summed sublayer thicknesses vs 5.0)
        edges = np.unique(np.round(edges, self.ref_decimals))
        return (edges[:-1] + edges[1:]) / 2

    def _interp(self, i, ref):
        """Assign each depth in ``ref`` the value of the layer containing it.

        A depth on a boundary belongs to the layer above it. Depths below the
        deepest layer take the deepest layer's value.
        """
        mids, values = self._column(i)
        ref = np.asarray(ref, dtype=float)
        if mids.size == 0:
            return np.full_like(ref, np.nan)

        bases = np.round(self._bases_from_mids(mids), self.ref_decimals)
        idx = np.searchsorted(bases, np.round(ref, self.ref_decimals), side="left")
        idx = np.clip(idx, 0, mids.size - 1)
        return values[idx]

    def _ln_interp(self, i, ref):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(self._interp(i, ref))

    def calc_stats(self, as_dataframe=False, ref=None):
        if ref is None:
            ref = self._default_ref()

        n = self.values.shape[1] if self.values.ndim > 1 else 1
        with np.errstate(divide="ignore", invalid="ignore"):
            # Ignore zeros in the data
            ln_values = np.array([self._ln_interp(i, ref) for i in range(n)]).T
            median = np.exp(np.nanmean(ln_values, axis=1))
            ln_std = np.nanstd(ln_values, axis=1)

        stats = {"ref": ref, "median": median, "ln_std": ln_std}
        if as_dataframe and pd:
            stats = pd.DataFrame(stats).set_index("ref")
            stats.index.name = self.ref_name

        return stats

    @classmethod
    def _steps(cls, mids, values):
        """Plot coordinates of a layer-wise constant profile."""
        mask = np.isfinite(mids)
        mids = np.asarray(mids, dtype=float)[mask]
        values = np.asarray(values, dtype=float)[mask]
        bases = cls._bases_from_mids(mids)
        tops = np.r_[0.0, bases[:-1]]
        depths = np.column_stack([tops, bases]).ravel()
        return np.repeat(values, 2), depths

    @classmethod
    def _get_xy(cls, refs, values):
        refs = np.asarray(refs, dtype=float)
        values = np.asarray(values, dtype=float)
        if values.ndim == 1:
            return cls._steps(refs, values)

        if refs.ndim == 1:
            refs = np.repeat(refs[:, None], values.shape[1], axis=1)
        cols = [cls._steps(refs[:, i], values[:, i]) for i in range(values.shape[1])]
        # Pad with NaN, which matplotlib skips
        n = max(len(x) for x, _ in cols)
        xs = np.full((n, len(cols)), np.nan)
        ys = np.full((n, len(cols)), np.nan)
        for i, (x, y) in enumerate(cols):
            xs[: len(x), i] = x
            ys[: len(y), i] = y
        return xs, ys

    def plot(self, ax=None, style="stats"):
        ax = Output.plot(self, ax, style)
        ax.invert_yaxis()
        return ax

    def to_dataframe(self, ref=None):
        if not pd:
            raise RuntimeError("Install `pandas` library.")

        if ref is None:
            ref = self._default_ref()

        columns = _make_columns(self.names)

        # Ignore zeros in the data
        n = self.values.shape[1] if self.values.ndim > 1 else 1
        values = np.exp(np.array([self._ln_interp(i, ref) for i in range(n)])).T

        df = pd.DataFrame(values, index=ref, columns=columns)

        return df


class MaxStrainProfile(ProfileBasedOutput):
    abbrev = 'Max Strain Profile'
    xlabel = "Max. Strain (dec)"

    def __init__(self):
        super().__init__()

    def __call__(self, calc, name=None):
        ProfileBasedOutput.__call__(self, calc, name)
        values = [layer.strain_max for layer in calc.profile[:-1]]
        self._add_values(values)


class DampingProfile(ProfileBasedOutput):
    abbrev = 'Damping Profile'
    xlabel = "Damping (dec)"

    def __call__(self, calc, name=None):
        ProfileBasedOutput.__call__(self, calc, name)

        # Frequency-dependent calculators give one value per frequency;
        # report the peak (low-frequency) damping, consistent with
        # CompatVelProfile using the minimum velocity.
        values = [np.max(layer.damping) for layer in calc.profile[:-1]]
        self._add_values(values)


class ShearModReducProfile(ProfileBasedOutput):
    abbrev = 'Shear Mod Reduc Profile'
    xlabel = "G/Gmax"

    def __call__(self, calc, name=None):
        ProfileBasedOutput.__call__(self, calc, name)

        # Minimum (low-frequency) value for frequency-dependent calculators
        values = [np.min(layer.shear_mod_reduc) for layer in calc.profile[:-1]]
        self._add_values(values)


class InitialVelProfile(ProfileBasedOutput):
    abbrev = 'Initial Vel Profile'
    xlabel = "Initial Velocity (m/s)"

    def __init__(self):
        super().__init__()

    def __call__(self, calc, name=None):
        ProfileBasedOutput.__call__(self, calc, name)

        values = [layer.initial_shear_vel for layer in calc.profile[:-1]]
        self._add_values(values)


class CompatVelProfile(ProfileBasedOutput):
    abbrev = 'compatible Strain Profile'
    xlabel = "Strain-Compatible Velocity (m/s)"

    def __init__(self):
        super().__init__()

    def __call__(self, calc, name=None):
        ProfileBasedOutput.__call__(self, calc, name)

        values = [np.min(layer.shear_vel) for layer in calc.profile[:-1]]
        self._add_values(values)


class CyclicStressRatioProfile(ProfileBasedOutput):
    # From Idriss and Boulanger (2008, pg. 70):
    # The 0.65 is a constant used to represent the reference stress
    # level. While being somewhat arbitrary it was selected in the
    # beginning of the development of liquefaction procedures in 1966
    # and has been in use ever since.
    _stress_level = 0.65
    abbrev = 'CSR Profile'

    def __init__(self):
        super().__init__()

    def __call__(self, calc, name=None):
        ProfileBasedOutput.__call__(self, calc, name)
        values = [
            layer.stress_shear_max / layer.stress_vert(layer.thickness / 2, True)
            for layer in calc.profile[:-1]
        ]
        values = self._stress_level * np.array(values)
        self._add_values(values)


class MaxAccelProfile(ProfileBasedOutput):
    abbrev = 'Max Acc Profile'
    xlabel = "Max. Accel. (g)"

    def __call__(self, calc, name=None):
        ProfileBasedOutput.__call__(self, calc, name)
        # Peak acceleration at the mid-depth of each soil layer
        values = [
            self._calc_accel(calc, depth) for depth in calc.profile.depth_mid[:-1]
        ]
        self._add_values(values)

    def _calc_accel(self, calc, depth):
        return calc.motion.calc_peak(
            calc.calc_accel_tf(
                calc.loc_input, calc.profile.location("within", depth=depth)
            )
        )

class LayerStrainFASOutput(LocationBasedOutput):
    _const_ref = True
    abbrev = "Strain FAS"


    @property
    def freqs(self):
        return self._refs
    
    def __call__(self, calc, name=None):
        Output.__call__(self, calc, name)
        loc = self._get_location(calc)

        refs = calc.motion.freqs

        strain = np.array(
            np.broadcast_to(loc.layer.strain, refs.shape), dtype=float
        )

        strain = np.interp(self.freqs, refs, strain)

        self._add_values(strain)

class LayerUnprocessedStrainFASOutput(LocationBasedOutput):
    _const_ref = True
    abbrev = "Unprocessed Strain FAS"

    @property
    def freqs(self):
        return self._refs
    
    def __call__(self, calc, name=None):
        Output.__call__(self, calc, name)
        loc = self._get_location(calc)

        refs = calc.motion.freqs

        if hasattr(loc.layer,'unsmoothed_strain'):
            strain = np.array(
                np.broadcast_to(loc.layer.unsmoothed_strain, refs.shape), dtype=float
            )
        else:
            strain = np.array(
                np.broadcast_to(loc.layer.strain, refs.shape), dtype=float
            )

        strain = np.interp(self.freqs, refs, strain)

        self._add_values(strain)

class LayerShearModReducFASOutput(LocationBasedOutput):
    _const_ref = True
    abbrev = "Shear Mod Reduc"


    @property
    def freqs(self):
        return self._refs
    
    def __call__(self, calc, name=None):
        Output.__call__(self, calc, name)
        loc = self._get_location(calc)

        refs = calc.motion.freqs

        FAS = np.array(
            np.broadcast_to(loc.layer.shear_mod_reduc, refs.shape), dtype=float
        )

        strain = np.interp(self.freqs, refs, FAS)

        self._add_values(strain)

class LayerImpliedStrengthFASOutput(LocationBasedOutput):
    """Shear strength implied at the layer's effective strain [kN/m²].

        tau(f) = G_max * (G/G_max)(strain_eff(f)) * strain_eff(f)

    The modulus reduction is taken from the layer's curve. For
    equivalent-linear calculators the effective strain is a scalar, so the
    value is constant over frequency. Calculators without an effective strain
    (e.g., linear elastic) are recorded as NaN.
    """

    _const_ref = True
    abbrev = "Implied Strength"


    @property
    def freqs(self):
        return self._refs

    def __call__(self, calc, name=None):
        Output.__call__(self, calc, name)
        loc = self._get_location(calc)

        refs = calc.motion.freqs

        if getattr(calc, "strain_ratio", None) is None:
            # Calculator does not compute an effective strain
            self._add_values(np.full(len(self.freqs), np.nan))
            return

        # Effective strain, already scaled by the strain ratio
        strain_FAS = np.array(
            np.broadcast_to(loc.layer.strain, refs.shape), dtype=float
        )
        try:
            shear_mod_reduc_FAS = loc.layer.soil_type.mod_reduc(strain_FAS)
        except TypeError:
            # Linear soil type
            shear_mod_reduc_FAS = np.ones_like(strain_FAS)

        FAS = loc.layer.initial_shear_mod * shear_mod_reduc_FAS * strain_FAS

        stress = np.interp(self.freqs, refs, FAS)

        self._add_values(stress)

class LayerDampingFASOutput(LocationBasedOutput):
    _const_ref = True
    abbrev = "Damping"

    @property
    def freqs(self):
        return self._refs
    
    def __call__(self, calc, name=None):
        Output.__call__(self, calc, name)
        loc = self._get_location(calc)

        refs = calc.motion.freqs

        FAS = np.array(
            np.broadcast_to(loc.layer.damping, refs.shape), dtype=float
        )

        strain = np.interp(self.freqs, refs, FAS)

        self._add_values(strain)


class LayerRelativeErrorFASOutput(LocationBasedOutput):
    """Relative error between the last two iterations at each frequency [%].

        error(f) = 100 * |previous(f) - value(f)| / value(f)

    The error is computed for each parameter in ``iterative_parameter`` and the
    maximum over the parameters is taken at each frequency, matching the
    parameters checked for convergence. For equivalent-linear calculators the
    properties are scalars, so the error is constant over frequency.
    Calculators that do not iterate (e.g., linear elastic) are recorded as NaN.
    """

    _const_ref = True
    abbrev = "Error FAS"
    xlabel = "Frequency (Hz)"
    ylabel = "Error (%)"
    ref_name = "freq"

    def __init__(self, freqs, location, iterative_parameter=None):
        super().__init__(freqs, location)
        if iterative_parameter is None:
            iterative_parameter = ["shear_mod_reduc", "damping"]
        self._iterative_parameter = list(iterative_parameter)

    @property
    def freqs(self):
        return self._refs

    @property
    def iterative_parameter(self):
        return self._iterative_parameter

    def __call__(self, calc, name=None):
        Output.__call__(self, calc, name)
        loc = self._get_location(calc)
        layer = loc.layer

        refs = calc.motion.freqs

        errors = []
        for p in self._iterative_parameter:
            value = getattr(layer, f"_{p}", None)
            # Only iterative values keep the previous iteration
            if not hasattr(value, "previous") or value.previous is None:
                continue

            current = np.array(np.broadcast_to(value.value, refs.shape), dtype=float)
            previous = np.array(
                np.broadcast_to(value.previous, refs.shape), dtype=float
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                err = 100.0 * np.abs(previous - current) / current
            # Zero values that did not change have no error
            err[np.isclose(current, previous)] = 0.0
            errors.append(err)

        if not errors:
            self._add_values(np.full(len(self.freqs), np.nan))
            return

        error = np.max(errors, axis=0)
        self._add_values(np.interp(self.freqs, refs, error))


class MaxErrorProfile(ProfileBasedOutput):
    """Final relative error (shear modulus or damping) of each layer.

    The error is signed and may be zero, so values are handled in linear space.
    """

    abbrev = 'Max Error Profile'
    xlabel = "Max. Error (%)"
    xscale = "linear"

    def __call__(self, calc, name=None):
        ProfileBasedOutput.__call__(self, calc, name)

        values = [layer.max_error() for layer in calc.profile[:-1]]
        self._add_values(values)

    def calc_stats(self, as_dataframe=False, ref=None):
        if ref is None:
            ref = self._default_ref()

        n = self.values.shape[1] if self.values.ndim > 1 else 1
        values = np.array([self._interp(i, ref) for i in range(n)]).T
        stats = {
            "ref": ref,
            "median": np.nanmedian(values, axis=1),
            "std": np.nanstd(values, axis=1),
        }
        if as_dataframe and pd:
            stats = pd.DataFrame(stats).set_index("ref")
            stats.index.name = self.ref_name

        return stats

    def to_dataframe(self, ref=None):
        if not pd:
            raise RuntimeError("Install `pandas` library.")

        if ref is None:
            ref = self._default_ref()

        n = self.values.shape[1] if self.values.ndim > 1 else 1
        values = np.array([self._interp(i, ref) for i in range(n)]).T
        df = pd.DataFrame(values, index=ref, columns=_make_columns(self.names))
        df.index.name = self.ref_name
        return df


class IterationMaxErrorOutput(Output):
    """Maximum error over all layers at each equivalent-linear iteration.

    Realizations that converge in fewer iterations are padded with NaN.
    Calculators that do not iterate (e.g., linear elastic) are recorded as a
    NaN column so the output can be shared by a mixed set of calculators.
    """

    abbrev = 'Iteration Max Error'
    # refs are derived from the number of rows, so merge() must not stack them
    _const_ref = True
    ref_name = "iteration"
    xlabel = "Iteration"
    ylabel = "Max. Error (%)"
    xscale = "linear"
    yscale = "linear"

    @property
    def refs(self):
        # Iteration numbers, shared by all realizations
        n = 0 if self.values is None else self.values.shape[0]
        return np.arange(1, n + 1)

    def __call__(self, calc, name=None):
        Output.__call__(self, calc, name)
        errors = getattr(calc, "iteration_errors", None)
        if errors is None or len(errors) == 0:
            errors = [np.nan]
        self._add_values(np.asarray(errors, dtype=float))

    def calc_stats(self, as_dataframe=False):
        values = self.values if self.values.ndim > 1 else self.values[:, None]
        stats = {
            "ref": self.refs,
            "median": np.nanmedian(values, axis=1),
            "std": np.nanstd(values, axis=1),
        }
        if as_dataframe and pd:
            stats = pd.DataFrame(stats).set_index("ref")
            stats.index.name = self.ref_name

        return stats


class ImpliedStrengthProfile(ProfileBasedOutput):
    """Shear strength implied at the effective strain of each layer.

    Uses the layer state after the iterations have finished:

        strain_eff = strain_ratio * strain_max
        tau = G_max * (G/G_max)(strain_eff) * strain_eff

    The modulus reduction is taken from the layer's curve at the scalar
    effective strain, also for frequency-dependent calculators. Calculators
    without an effective strain (e.g., linear elastic) are recorded as NaN.

    Parameters
    ----------
    normalized: bool, default=False
        If True, divide by the vertical effective stress at the middle of the
        layer, giving tau_max / sigma'_v. Otherwise, the strength is in kN/m².
    """

    abbrev = 'Implied Strength Profile'

    def __init__(self, normalized=False):
        super().__init__()
        self._normalized = normalized

    @property
    def normalized(self):
        return self._normalized

    @property
    def xlabel(self):
        if self._normalized:
            return r"Implied Strength, $\tau_{max} / \sigma'_v$"
        return r"Implied Strength, $\tau_{max}$ (kN/m²)"

    def __call__(self, calc, name=None):
        ProfileBasedOutput.__call__(self, calc, name)

        values = [self._calc_strength(calc, layer) for layer in calc.profile[:-1]]
        self._add_values(values)

    def _calc_strength(self, calc, layer):
        strain_ratio = getattr(calc, "strain_ratio", None)
        if strain_ratio is None or layer.strain_max is None:
            # Calculator does not compute an effective strain
            return np.nan

        strain_eff = strain_ratio * layer.strain_max
        try:
            mod_reduc = layer.soil_type.mod_reduc(strain_eff)
        except TypeError:
            # Linear soil type
            mod_reduc = 1.0
        strength = float(layer.initial_shear_mod * mod_reduc * strain_eff)

        if self._normalized:
            strength /= layer.stress_vert(layer.thickness / 2, effective=True)
        return strength
