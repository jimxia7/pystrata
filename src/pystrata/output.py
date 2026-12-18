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
import numpy.typing as npt
import scipy.integrate
import xarray as xr
from matplotlib.colors import LogNorm, TwoSlopeNorm
from scipy.interpolate import interp1d
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    pd = None

import pykooh

from .motion import TimeSeriesMotion, WaveField
from .units import GRAVITY, convert_units


def plot_amplification_evolv(
    calc,
    metric: str = "accel_tf",
    depths: npt.ArrayLike | None = None,
    freqs: npt.ArrayLike | None = None,
    normalized: bool = False,
    wave_field_out: str = "within",
    diverging_cmap: bool = True,
    include_vs_profile: bool = False,
    ax=None,
    **kwds,
):
    """Plot the evolution of the amplification with depth, against frequency."""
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
    """Collection of outputs that are populated together after each calculation."""

    def __init__(self, outputs: list[Output]) -> None:
        super().__init__()
        self.outputs = outputs

    def __iter__(self):
        return iter(self.outputs)

    def __contains__(self, value) -> bool:
        return value in self.outputs

    def __len__(self) -> int:
        return len(self.outputs)

    def __getitem__(self, key) -> Output:
        return self.outputs[key]

    def __call__(self, calc, name=None, index: int | None = None) -> None:
        """Compute every output for a calculation.

        Parameters
        ----------
        calc : AbstractCalculator
            Calculator that has been run.
        name : str, optional
            Name of the realization.
        index : int, optional
            Column to write, for outputs with pre-allocated storage.
        """
        # Save results
        for o in self:
            o(calc, name=name, index=index)

    def reset(self) -> None:
        """Clear the results of every output."""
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

    def reserve(self, count: int) -> None:
        """Pre-allocate storage for *count* realizations in each output."""
        for o in self:
            o.reserve(count)

    def extend(self, other: OutputCollection) -> None:
        """Append the results of *other*, output by output."""
        if len(other) != len(self):
            raise ValueError(
                f"Cannot extend {len(self)} outputs with {len(other)} outputs."
            )
        for mine, theirs in zip(self, other):
            mine.extend(theirs)


def append_arrays(many: np.ndarray, single: npt.ArrayLike) -> np.ndarray:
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

def stack_columns(columns: list[np.ndarray]) -> np.ndarray:
    """Stack 1-D arrays as columns, padding short ones with NaN.

    Parameters
    ----------
    columns : list of :class:`numpy.ndarray`
        1-D arrays, which need not share a length.

    Returns
    -------
    :class:`numpy.ndarray`
        2-D array of shape ``(max length, len(columns))``.
    """
    length = max(len(c) for c in columns)
    dtype = np.result_type(*[c.dtype for c in columns], np.float64)

    if all(len(c) == length for c in columns):
        return np.column_stack(columns).astype(dtype, copy=False)

    stacked = np.full((length, len(columns)), np.nan, dtype=dtype)
    for i, column in enumerate(columns):
        stacked[: len(column), i] = column

    return stacked


class Output:
    """Base class for results collected from a calculator.

    Values are stored against a reference variable (for example time, frequency or
    depth), with one column per realization.
    """

    _const_ref = False
    abbrev = ""

    xscale = "log"
    yscale = "log"
    drawstyle = "default"

    #: dtype of the stored values. Overridden per instance by outputs that
    #: store complex values.
    _dtype = float

    def __init__(self, refs: npt.ArrayLike | None = None) -> None:
        self._refs = np.asarray([] if refs is None else refs)
        self._names: list = []

        # Results accumulate as a list of columns and are stacked on demand.
        # Stacking on every call is quadratic in the number of realizations.
        self._ref_cols: list[np.ndarray] = []
        self._value_cols: list[np.ndarray] = []
        self._refs_cache: np.ndarray | None = None
        self._values_cache: np.ndarray | None = None

        # Populated by reserve(), which switches to assignment by index
        self._buffer: np.ndarray | None = None
        self._index: int | None = None

    def reserve(self, count: int) -> None:
        """Pre-allocate storage for *count* realizations.

        Results are then written by index rather than appended, so they may be
        collected out of order -- realization *i* always lands in column *i*.
        Columns that are never written remain NaN.

        This requires constant references, since the shape must be known up
        front. Calling it is optional; without it results are appended.

        Parameters
        ----------
        count : int
            Number of realizations to allocate.
        """
        if not self._const_ref:
            raise RuntimeError(
                f"{type(self).__name__} does not have constant references, so "
                "the result shape is not known in advance and cannot be "
                "pre-allocated."
            )
        if self._value_cols or self._buffer is not None:
            raise RuntimeError("reserve() must be called before collecting results.")

        self._buffer = np.full((len(self._refs), count), np.nan, dtype=self._dtype)
        self._names = [None] * count

    def __call__(self, calc, name=None, index: int | None = None) -> None:
        """Compute the output for a calculation and store the result.

        Parameters
        ----------
        calc : AbstractCalculator
            Calculator that has been run.
        name : str, optional
            Name of the realization. Defaults to ``r{index + 1}``.
        index : int, optional
            Column to write, for outputs with pre-allocated storage. Defaults to
            the next column.
        """
        if index is None:
            index = (
                len(self._value_cols) if self._buffer is None else self._next_index()
            )
        self._index = index

        if name is None:
            name = f"r{index + 1}"

        if self._buffer is None:
            self._names.append(name)
        else:
            self._names[index] = name

    def _next_index(self) -> int:
        """Index of the first unwritten column of a pre-allocated buffer."""
        written = [i for i, n in enumerate(self._names) if n is not None]
        return (max(written) + 1) if written else 0

    @property
    def refs(self) -> np.ndarray:
        """Reference values (time, frequency or depth) of the results."""
        if self._ref_cols:
            if self._refs_cache is None:
                self._refs_cache = (
                    self._ref_cols[0]
                    if len(self._ref_cols) == 1
                    else stack_columns(self._ref_cols)
                )
            return self._refs_cache
        return self._refs

    @property
    def values(self) -> np.ndarray | None:
        """Results, with a column per realization; ``None`` before any are stored."""
        if self._buffer is not None:
            return self._buffer
        if not self._value_cols:
            return None
        if self._values_cache is None:
            self._values_cache = (
                self._value_cols[0]
                if len(self._value_cols) == 1
                else stack_columns(self._value_cols)
            )
        return self._values_cache

    @property
    def names(self) -> list:
        """Names of the realizations."""
        return self._names

    def reset_all(self):
        self._values = None

    def reset(self) -> None:
        """Clear the stored results."""
        self._names = []
        self._value_cols = []
        self._values_cache = None
        self._index = None
        if self._buffer is not None:
            self._buffer[:] = np.nan
            self._names = [None] * self._buffer.shape[1]
        if not self._const_ref:
            self._refs = np.array([])
            self._ref_cols = []
            self._refs_cache = None

    def extend(self, other: Output) -> None:
        """Append the results of *other* to this output.

        Used to combine results computed separately, such as chunks of an
        ensemble evaluated in different processes.

        Parameters
        ----------
        other : Output
            Output of the same type holding additional realizations.
        """
        if type(other) is not type(self):
            raise TypeError(
                f"Cannot extend {type(self).__name__} with {type(other).__name__}."
            )
        if self._buffer is not None or other._buffer is not None:
            raise RuntimeError(
                "extend() is not supported for pre-allocated outputs; write "
                "into the reserved columns by index instead."
            )

        self._value_cols.extend(other._value_cols)
        self._ref_cols.extend(other._ref_cols)
        self._names.extend(other._names)
        self._values_cache = None
        self._refs_cache = None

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
        """Iterate over the realizations.

        Yields
        ------
        name, refs, values
            Name, reference values and values of each realization.
        """
        shared_ref = len(self.refs.shape) == 1
        for i, name in enumerate(self.names):
            refs = self.refs if shared_ref else self.refs[:, i]
            values = self.values if len(self.values.shape) == 1 else self.values[:, i]
            yield name, refs, values

    def _add_refs(self, refs: npt.ArrayLike) -> None:
        self._ref_cols.append(np.asarray(refs))
        self._refs_cache = None

    def _add_values(self, values: npt.ArrayLike) -> None:
        values = np.asarray(values)
        if self._buffer is None:
            self._value_cols.append(values)
            self._values_cache = None
        else:
            self._buffer[:, self._index] = values

    def calc_stats(self, as_dataframe: bool = False):
        """Compute the statistics of the realizations.

        Parameters
        ----------
        as_dataframe : bool, default=False
            If the statistics are returned as a :class:`pandas.DataFrame`.

        Returns
        -------
        dict or pandas.DataFrame
            The reference values (``ref``), the median (``median``) and the natural
            log standard deviation (``ln_std``).
        """
        ln_values = np.log(self.values)
        median = np.exp(np.nanmean(ln_values, axis=1))
        ln_std = np.nanstd(ln_values, axis=1)

        stats = {"ref": self.refs, "median": median, "ln_std": ln_std}
        if as_dataframe and pd:
            stats = pd.DataFrame(stats).set_index("ref")
            stats.index.name = self.ref_name

        return stats

    def to_dataframe(self):
        """Return the results as a table with a column per realization."""
        if not pd:
            raise RuntimeError("Install `pandas` library.")

        columns = _make_columns(self.names)
        
        df = pd.DataFrame(self.values, index=self.refs, columns=columns)
        df.index.name = getattr(self, "ref_name", None)
        return df

    def _to_xarray_flat(self) -> xr.DataArray | xr.Dataset:
        """Results keyed by realization, without a logic tree.

        Constant references become a coordinate. Varying references are stored
        as a 2-D data variable instead: aligning on them would outer-join every
        distinct value, producing an array that is almost entirely empty.
        """
        ref_name = getattr(self, "ref_name", "ref")
        values = self.values
        if values is None:
            raise ValueError("No results have been collected.")
        if values.ndim == 1:
            values = values[:, None]

        realizations = [
            name if isinstance(name, str) else str(name) for name in self.names
        ]

        if self.refs.ndim == 1:
            return xr.DataArray(
                values,
                dims=(ref_name, "realization"),
                coords={ref_name: self.refs, "realization": realizations},
                name=getattr(self, "ylabel", None),
            )

        # A positional dimension, so that the varying references stay a data
        # variable. Naming the dimension after them would make xarray promote
        # them to a coordinate and align on their values.
        return xr.Dataset(
            {
                "value": (("index", "realization"), values),
                ref_name: (("index", "realization"), self.refs),
            },
            coords={"realization": realizations},
        )

    def to_xarray(self, tree=None) -> xr.DataArray | xr.Dataset:
        """Convert output results into a labeled array.

        With no *tree*, results are keyed by realization. Given a logic tree,
        results are reshaped into one dimension per node; the stored ``names``
        must then be :class:`~pystrata.logic_tree.Branch` objects (i.e. the
        output was called with ``output(calc, name=branch)``).

        Parameters
        ----------
        tree : LogicTree, optional
            A rectangular logic tree (no ``requires``/``excludes`` conditions).

        Returns
        -------
        xr.DataArray or xr.Dataset
            With *tree*, a DataArray with dimensions
            ``(ref_name, node1, node2, ...)``. Without one, a DataArray with
            dimensions ``(ref_name, realization)``, or a Dataset when the
            references vary between realizations.

        Raises
        ------
        ValueError
            If the tree is not rectangular or names are not Branch objects.
        """
        from .logic_tree import Branch

        if tree is None:
            return self._to_xarray_flat()

        if not tree.is_rectangular:
            raise ValueError(
                "to_xarray only supports fully-crossed (rectangular) logic trees. "
                "The provided tree has conditional requires/excludes."
            )

        if not self.names or not isinstance(self.names[0], Branch):
            raise ValueError(
                "Output.names must contain Branch objects. "
                "Call the output with name=branch."
            )

        ref_name = getattr(self, "ref_name", "ref")
        node_names = [n.name for n in tree.nodes]
        shape = [len(self.refs)] + [len(n) for n in tree.nodes]

        data = np.full(shape, np.nan)

        for i, branch in enumerate(self.names):
            idx = []
            for node in tree.nodes:
                bval = branch.value(node.name)
                for j, opt in enumerate(node.options):
                    if (
                        isinstance(opt, float) and np.isclose(opt, bval)
                    ) or opt == bval:
                        idx.append(j)
                        break
            col = self.values[:, i] if self.values.ndim > 1 else self.values
            data[(slice(None), *idx)] = col

        coords = {ref_name: self.refs}
        for node in tree.nodes:
            coords[node.name] = list(node.options)

        dims = [ref_name] + node_names

        return xr.DataArray(data, dims=dims, coords=coords)

    @staticmethod
    def _get_xy(refs, values):
        return refs, values

    def plot(self, ax=None, style: str = "indiv"):
        """Plot the results.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to plot on. A new figure is created if not provided.
        style : {"indiv", "stats"}, default="indiv"
            Plot the individual realizations or their statistics.

        Returns
        -------
        matplotlib.axes.Axes
            Axes with the plot.
        """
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
    """Location in the profile at which an output is computed.

    The location is a wave field at a depth or at the top of a layer index.
    """

    @convert_units(depth="meter")
    def __init__(
        self,
        wave_field: str | WaveField,
        depth: float | None = None,
        index: int | None = None,
    ) -> None:
        self._depth = depth
        self._index = index
        self._wave_field = WaveField(wave_field)

    @property
    def depth(self) -> float | None:
        """Depth of the location [m]; ``None`` if it is given by an index."""
        return self._depth

    @property
    def index(self) -> int | None:
        """Index of the layer; ``None`` if the location is given by a depth."""
        return self._index

    @property
    def wave_field(self) -> WaveField:
        """Wave field of the location."""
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
    """Base class for outputs computed at a single location."""

    def __init__(self, ref: npt.ArrayLike | None, location: OutputLocation) -> None:
        super().__init__(ref)
        self._location = location

    @property
    def location(self) -> OutputLocation:
        """Location at which the output is computed."""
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
    """Base class for outputs that are time series."""

    xlabel = "Time (sec)"
    xscale = "linear"
    ylabel = NotImplemented
    yscale = "linear"

    ref_name = "time"
    abbrev = "TS"

    def __init__(self, location: OutputLocation) -> None:
        super().__init__(None, location)

    @property
    def times(self) -> np.ndarray:
        """Times [s] of the time series."""
        return self.refs

    def __call__(self, calc, name=None, index: int | None = None) -> None:
        """Compute the time series; requires a time series motion."""
        if not isinstance(calc.motion, TimeSeriesMotion):
            raise NotImplementedError
        Output.__call__(self, calc, name, index)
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

    def _modify_values(self, calc, location, values: np.ndarray) -> np.ndarray:
        return values

    def to_dataframe(self):
        """Not implemented for time series."""
        raise NotImplementedError


class AccelerationTSOutput(TimeSeriesOutput):
    abbrev = "Acc TS"
    """Acceleration time series [g] at a location."""

    ylabel = "Acceleration (g)"

    def _get_trans_func(self, calc, location) -> np.ndarray:
        return calc.calc_accel_tf(calc.loc_input, location)


class AriasIntensityTSOutput(AccelerationTSOutput):
    abbrev = 'IA'
    """Arias intensity time series [m/s] at a location."""

    ylabel = "Arias Intensity (m/s)"

    def _modify_values(self, calc, location, values: np.ndarray) -> np.ndarray:
        time_step = calc.motion.time_step
        values = scipy.integrate.cumulative_trapezoid(values**2, dx=time_step)
        values *= GRAVITY * np.pi / 2
        return values


class StrainTSOutput(TimeSeriesOutput):
    abbrev = 'Strain TS'
    """Shear strain time series at a location within the profile."""
    def __init__(self, location, in_percent: bool = False) -> None:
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
        """Label of the strain axis."""
        suffix = "(%)" if self._in_percent else "(dec)"
        return "Shear Strain " + suffix


class StressTSOutput(TimeSeriesOutput):
    abbrev = 'Stress TS'
    """Shear stress time series at a location within the profile."""

    def __init__(
        self,
        location: OutputLocation,
        damped: bool = False,
        normalized: bool = False,
    ) -> None:
        super().__init__(location)
        self._damped = damped
        self._normalized = normalized
        assert self.location.wave_field == WaveField.within

    @property
    def damped(self) -> bool:
        """If the stress is scaled by the complex shear modulus (includes damping)."""
        return self._damped

    @property
    def ylabel(self) -> str:
        """Label of the stress axis."""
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
    """Fourier amplitude spectrum [cm/s] of the acceleration at a location."""

    _const_ref = True
    xlabel = "Frequency (Hz)"
    ylabel = "Fourier Ampl. (cm/s)"

    ref_name = "freq"

    @convert_units(freqs="hertz")
    def __init__(
        self,
        freqs: npt.ArrayLike,
        location: OutputLocation,
        ko_bandwidth: float | None = None,
    ) -> None:
        super().__init__(freqs, location)
        self._ko_bandwidth = ko_bandwidth

    @property
    def freqs(self) -> np.ndarray:
        """Frequencies [Hz] of the spectrum."""
        return self._refs

    @property
    def ko_bandwidth(self) -> float:
        """Konno-Ohmachi bandwidth; ``None`` if the spectrum is not smoothed."""
        return self._ko_bandwidth

    def __call__(self, calc, name=None, index: int | None = None) -> None:
        """Compute the Fourier amplitude spectrum at the location."""
        Output.__call__(self, calc, name, index)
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

class ResponseSpectrumOutput(LocationBasedOutput):
    abbrev = 'RS'
    """Pseudo-spectral acceleration response spectrum at a location."""

    _const_ref = True
    xlabel = "Frequency (Hz)"

    ref_name = "freq"

    @convert_units(freqs="hertz")
    def __init__(
        self,
        freqs: npt.ArrayLike,
        location: OutputLocation,
        osc_damping: float,
    ) -> None:
        super().__init__(freqs, location)
        self._osc_damping = osc_damping

    @property
    def freqs(self) -> np.ndarray:
        """Oscillator frequencies [Hz] of the spectrum."""
        return self._refs

    @property
    def periods(self) -> np.ndarray:
        """Oscillator periods [s] of the spectrum."""
        return 1.0 / np.asarray(self._refs)

    @property
    def osc_damping(self) -> float:
        """Damping of the oscillators [decimal]."""
        return self._osc_damping

    @property
    def ylabel(self) -> str:
        """Label of the spectral acceleration axis."""
        return f"{100 * self.osc_damping:g}%-Damped, Spec. Accel. (g)"

    def __call__(self, calc, name=None, index: int | None = None) -> None:
        """Compute the response spectrum at the location."""
        Output.__call__(self, calc, name, index)
        loc = self._get_location(calc)
        tf = calc.calc_accel_tf(calc.loc_input, loc)
        if hasattr(calc,"kappa_correction"):
            tf = calc.kappa_correction(calc.motion.freqs)*tf
        tf = self._modify_tf(calc,tf)
        ars = calc.motion.calc_osc_accels(self.freqs, self.osc_damping, tf)
        self._add_values(ars)

    def _modify_tf(self,calc,values):
        return values

class RatioBasedOutput(Output):
    """Base class for outputs that are a ratio between two locations."""

    _const_ref = True

    def __init__(
        self,
        refs: npt.ArrayLike,
        location_in: OutputLocation,
        location_out: OutputLocation,
    ) -> None:
        super().__init__(refs)
        self._location_in = location_in
        self._location_out = location_out

    @property
    def location_in(self) -> OutputLocation:
        """Location of the denominator of the ratio."""
        return self._location_in

    @property
    def location_out(self) -> OutputLocation:
        """Location of the numerator of the ratio."""
        return self._location_out

    @property
    def sheet_name(self):
        # "/" is not allowed in Excel sheet names
        return f"{self.abbrev} {self.location_in.label}-{self.location_out.label}"[:31]

    def __call__(self, calc, name=None, index: int | None = None):
        """Compute the ratio; implemented by the subclasses."""
        raise NotImplementedError

    def _get_locations(self, calc):
        """Locate locations within the profile."""
        return (self._location_in(calc.profile), self._location_out(calc.profile))


class AccelTransferFunctionOutput(RatioBasedOutput):
    abbrev = 'Acc TF'
    """Acceleration transfer function between two locations."""

    xlabel = "Frequency (Hz)"
    ylabel = "Accel. Transfer Func."

    ref_name = "freq"

    @convert_units(refs="hertz")
    def __init__(
        self,
        refs: npt.ArrayLike,
        location_in: OutputLocation,
        location_out: OutputLocation,
        ko_bandwidth: float | None = None,
        absolute: bool = True,
    ) -> None:
        
        super().__init__(refs, location_in, location_out)
        self._ko_bandwidth = ko_bandwidth
        self._absolute = absolute
        # The unmodified transfer function is complex. Assigning it into a
        # real-valued buffer would silently discard the imaginary part.
        self._dtype = float if absolute else complex

    def __call__(self, calc, name=None, index: int | None = None) -> None:
        """Compute the acceleration transfer function between the locations."""
        Output.__call__(self, calc, name, index)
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
    def freqs(self) -> np.ndarray:
        """Frequencies [Hz] of the transfer function."""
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
    """Ratio of the response spectra at two locations."""

    xlabel = "Frequency (Hz)"

    ref_name = "freq"

    @convert_units(freqs="hertz")
    def __init__(
        self,
        freqs: npt.ArrayLike,
        location_in: OutputLocation,
        location_out: OutputLocation,
        osc_damping: float,
    ) -> None:
        super().__init__(freqs, location_in, location_out)
        self._osc_damping = osc_damping

    def freqs(self) -> np.ndarray:
        """Oscillator frequencies [Hz] of the ratio."""
        return self._refs

    @property
    def periods(self) -> np.ndarray:
        """Oscillator periods [s] of the ratio."""
        return 1.0 / np.asarray(self._refs)

    @property
    def osc_damping(self) -> float:
        """Damping of the oscillators [decimal]."""
        return self._osc_damping

    @property
    def ylabel(self) -> str:
        """Label of the ratio axis."""
        return f"{100 * self.osc_damping:g}%-Damped, Resp. Spectral Ratio"

    def __call__(self, calc, name=None, index: int | None = None) -> None:
        """Compute the ratio of the response spectra at the locations."""
        Output.__call__(self, calc, name, index)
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

class ProfileBasedOutput(Output):
    """Base class for outputs reported as a function of depth.

    By default each realization stores its own layer depths, which differ
    whenever the layering varies. Passing *depths* instead resamples every
    realization onto a fixed grid, so results are directly comparable and the
    stored array has a constant shape. Use
    :meth:`~pystrata.site.Profile.depth_grid` to build a suitable grid.

    Resampling is lossy: layer interfaces are snapped to the next grid node and
    the original depths are not recoverable.

    Parameters
    ----------
    depths : array_like, optional
        Fixed, monotonically increasing depths [m] onto which each realization
        is resampled. When ``None`` (default) the layer depths of each
        realization are stored as-is.
    fill_below : {'nan', 'hold'}, optional
        Value reported below the base of a realization's soil column.
        ``'nan'`` excludes those depths from statistics, and is the default
        when *depths* is given. ``'hold'`` repeats the deepest value, and is
        the default otherwise.
    """

    ylabel = "Depth (m)"
    yscale = "linear"
    # Steps are built explicitly in _get_xy
    drawstyle = "default"

    ref_name = "depth"
    ref_decimals = 6

    #: Interpolation used when resampling. Layer properties are piecewise
    #: constant, so they use the value of the layer the depth falls within.
    _interp_kind = "next"

    #: Number of points in the default reporting grid.
    _stats_count = 512

    def __init__(
        self,
        depths: npt.ArrayLike | None = None,
        fill_below: str | None = None,
    ) -> None:
        super().__init__(depths)
        self._const_ref = depths is not None

        if self._const_ref:
            _depths = self._refs
            if _depths.ndim != 1 or _depths.size < 2:
                raise ValueError(
                    "depths must be a 1-D array of at least two values; got shape "
                    f"{_depths.shape}."
                )
            if not np.all(np.diff(_depths) > 0):
                raise ValueError("depths must be strictly increasing.")

        if fill_below is None:
            fill_below = "nan" if self._const_ref else "hold"
        if fill_below not in ("nan", "hold"):
            raise ValueError(f"fill_below must be 'nan' or 'hold', not {fill_below!r}.")
        self._fill_below = fill_below
        self._warned_extent = False

    @property
    def depths(self) -> np.ndarray:
        """Depths at which the values are reported."""
        return self._refs

    @property
    def fill_below(self) -> str:
        """Value reported below the base of a realization's soil column.

        ``'nan'`` excludes those depths from the statistics and ``'hold'``
        repeats the deepest value.
        """
        return self._fill_below

    def __call__(self, calc, name=None, index: int | None = None) -> None:
        """Compute the profile, resampled to the reference depths if they are fixed."""
        Output.__call__(self, calc, name, index)
        depths, values = self._calc_profile(calc)

        if self._const_ref:
            self._check_extent(calc)
            self._add_values(self._resample(depths, values))
        else:
            self._add_refs(depths)
            self._add_values(values)

    def reset(self) -> None:
        """Clear the stored results."""
        super().reset()
        self._warned_extent = False

    def _calc_profile(self, calc) -> tuple[np.ndarray, np.ndarray]:
        """Return the depths and values of a single realization."""
        raise NotImplementedError

    def _check_extent(self, calc) -> None:
        """Warn once if a realization extends below the fixed grid."""
        base = calc.profile[-2].depth_base
        if base > self._refs[-1] and not self._warned_extent:
            self._warned_extent = True
            warnings.warn(
                "A realization extends below the fixed depth grid; results "
                f"below {self._refs[-1]:.1f} m are discarded. Rebuild the grid "
                "with a larger max_depth.",
                stacklevel=3,
            )

    def _resample(
        self,
        depths: npt.ArrayLike,
        values: npt.ArrayLike,
        grid: npt.ArrayLike | None = None,
    ) -> np.ndarray:
        """Resample one realization onto *grid*.

        Interpolation is performed in linear space. For ``kind='next'`` no
        arithmetic is done between nodes, so this is identical to interpolating
        the logarithm, while avoiding the round trip through ``log(0)`` for
        outputs that report zero at the surface.
        """
        grid = self._refs if grid is None else np.asarray(grid, dtype=float)
        depths = np.asarray(depths, dtype=float)
        values = np.asarray(values, dtype=float)

        below = values[-1] if self._fill_below == "hold" else np.nan
        f = interp1d(
            depths,
            values,
            kind=self._interp_kind,
            fill_value=(values[0], below),
            bounds_error=False,
        )
        return f(grid)

    def _resample_stored(self, i: int, grid: npt.ArrayLike) -> np.ndarray:
        """Resample stored realization *i*, dropping any NaN padding."""
        refs = self.refs[:, i] if self.refs.ndim > 1 else self.refs
        values = self.values[:, i] if self.values.ndim > 1 else self.values

        mask = np.isfinite(refs)
        if not np.any(mask):
            return np.full(np.shape(grid), np.nan)

        return self._resample(refs[mask], values[mask], grid)

    def _default_ref(self) -> np.ndarray:
        """The grid used by :meth:`calc_stats` and :meth:`to_dataframe`."""
        if self._const_ref:
            return self._refs

        # With NaN fill the padded tail would be empty by construction, so the
        # margin only manufactures rows with no data behind them.
        margin = 1.0 if self._fill_below == "nan" else 1.05
        return np.linspace(0, np.nanmax(self.refs) * margin, num=self._stats_count)

    def calc_stats(self, as_dataframe: bool = False, ref: npt.ArrayLike | None = None):
        """Compute the statistics of the realizations with depth.

        Parameters
        ----------
        as_dataframe : bool, default=False
            If the statistics are returned as a :class:`pandas.DataFrame`.
        ref : array_like, optional
            Depths [m] at which to evaluate the statistics. Defaults to the
            reference depths of the output.

        Returns
        -------
        dict or pandas.DataFrame
            The depths (``ref``), the median (``median``) and the natural log
            standard deviation (``ln_std``).
        """
        if ref is None:
            ref = self._default_ref()
            resampled = self._const_ref
        else:
            ref = np.asarray(ref, dtype=float)
            resampled = False

        with (
            np.errstate(divide="ignore", invalid="ignore"),
            warnings.catch_warnings(),
        ):
            # Depths below every realization have no data, which numpy reports
            # as an empty slice. A count of zero already conveys this.
            warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
            warnings.filterwarnings("ignore", "Degrees of freedom", RuntimeWarning)

            # Outputs that report zero at the surface give -inf here, which
            # carries through to a median of zero.
            if resampled:
                values = self.values
                ln_values = np.log(values if values.ndim > 1 else values[:, None])
            else:
                n = self.values.shape[1] if self.values.ndim > 1 else 1
                ln_values = np.array(
                    [self._resample_stored(i, ref) for i in range(n)]
                ).T
                ln_values = np.log(ln_values)

            median = np.exp(np.nanmean(ln_values, axis=1))
            ln_std = np.nanstd(ln_values, axis=1)

        stats = {
            "ref": ref,
            "median": median,
            "ln_std": ln_std,
            # Realizations contributing at each depth. Varies with depth when
            # fill_below='nan' and the profile depth is randomized.
            "count": np.sum(np.isfinite(ln_values), axis=1),
        }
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

    def plot(self, ax=None, style: str = "stats"):
        """Plot the profile with depth increasing downward.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to plot on. A new figure is created if not provided.
        style : {"stats", "indiv"}, default="stats"
            Plot the statistics or the individual realizations.

        Returns
        -------
        matplotlib.axes.Axes
            Axes with the plot.
        """
        ax = Output.plot(self, ax, style)
        ax.invert_yaxis()
        return ax

    def to_dataframe(self, ref: npt.ArrayLike | None = None):
        """Return the results as a table.

        Parameters
        ----------
        ref : array_like, optional
            Depths [m] at which to evaluate the results. Defaults to the reference
            depths of the output.
        """
        if not pd:
            raise RuntimeError("Install `pandas` library.")

        if ref is None:
            ref = self._default_ref()
            resampled = self._const_ref
        else:
            ref = np.asarray(ref, dtype=float)
            resampled = False

        columns = _make_columns(self.names)

        if resampled:
            values = self.values
            values = values if values.ndim > 1 else values[:, None]
        else:
            n = self.values.shape[1] if self.values.ndim > 1 else 1
            values = np.array([self._resample_stored(i, ref) for i in range(n)]).T

        return pd.DataFrame(values, index=ref, columns=columns)


class _LayerTopProfile(ProfileBasedOutput):
    """Profile output reported at the top of each layer.

    The surface takes the value of the first layer, so the reported depths are the layer
    tops and the deepest is the base of the soil column.
    """

    def _layer_values(self, calc) -> list:
        raise NotImplementedError

    def _calc_profile(self, calc):
        depths = np.asarray(calc.profile.depth, dtype=float)
        values = self._layer_values(calc)
        # Bring the first mid-layer value to the surface
        return depths, np.r_[values[0], values]


class _LayerMidProfile(ProfileBasedOutput):
    """Profile output reported at the mid-depth of each layer.

    The surface takes the value of the first layer. A final point is reported at the
    base of the soil column so that the deepest layer is represented over its full
    thickness rather than only to its mid-depth.
    """

    def _layer_values(self, calc) -> list:
        raise NotImplementedError

    def _surface_value(self, values):
        return values[0]

    def _calc_profile(self, calc):
        depths = np.r_[
            0, calc.profile.depth_mid[:-1], calc.profile[-2].depth_base
        ].astype(float)
        values = self._layer_values(calc)
        return depths, np.r_[self._surface_value(values), values, values[-1]]


class MaxStrainProfile(_LayerMidProfile):
    """Maximum shear strain [decimal] at the middle of each layer."""

    xlabel = "Max. Strain (dec)"

    def _surface_value(self, values):
        # No strain at the free surface
        return 0.0

    def _layer_values(self, calc):
        return [layer.strain_max for layer in calc.profile[:-1]]


class DampingProfile(_LayerTopProfile):
    """Damping [decimal] of each layer."""
    abbrev = 'Damping Profile'
    xlabel = "Damping (dec)"

    def _layer_values(self, calc):
        return [layer.damping for layer in calc.profile[:-1]]


class ShearModReducProfile(_LayerTopProfile):
    """Shear modulus reduction, :math:`G / G_{max}`, of each layer."""
    abbrev = 'Shear Mod Reduc Profile'
    xlabel = "G/Gmax"

    def _layer_values(self, calc):
        return [layer.shear_mod_reduc for layer in calc.profile[:-1]]


class InitialVelProfile(_LayerTopProfile):
    """Initial shear-wave velocity [m/s] of each layer."""
    abbrev = 'Initial Vel Profile'
    xlabel = "Initial Velocity (m/s)"

    def _layer_values(self, calc):
        return [layer.initial_shear_vel for layer in calc.profile[:-1]]


class CompatVelProfile(_LayerTopProfile):
    """Strain-compatible shear-wave velocity [m/s] of each layer."""
    abbrev = 'compatible Strain Profile'
    xlabel = "Strain-Compatible Velocity (m/s)"

    def _layer_values(self, calc):
        return [np.min(layer.shear_vel) for layer in calc.profile[:-1]]


class CyclicStressRatioProfile(_LayerMidProfile):
    """Cyclic stress ratio at the middle of each layer."""

    xlabel = "Cyclic Stress Ratio"

    # From Idriss and Boulanger (2008, pg. 70):
    # The 0.65 is a constant used to represent the reference stress
    # level. While being somewhat arbitrary it was selected in the
    # beginning of the development of liquefaction procedures in 1966
    # and has been in use ever since.
    _stress_level = 0.65
    abbrev = 'CSR Profile'

    def _layer_values(self, calc):
        return [
            self._stress_level
            * layer.stress_shear_max
            / layer.stress_vert(layer.thickness / 2, True)
            for layer in calc.profile[:-1]
        ]


class MaxAccelProfile(_LayerTopProfile):
    """Maximum acceleration [g] with depth."""
    abbrev = 'Max Acc Profile'
    xlabel = "Max. Accel. (g)"

    # Acceleration is a continuous field rather than a layer property, so it is
    # interpolated between the depths at which it was computed.
    _interp_kind = "linear"

    def _calc_profile(self, calc):
        depths = np.asarray(calc.profile.depth, dtype=float)
        values = np.array([self._calc_accel(calc, depth) for depth in depths])
        return depths, values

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
