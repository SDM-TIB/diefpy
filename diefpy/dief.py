"""
Python library for computing diefficiency metrics **dief@t** and **dief@k**.

The metrics **dief@t** and **dief@k** allow for measuring the diefficiency during
an elapsed time period *t* or while *k* answers are produced, respectively.
**dief@t** and **dief@k** rely on the computation of the area under the curve (AUC) of
answer traces, and thus capturing the answer rate concentration over a time interval.

The answer traces and the other metrics are represented as structured NumPy arrays.
They are created from CSV files by :func:`load_trace` and :func:`load_metrics`, where each column of the file
is a field of the array. To inspect an array as a table, convert it with ``pandas.DataFrame(array)``.

The plot functions return :class:`matplotlib.figure.Figure` objects that are not managed by pyplot.
Hence, they neither use nor change the global state of pyplot, they do not have to be closed, and they are released
as soon as they are no longer referenced. Save a figure with ``fig.savefig("plot.png")``; the file format is derived
from the extension, e.g., ``.png``, ``.pdf``, or ``.svg``. In a Jupyter notebook, a figure is displayed if it is the
last expression of a cell or if it is passed to ``display``. ``Figure.show()`` is not available for figures that are
not managed by pyplot.

To combine several plots in one figure, pass an axes to the plot functions with the parameter ``ax``. The radar plots need
an axes that is created by :func:`add_radar_subplot`.
"""
import functools
import inspect
import logging
import io
import re
import warnings
from collections.abc import Mapping, Sequence
from itertools import cycle
from types import MappingProxyType
from typing import Any, Callable, ParamSpec, TypeVar, cast

import matplotlib.lines as mlines
import matplotlib.ticker as mticker
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure

from diefpy.radaraxes import radar_factory


TOL_HIGH_CONTRAST: tuple[str, ...] = ("#DDAA33", "#BB5566", "#004488")
"""
High-contrast palette of Paul Tol with three colors: yellow, red, blue.

The palette is safe for people with color vision deficiency and stays distinguishable in grayscale.
It is the default of the plot functions.

Reference: P. Tol, `Colour Schemes <https://sronpersonalpages.nl/~pault/data/colourschemes.pdf>`__, SRON Technical Note
SRON/EPS/TN/09-002, issue 3.2, 2021.
"""

TOL_BRIGHT: tuple[str, ...] = ("#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB")
"""
Bright palette of Paul Tol with seven colors: blue, red, green, yellow, cyan, purple, grey.

The palette is safe for people with color vision deficiency. Use it to compare more than three approaches.

Reference: P. Tol, `Colour Schemes <https://sronpersonalpages.nl/~pault/data/colourschemes.pdf>`__, SRON Technical Note
SRON/EPS/TN/09-002, issue 3.2, 2021.
"""

OKABE_ITO: tuple[str, ...] = ("#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000")
"""
Palette of Okabe and Ito with eight colors: orange, sky blue, bluish green, yellow, blue, vermillion, reddish purple,
black.

The palette is safe for people with color vision deficiency. Use it to compare up to eight approaches.
Black is the last color, whereas some tools use it as the first one.

Reference: M. Okabe and K. Ito, `Color Universal Design (CUD) <https://jfly.uni-koeln.de/color/>`__, 2008.
See also B. Wong, `Points of view: Color blindness <https://doi.org/10.1038/nmeth.1618>`__, Nature Methods 8, 441 (2011).
"""

PALETTES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    'tol_high_contrast': TOL_HIGH_CONTRAST,
    'tol_bright': TOL_BRIGHT,
    'okabe_ito': OKABE_ITO,
})
"""
The color-blind safe palettes by name: ``tol_high_contrast``, ``tol_bright``, and ``okabe_ito``.

The mapping is read-only. Pass a palette or its name to the parameter ``colors`` of the plot functions, e.g.,
``diefpy.plot_answer_trace(traces, "Q9.sparql", "okabe_ito")``.
"""

DEFAULT_COLORS = TOL_HIGH_CONTRAST
"""
Default colors for printing plots: yellow, red, blue.

The colors are the high-contrast palette of Paul Tol (:data:`TOL_HIGH_CONTRAST`). See :data:`PALETTES` for
more color-blind safe palettes.
"""

logger = logging.getLogger(__name__)


ColorSpec = str | Sequence[str]
"""Colors of the approaches: a list of colors or the name of a palette of :data:`PALETTES`."""


def _resolve_colors(colors: ColorSpec) -> Sequence[str]:
    """
    Turns the colors of a plot function into a sequence of colors.

    :param colors: A sequence of colors or the name of a palette of :data:`PALETTES`. The name is not case-sensitive,
                   and hyphens and spaces are treated like underscores, e.g., ``"Okabe-Ito"``.
    :return: The sequence of colors.
    :raises ValueError: If *colors* is a string that is not the name of a palette. The message lists the palettes.
    """
    if not isinstance(colors, str):
        return colors
    name = colors.strip().lower().replace('-', '_').replace(' ', '_')
    if name not in PALETTES:
        raise ValueError(f"Unknown palette '{colors}'. Available palettes: {', '.join(PALETTES)}. "
                         f"To use a single color, pass it in a list, e.g., ['{colors}'].")
    return PALETTES[name]


def _get_color_map(approaches: np.ndarray, colors: ColorSpec = DEFAULT_COLORS):
    colors = _resolve_colors(colors)
    if len(approaches) > len(colors):
        logger.warning(f"More approaches ({len(approaches)}) than colors ({len(colors)}). Colors will be reused.")
        return dict(zip(approaches, cycle(colors)))
    else:
        return dict(zip(approaches, colors))


def _require_test(data: np.ndarray, test: str) -> np.ndarray:
    """
    Selects the entries of a given test and makes sure that the test exists.

    :param data: Structured array with an attribute *test*, e.g., the answer trace or the metrics.
    :param test: The name of the test to select.
    :return: The entries of *data* that belong to *test*.
    :raises ValueError: If *data* contains no entries for *test*. The message lists the available tests.
    """
    selection = data[data['test'] == test]
    if selection.size == 0:
        available = _sorted_alphanumeric([str(t) for t in np.unique(data['test'])])
        if len(available) > 10:
            shown = ', '.join(available[:10]) + f', ... ({len(available)} tests in total)'
        else:
            shown = ', '.join(available) if available else '(none)'
        raise ValueError(f"Test '{test}' not found. Available tests: {shown}")
    return selection


def _caller_stacklevel() -> int:
    """
    Computes the stacklevel for ``warnings.warn()`` such that the warning points to the first line outside of this
    module, i.e., to the code of the user, independent of how many functions of this module are involved.

    :return: The stacklevel, to be used in the function that calls ``warnings.warn()``, which is the caller of this one.
    """
    frame = inspect.currentframe()
    frame = frame.f_back if frame is not None else None  # the function that calls warnings.warn()
    level = 1
    while frame is not None and frame.f_code.co_filename == __file__:
        frame = frame.f_back
        level += 1
    return level


def _deprecated_default(value, name: str):
    """
    Maps the deprecated value -1, which used to select the default of a parameter, to None.

    :param value: The value passed by the caller.
    :param name: The name of the parameter, used in the warning.
    :return: None if value is the deprecated -1, otherwise value itself.
    """
    if value is not None and value == -1:
        warnings.warn(f"Passing {name}=-1 to select the default is deprecated and will be removed in a future "
                      f"version. Omit the argument or pass {name}=None instead.",
                      DeprecationWarning, stacklevel=_caller_stacklevel())
        return None
    return value


P = ParamSpec('P')
R = TypeVar('R')


def _renamed_parameters(**renamed: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """
    Keeps the old names of renamed parameters working as keyword arguments for the time being.

    Calling the decorated function with an old name emits a DeprecationWarning that points to the calling line and
    passes the value on under the new name. The renaming is added to the documentation of the function.

    :param renamed: The old names of the parameters mapped to their new names, e.g., ``inputtrace='traces'``.
    :return: The decorator.
    """
    def enumerate_names(names: list[str]) -> str:
        return ' and '.join(f'``{name}``' for name in names) if len(names) < 3 else \
            ', '.join(f'``{name}``' for name in names[:-1]) + f', and ``{names[-1]}``'

    def decorator(function: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            used = {old: new for old, new in renamed.items() if old in kwargs}
            if used:
                for old, new in used.items():
                    if new in kwargs:
                        raise TypeError(f"{function.__name__}() got the parameter '{new}' and its deprecated old name "
                                        f"'{old}'. Use only '{new}'.")
                warnings.warn(f"Renamed parameters of {function.__name__}(): "
                              f"{', '.join(f'{old!r} to {new!r}' for old, new in used.items())}. "
                              f"The old names are deprecated and will be removed in a future version.",
                              DeprecationWarning, stacklevel=_caller_stacklevel())
                for old, new in used.items():
                    kwargs[new] = kwargs.pop(old)
            return function(*args, **kwargs)

        # Document the renaming before the examples. The indentation of docstrings depends on the Python version
        # (it is removed by the compiler since Python 3.13), which is why the documentation is normalized first.
        single = len(renamed) == 1
        note = ('.. note::\n'
                f"   The {'parameter' if single else 'parameters'} {enumerate_names(list(renamed))} "
                f"{'was' if single else 'were'} renamed to {enumerate_names(list(renamed.values()))}. "
                f"The old {'name is' if single else 'names are'} deprecated and can still be used as keyword "
                f"{'argument' if single else 'arguments'}.\n")
        documentation = inspect.cleandoc(function.__doc__ or '')
        marker = '**Examples**'
        wrapper.__doc__ = documentation.replace(marker, note + '\n' + marker, 1) if marker in documentation \
            else documentation + '\n\n' + note
        return cast(Callable[P, R], wrapper)

    return decorator


def _factorize(column: np.ndarray) -> tuple[np.ndarray, npt.NDArray[np.int32]]:
    """
    Replaces the values of a column by their position in the sorted unique values.

    Sorting the strings is the most expensive part of finding the unique values. It is skipped for a column that
    consists of a single value, which is the case for the test of a single test.

    :param column: The column, e.g., the tests of an answer trace.
    :return: The sorted unique values and, for each entry of the column, the position of its value in them.
    """
    if column.size and (column == column[0]).all():
        return column[:1].copy(), np.zeros(column.size, dtype=np.int32)
    values, index = np.unique(column, return_inverse=True)
    return values, index.astype(np.int32)


class _Groups:
    """
    The rows of an answer trace sorted by their pair of test and approach.

    Computing a metric for one pair at a time needs a boolean mask over the whole trace for each pair, which takes
    O(rows x pairs). Here, the pairs are determined once and the rows are sorted by them. Afterwards, the areas under
    the curve of all pairs are computed at once with a few vectorized operations over the rows, i.e., in
    O(rows log rows). The order of the rows of each pair is kept, as is the order of the unsorted trace.
    Rows that already are sorted by their pair, which is usual for answer traces from files, are not copied.

    The pairs are numbered ``test_index * number_of_approaches + approach_index``, where the index is the position in
    the sorted unique values. Pairs that do not occur in the trace have no rows.
    """

    CHUNK = 1 << 20
    """Number of rows that are processed at once when computing areas; this limits the size of temporary arrays."""

    def __init__(self, traces: np.ndarray) -> None:
        """
        :param traces: Structured array with the answer trace. Fields of the array: test, approach, answer, time.
        """
        self._dtype = [('test', traces['test'].dtype), ('approach', traces['approach'].dtype)]
        self.tests, test_index = _factorize(traces['test'])
        self.approaches, approach_index = _factorize(traces['approach'])
        self.stride = max(len(self.approaches), 1)
        self.size = len(self.tests) * self.stride
        # int32 halves the memory of the keys; there are far fewer pairs than 2^31
        wide = test_index.astype(np.int32 if self.size < 2**31 else np.int64)
        key = cast(npt.NDArray[np.integer[Any]], wide) * self.stride + approach_index
        del test_index, approach_index
        if (key[1:] >= key[:-1]).all():
            order = None
        else:
            order = np.argsort(key, kind='stable')  # stable: the rows of a pair keep their order
            key = key[order]
        self.key = cast(npt.NDArray[np.integer[Any]], key)
        answer, time = traces['answer'], traces['time']
        self.answer = (answer if order is None else answer[order]).astype(float)
        self.time = (time if order is None else time[order]).astype(float, copy=False)
        self.count = np.bincount(self.key, minlength=self.size)  # rows per pair

    def min_answers(self) -> np.ndarray:
        """
        Computes for each test the minimum over its approaches of the number of answers.

        :return: Array with one entry per test, in the order of :attr:`tests`.
        """
        counts = self.count.reshape(len(self.tests), self.stride)
        return np.where(counts > 0, counts, np.iinfo(counts.dtype).max).min(axis=1)

    def _areas(self, key: np.ndarray, answer: np.ndarray, time: np.ndarray) -> np.ndarray:
        """
        Computes the area under the curve of the given rows with the trapezoidal rule for each pair.

        The rows are processed in chunks so that the temporary arrays stay small for traces with many rows.

        :param key: The pair of each row; non-decreasing, i.e., the rows of a pair are consecutive.
        :param answer: The number of the answer of each row.
        :param time: The time of each row.
        :return: Array with the area of each pair. Pairs with fewer than two rows have the area 0.
        """
        area = np.zeros(self.size)
        for start in range(0, len(key) - 1, self.CHUNK):
            stop = min(start + self.CHUNK, len(key) - 1)  # the segments start..stop use the rows start..stop + 1
            first, second = slice(start, stop), slice(start + 1, stop + 1)
            segments = (time[second] - time[first]) * (answer[second] + answer[first]) / 2
            same_pair = key[first] == key[second]
            if same_pair.all():
                area += np.bincount(key[first], weights=segments, minlength=self.size)
            else:
                area += np.bincount(key[first][same_pair], weights=segments[same_pair], minlength=self.size)
        return area

    def _result(self, values: np.ndarray, field: str) -> np.ndarray:
        """
        Builds the result array with one row for each pair of the trace, sorted by test and approach.

        :param values: Array with a value for each pair.
        :param field: The name of the field of the values in the result.
        :return: Structured array with the fields test, approach, and *field*.
        """
        present = np.flatnonzero(self.count > 0)
        result = np.empty(len(present), dtype=self._dtype + [(field, float)])
        result['test'] = self.tests[present // self.stride]
        result['approach'] = self.approaches[present % self.stride]
        result[field] = values[present]
        return result

    def dieft(self, t: float | None, continue_to_end: bool) -> np.ndarray:
        """
        Computes dief@t for all pairs.

        :param t: Point in time to compute dief@t for. If None, the maximum of the time of each test is used.
        :param continue_to_end: Whether the number of answers is held constant until *t*, see :func:`dieft`.
        :return: Structured array with the fields test, approach, and dieft.
        """
        if self.key.size == 0:
            return self._result(np.zeros(self.size), 'dieft')

        rows_per_test = self.count.reshape(len(self.tests), self.stride).sum(axis=1)
        key, answer, time = self.key, self.answer, self.time
        if t is None:
            # the rows are sorted by pair and thus by test; the maximum of each test is the maximum of its block
            starts = np.cumsum(rows_per_test) - rows_per_test
            end = np.maximum.reduceat(time, starts)  # no row is later than the end of its test, nothing to drop
        else:
            end = np.full(len(self.tests), float(t))
            keep = time <= np.repeat(end, rows_per_test)
            if not keep.all():
                key, answer, time = key[keep], answer[keep], time[keep]
        count = np.bincount(key, minlength=self.size)

        area = self._areas(key, answer, time)
        if continue_to_end:
            # add the point (number of answers until t, t) to each trace
            last = np.cumsum(count) - 1
            pairs = np.flatnonzero(count > 0)
            first = last[pairs] - count[pairs] + 1
            # a trace that only consists of the answer 0 has no area
            pairs = pairs[~((count[pairs] == 1) & (answer[first] == 0))]
            area[pairs] += (end[pairs // self.stride] - time[last[pairs]]) * (answer[last[pairs]] + count[pairs]) / 2
        return self._result(area, 'dieft')

    def diefk(self, k: np.ndarray) -> np.ndarray:
        """
        Computes dief@k for all pairs.

        :param k: Array with the number of answers for each test, in the order of :attr:`tests`.
                  Answers 1 to floor(k) are taken into account.
        :return: Structured array with the fields test, approach, and diefk.
        """
        if self.key.size == 0:
            return self._result(np.zeros(self.size), 'diefk')

        rows_per_test = self.count.reshape(len(self.tests), self.stride).sum(axis=1)
        keep = self.answer <= np.repeat(k, rows_per_test)
        if keep.all():
            area = self._areas(self.key, self.answer, self.time)
        else:
            area = self._areas(self.key[keep], self.answer[keep], self.time[keep])
        return self._result(area, 'diefk')


@_renamed_parameters(inputtrace='traces', inputtest='test')
def dieft(traces: np.ndarray, test: str, t: float | None = None, continue_to_end: bool = True) -> np.ndarray:
    """
    Computes the **dief@t** metric for a specific test at a given time point *t*.

    **dief@t** measures the diefficiency during an elapsed time period *t* by computing
    the area under the curve of the answer traces.
    By default, the function computes the maximum of the execution time among the approaches
    in the answer trace, i.e., until the point in time when the slowest approach finishes.

    The areas of all approaches are computed at once. The run time grows with the number of rows of the test and hardly
    with the number of approaches. The areas are summed up row by row, which can differ from a pairwise summation by
    rounding errors in the order of 1e-12 (relative).

    :param traces: Structured array with the answer trace. Fields of the array: test, approach, answer, time.
    :param test: Specifies the specific test to analyze from the answer trace.
    :param t: Point in time to compute dief@t for (t >= 0). By default (None), the function computes the maximum of
              the execution time among the approaches in the answer trace. Passing -1 is deprecated; use None.
    :param continue_to_end: Indicates whether the answer traces are continued until the end of the time frame.
                            If True, the last number of answers of each approach is held constant until *t*
                            so that the area under the curve covers the whole time frame for all approaches,
                            including the ones that finished earlier. If False, the area ends with the last answer
                            that was produced until *t*.
    :return: Structured array with the dief@t values for each approach. Fields of the array: test, approach, dieft.
    :raises ValueError: If *test* does not exist (the message lists the available tests)
                        or if *t* is negative.

    **Examples**

    .. code-block:: python

        diefpy.dieft(traces, "Q9.sparql")
        diefpy.dieft(traces, "Q9.sparql", 7.5)
    """
    t = _deprecated_default(t, 't')
    if t is not None and not t >= 0:
        raise ValueError(f"t must not be negative, but is {t}.")

    return _Groups(_require_test(traces, test)).dieft(t, continue_to_end)


@_renamed_parameters(inputtrace='traces', inputtest='test')
def diefk(traces: np.ndarray, test: str, k: int | None = None) -> np.ndarray:
    """
    Computes the **dief@k** metric for a specific test at a given number of answers *k*.

    **dief@k** measures the diefficiency while *k* answers are produced by computing
    the area under the curve of the answer traces.
    By default, the function computes the minimum of the total number of answers produced by the approaches.
    Only the answers 1 to *k* are taken into account, i.e., non-integer values of *k* are rounded down.
    As an area requires at least two answers, dief@k is 0 for an approach if *k* is smaller than 2.

    The areas of all approaches are computed at once. The run time grows with the number of rows of the test and hardly
    with the number of approaches.

    :param traces: Structured array with the answer trace. Fields of the array: test, approach, answer, time.
    :param test: Specifies the specific test to analyze from the answer trace.
    :param k: Number of answers to compute dief@k for (k >= 1). By default (None), the function computes the minimum
              of the total number of answers produced by the approaches. Passing -1 is deprecated; use None.
    :return: Structured array with the dief@k values for each approach. Fields of the array: test, approach, diefk.
    :raises ValueError: If *test* does not exist (the message lists the available tests)
                        or if *k* is smaller than 1.

    **Examples**

    .. code-block:: python

        diefpy.diefk(traces, "Q9.sparql")
        diefpy.diefk(traces, "Q9.sparql", 1000)
    """
    k = _deprecated_default(k, 'k')
    if k is not None and not k >= 1:
        raise ValueError(f"k must be at least 1, but is {k}.")

    groups = _Groups(_require_test(traces, test))
    return groups.diefk(groups.min_answers() if k is None else np.full(len(groups.tests), k))


@_renamed_parameters(inputtrace='traces', inputtest='test')
def diefk2(traces: np.ndarray, test: str, kp: float | None = None) -> np.ndarray:
    """
    Computes the **dief@k** metric for a specific test at a given percentage of answers *kp*.

    **dief@k** measures the diefficiency while the first *kp* percent of answers are produced
    by computing the area under the curve of the answer traces.
    By default, this function behaves the same as ``diefk``. This also holds for kp = 1.0.
    The function computes the portion *kp* of the minimum number of answers produced by the approaches.
    The resulting number of answers is rounded down. As an area requires at least two answers,
    dief@k is 0 if the number of answers is smaller than 2, e.g., for few answers and a small *kp*.

    The areas of all approaches are computed at once, as in :func:`diefk`.

    :param traces: Structured array with the answer trace. Fields of the array: test, approach, answer, time.
    :param test: Specifies the specific test to analyze from the answer trace.
    :param kp: Ratio of answers to compute dief@k for (0 < kp <= 1). By default (None) and when kp=1.0, this function
               behaves the same as diefk. It computes the kp portion of the minimum number of answers produced by
               the approaches. Passing -1 is deprecated; use None.
    :return: Structured array with the dief@k values for each approach. Fields of the array: test, approach, diefk.
    :raises ValueError: If *test* does not exist (the message lists the available tests)
                        or if *kp* is not in the interval (0, 1].

    **Examples**

    .. code-block:: python

        diefpy.diefk2(traces, "Q9.sparql")
        diefpy.diefk2(traces, "Q9.sparql", 0.25)
    """
    kp = _deprecated_default(kp, 'kp')
    if kp is not None and not 0 < kp <= 1:
        raise ValueError(f"kp must be greater than 0 and at most 1, but is {kp}.")

    # Obtain k from the minimum number of answers.
    groups = _Groups(_require_test(traces, test))
    k = groups.min_answers()
    if kp is not None:
        k = np.floor(k * kp)

    return groups.diefk(k)


class _Figure(Figure):
    """
    A figure that is displayed as an image in Jupyter notebooks and other frontends of IPython.

    The figures returned by the plot functions are not managed by pyplot. Whether frontends display such figures
    depends on the matplotlib backend that is active in the notebook. IPython falls back to ``_repr_png_`` to
    display an object, which is independent of the backend.
    If the inline backend is active, its own formatter for figures takes precedence.
    """

    def _repr_png_(self) -> bytes:
        buffer = io.BytesIO()
        self.savefig(buffer, format='png', bbox_inches='tight')
        return buffer.getvalue()

    def show(self, warn: bool = True) -> None:
        raise AttributeError('Figure.show() is not available for the figures of diefpy, which are not managed by '
                             'pyplot. Save the figure with fig.savefig("plot.png") or, in a Jupyter notebook, '
                             'display it by passing it to display(fig) or by making it the last expression of a cell.')


RASTERIZE_ABOVE = 10_000
"""
Number of answers of an approach above which :func:`plot_answer_trace` draws its markers as a raster graphic.

Each marker is a vector element in PDF and SVG files, which makes the files huge and slow to display
for traces with many answers. Plots with fewer answers per approach stay vector graphics.
"""


def _downsample(size: int, max_points: int | None) -> slice | np.ndarray:
    """
    Selects at most *max_points* of *size* consecutive entries, evenly spaced, including the first and the last one.

    :param size: Number of entries.
    :param max_points: Maximum number of entries to keep or None to keep all of them.
    :return: Index for selecting the entries; all of them if there are not more than *max_points*.
    """
    if max_points is None or size <= max_points:
        return slice(None)
    return np.unique(np.round(np.linspace(0, size - 1, max_points)).astype(np.intp))


@_renamed_parameters(inputtrace='traces', inputtest='test')
def plot_answer_trace(traces: np.ndarray, test: str, colors: ColorSpec = DEFAULT_COLORS,
                      ax: Axes | None = None, max_points: int | None = None) -> Figure:
    """
    Plots the answer trace of a given test for all approaches.

    Answer traces record the points in time when an approach produces an answer.
    The plot generated by this function shows the answer traces of all approaches
    for the same test, e.g., execution of a specific query.

    :param traces: Structured array with the answer trace. Fields of the array: test, approach, answer, time.
    :param test: Specifies the specific test to analyze from the answer trace.
    :param colors: List of colors to use for the different approaches or the name of a palette of :data:`PALETTES`,
        e.g., ``"okabe_ito"``.
    :param ax: Axes to draw the plot on, e.g., to combine several plots in one figure. By default (None), a new
               figure of the usual size is created. If *ax* is given, only the plot is drawn on it, and the size and
               the layout of its figure are not changed, which is up to the caller.
    :param max_points: Maximum number of answers to draw per approach. By default (None), all answers are drawn. If an
                       approach produced more answers, evenly spaced answers, including the first and the last one,
                       are drawn. This keeps the plot fast and the files small for traces with millions of answers
                       and does not change the shape of the curve. The computed metrics are not affected.
    :return: Figure with the plot of the answer traces of each approach when evaluating the input test.
             If *ax* is given, this is the figure that contains *ax*.
    :raises ValueError: If *test* does not exist (the message lists the available tests)
                        or if *max_points* is smaller than 2.

    **Examples**

    .. code-block:: python

        fig = diefpy.plot_answer_trace(traces, "Q9.sparql")
        fig.savefig("answer_trace_Q9.png")
        diefpy.plot_answer_trace(traces, "Q9.sparql", ["#DDAA33","#BB5566","#004488"])
    """
    if max_points is not None and not max_points >= 2:
        raise ValueError(f"max_points must be at least 2, but is {max_points}.")

    # Obtain test and approaches to compare.
    results = _require_test(traces, test)
    approaches = np.unique(traces['approach'])
    color_map = _get_color_map(approaches, colors)

    # Generate plot.
    new_figure = ax is None
    fig, ax = _figure_and_axes(ax, figsize=(10, 6), dpi=100)
    for a in approaches:
        subtrace = results[results['approach'] == a]
        if subtrace.size == 0:
            continue
        drawn = subtrace[_downsample(subtrace.size, max_points)]
        ax.plot(drawn['time'], drawn['answer'], color=color_map[a], label=a,
                marker='o', markeredgewidth=0.0, linestyle='None', rasterized=drawn.size > RASTERIZE_ABOVE)

    ax.set_xlabel('Time')
    ax.set_ylabel('# Answers Produced')
    ax.legend(loc='upper left')
    ax.set_title(test, fontsize=16, loc="center", pad=20)
    if new_figure:
        fig.tight_layout()

    return fig


@_renamed_parameters(inputtrace='traces')
def plot_all_answer_traces(traces: np.ndarray, colors: ColorSpec = DEFAULT_COLORS,
                           max_points: int | None = None) -> list[Figure]:
    """
    Plots the answer traces of all tests; one plot per test.

    Answer traces record the points in time when an approach produces an answer.
    This function generates one plot per test showing the answer traces of all
    approaches for that specific test.

    :param traces: Structured array with the answer trace. Fields of the array: test, approach, answer, time.
    :param colors: List of colors to use for the different approaches or the name of a palette of :data:`PALETTES`,
        e.g., ``"okabe_ito"``.
    :param max_points: Maximum number of answers to draw per approach and test, see :func:`plot_answer_trace`.
                       By default (None), all answers are drawn.
    :return: List of figures (one per test) with the plots of the answer traces of each approach.
    :raises ValueError: If *max_points* is smaller than 2.

    **Examples**

    .. code-block:: python

        diefpy.plot_all_answer_traces(traces)
        diefpy.plot_all_answer_traces(traces, ["#DDAA33","#BB5566","#004488"])

        # save one image per test
        for i, fig in enumerate(diefpy.plot_all_answer_traces(traces)):
            fig.savefig(f"answer_trace_{i}.png")
    """
    if max_points is not None and not max_points >= 2:
        raise ValueError(f"max_points must be at least 2, but is {max_points}.")

    # Obtain tests.
    tests = np.unique(traces['test'])

    plots = []

    # Plot the answer traces for each test.
    for t in tests:
        plots.append(plot_answer_trace(traces, t, colors, max_points=max_points))

    return plots


def _sorted_alphanumeric(list_):
    """
    Sorts a list alphanumerically.

    The given list is sorted alphanumerically. This is done using two lambda expressions for the sorting key.

    :param list_: The list to be sorted.
    :return: The alphanumerically sorted list.

    **Examples**

    >>> _sorted_alphanumeric(['Q1', 'Q3', 'Q10', 'Q2'])
    ['Q1', 'Q2', 'Q3', 'Q10']
    >>> _sorted_alphanumeric(['A', '1', '10', '2', '100', 'B', 'a', 'Hello', 'Q1', 'Q2'])
    ['1', '2', '10', '100', 'A', 'a', 'B', 'Hello', 'Q1', 'Q2']
    >>> _sorted_alphanumeric(['1.0.0', '0.9.0', '1.2.1', '1.2.0'])
    ['0.9.0', '1.0.0', '1.2.0', '1.2.1']
    """
    digit2int = lambda text: int(text) if text.isdigit() else text
    alphanumeric_key = lambda key: [digit2int(c) for c in re.split('([0-9]+)', key.lower())]
    return sorted(list_, key=alphanumeric_key)


def plot_execution_time(metrics: np.ndarray, colors: ColorSpec = DEFAULT_COLORS, log_scale: bool = False,
                        ax: Axes | None = None) -> Figure:
    """
    Creates a bar chart with the overall *execution time* for all the tests and approaches in the metrics data.

    Bar chart presenting the conventional performance measure *execution time*.
    Each test is represented as a group of bars representing the approaches.

    The figure is 5 inches high and 0.95 inches wide per test, which is chosen such that the plots align nicely in a
    paper. It is at least as wide as for three tests, because the legend is placed to the right of the plot and needs
    this space. Very long names of the approaches, roughly 20 characters or more, need even more space. The legend is
    then cut off and matplotlib warns that the tight layout could not be applied. In this case, create a wider
    figure, pass its axes with the parameter *ax*, and call ``fig.tight_layout()`` (see the examples).

    :param metrics: Structured array with the metrics. Fields of the array: test, approach, tfft, totaltime, comp.
    :param colors: List of colors to use for the different approaches or the name of a palette of :data:`PALETTES`,
        e.g., ``"okabe_ito"``.
    :param log_scale: (optional) If log_scale is set to True, logarithmic scale for the y-axis will be used.
    :param ax: Axes to draw the plot on, e.g., to combine several plots in one figure. By default (None), a new
               figure of the usual size is created. If *ax* is given, only the plot is drawn on it, and the size and
               the layout of its figure are not changed, which is up to the caller.
    :return: Figure with the plot of the execution time for all tests and approaches in the metrics data provided.
             If *ax* is given, this is the figure that contains *ax*.

    **Examples**

    .. code-block:: python

        fig = diefpy.plot_execution_time(metrics)
        fig.savefig("execution_time.png")
        diefpy.plot_execution_time(metrics, ["#DDAA33","#BB5566","#004488"])
        diefpy.plot_execution_time(metrics, log_scale=True)
        diefpy.plot_execution_time(metrics, ["#DDAA33","#BB5566","#004488"], log_scale=True)

        # very long names of the approaches need a wider figure: create it and pass its axes
        from matplotlib.figure import Figure
        fig = Figure(figsize=(8, 5))
        diefpy.plot_execution_time(metrics, ax=fig.add_subplot())
        fig.tight_layout()
        fig.savefig("execution_time_wide.png")
    """
    # Obtain test and approaches to compare.
    approaches = np.unique(metrics['approach'])
    tests = _sorted_alphanumeric(np.unique(metrics['test']))
    color_map = _get_color_map(approaches, colors)

    # The width of the figure is 0.95 inches per test, but not less than for three tests. The legend is placed right
    # of the plot and needs that much space, which is why the figure would be too narrow for one or two tests.
    new_figure = ax is None
    fig, ax = _figure_and_axes(ax, figsize=(0.95 * max(len(tests), 3), 5), dpi=100)
    if new_figure:
        fig.subplots_adjust(top=0.85, bottom=0.25, left=0.08)

    index = np.arange(len(tests))
    bar_width = 0.8 / len(approaches)

    # Compute x position of bar.
    def compute_x_pos(number_approaches: int, approach_pos: int) -> float:
        lower = -0.4 + bar_width / 2
        upper = 0.4 - bar_width / 2
        return lower + approach_pos*(upper - lower)/(number_approaches-1)

    # Generate plot.
    a_num = -1
    for a in approaches:
        a_num += 1
        submetrics = metrics[metrics['approach'] == a]
        tests_in_approach = np.unique(submetrics['test'])

        results = []
        for t in tests:
            if t not in tests_in_approach:
                results.append(0.0)
            else:
                results.append(submetrics[submetrics['test'] == t]['totaltime'][0])

        offset = compute_x_pos(len(approaches), a_num)
        ax.set_xlim(-0.4, len(tests)-0.6)
        ax.bar(index + offset, results, bar_width, color=color_map[a], label=a)

    ax.set_xticks(range(0, len(tests)))
    ax.set_xticklabels(tests, rotation=90)
    ax.set_xlabel("Performed Test", fontsize='large', labelpad=10)
    ax.set_ylabel("Execution Time [s]", fontsize='large')
    ax.legend(approaches, bbox_to_anchor=(1, 1), loc="upper left", labelspacing=0.1, fontsize='medium', frameon=False)
    ax.set_title("Execution Time for Performed Tests", fontsize=16, loc="center", pad=10)
    if log_scale:
        ax.set_yscale('log')
    if new_figure:
        fig.tight_layout()

    return fig


def _read_csv_generic(filename: str) -> np.ndarray:
    """
    Reads a CSV file with a header into a one-dimensional structured array, inferring the type of each column.

    This is the slow, but tolerant reader. It is the fallback for files that :func:`_read_csv` cannot parse with the
    types that it expects, e.g., a column of integers that contains decimal numbers.

    ``numpy.genfromtxt`` returns a zero-dimensional array if the file contains a single data row.
    NumPy 1.23 introduced the ``ndmin`` parameter to avoid this, but older versions do not know it.
    Wrapping the result in ``numpy.atleast_1d`` gives the same behavior on all NumPy versions
    without having to compare version strings.

    :param filename: Path to the CSV file.
    :return: One-dimensional structured array with the columns named by the header.
    """
    # names=True is not an error, it is valid for reading the column names from the data
    return np.atleast_1d(np.genfromtxt(filename, delimiter=',', names=True, dtype=None, encoding="utf8"))


def _read_csv(filename: str, columns: Mapping[str, str]) -> np.ndarray:
    """
    Reads the given columns of a CSV file with a header into a one-dimensional structured array.

    The columns are parsed with ``numpy.loadtxt``, which is much faster and needs far less memory than
    ``numpy.genfromtxt`` (it does not infer the types and does not build intermediate Python lists).
    The text columns are read with the smallest string width that fits, and the other columns are read with the
    types given in *columns*. Columns of the file that are not requested are not parsed at all.
    If the file does not fit the expected types, e.g., if a column of integers contains decimal numbers, or if a
    requested column is missing, the file is read with the slower, type-inferring :func:`_read_csv_generic`.
    Errors of the file system or the network are not caught.

    :param filename: Path or URL of the CSV file.
    :param columns: The requested columns in the order of the result. The key is the name of the column in the header
                    and the value is its type: ``'U'`` for text or a NumPy type code such as ``'i8'`` or ``'f8'``.
    :return: One-dimensional structured array with the requested columns.
    """
    try:
        with warnings.catch_warnings():
            # a file without any data row is valid and results in an empty array
            warnings.filterwarnings('ignore', message='loadtxt: input contained no data')
            return _read_columns(filename, columns)
    except ValueError:
        # also raises the error for requested columns that are missing in the file
        return _read_csv_generic(filename)[list(columns)]


def _read_columns(filename: str, columns: Mapping[str, str]) -> np.ndarray:
    """
    Reads the given columns of a CSV file with ``numpy.loadtxt``; the implementation of :func:`_read_csv`.

    :param filename: Path or URL of the CSV file.
    :param columns: The requested columns in the order of the result, see :func:`_read_csv`.
    :return: One-dimensional structured array with the requested columns.
    :raises ValueError: If a requested column is missing or if its values do not have the expected type.
    """
    header = np.loadtxt(filename, delimiter=',', max_rows=1, dtype=str, encoding='utf8', ndmin=1)
    names = [str(name).strip() for name in header]
    position = {name: names.index(name) for name in columns}  # raises a ValueError for missing columns

    text = [name for name, kind in columns.items() if kind == 'U']
    numbers = [name for name, kind in columns.items() if kind != 'U']
    parsed: dict[str, np.ndarray] = {}
    if text:
        values = np.loadtxt(filename, delimiter=',', skiprows=1, usecols=[position[n] for n in text],
                            dtype=str, encoding='utf8', ndmin=2)
        for index, name in enumerate(text):
            column = values[:, index]
            width = max(1, int(np.char.str_len(column).max())) if column.size else 1
            parsed[name] = column.astype(f'U{width}')  # every column gets its own width
    if numbers:
        values = np.loadtxt(filename, delimiter=',', skiprows=1, usecols=[position[n] for n in numbers],
                            dtype=[(n, columns[n]) for n in numbers], encoding='utf8', ndmin=1)
        for name in numbers:
            parsed[name] = values[name]

    result = np.empty(len(next(iter(parsed.values()))), dtype=[(name, parsed[name].dtype) for name in columns])
    for name in columns:
        result[name] = parsed[name]
    return result


def load_trace(filename: str) -> np.ndarray:
    """
    Reads answer traces from a CSV file.

    Answer traces record the points in time when an approach produces an answer.
    The attributes of the file specified in the header are expected to be:

    * *test*: the name of the executed test
    * *approach*: the name of the approach executed
    * *answer*: the number of the answer produced
    * *time*: time elapsed from the start of the execution until the generation of the answer

    The columns are identified by the names in the header. Their order in the file does not matter and
    additional columns are ignored. Each text column is stored with the smallest string width that fits.

    .. note::
       The file is parsed with :func:`numpy.loadtxt`, which is fast and needs little memory also for answer traces with
       millions of rows. If a value does not have the expected type, e.g., if the column *answer* contains decimal
       numbers, the file is read with the slower :func:`numpy.genfromtxt`, which infers the type of each column.
       Pass a path or URL; the data is not read into a Python list first.

    :param filename: Path to the CSV file that contains the answer traces.
                     Attributes of the file specified in the header: test, approach, answer, time.
    :return: Structured array with the answer trace. Fields of the array: test, approach, answer, time.

    **Examples**

    .. code-block:: python

        # from a local file
        traces = diefpy.load_trace("data/traces.csv")
        # from a URL
        traces = diefpy.load_trace("https://ndownloader.figshare.com/files/9625852")
    """
    return _read_csv(filename, {'test': 'U', 'approach': 'U', 'answer': 'i8', 'time': 'f8'})


def load_metrics(filename: str) -> np.ndarray:
    """
    Reads the other metrics from a CSV file.

    Conventional query performance measurements.
    The attributes of the file specified in the header are expected to be:

    * *test*: the name of the executed test
    * *approach*: the name of the approach executed
    * *tfft*: time elapsed until the first answer was generated
    * *totaltime*: time elapsed until the last answer was generated
    * *comp*: number of answers produced

    The columns are identified by the names in the header. Their order in the file does not matter and
    additional columns are ignored. As in :func:`load_trace`, the file is parsed with :func:`numpy.loadtxt`
    and only if a value does not have the expected type, with the slower :func:`numpy.genfromtxt`.

    :param filename: Path to the CSV file that contains the other metrics.
                     Attributes of the file specified in the header: test, approach, tfft, totaltime, comp.
    :return: Structured array with the other metrics. Fields of the array: test, approach, tfft, totaltime, comp.

    **Examples**

    .. code-block:: python

        # from a local file
        metrics = diefpy.load_metrics("data/metrics.csv")
        # from a URL
        metrics = diefpy.load_metrics("https://ndownloader.figshare.com/files/9660316")
    """
    return _read_csv(filename, {'test': 'U', 'approach': 'U', 'tfft': 'f8', 'totaltime': 'f8', 'comp': 'i8'})


def performance_of_approaches_with_dieft(traces: np.ndarray, metrics: np.ndarray, continue_to_end: bool = True) -> np.ndarray:
    """
    Compares **dief@t** with other conventional metrics used in query performance analysis.

    This function repeats the results reported in "Experiment 1" of :cite:p:`dief`.
    "Experiment 1" compares the performance of testing approaches when using metrics defined in the
    literature (*total execution time*, *time for the first tuple*, *throughput*, and *completeness*) and the metric **dief@t**.

    The metrics are computed for the tests and approaches of *metrics*. The dief@t values of all of these tests are
    computed at once, which is fast also for answer traces with many tests. Each test of *metrics* has to exist in the
    answer traces. Tests of the answer traces that are not part of *metrics* are ignored. A pair of test and
    approach is skipped if it has no answers in the answer traces or no entry in *metrics*. If *metrics* contains
    several entries for a pair, the first one is used.

    :param traces: Structured array with the answer trace. Fields of the array: test, approach, answer, time.
    :param metrics: Structured array with the result of the other metrics.
                    The structure is as follows: test, approach, tfft, totaltime, comp.
    :param continue_to_end: Indicates whether the answer traces are continued until the end of the time frame,
                            i.e., until the slowest approach finishes. If True, the last number of answers of each
                            approach is held constant until then so that the area under the curve covers the whole
                            time frame for all approaches, including the ones that finished earlier.
                            If False, the area ends with the last answer of each approach.
    :return: Structured array with all the metrics.
             The structure is: test, approach, tfft, totaltime, comp, throughput, invtfft, invtotaltime, dieft
    :raises ValueError: If a test of the metrics does not exist in the answer traces.

    **Examples**

    .. code-block:: python

        extended_metrics = diefpy.performance_of_approaches_with_dieft(traces, metrics)
    """
    # Obtain tests and approaches.
    tests = np.unique(metrics['test'])
    approaches = np.unique(metrics['approach'])

    # All tests of the metrics have to exist in the answer traces; the error is the one of the first missing test.
    available = np.unique(traces['test'])
    missing = tests[~np.isin(tests, available)]
    if missing.size:
        _require_test(traces, missing[0])
    if not np.isin(available, tests).all():
        traces = traces[np.isin(traces['test'], tests)]

    # Compute dieft of all tests and approaches at once, and look up the first entry of each pair in the metrics.
    dieft_res = _Groups(traces).dieft(None, continue_to_end)
    dieft_of = dict(zip(zip(dieft_res['test'].tolist(), dieft_res['approach'].tolist()), dieft_res['dieft'].tolist()))
    first_row: dict[tuple[str, str], int] = {}
    for row, pair in enumerate(zip(metrics['test'].tolist(), metrics['approach'].tolist())):
        first_row.setdefault(pair, row)

    # Select the pairs that have a dieft and a metric, ordered by test and approach.
    pairs = [(t, a) for t in tests.tolist() for a in approaches.tolist() if (t, a) in dieft_of and (t, a) in first_row]
    selected = metrics[[first_row[pair] for pair in pairs]]

    # Compute metrics: dieft, throughput, inverse of execution time, inverse of time for the first tuple.
    df = np.empty(len(pairs), dtype=[('test', np.promote_types(traces['test'].dtype, metrics['test'].dtype)),
                                     ('approach', np.promote_types(traces['approach'].dtype, metrics['approach'].dtype)),
                                     ('tfft', metrics['tfft'].dtype),
                                     ('totaltime', metrics['totaltime'].dtype),
                                     ('comp', metrics['comp'].dtype),
                                     ('throughput', float),
                                     ('invtfft', float),
                                     ('invtotaltime', float),
                                     ('dieft', float)])
    df['test'] = selected['test']
    df['approach'] = selected['approach']
    df['tfft'] = selected['tfft']
    df['totaltime'] = selected['totaltime']
    df['comp'] = selected['comp']
    df['throughput'] = selected['comp'] / selected['totaltime']
    df['invtfft'] = 1 / selected['tfft']
    df['invtotaltime'] = 1 / selected['totaltime']
    df['dieft'] = [dieft_of[pair] for pair in pairs]

    return df


def _normalize_by_max(data: np.ndarray) -> np.ndarray:
    """
    Normalizes each column of the given two-dimensional array by its maximum value.

    If the maximum of a column is zero, all values of that column are zero and there is nothing to normalize.
    In this case, the normalized values are zero instead of NaN (0 / 0).

    :param data: Two-dimensional array; rows are approaches, columns are metrics.
    :return: Array of the same shape with every column divided by its maximum.
    """
    maxs = data.max(axis=0)
    return np.divide(data, maxs, out=np.zeros_like(data, dtype=float), where=maxs != 0)


def _root_figure(ax: Axes) -> Figure:
    """
    Returns the figure that contains an axes, also if the axes belongs to a subfigure.

    :param ax: The axes.
    :return: The figure.
    """
    figure = ax.figure
    while isinstance(figure, SubFigure) and figure.figure is not figure:
        figure = figure.figure
    return cast(Figure, figure)


def _figure_and_axes(ax: Axes | None, **figure_arguments: Any) -> tuple[Figure, Axes]:
    """
    Returns the figure and the axes to draw a plot on.

    :param ax: The axes to draw on, or None to create a new figure.
    :param figure_arguments: Arguments of the new figure, e.g., its size.
    :return: The figure and the axes. If *ax* is given, this is the axes with its figure.
    """
    if ax is not None:
        return _root_figure(ax), ax
    figure = _Figure(**figure_arguments)
    return figure, figure.subplots()


def add_radar_subplot(fig: Figure | SubFigure, num_spokes: int, *args: Any, **kwargs: Any) -> Axes:
    """
    Adds an axes for a radar plot to a figure, e.g., to combine several plots in one figure.

    The radar plots :func:`plot_performance_of_approaches_with_dieft` (5 spokes) and
    :func:`plot_continuous_efficiency_with_diefk` (4 spokes) draw on an axes that is created by this function
    if they are given the parameter ``ax``. The position of the axes is given as for ``Figure.add_subplot``.

    :param fig: The figure to add the axes to.
    :param num_spokes: The number of spokes of the radar plot, which must be at least 3.
    :param args: The position of the axes in the figure, e.g., ``1, 3, 2`` for the second of three plots next to each
                 other, as for ``Figure.add_subplot``. By default, the axes fills the figure.
    :param kwargs: Further arguments for ``Figure.add_subplot``, e.g., ``label``.
    :return: The axes of the radar plot.
    :raises ValueError: If *num_spokes* is less than 3.

    **Examples**

    .. code-block:: python

        from matplotlib.figure import Figure

        extended_metrics = diefpy.performance_of_approaches_with_dieft(traces, metrics)
        continuous_efficiency = diefpy.continuous_efficiency_with_diefk(traces)

        # three plots next to each other in one figure
        fig = Figure(figsize=(18, 6))
        diefpy.plot_answer_trace(traces, "Q9.sparql", ax=fig.add_subplot(1, 3, 1))
        diefpy.plot_performance_of_approaches_with_dieft(
            extended_metrics, "Q9.sparql", ax=diefpy.add_radar_subplot(fig, 5, 1, 3, 2))
        diefpy.plot_continuous_efficiency_with_diefk(
            continuous_efficiency, "Q9.sparql", ax=diefpy.add_radar_subplot(fig, 4, 1, 3, 3))
        fig.savefig("combined.png")
    """
    if num_spokes < 3:
        raise ValueError(f"A radar plot needs at least 3 spokes, but num_spokes is {num_spokes}.")
    radar_factory(num_spokes, frame='polygon')  # registers the projection with this number of spokes
    return fig.add_subplot(*args, projection='radar', **kwargs)


def _plot_radar(data: np.ndarray, test: str, colors: ColorSpec, metrics: Sequence[str],
                spoke_labels: Sequence[str], ax: Axes | None = None) -> Figure:
    """
    Creates the radar plot of the given metrics of all approaches for a test.

    Each metric is normalized by its maximum value over all approaches, i.e., the best value of a metric is 1.

    :param data: Structured array with the fields test, approach, and the given metrics.
    :param test: Specifies the specific test to analyze.
    :param colors: List of colors of the approaches or the name of a palette of :data:`PALETTES`,
        e.g., ``"okabe_ito"``.
    :param metrics: Fields of *data* that are shown, one per spoke of the radar plot.
    :param spoke_labels: Labels of the spokes in the order of *metrics*. The labels may be padded with spaces
                         on purpose, which moves them such that they do not overlap with the plot.
    :param ax: Radar axes with one spoke per metric to draw the plot on, or None to create a new figure.
    :return: Figure with the radar plot.
    :raises ValueError: If *test* does not exist or if *ax* is not a radar axes with one spoke per metric.
    """
    _require_test(data, test)  # fail early with a helpful message if the test does not exist
    num_spokes = len(metrics)
    if ax is not None and getattr(ax, 'num_spokes', None) != num_spokes:
        found = (f"a radar axes with {ax.num_spokes} spokes" if hasattr(ax, 'num_spokes')
                 else f"an axes of type {type(ax).__name__}")
        raise ValueError(f"ax must be a radar axes with {num_spokes} spokes, e.g., created with "
                         f"diefpy.add_radar_subplot(fig, {num_spokes}, ...), but it is {found}.")

    # Obtain approaches.
    approaches = np.unique(data['approach'])
    color_map = _get_color_map(approaches, colors)
    labels = []
    rows = []
    for a in approaches:
        submetric_approaches = data[(data['approach'] == a) & (data['test'] == test)]

        if submetric_approaches.size == 0:
            continue
        else:
            labels.append(a)

        # There is one entry per approach and test; take its scalar values.
        rows.append([submetric_approaches[metric][0] for metric in metrics])

    # Normalize each metric by its maximum value over all approaches.
    values = _normalize_by_max(np.array(rows, dtype=float))

    # Plot metrics using spider plot.
    new_figure = ax is None
    fig: Figure
    if ax is None:
        fig = _Figure(figsize=(6, 6))
        ax = add_radar_subplot(fig, num_spokes)
        fig.subplots_adjust(top=0.85, bottom=0.05)
    else:
        fig = _root_figure(ax)
    theta = ax.spoke_angles  # type: ignore[attr-defined]  # attribute of the radar axes
    ax.set_ylim(0, 1)
    ticks_loc = ax.get_yticks()
    ax.yaxis.set_major_locator(mticker.FixedLocator(ticks_loc))  # type: ignore[arg-type]
    ax.set_yticklabels("" for _ in ticks_loc)
    legend_handles = []
    for row, label in zip(values, labels):
        legend_handles.append(mlines.Line2D([], [], color=color_map[label], ls='-', label=label))
        ax.plot(theta, row, label=label, color=color_map[label], zorder=10, clip_on=False)
        ax.fill(theta, row, label=label, facecolor=color_map[label], alpha=0.15)

    ax.set_varlabels(spoke_labels)  # type: ignore[attr-defined]  # method of the radar axes
    ax.tick_params(labelsize=14, zorder=0)
    ax.legend(handles=legend_handles, loc=(0.80, 0.90), labelspacing=0.1, fontsize='medium', frameon=False)

    for spine in ax.spines.values():
        spine.set_color("grey")
    ax.set_title(test, fontsize=16, loc="center", pad=30)
    if new_figure:
        fig.tight_layout()

    return fig


@_renamed_parameters(allmetrics='extended_metrics', q='test')
def plot_performance_of_approaches_with_dieft(extended_metrics: np.ndarray, test: str,
                                              colors: ColorSpec = DEFAULT_COLORS,
                                              ax: Axes | None = None) -> Figure:
    """
    Generates a radar plot that compares **dief@t** with conventional metrics for a specific test.

    This function plots the results reported for a single given test in "Experiment 1" (see :cite:p:`dief`).
    "Experiment 1" compares the performance of testing approaches when using metrics defined in the literature
    (*total execution time*, *time for the first tuple*, *throughput*, and *completeness*) and the metric **dief@t**.

    :param extended_metrics: Structured array with all the metrics from "Experiment 1".
    :param test: ID of the selected test to plot.
    :param colors: List of colors to use for the different approaches or the name of a palette of :data:`PALETTES`,
        e.g., ``"okabe_ito"``.
    :param ax: Axes with 5 spokes to draw the plot on, e.g., to combine several plots in one figure. Create it with
               :func:`add_radar_subplot`. By default (None), a new figure of the usual size is created. If *ax* is
               given, only the plot is drawn on it, and the size and the layout of its figure are not changed,
               which is up to the caller.
    :return: Figure with the radar plot for the specified test over the provided metrics.
             If *ax* is given, this is the figure that contains *ax*.
    :raises ValueError: If *test* does not exist (the message lists the available tests) or if *ax* is not a radar axes
                        with 5 spokes.

    **Examples**

    .. code-block:: python

        extended_metrics = diefpy.performance_of_approaches_with_dieft(traces, metrics)
        fig = diefpy.plot_performance_of_approaches_with_dieft(extended_metrics, "Q9.sparql")
        fig.savefig("dieft_radar_Q9.png")
        diefpy.plot_performance_of_approaches_with_dieft(extended_metrics, "Q9.sparql", ["#DDAA33","#BB5566","#004488"])
    """
    # The labels are padded with spaces on purpose: they are moved such that they do not overlap with the plot.
    return _plot_radar(extended_metrics, test, colors, ('invtfft', 'invtotaltime', 'comp', 'throughput', 'dieft'),
                       ['(TFFT)^-1', '(ET)^-1       ', 'Comp', 'T', '     dief@t'], ax)


@_renamed_parameters(allmetrics='extended_metrics')
def plot_all_performance_of_approaches_with_dieft(extended_metrics: np.ndarray,
                                                  colors: ColorSpec = DEFAULT_COLORS) -> list[Figure]:
    """
    Generates radar plots that compare dief@t with conventional metrics; one plot per test.

    This function plots the results reported in "Experiment 1" (see :cite:p:`dief`).
    "Experiment 1" compares the performance of testing approaches when using metrics defined in the literature
    (*total execution time*, *time for the first tuple*, *throughput*, and *completeness*) and the metric **dief@t**.

    :param extended_metrics: Structured array with all the metrics from "Experiment 1".
    :param colors: List of colors to use for the different approaches or the name of a palette of :data:`PALETTES`,
        e.g., ``"okabe_ito"``.
    :return: List of figures (one per test) with the radar plots over the provided metrics.

    **Examples**

    .. code-block:: python

        extended_metrics = diefpy.performance_of_approaches_with_dieft(traces, metrics)
        diefpy.plot_all_performance_of_approaches_with_dieft(extended_metrics)
        diefpy.plot_all_performance_of_approaches_with_dieft(extended_metrics, ["#DDAA33","#BB5566","#004488"])

        # save one image per test
        for i, fig in enumerate(diefpy.plot_all_performance_of_approaches_with_dieft(extended_metrics)):
            fig.savefig(f"dieft_radar_{i}.png")
    """
    # Obtain tests.
    tests = np.unique(extended_metrics['test'])

    plots = []

    # Plot the metrics for each test in "Experiment 1"
    for t in tests:
        plots.append(plot_performance_of_approaches_with_dieft(extended_metrics, t, colors))

    return plots


def continuous_efficiency_with_diefk(traces: np.ndarray) -> np.ndarray:
    """
    Compares **dief@k** at different answer completeness percentages.

    This function repeats the results reported in "Experiment 2"
    (see :cite:p:`dief`).
    "Experiment 2" measures the continuous efficiency of approaches when producing
    the first 25%, 50%, 75%, and 100% of the answers.

    The tests and approaches are determined once and dief@k is computed for all of them at once.
    The result is empty for an empty answer trace.

    :param traces: Structured array with the answer trace. Fields of the array: test, approach, answer, time.
    :return: Structured array with all the metrics. The structure is: test, approach, diefk25, diefk50, diefk75, diefk100.

    **Examples**

    .. code-block:: python

        continuous_efficiency = diefpy.continuous_efficiency_with_diefk(traces)
    """
    # Compute diefk for different k%: 25, 50, 75, 100; the groups of all tests are determined only once.
    groups = _Groups(traces)
    minimum = groups.min_answers()
    parts = {name: groups.diefk(np.floor(minimum * portion))
             for name, portion in (('diefk25', 0.25), ('diefk50', 0.50), ('diefk75', 0.75), ('diefk100', 1.00))}

    df = np.empty(len(parts['diefk25']), dtype=[('test', traces['test'].dtype),
                                                ('approach', traces['approach'].dtype),
                                                ('diefk25', float),
                                                ('diefk50', float),
                                                ('diefk75', float),
                                                ('diefk100', float)])
    df['test'] = parts['diefk25']['test']
    df['approach'] = parts['diefk25']['approach']
    for name, part in parts.items():
        df[name] = part['diefk']

    return df


@_renamed_parameters(diefkDF='continuous_efficiency', q='test')
def plot_continuous_efficiency_with_diefk(continuous_efficiency: np.ndarray, test: str,
                                          colors: ColorSpec = DEFAULT_COLORS,
                                          ax: Axes | None = None) -> Figure:
    """
    Generates a radar plot that compares **dief@k** at different answer completeness percentages for a specific test.

    This function plots the results reported for a single given test in "Experiment 2"
    (see :cite:p:`dief`).
    "Experiment 2" measures the continuous efficiency of approaches when producing
    the first 25%, 50%, 75%, and 100% of the answers.

    :param continuous_efficiency: Structured array with the results from "Experiment 2".
    :param test: ID of the selected test to plot.
    :param colors: List of colors to use for the different approaches or the name of a palette of :data:`PALETTES`,
        e.g., ``"okabe_ito"``.
    :param ax: Axes with 4 spokes to draw the plot on, e.g., to combine several plots in one figure. Create it with
               :func:`add_radar_subplot`. By default (None), a new figure of the usual size is created. If *ax* is
               given, only the plot is drawn on it, and the size and the layout of its figure are not changed,
               which is up to the caller.
    :return: Figure with the radar plot for the specified test over the provided metrics.
             If *ax* is given, this is the figure that contains *ax*.
    :raises ValueError: If *test* does not exist (the message lists the available tests) or if *ax* is not a radar axes
                        with 4 spokes.

    **Examples**

    .. code-block:: python

        continuous_efficiency = diefpy.continuous_efficiency_with_diefk(traces)
        fig = diefpy.plot_continuous_efficiency_with_diefk(continuous_efficiency, "Q9.sparql")
        fig.savefig("diefk_radar_Q9.png")
        diefpy.plot_continuous_efficiency_with_diefk(continuous_efficiency, "Q9.sparql", ["#DDAA33","#BB5566","#004488"])
    """
    # The labels are padded with spaces on purpose: they are moved such that they do not overlap with the plot.
    return _plot_radar(continuous_efficiency, test, colors, ('diefk25', 'diefk50', 'diefk75', 'diefk100'),
                       ['k=25%', 'k=50%      ', 'k=75%', '        k=100%'], ax)


@_renamed_parameters(diefkDF='continuous_efficiency')
def plot_all_continuous_efficiency_with_diefk(continuous_efficiency: np.ndarray,
                                              colors: ColorSpec = DEFAULT_COLORS) -> list[Figure]:
    """
    Generates radar plots that compare **dief@k** at different answer completeness percentages; one per test.

    This function plots the results reported in "Experiment 2"
    (see :cite:p:`dief`).
    "Experiment 2" measures the continuous efficiency of approaches when producing
    the first 25%, 50%, 75%, and 100% of the answers.

    :param continuous_efficiency: Structured array with the results from "Experiment 2".
    :param colors: List of colors to use for the different approaches or the name of a palette of :data:`PALETTES`,
        e.g., ``"okabe_ito"``.
    :return: List of figures (one per test) with the radar plots over the provided metrics.

    **Examples**

    .. code-block:: python

        continuous_efficiency = diefpy.continuous_efficiency_with_diefk(traces)
        diefpy.plot_all_continuous_efficiency_with_diefk(continuous_efficiency)
        diefpy.plot_all_continuous_efficiency_with_diefk(continuous_efficiency, ["#DDAA33","#BB5566","#004488"])

        # save one image per test
        for i, fig in enumerate(diefpy.plot_all_continuous_efficiency_with_diefk(continuous_efficiency)):
            fig.savefig(f"diefk_radar_{i}.png")
    """
    # Obtain tests.
    tests = np.unique(continuous_efficiency['test'])

    plots = []
    # Plot the metrics for each test in "Experiment 2"
    for t in tests:
        plots.append(plot_continuous_efficiency_with_diefk(continuous_efficiency, t, colors))

    return plots
