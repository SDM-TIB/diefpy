import functools
import gc
import http.server
import inspect
import io
import json
import pathlib
import re
import sys
import threading
import warnings
import weakref
from importlib.resources import files

import numpy as np
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

import diefpy as package
import diefpy.dief as diefpy


def _resource_path(package: str, resource: str) -> str:
    return str(files(package).joinpath(resource))


def _expected_key(value) -> str:
    """The expected values are stored by argument value; the default (None) is stored under -1."""
    return '-1' if value is None else str(value)


@pytest.fixture(scope="session")
def traces():
    input_file_traces = _resource_path('diefpy', 'data/traces.csv')
    return diefpy.load_trace(input_file_traces)


@pytest.fixture(scope="session")
def metrics():
    input_file_metrics = _resource_path('diefpy', 'data/metrics.csv')
    return diefpy.load_metrics(input_file_metrics)


@pytest.fixture(scope="session")
def data_performance_metrics():
    file_name = _resource_path('diefpy', 'tests/expected_values/performance_metrics.json')
    file = pathlib.Path(file_name)
    return json.loads(file.read_text())


@pytest.fixture
def expected_performance_metrics(request, data_performance_metrics):
    approach = request.node.funcargs['approach']
    test = request.node.funcargs['test']
    metric = request.node.funcargs['metric']
    return data_performance_metrics[approach][test][metric]


@pytest.fixture(scope="session")
def actual_performance_metrics(traces, metrics):
    return diefpy.performance_of_approaches_with_dieft(traces, metrics, continue_to_end=False)


@pytest.mark.parametrize('approach', ['Selective', 'Random', 'NotAdaptive'])
@pytest.mark.parametrize('test', ['Q9.rq', 'Q14.rq'])
@pytest.mark.parametrize('metric', ['tfft', 'totaltime', 'comp', 'throughput', 'invtfft', 'invtotaltime', 'dieft'])
def test_performance_metrics(approach, test, metric, expected_performance_metrics, actual_performance_metrics):
    actual = actual_performance_metrics
    actual = actual[(actual['approach'] == approach) & (actual['test'] == test)][metric][0]
    assert expected_performance_metrics == pytest.approx(actual, abs=1e-5)


@pytest.fixture(scope="session")
def data_continuous_efficiency():
    file_name = _resource_path('diefpy', 'tests/expected_values/continuous_efficiency.json')
    file = pathlib.Path(file_name)
    return json.loads(file.read_text())


@pytest.fixture
def expected_continuous_efficiency(request, data_continuous_efficiency):
    approach = request.node.funcargs['approach']
    test = request.node.funcargs['test']
    metric = request.node.funcargs['metric']
    return data_continuous_efficiency[approach][test][metric]


@pytest.fixture(scope="session")
def actual_continuous_efficiency(traces):
    return diefpy.continuous_efficiency_with_diefk(traces)


@pytest.mark.parametrize('approach', ['Selective', 'Random', 'NotAdaptive'])
@pytest.mark.parametrize('test', ['Q9.rq', 'Q14.rq'])
@pytest.mark.parametrize('metric', ['diefk25', 'diefk50', 'diefk75', 'diefk100'])
def test_continuous_efficiency(approach, test, metric, expected_continuous_efficiency, actual_continuous_efficiency):
    actual = actual_continuous_efficiency
    actual = actual[(actual['approach'] == approach) & (actual['test'] == test)][metric][0]
    assert expected_continuous_efficiency == pytest.approx(actual, abs=1e-3)


@pytest.fixture(scope="session")
def data_dieft():
    file_name = _resource_path('diefpy', 'tests/expected_values/dieft.json')
    file = pathlib.Path(file_name)
    return json.loads(file.read_text())


@pytest.fixture
def expected_dieft(request, data_dieft):
    approach = request.node.funcargs['approach']
    test = request.node.funcargs['test']
    time = request.node.funcargs['time']
    return data_dieft[approach][test][_expected_key(time)]


@pytest.mark.parametrize('approach', ['Selective', 'Random', 'NotAdaptive'])
@pytest.mark.parametrize('test', ['Q9.rq'])
@pytest.mark.parametrize('time', [None, 7.5])
def test_dieft(approach, test, time, traces, expected_dieft):
    res = diefpy.dieft(traces, test, time, continue_to_end=False)
    actual = res[res['approach'] == approach]['dieft'][0]
    assert expected_dieft == pytest.approx(actual, abs=1e-3)


@pytest.fixture(scope="session")
def data_diefk():
    file_name = _resource_path('diefpy', 'tests/expected_values/diefk.json')
    file = pathlib.Path(file_name)
    return json.loads(file.read_text())


@pytest.fixture
def expected_diefk(request, data_diefk):
    approach = request.node.funcargs['approach']
    test = request.node.funcargs['test']
    answers = request.node.funcargs['answers']
    return data_diefk[approach][test][_expected_key(answers)]


@pytest.mark.parametrize('approach', ['Selective', 'Random', 'NotAdaptive'])
@pytest.mark.parametrize('test', ['Q9.rq'])
@pytest.mark.parametrize('answers', [None, 1000])
def test_diefk(approach, test, answers, traces, expected_diefk):
    res = diefpy.diefk(traces, test, answers)
    actual = res[res['approach'] == approach]['diefk'][0]
    assert expected_diefk == pytest.approx(actual, abs=1e-3)


@pytest.fixture(scope="session")
def data_diefk2():
    file_name = _resource_path('diefpy', 'tests/expected_values/diefk2.json')
    file = pathlib.Path(file_name)
    return json.loads(file.read_text())


@pytest.fixture
def expected_diefk2(request, data_diefk2):
    approach = request.node.funcargs['approach']
    test = request.node.funcargs['test']
    percentage = request.node.funcargs['percentage']
    return data_diefk2[approach][test][str(percentage)]


@pytest.mark.parametrize('approach', ['Selective', 'Random', 'NotAdaptive'])
@pytest.mark.parametrize('test', ['Q9.rq'])
@pytest.mark.parametrize('percentage', [0.25, 1.0])
def test_diefk2(approach, test, percentage, traces, expected_diefk2):
    res = diefpy.diefk2(traces, test, percentage)
    actual = res[res['approach'] == approach]['diefk'][0]
    assert expected_diefk2 == pytest.approx(actual, abs=1e-3)


@pytest.mark.parametrize('loader,header,row,expected_fields', [
    (diefpy.load_trace, 'test,approach,answer,time', 'Q1.rq,A,1,0.5', ('test', 'approach', 'answer', 'time')),
    (diefpy.load_metrics, 'test,approach,tfft,totaltime,comp', 'Q1.rq,A,0.1,1.0,5',
     ('test', 'approach', 'tfft', 'totaltime', 'comp')),
])
def test_loaders_return_one_dimensional_array_for_single_row(tmp_path, loader, header, row, expected_fields):
    file = tmp_path / 'single_row.csv'
    file.write_text(header + '\n' + row + '\n')
    result = loader(str(file))
    assert result.ndim == 1
    assert len(result) == 1
    assert result.dtype.names == expected_fields


@pytest.mark.parametrize('name', ['traces.csv', 'metrics.csv'])
def test_loaders_return_the_same_values_as_the_generic_reader(name):
    loader = diefpy.load_trace if name == 'traces.csv' else diefpy.load_metrics
    path = _resource_path('diefpy', f'data/{name}')
    actual = loader(path)
    expected = diefpy._read_csv_generic(path)[list(actual.dtype.names)]
    assert actual.dtype == expected.dtype
    assert (actual == expected).all()


def test_load_trace_uses_the_header_for_selecting_and_ordering_the_columns(tmp_path):
    file = tmp_path / 'reordered.csv'
    file.write_text('unused,time,answer,approach,test\nx,0.5,1,A,Q1\ny,1.5,2,Bb,Q22\n')
    result = diefpy.load_trace(str(file))
    assert result.dtype.names == ('test', 'approach', 'answer', 'time')
    assert result.tolist() == [('Q1', 'A', 1, 0.5), ('Q22', 'Bb', 2, 1.5)]


def test_load_trace_uses_the_smallest_width_for_each_text_column(tmp_path):
    file = tmp_path / 'widths.csv'
    name = 'http://example.org/a-long-test-name'
    file.write_text(f'test,approach,answer,time\n{name},A,1,0.5\n')
    result = diefpy.load_trace(str(file))
    assert result.dtype['test'] == np.dtype(f'U{len(name)}')
    assert result.dtype['approach'] == np.dtype('U1')


def test_load_trace_reads_non_ascii_text(tmp_path):
    file = tmp_path / 'unicode.csv'
    file.write_text('test,approach,answer,time\nQ\u00e4,\u03b1,1,0.5\n', encoding='utf8')
    assert diefpy.load_trace(str(file)).tolist() == [('Q\u00e4', '\u03b1', 1, 0.5)]


def test_load_trace_falls_back_to_inferred_types_for_unexpected_values(tmp_path):
    file = tmp_path / 'decimals.csv'
    file.write_text('test,approach,answer,time\nQ1,A,1.0,0.5\nQ1,A,2.0,1\n')
    result = diefpy.load_trace(str(file))
    assert result['answer'].tolist() == [1.0, 2.0]  # the answers are not integers; they are read as they are
    assert result['time'].tolist() == [0.5, 1.0]


@pytest.mark.parametrize('loader,header', [(diefpy.load_trace, 'test,approach,answer,time'),
                                           (diefpy.load_metrics, 'test,approach,tfft,totaltime,comp')])
def test_loaders_return_empty_array_without_warning_for_file_without_data_rows(loader, header, tmp_path):
    file = tmp_path / 'header_only.csv'
    file.write_text(header + '\n')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = loader(str(file))
    assert len(result) == 0
    assert result.dtype.names == tuple(header.split(','))


def test_load_trace_raises_key_error_for_missing_column(tmp_path):
    file = tmp_path / 'missing_column.csv'
    file.write_text('test,approach,answer\nQ1,A,1\n')
    with pytest.raises(KeyError, match='time'):
        diefpy.load_trace(str(file))


class _QuietServer(http.server.ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # NumPy checks whether a URL exists and closes the connection before the response was read completely
        if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            super().handle_error(request, client_address)


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture(scope='module')
def data_url(tmp_path_factory):
    """Serves the sample data on a local web server like the tutorial loads its data from a web server."""
    directory = tmp_path_factory.mktemp('served_data')
    for name in ('traces.csv', 'metrics.csv'):
        (directory / name).write_bytes(pathlib.Path(_resource_path('diefpy', f'data/{name}')).read_bytes())
    try:
        server = _QuietServer(('127.0.0.1', 0), functools.partial(_QuietHandler, directory=str(directory)))
    except OSError as error:
        pytest.skip(f'cannot start a local web server: {error}')
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('NO_PROXY', '127.0.0.1')  # do not send the requests to a proxy of the system
        patch.setenv('no_proxy', '127.0.0.1')
        yield f'http://127.0.0.1:{server.server_address[1]}'
    server.shutdown()
    server.server_close()
    thread.join()


@pytest.mark.parametrize('loader,name', [(diefpy.load_trace, 'traces.csv'), (diefpy.load_metrics, 'metrics.csv')])
def test_loaders_read_data_from_a_url(loader, name, data_url, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # NumPy keeps a copy of the downloaded file in the working directory
    from_url = loader(f'{data_url}/{name}')
    from_file = loader(_resource_path('diefpy', f'data/{name}'))
    assert from_url.dtype == from_file.dtype
    assert len(from_url) == len(from_file) > 0
    assert (from_url == from_file).all()


def test_results_of_data_from_urls_are_the_same_as_the_ones_of_files(data_url, tmp_path, monkeypatch):
    # the workflow of the tutorial: load the answer traces and the metrics from URLs and compute the metrics
    monkeypatch.chdir(tmp_path)
    traces_from_url = diefpy.load_trace(f'{data_url}/traces.csv')
    metrics_from_url = diefpy.load_metrics(f'{data_url}/metrics.csv')
    traces_from_file = diefpy.load_trace(_resource_path('diefpy', 'data/traces.csv'))
    metrics_from_file = diefpy.load_metrics(_resource_path('diefpy', 'data/metrics.csv'))
    assert _same(diefpy.performance_of_approaches_with_dieft(traces_from_url, metrics_from_url),
                 diefpy.performance_of_approaches_with_dieft(traces_from_file, metrics_from_file))
    assert _same(diefpy.continuous_efficiency_with_diefk(traces_from_url),
                 diefpy.continuous_efficiency_with_diefk(traces_from_file))


@pytest.mark.parametrize('loader', [diefpy.load_trace, diefpy.load_metrics])
def test_loaders_raise_file_not_found_error_for_missing_files_and_urls(loader, data_url, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match='missing.csv'):
        loader(str(tmp_path / 'missing.csv'))
    with pytest.raises(FileNotFoundError, match='missing.csv'):
        loader(f'{data_url}/missing.csv')


def _approaches(data, test):
    return np.unique(data['approach'][data['test'] == test]).tolist()


def _legend_labels(fig):
    return [text.get_text() for text in fig.axes[0].get_legend().get_texts()]


def _radar_values(fig):
    """Returns the values of all lines of the radar plot as 2D array (rows: approaches, columns: spokes)."""
    return np.array([line.get_ydata() for line in fig.axes[0].lines])


@pytest.mark.parametrize('test', ['Q9.rq', 'Q14.rq'])
def test_plot_performance_of_approaches_with_dieft(test, actual_performance_metrics):
    fig = diefpy.plot_performance_of_approaches_with_dieft(actual_performance_metrics, test)
    lines = fig.axes[0].lines
    values = _radar_values(fig)

    assert _legend_labels(fig) == _approaches(actual_performance_metrics, test)
    assert [to_hex(line.get_color()) for line in lines] == [to_hex(c) for c in diefpy.DEFAULT_COLORS]
    # Five metrics; the radar plot repeats the first value to close the polygon.
    assert values.shape == (len(lines), 6)
    assert values[:, 0] == pytest.approx(values[:, -1])
    # Each metric is normalized by its maximum over all approaches.
    assert values[:, :-1].max(axis=0) == pytest.approx(1.0)
    assert values.min() >= 0.0


EXPECTED_PALETTES = {
    'tol_high_contrast': ('#DDAA33', '#BB5566', '#004488'),
    'tol_bright': ('#4477AA', '#EE6677', '#228833', '#CCBB44', '#66CCEE', '#AA3377', '#BBBBBB'),
    'okabe_ito': ('#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7', '#000000'),
}


def test_palettes_are_the_expected_ones():
    assert dict(diefpy.PALETTES) == EXPECTED_PALETTES
    assert diefpy.TOL_HIGH_CONTRAST == EXPECTED_PALETTES['tol_high_contrast']
    assert diefpy.TOL_BRIGHT == EXPECTED_PALETTES['tol_bright']
    assert diefpy.OKABE_ITO == EXPECTED_PALETTES['okabe_ito']


@pytest.mark.parametrize('name', EXPECTED_PALETTES)
def test_palettes_consist_of_distinct_colors(name):
    palette = diefpy.PALETTES[name]
    assert all(re.fullmatch(r'#[0-9A-F]{6}', color) for color in palette)
    assert len(set(palette)) == len(palette)


def test_default_colors_are_the_high_contrast_palette_of_tol():
    assert diefpy.DEFAULT_COLORS == diefpy.TOL_HIGH_CONTRAST == ('#DDAA33', '#BB5566', '#004488')


def test_palettes_cannot_be_modified():
    with pytest.raises(TypeError):
        diefpy.PALETTES['custom'] = ('#000000',)  # type: ignore[index]
    assert isinstance(diefpy.TOL_BRIGHT, tuple)


@pytest.mark.parametrize('name', ['DEFAULT_COLORS', 'TOL_HIGH_CONTRAST', 'TOL_BRIGHT', 'OKABE_ITO', 'PALETTES'])
def test_palettes_are_available_in_the_package(name):
    assert getattr(package, name) is getattr(diefpy, name)


@pytest.mark.parametrize('name', EXPECTED_PALETTES)
def test_plots_use_the_given_palette(name, actual_performance_metrics):
    palette = diefpy.PALETTES[name]
    fig = diefpy.plot_performance_of_approaches_with_dieft(actual_performance_metrics, 'Q9.rq', palette)
    approaches = _approaches(actual_performance_metrics, 'Q9.rq')
    assert [to_hex(line.get_color()) for line in fig.axes[0].lines] == [to_hex(c) for c in palette[:len(approaches)]]


# The plot functions with the colors as their last argument.
PLOTS_WITH_COLORS = {
    'answer_trace': lambda d, colors: diefpy.plot_answer_trace(d['traces'], 'Q9.rq', colors),
    'execution_time': lambda d, colors: diefpy.plot_execution_time(d['metrics'], colors),
    'performance': lambda d, colors: diefpy.plot_performance_of_approaches_with_dieft(d['performance'], 'Q9.rq', colors),
    'continuous_efficiency': lambda d, colors: diefpy.plot_continuous_efficiency_with_diefk(d['efficiency'], 'Q9.rq', colors),
    'all_answer_traces': lambda d, colors: diefpy.plot_all_answer_traces(d['traces'], colors)[0],
    'all_performance': lambda d, colors: diefpy.plot_all_performance_of_approaches_with_dieft(d['performance'], colors)[0],
    'all_continuous_efficiency': lambda d, colors: diefpy.plot_all_continuous_efficiency_with_diefk(d['efficiency'], colors)[0],
}


def _used_colors(fig):
    """The colors of the lines, patches, and collections of the first axes of the figure."""
    ax = fig.axes[0]
    return ([to_hex(line.get_color()) for line in ax.lines]
            + [to_hex(patch.get_facecolor()) for patch in ax.patches]
            + [to_hex(collection.get_facecolor()[0]) for collection in ax.collections if len(collection.get_facecolor())])


@pytest.mark.parametrize('plot', PLOTS_WITH_COLORS)
@pytest.mark.parametrize('name', EXPECTED_PALETTES)
def test_plots_accept_the_name_of_a_palette(plot, name, plot_data):
    by_name = _used_colors(PLOTS_WITH_COLORS[plot](plot_data, name))
    by_colors = _used_colors(PLOTS_WITH_COLORS[plot](plot_data, diefpy.PALETTES[name]))
    assert by_name and by_name == by_colors
    assert set(by_name) <= {to_hex(color) for color in diefpy.PALETTES[name]}


@pytest.mark.parametrize('name', ['okabe_ito', 'Okabe_Ito', 'OKABE-ITO', 'okabe ito', '  okabe-ito  '])
def test_names_of_palettes_are_not_case_sensitive_and_accept_hyphens_and_spaces(name):
    assert diefpy._resolve_colors(name) == diefpy.OKABE_ITO


def test_colors_that_are_not_a_name_are_returned_unchanged():
    colors = ['#112233', 'red']
    assert diefpy._resolve_colors(colors) is colors
    assert diefpy._resolve_colors(diefpy.TOL_BRIGHT) is diefpy.TOL_BRIGHT


@pytest.mark.parametrize('plot', PLOTS_WITH_COLORS)
@pytest.mark.parametrize('name', ['viridis', 'red', '#DDAA33', ''])
def test_unknown_palette_names_are_rejected_with_the_available_palettes(plot, name, plot_data):
    with pytest.raises(ValueError, match=rf"Unknown palette '{name}'.*tol_high_contrast, tol_bright, okabe_ito"):
        PLOTS_WITH_COLORS[plot](plot_data, name)


@pytest.mark.parametrize('test', ['Q9.rq', 'Q14.rq'])
def test_plot_continuous_efficiency_with_diefk(test, actual_continuous_efficiency):
    fig = diefpy.plot_continuous_efficiency_with_diefk(actual_continuous_efficiency, test)
    lines = fig.axes[0].lines
    values = _radar_values(fig)

    assert _legend_labels(fig) == _approaches(actual_continuous_efficiency, test)
    assert [to_hex(line.get_color()) for line in lines] == [to_hex(c) for c in diefpy.DEFAULT_COLORS]
    # Four metrics (25%, 50%, 75%, 100%); the radar plot repeats the first value to close the polygon.
    assert values.shape == (len(lines), 5)
    assert values[:, 0] == pytest.approx(values[:, -1], nan_ok=True)
    # Each metric is normalized by its maximum over all approaches. If dief@k is zero for all approaches
    # (too few answers for the given percentage), there is nothing to normalize and the values are 0.
    assert not np.isnan(values).any()
    maxima = values[:, :-1].max(axis=0)
    assert (np.isclose(maxima, 1.0) | np.isclose(maxima, 0.0)).all()
    assert values.min() >= 0.0


def test_plot_all_radar_plots(actual_performance_metrics, actual_continuous_efficiency):
    tests = np.unique(actual_performance_metrics['test'])
    assert len(diefpy.plot_all_performance_of_approaches_with_dieft(actual_performance_metrics)) == len(tests)
    assert len(diefpy.plot_all_continuous_efficiency_with_diefk(actual_continuous_efficiency)) == len(tests)


@pytest.mark.parametrize('test', ['Q9.rq', 'Q14.rq'])
def test_plot_answer_trace(test, traces):
    fig = diefpy.plot_answer_trace(traces, test)
    assert [line.get_label() for line in fig.axes[0].lines] == _approaches(traces, test)


def test_plot_all_answer_traces(traces):
    assert len(diefpy.plot_all_answer_traces(traces)) == len(np.unique(traces['test']))


@pytest.mark.parametrize('log_scale', [False, True])
def test_plot_execution_time(log_scale, metrics):
    fig = diefpy.plot_execution_time(metrics, log_scale=log_scale)
    assert fig.axes[0].get_yscale() == ('log' if log_scale else 'linear')
    assert len(fig.axes[0].patches) == len(metrics)


def test_plot_continuous_efficiency_with_diefk_zero_for_all_approaches(actual_continuous_efficiency):
    # In the test data, dief@k for 25% and 50% of the answers is zero for all approaches of Q14.
    q14 = actual_continuous_efficiency[actual_continuous_efficiency['test'] == 'Q14.rq']
    assert (q14['diefk25'] == 0).all() and (q14['diefk50'] == 0).all()

    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)  # no "invalid value encountered in divide"
        fig = diefpy.plot_continuous_efficiency_with_diefk(actual_continuous_efficiency, 'Q14.rq')

    values = _radar_values(fig)
    assert (values[:, :2] == 0).all()  # spokes of 25% and 50%
    assert values[:, 2:4].max(axis=0) == pytest.approx(1.0)  # spokes of 75% and 100%


def test_normalize_by_max():
    data = np.array([[0.0, 2.0, 1.0],
                     [0.0, 4.0, 3.0]])
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        normalized = diefpy._normalize_by_max(data)
    assert normalized == pytest.approx(np.array([[0.0, 0.5, 1 / 3],
                                                 [0.0, 1.0, 1.0]]))
    assert data[1, 1] == 4.0  # input is not modified


@pytest.mark.parametrize('call', [
    lambda data, test: diefpy.dieft(data['traces'], test),
    lambda data, test: diefpy.diefk(data['traces'], test),
    lambda data, test: diefpy.diefk2(data['traces'], test, 0.5),
    lambda data, test: diefpy.plot_answer_trace(data['traces'], test),
    lambda data, test: diefpy.plot_performance_of_approaches_with_dieft(data['performance'], test),
    lambda data, test: diefpy.plot_continuous_efficiency_with_diefk(data['efficiency'], test),
], ids=['dieft', 'diefk', 'diefk2', 'plot_answer_trace', 'plot_performance', 'plot_continuous_efficiency'])
def test_unknown_test_raises_helpful_error(call, traces, actual_performance_metrics, actual_continuous_efficiency):
    data = {'traces': traces, 'performance': actual_performance_metrics, 'efficiency': actual_continuous_efficiency}
    with pytest.raises(ValueError, match=r"Test 'Q99.rq' not found\. Available tests: Q9\.rq, Q14\.rq"):
        call(data, 'Q99.rq')


def test_unknown_test_does_not_leave_figure_open(traces):
    import matplotlib.pyplot as plt
    figures_before = plt.get_fignums()
    with pytest.raises(ValueError):
        diefpy.plot_answer_trace(traces, 'Q99.rq')
    assert plt.get_fignums() == figures_before


def test_performance_of_approaches_with_dieft_test_missing_in_traces(traces, metrics):
    traces_without_q14 = traces[traces['test'] != 'Q14.rq']
    with pytest.raises(ValueError, match=r"Test 'Q14\.rq' not found\. Available tests: Q9\.rq"):
        diefpy.performance_of_approaches_with_dieft(traces_without_q14, metrics)


def test_unknown_test_message_lists_at_most_ten_tests(traces):
    tests = [f'Q{i}' for i in range(1, 26)]
    data = np.array([(t, 'A', 1, 0.1) for t in tests], dtype=traces.dtype)
    with pytest.raises(ValueError) as excinfo:
        diefpy.dieft(data, 'unknown')
    message = str(excinfo.value)
    assert 'Q1, Q2, Q3, Q4, Q5, Q6, Q7, Q8, Q9, Q10, ... (25 tests in total)' in message
    assert 'Q11' not in message


def _same(a, b):
    return a.dtype == b.dtype and bool((a == b).all())


def test_default_arguments_can_be_passed_as_none(traces):
    assert _same(diefpy.dieft(traces, 'Q9.rq'), diefpy.dieft(traces, 'Q9.rq', None))
    assert _same(diefpy.diefk(traces, 'Q9.rq'), diefpy.diefk(traces, 'Q9.rq', None))
    assert _same(diefpy.diefk2(traces, 'Q9.rq'), diefpy.diefk2(traces, 'Q9.rq', None))
    # By default and for kp=1.0, diefk2 behaves the same as diefk.
    assert _same(diefpy.diefk2(traces, 'Q9.rq'), diefpy.diefk(traces, 'Q9.rq'))
    assert _same(diefpy.diefk2(traces, 'Q9.rq', 1.0), diefpy.diefk(traces, 'Q9.rq'))


@pytest.mark.parametrize('function,name,minus_one', [
    (diefpy.dieft, 't', -1), (diefpy.dieft, 't', -1.0),
    (diefpy.diefk, 'k', -1), (diefpy.diefk, 'k', -1.0),
    (diefpy.diefk2, 'kp', -1), (diefpy.diefk2, 'kp', -1.0),
])
def test_minus_one_is_deprecated_but_still_selects_the_default(function, name, minus_one, traces):
    expected = function(traces, 'Q9.rq')
    with pytest.warns(DeprecationWarning, match=rf'Passing {name}=-1 .* {name}=None') as record:
        actual = function(traces, 'Q9.rq', minus_one)
    assert _same(actual, expected)
    assert len(record) == 1
    assert pathlib.Path(record[0].filename).samefile(__file__)  # the warning points to the caller


def test_valid_arguments_do_not_warn(traces):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        diefpy.dieft(traces, 'Q9.rq')
        diefpy.dieft(traces, 'Q9.rq', None)
        diefpy.dieft(traces, 'Q9.rq', 7.5)
        diefpy.diefk(traces, 'Q9.rq')
        diefpy.diefk(traces, 'Q9.rq', 1000)
        diefpy.diefk2(traces, 'Q9.rq')
        diefpy.diefk2(traces, 'Q9.rq', 0.25)
        diefpy.continuous_efficiency_with_diefk(traces)


@pytest.mark.parametrize('function,kwargs,message', [
    (diefpy.dieft, {'t': -2}, r'^t must not be negative, but is -2\.$'),
    (diefpy.dieft, {'t': -0.5}, r'^t must not be negative'),
    (diefpy.dieft, {'t': float('nan')}, r'^t must not be negative'),
    (diefpy.diefk, {'k': 0}, r'^k must be at least 1, but is 0\.$'),
    (diefpy.diefk, {'k': -5}, r'^k must be at least 1'),
    (diefpy.diefk, {'k': 0.5}, r'^k must be at least 1'),
    (diefpy.diefk, {'k': float('nan')}, r'^k must be at least 1'),
    (diefpy.diefk2, {'kp': 0}, r'^kp must be greater than 0 and at most 1, but is 0\.$'),
    (diefpy.diefk2, {'kp': -0.5}, r'^kp must be greater than 0 and at most 1'),
    (diefpy.diefk2, {'kp': -5}, r'^kp must be greater than 0 and at most 1'),  # was the default before
    (diefpy.diefk2, {'kp': 1.5}, r'^kp must be greater than 0 and at most 1, but is 1\.5\.$'),
    (diefpy.diefk2, {'kp': 1.0000001}, r'^kp must be greater than 0 and at most 1'),
    (diefpy.diefk2, {'kp': float('nan')}, r'^kp must be greater than 0 and at most 1'),
])
def test_invalid_arguments_raise_value_error(function, kwargs, message, traces):
    with warnings.catch_warnings():
        warnings.simplefilter('error')  # not a deprecation case
        with pytest.raises(ValueError, match=message):
            function(traces, 'Q9.rq', **kwargs)


def test_boundary_values_are_valid(traces):
    # No time has elapsed or only one answer is considered: there is no area under the curve.
    assert (diefpy.dieft(traces, 'Q9.rq', 0)['dieft'] == 0).all()
    assert (diefpy.diefk(traces, 'Q9.rq', 1)['diefk'] == 0).all()
    assert _same(diefpy.diefk2(traces, 'Q9.rq', 1.0), diefpy.diefk(traces, 'Q9.rq'))
    # A few answers and a small kp yield fewer than two answers and, hence, zero without an error.
    assert (diefpy.diefk2(traces, 'Q14.rq', 0.25)['diefk'] == 0).all()


def test_diefk_rounds_the_number_of_answers_down(traces):
    n = min(np.count_nonzero((traces['test'] == 'Q9.rq') & (traces['approach'] == a)) for a in np.unique(traces['approach']))
    assert n % 2 == 1  # kp * n = 0.5 * n is not an integer
    k = int(n * 0.5)
    expected = diefpy.diefk(traces, 'Q9.rq', k)
    assert _same(diefpy.diefk2(traces, 'Q9.rq', 0.5), expected)
    assert _same(diefpy.diefk(traces, 'Q9.rq', k + 0.5), expected)
    assert not _same(diefpy.diefk(traces, 'Q9.rq', k + 1), expected)


def _with_many_tests(data, n):
    """Repeats the entries of Q9.rq under n different test names."""
    base = data[data['test'] == 'Q9.rq']
    dtype = [(name, 'U8' if name == 'test' else data.dtype[name]) for name in data.dtype.names]
    parts = []
    for i in range(n):
        part = np.empty(len(base), dtype=dtype)
        for name in data.dtype.names:
            part[name] = base[name]
        part['test'] = f'Q{i}'
        parts.append(part)
    return np.concatenate(parts)


# The plot functions, each called with the sample data; plot_all_* return lists of figures.
PLOT_FUNCTIONS = {
    'answer_trace': lambda d: diefpy.plot_answer_trace(d['traces'], 'Q9.rq'),
    'execution_time': lambda d: diefpy.plot_execution_time(d['metrics']),
    'performance': lambda d: diefpy.plot_performance_of_approaches_with_dieft(d['performance'], 'Q9.rq'),
    'continuous_efficiency': lambda d: diefpy.plot_continuous_efficiency_with_diefk(d['efficiency'], 'Q9.rq'),
    'all_answer_traces': lambda d: diefpy.plot_all_answer_traces(d['traces']),
    'all_performance': lambda d: diefpy.plot_all_performance_of_approaches_with_dieft(d['performance']),
    'all_continuous_efficiency': lambda d: diefpy.plot_all_continuous_efficiency_with_diefk(d['efficiency']),
}


@pytest.fixture
def plot_data(traces, metrics, actual_performance_metrics, actual_continuous_efficiency):
    return {'traces': traces, 'metrics': metrics,
            'performance': actual_performance_metrics, 'efficiency': actual_continuous_efficiency}


def _as_list(result):
    return result if isinstance(result, list) else [result]


@pytest.mark.parametrize('name', PLOT_FUNCTIONS)
def test_plots_do_not_use_pyplot(name, plot_data):
    import matplotlib.pyplot as plt
    other = plt.figure()  # an unrelated figure, which is the current figure of pyplot
    other_ax = other.add_subplot()
    figures_before = plt.get_fignums()

    figures = _as_list(PLOT_FUNCTIONS[name](plot_data))

    assert figures and all(figure.canvas.manager is None for figure in figures)  # not managed by pyplot
    assert plt.get_fignums() == figures_before  # nothing was registered and, hence, nothing has to be closed
    assert plt.gcf() is other  # the global state of pyplot was not touched ...
    assert not other_ax.lines and not other_ax.patches and not other_ax.texts  # ... and nothing was drawn to it
    assert other_ax.get_title() == '' and other_ax.get_xlabel() == '' and other_ax.get_ylabel() == ''


@pytest.mark.parametrize('image_format,signature', [('png', b'\x89PNG'), ('pdf', b'%PDF'), ('svg', b'<?xml')])
@pytest.mark.parametrize('name', ['answer_trace', 'execution_time', 'performance', 'continuous_efficiency'])
def test_plots_can_be_saved(name, image_format, signature, plot_data):
    buffer = io.BytesIO()
    PLOT_FUNCTIONS[name](plot_data).savefig(buffer, format=image_format)
    assert buffer.getvalue().startswith(signature) and len(buffer.getvalue()) > 1000


def test_figure_sizes_are_fixed(plot_data, traces, metrics):
    # The sizes are chosen such that the plots align nicely in a paper. They must not change by accident.
    assert tuple(PLOT_FUNCTIONS['answer_trace'](plot_data).get_size_inches()) == (10, 6)
    assert PLOT_FUNCTIONS['answer_trace'](plot_data).dpi == 100
    assert tuple(PLOT_FUNCTIONS['performance'](plot_data).get_size_inches()) == (6, 6)
    assert tuple(PLOT_FUNCTIONS['continuous_efficiency'](plot_data).get_size_inches()) == (6, 6)
    # The width of the bar chart is 0.95 inches per test, but not less than for three tests.
    for number_of_tests in (1, 2, 3, 4, 25):
        figure = diefpy.plot_execution_time(_with_many_tests(metrics, number_of_tests))
        assert tuple(figure.get_size_inches()) == pytest.approx((0.95 * max(number_of_tests, 3), 5))
        assert figure.dpi == 100
    for figure in diefpy.plot_all_answer_traces(traces) + [PLOT_FUNCTIONS['all_performance'](plot_data)[0]]:
        assert tuple(figure.get_size_inches()) in ((10, 6), (6, 6))


def _legend_is_inside_the_figure(figure):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(figure).draw()
    return figure.axes[0].get_legend().get_window_extent().x1 <= figure.bbox.x1 + 0.5


@pytest.mark.parametrize('number_of_tests', [1, 2, 3, 4])
def test_bar_chart_for_few_tests_has_room_for_the_legend(number_of_tests, metrics):
    with warnings.catch_warnings():
        warnings.simplefilter('error')  # e.g., "Tight layout not applied"
        figure = diefpy.plot_execution_time(_with_many_tests(metrics, number_of_tests))
    assert _legend_is_inside_the_figure(figure)


def _metrics_with_long_names(number_of_tests):
    names = ['nLDE not adaptive (baseline version)', 'nLDE random (baseline version)',
             'nLDE selective (proposed version)']
    dtype = [('test', 'U8'), ('approach', 'U60'), ('tfft', float), ('totaltime', float), ('comp', int)]
    return np.array([(f'Q{t + 1}', name, 0.3, 5.0 + i + t, 100)
                     for t in range(number_of_tests) for i, name in enumerate(names)], dtype=dtype)


def test_bar_chart_with_very_long_approach_names_needs_a_wider_figure():
    # This is documented at plot_execution_time(): the minimum width is not enough for names of about 20 characters or
    # more. The documented solution is a wider figure, whose axes are passed with ax.
    metrics = _metrics_with_long_names(2)
    with pytest.warns(UserWarning, match='Tight layout not applied'):
        figure = diefpy.plot_execution_time(metrics)
    assert not _legend_is_inside_the_figure(figure)

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        wide_figure = Figure(figsize=(8, 5))
        diefpy.plot_execution_time(metrics, ax=wide_figure.add_subplot())
        wide_figure.tight_layout()
    assert _legend_is_inside_the_figure(wide_figure)


@pytest.mark.parametrize('name', ['all_answer_traces', 'all_performance', 'all_continuous_efficiency'])
def test_plot_all_figures_are_released_and_never_warn(name, traces, metrics):
    import matplotlib.pyplot as plt
    many_traces, many_metrics = _with_many_tests(traces, 25), _with_many_tests(metrics, 25)
    data = {'traces': many_traces, 'metrics': many_metrics,
            'performance': diefpy.performance_of_approaches_with_dieft(many_traces, many_metrics),
            'efficiency': diefpy.continuous_efficiency_with_diefk(many_traces)}
    figures_before = plt.get_fignums()

    with warnings.catch_warnings():
        warnings.simplefilter('error')  # e.g., "More than 20 figures have been opened"
        figures = PLOT_FUNCTIONS[name](data)
    references = [weakref.ref(figure) for figure in figures]

    assert len(figures) == 25 and plt.get_fignums() == figures_before
    del figures
    gc.collect()
    assert all(reference() is None for reference in references)  # nothing keeps the figures alive


@pytest.mark.parametrize('name', ['answer_trace', 'execution_time', 'performance', 'continuous_efficiency'])
def test_plots_are_displayed_as_images_in_notebooks(name, plot_data):
    # IPython displays objects with _repr_png_, which makes the figures independent of the active matplotlib backend.
    figure = PLOT_FUNCTIONS[name](plot_data)
    assert isinstance(figure, Figure)
    png = figure._repr_png_()
    assert png.startswith(b'\x89PNG') and len(png) > 1000


def test_show_explains_how_to_save_or_display_the_figure(plot_data):
    figure = PLOT_FUNCTIONS['execution_time'](plot_data)
    with pytest.raises(AttributeError, match=r'not managed by pyplot.*savefig.*display\(fig\)'):
        figure.show(warn=False)


@pytest.mark.parametrize('name,spoke_labels', [
    ('performance', ['(TFFT)^-1', '(ET)^-1       ', 'Comp', 'T', '     dief@t']),
    ('continuous_efficiency', ['k=25%', 'k=50%      ', 'k=75%', '        k=100%']),
])
def test_radar_plots_spoke_labels_are_padded_on_purpose(name, spoke_labels, plot_data):
    # The labels are padded with spaces on purpose: they are moved such that they do not overlap with the plot.
    figure = PLOT_FUNCTIONS[name](plot_data)
    assert [label.get_text() for label in figure.axes[0].get_xticklabels()] == spoke_labels


@pytest.mark.parametrize('name', ['performance', 'continuous_efficiency'])
def test_radar_plots_label_the_lines_with_the_approaches(name, plot_data):
    figure = PLOT_FUNCTIONS[name](plot_data)
    assert [line.get_label() for line in figure.axes[0].lines] == _approaches(plot_data['traces'], 'Q9.rq')


def test_plot_radar_works_for_any_metrics():
    data = np.array([('T', 'A', 1.0, 2.0, 4.0), ('T', 'B', 2.0, 1.0, 2.0), ('S', 'A', 9.0, 9.0, 9.0)],
                    dtype=[('test', 'U1'), ('approach', 'U1'), ('m1', float), ('m2', float), ('m3', float)])
    figure = diefpy._plot_radar(data, 'T', diefpy.DEFAULT_COLORS, ('m1', 'm2', 'm3'), ['a', 'b', 'c'])
    lines = {line.get_label(): list(line.get_ydata()) for line in figure.axes[0].lines}
    # Each metric is normalized by its maximum over the approaches of the test; the first value closes the polygon.
    assert lines == {'A': pytest.approx([0.5, 1.0, 1.0, 0.5]), 'B': pytest.approx([1.0, 0.5, 0.5, 1.0])}
    assert [label.get_text() for label in figure.axes[0].get_xticklabels()] == ['a', 'b', 'c']
    with pytest.raises(ValueError, match="Test 'X' not found"):
        diefpy._plot_radar(data, 'X', diefpy.DEFAULT_COLORS, ('m1', 'm2', 'm3'), ['a', 'b', 'c'])


# The parameters that were renamed to use the same name for the same kind of data in all functions.
RENAMED_PARAMETERS = {
    'dieft': {'inputtrace': 'traces', 'inputtest': 'test'},
    'diefk': {'inputtrace': 'traces', 'inputtest': 'test'},
    'diefk2': {'inputtrace': 'traces', 'inputtest': 'test'},
    'plot_answer_trace': {'inputtrace': 'traces', 'inputtest': 'test'},
    'plot_all_answer_traces': {'inputtrace': 'traces'},
    'plot_performance_of_approaches_with_dieft': {'allmetrics': 'extended_metrics', 'q': 'test'},
    'plot_all_performance_of_approaches_with_dieft': {'allmetrics': 'extended_metrics'},
    'plot_continuous_efficiency_with_diefk': {'diefkDF': 'continuous_efficiency', 'q': 'test'},
    'plot_all_continuous_efficiency_with_diefk': {'diefkDF': 'continuous_efficiency'},
}


def _same_result(a, b):
    if isinstance(a, list):
        return len(a) == len(b) and all(_same_result(x, y) for x, y in zip(a, b))
    if isinstance(a, Figure):
        return a._repr_png_() == b._repr_png_()
    return _same(a, b)


def _required_arguments(function, plot_data):
    values = {'traces': plot_data['traces'], 'test': 'Q9.rq', 'extended_metrics': plot_data['performance'],
              'continuous_efficiency': plot_data['efficiency']}
    return {name: values[name] for name, parameter in inspect.signature(function).parameters.items()
            if parameter.default is inspect.Parameter.empty}


@pytest.mark.parametrize('name', RENAMED_PARAMETERS)
def test_renamed_parameters_work_with_the_new_names_without_warning(name, plot_data):
    function = getattr(diefpy, name)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        function(**_required_arguments(function, plot_data))


@pytest.mark.parametrize('name', RENAMED_PARAMETERS)
def test_renamed_parameters_still_work_with_the_old_names_but_are_deprecated(name, plot_data):
    function = getattr(diefpy, name)
    arguments = _required_arguments(function, plot_data)
    expected = function(**arguments)

    old_arguments = dict(arguments)
    for old, new in RENAMED_PARAMETERS[name].items():
        old_arguments[old] = old_arguments.pop(new)
    with pytest.warns(DeprecationWarning, match=rf'Renamed parameters of {name}\(\)') as record:
        actual = function(**old_arguments)

    assert len(record) == 1  # one warning per call, independent of the number of renamed parameters
    message = str(record[0].message)
    assert all(f"'{old}' to '{new}'" in message for old, new in RENAMED_PARAMETERS[name].items())
    assert pathlib.Path(record[0].filename).samefile(__file__)  # the warning points to the caller
    assert _same_result(actual, expected)


@pytest.mark.parametrize('name', ['dieft', 'plot_performance_of_approaches_with_dieft'])
def test_renamed_parameters_can_be_mixed_with_new_names(name, plot_data):
    function = getattr(diefpy, name)
    arguments = _required_arguments(function, plot_data)
    expected = function(**arguments)
    (old, new), = list(RENAMED_PARAMETERS[name].items())[-1:]  # rename only the last parameter
    mixed = dict(arguments)
    mixed[old] = mixed.pop(new)
    with pytest.warns(DeprecationWarning, match=rf"'{old}' to '{new}'") as record:
        actual = function(**mixed)
    assert len(record) == 1 and all(other not in str(record[0].message) for other in list(RENAMED_PARAMETERS[name])[:-1])
    assert _same_result(actual, expected)


@pytest.mark.parametrize('name', RENAMED_PARAMETERS)
def test_old_and_new_name_of_a_parameter_cannot_be_combined(name, plot_data):
    function = getattr(diefpy, name)
    arguments = _required_arguments(function, plot_data)
    old, new = next(iter(RENAMED_PARAMETERS[name].items()))
    arguments[old] = arguments[new]
    with pytest.raises(TypeError, match=rf"'{new}' and its deprecated old name '{old}'"):
        function(**arguments)


def test_public_functions_use_the_same_name_for_the_same_data():
    old_names = {old for renamed in RENAMED_PARAMETERS.values() for old in renamed}
    allowed = {'traces', 'test', 'metrics', 'extended_metrics', 'continuous_efficiency', 'colors', 't', 'k', 'kp',
               'continue_to_end', 'log_scale', 'filename', 'ax', 'fig', 'num_spokes', 'max_points'}
    functions = [function for name, function in inspect.getmembers(diefpy, inspect.isfunction)
                 if not name.startswith('_') and function.__module__ == diefpy.__name__]
    assert len(functions) == 15
    for function in functions:
        parameters = {name for name, parameter in inspect.signature(function).parameters.items()
                      if parameter.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)}
        assert not parameters & old_names, function.__name__
        assert parameters <= allowed, (function.__name__, parameters - allowed)


def test_renaming_is_documented_for_the_functions_that_were_changed():
    documentation = diefpy.dieft.__doc__
    assert 'The parameters ``inputtrace`` and ``inputtest`` were renamed to ``traces`` and ``test``.' in documentation
    assert documentation.index('.. note::') < documentation.index('**Examples**')
    assert 'The parameter ``allmetrics`` was renamed to ``extended_metrics``.' in \
        diefpy.plot_all_performance_of_approaches_with_dieft.__doc__
    assert '.. note::' not in diefpy.plot_execution_time.__doc__  # nothing was renamed


# How to draw the plots on an axes: the function and the creation of a suitable axes.
DRAW_ON_AXES = {
    'answer_trace': (lambda d, ax: diefpy.plot_answer_trace(d['traces'], 'Q9.rq', ax=ax),
                     lambda fig: fig.add_subplot()),
    'execution_time': (lambda d, ax: diefpy.plot_execution_time(d['metrics'], ax=ax),
                       lambda fig: fig.add_subplot()),
    'performance': (lambda d, ax: diefpy.plot_performance_of_approaches_with_dieft(d['performance'], 'Q9.rq', ax=ax),
                    lambda fig: diefpy.add_radar_subplot(fig, 5)),
    'continuous_efficiency': (lambda d, ax: diefpy.plot_continuous_efficiency_with_diefk(d['efficiency'], 'Q9.rq', ax=ax),
                              lambda fig: diefpy.add_radar_subplot(fig, 4)),
}


def _plot_content(ax):
    """The data of the plot on an axes: the lines, the heights of the bars, and the texts."""
    ax.figure.savefig(io.BytesIO(), format='png')  # draw the figure, matplotlib 3.5 creates the tick labels only then
    return ([line.get_xydata().tolist() for line in ax.lines],
            [patch.get_height() for patch in ax.patches if isinstance(patch, Rectangle)],
            ax.get_title(), ax.get_xlabel(), ax.get_ylabel(),
            [text.get_text() for text in ax.get_xticklabels()])


@pytest.mark.parametrize('name', DRAW_ON_AXES)
def test_plots_can_be_drawn_on_a_given_axes(name, plot_data):
    draw, create_axes = DRAW_ON_AXES[name]
    figure = Figure(figsize=(7, 3))
    ax = create_axes(figure)
    subplot_parameters = vars(figure.subplotpars).copy()

    returned = draw(plot_data, ax)

    assert returned is figure  # the figure that contains the axes
    assert tuple(figure.get_size_inches()) == (7, 3)  # size and layout are up to the caller
    assert vars(figure.subplotpars) == subplot_parameters
    assert len(figure.axes) == 1  # nothing was added
    # the same plot as the plot of the figure that is created by the function
    assert _plot_content(ax) == _plot_content(PLOT_FUNCTIONS[name](plot_data).axes[0])
    assert ax.lines or ax.patches


@pytest.mark.parametrize('name', DRAW_ON_AXES)
def test_plots_on_a_given_axes_do_not_use_pyplot(name, plot_data):
    import matplotlib.pyplot as plt
    draw, create_axes = DRAW_ON_AXES[name]
    figures_before = plt.get_fignums()
    figure = Figure()
    draw(plot_data, create_axes(figure))
    assert plt.get_fignums() == figures_before


def test_several_plots_can_be_combined_in_one_figure(plot_data):
    figure = Figure(figsize=(18, 6))
    diefpy.plot_answer_trace(plot_data['traces'], 'Q9.rq', ax=figure.add_subplot(1, 3, 1))
    diefpy.plot_performance_of_approaches_with_dieft(plot_data['performance'], 'Q9.rq',
                                                     ax=diefpy.add_radar_subplot(figure, 5, 1, 3, 2))
    diefpy.plot_continuous_efficiency_with_diefk(plot_data['efficiency'], 'Q14.rq',
                                                 ax=diefpy.add_radar_subplot(figure, 4, 1, 3, 3))

    assert [ax.get_title() for ax in figure.axes] == ['Q9.rq', 'Q9.rq', 'Q14.rq']
    assert [getattr(ax, 'num_spokes', None) for ax in figure.axes] == [None, 5, 4]
    positions = [tuple(ax.get_position().bounds) for ax in figure.axes]
    assert len(set(positions)) == 3 and positions == sorted(positions)  # next to each other
    buffer = io.BytesIO()
    figure.savefig(buffer, format='png')
    assert buffer.getvalue().startswith(b'\x89PNG')


@pytest.mark.parametrize('name,create_axes,message', [
    ('performance', lambda fig: fig.add_subplot(),
     r'ax must be a radar axes with 5 spokes.*add_radar_subplot\(fig, 5, \.\.\.\).*but it is an axes of type'),
    ('performance', lambda fig: diefpy.add_radar_subplot(fig, 4),
     r'radar axes with 5 spokes.*but it is a radar axes with 4 spokes'),
    ('continuous_efficiency', lambda fig: diefpy.add_radar_subplot(fig, 5),
     r'radar axes with 4 spokes.*but it is a radar axes with 5 spokes'),
])
def test_radar_plots_need_a_radar_axes_with_matching_spokes(name, create_axes, message, plot_data):
    draw, _ = DRAW_ON_AXES[name]
    figure = Figure()
    with pytest.raises(ValueError, match=message):
        draw(plot_data, create_axes(figure))


def test_add_radar_subplot_adds_a_radar_axes_at_the_given_position():
    figure = Figure()
    ax = diefpy.add_radar_subplot(figure, 5, 1, 2, 2, label='second')
    assert ax.num_spokes == 5 and len(ax.spoke_angles) == 5
    assert ax.get_label() == 'second'  # further arguments are passed on to add_subplot
    assert tuple(ax.get_position().bounds)[0] > 0.5  # the right one of two plots next to each other
    assert diefpy.add_radar_subplot(figure, 4).num_spokes == 4


@pytest.mark.parametrize('num_spokes', [-1, 0, 2])
def test_add_radar_subplot_needs_at_least_three_spokes(num_spokes):
    with pytest.raises(ValueError, match=rf'at least 3 spokes, but num_spokes is {num_spokes}'):
        diefpy.add_radar_subplot(Figure(), num_spokes)


def test_radar_axes_with_different_numbers_of_spokes_can_be_used_in_one_figure(plot_data):
    # creating an axes with another number of spokes must not change the axes that were created before
    figure = Figure(figsize=(12, 6))
    ax5 = diefpy.add_radar_subplot(figure, 5, 1, 2, 1)
    ax4 = diefpy.add_radar_subplot(figure, 4, 1, 2, 2)
    diefpy.plot_continuous_efficiency_with_diefk(plot_data['efficiency'], 'Q9.rq', ax=ax4)
    diefpy.plot_performance_of_approaches_with_dieft(plot_data['performance'], 'Q9.rq', ax=ax5)
    assert [len(ax.lines[0].get_xdata()) for ax in (ax5, ax4)] == [6, 5]  # the polygons are closed


def test_plots_can_be_drawn_in_subfigures(plot_data):
    figure = Figure(figsize=(10, 5))
    left, right = figure.subfigures(1, 2)
    returned = diefpy.plot_answer_trace(plot_data['traces'], 'Q9.rq', ax=left.subplots())
    assert returned is figure  # the figure and not the subfigure
    ax = diefpy.add_radar_subplot(right, 5)
    assert diefpy.plot_performance_of_approaches_with_dieft(plot_data['performance'], 'Q9.rq', ax=ax) is figure
    buffer = io.BytesIO()
    figure.savefig(buffer, format='png')
    assert len(buffer.getvalue()) > 1000


def test_plots_can_be_drawn_on_the_axes_of_pyplot(plot_data):
    import matplotlib.pyplot as plt
    figure, ax = plt.subplots()
    assert diefpy.plot_answer_trace(plot_data['traces'], 'Q9.rq', ax=ax) is figure
    assert plt.fignum_exists(figure.number)  # the figure is still managed by pyplot


def test_plots_on_a_given_axes_still_check_the_test(plot_data):
    figure = Figure()
    with pytest.raises(ValueError, match="Test 'Q99' not found"):
        diefpy.plot_answer_trace(plot_data['traces'], 'Q99', ax=figure.add_subplot())
    assert not figure.axes[0].lines  # nothing was drawn


# --- comparison with straightforward implementations that process one test and approach at a time ---

def _random_traces(seed, tests=4, approaches=3):
    """Random answer traces with ties, traces that start with the answer 0, missing approaches, and mixed rows."""
    rng = np.random.default_rng(seed)
    groups = []
    for t in range(tests):
        for a in range(approaches):
            if rng.random() < 0.15:
                continue  # the approach does not occur in this test
            n = int(rng.integers(1, 30))
            times = np.sort(rng.integers(0, 20, n) * 0.5)
            start = int(rng.integers(0, 2))
            groups.append([(f'Q{t}', f'A{a}', start + i, times[i]) for i in range(n)])
    rows = []
    while groups:  # interleave the rows of the groups, the order within each group stays
        i = int(rng.integers(0, len(groups)))
        rows.append(groups[i].pop(0))
        if not groups[i]:
            groups.pop(i)
    return np.array(rows, dtype=[('test', 'U4'), ('approach', 'U4'), ('answer', 'i8'), ('time', 'f8')])


def _area(answers, times):
    return sum((times[i + 1] - times[i]) * (answers[i] + answers[i + 1]) / 2 for i in range(len(times) - 1))


def _reference_dieft(traces, test, approach, t, continue_to_end):
    results = traces[traces['test'] == test]
    if t is None:
        t = results['time'].max()
    sub = results[(results['approach'] == approach) & (results['time'] <= t)]
    answers, times = sub['answer'].tolist(), sub['time'].tolist()
    if continue_to_end and not (len(sub) == 1 and answers[0] == 0):
        answers, times = answers + [len(sub)], times + [t]
    return _area(answers, times)


def _reference_diefk(traces, test, approach, k):
    results = traces[traces['test'] == test]
    if k is None:
        k = min(np.count_nonzero(results['approach'] == a) for a in np.unique(results['approach']))
    sub = results[(results['approach'] == approach) & (results['answer'] <= k)]
    return _area(sub['answer'].tolist(), sub['time'].tolist())


@pytest.mark.parametrize('seed', range(8))
@pytest.mark.parametrize('continue_to_end', [True, False])
@pytest.mark.parametrize('t', [None, 0.0, 3.25, 7.0, 100.0])
def test_dieft_is_the_same_as_the_one_of_each_approach_alone(seed, continue_to_end, t):
    traces = _random_traces(seed)
    for test in np.unique(traces['test']):
        actual = diefpy.dieft(traces, test, t, continue_to_end)
        assert actual['approach'].tolist() == np.unique(traces['approach'][traces['test'] == test]).tolist()
        assert (actual['test'] == test).all()
        expected = [_reference_dieft(traces, test, a, t, continue_to_end) for a in actual['approach']]
        assert actual['dieft'].tolist() == pytest.approx(expected, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize('seed', range(8))
@pytest.mark.parametrize('k', [None, 1, 2, 5, 12.5, 1000])
def test_diefk_is_the_same_as_the_one_of_each_approach_alone(seed, k):
    traces = _random_traces(seed)
    for test in np.unique(traces['test']):
        actual = diefpy.diefk(traces, test, k)
        expected = [_reference_diefk(traces, test, a, k) for a in actual['approach']]
        assert actual['diefk'].tolist() == pytest.approx(expected, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize('seed', range(8))
@pytest.mark.parametrize('kp', [None, 0.1, 0.25, 0.5, 0.75, 1.0])
def test_diefk2_is_the_same_as_diefk_with_the_corresponding_number_of_answers(seed, kp):
    traces = _random_traces(seed)
    for test in np.unique(traces['test']):
        results = traces[traces['test'] == test]
        minimum = min(np.count_nonzero(results['approach'] == a) for a in np.unique(results['approach']))
        k = minimum if kp is None else int(np.floor(minimum * kp))
        actual = diefpy.diefk2(traces, test, kp)
        expected = [_reference_diefk(traces, test, a, k) for a in actual['approach']]
        assert actual['diefk'].tolist() == pytest.approx(expected, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize('continue_to_end', [True, False])
def test_the_groups_of_all_tests_give_the_same_dieft_as_the_tests_alone(continue_to_end):
    traces = _random_traces(3, tests=12)
    actual = diefpy._Groups(traces).dieft(None, continue_to_end)
    expected = np.concatenate([diefpy.dieft(traces, t, continue_to_end=continue_to_end) for t in np.unique(traces['test'])])
    assert actual['test'].tolist() == expected['test'].tolist()
    assert actual['approach'].tolist() == expected['approach'].tolist()
    assert actual['dieft'].tolist() == pytest.approx(expected['dieft'].tolist(), rel=1e-9, abs=1e-9)


def test_dieft_of_a_trace_with_only_the_answer_zero_is_zero():
    traces = np.array([('Q', 'A', 0, 0.0), ('Q', 'B', 1, 1.0), ('Q', 'B', 2, 2.0)],
                      dtype=[('test', 'U1'), ('approach', 'U1'), ('answer', 'i8'), ('time', 'f8')])
    # B: (1 + 2) / 2 * (2 - 1) until its last answer, and (2 + 2) / 2 * (5 - 2) from there until t = 5
    assert diefpy.dieft(traces, 'Q')['dieft'].tolist() == [0.0, 1.5]
    assert diefpy.dieft(traces, 'Q', 5.0)['dieft'].tolist() == [0.0, 7.5]


def test_the_results_keep_the_dtype_of_the_text_columns():
    traces = np.array([('Q', 'A', 1, 0.5), ('Q', 'A', 2, 1.0)],
                      dtype=[('test', 'U30'), ('approach', 'U20'), ('answer', 'i8'), ('time', 'f8')])
    for result in (diefpy.dieft(traces, 'Q'), diefpy.diefk(traces, 'Q')):
        assert result.dtype['test'] == np.dtype('U30')
        assert result.dtype['approach'] == np.dtype('U20')


def _random_metrics(traces, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for test, approach in sorted({(t, a) for t, a in zip(traces['test'].tolist(), traces['approach'].tolist())}):
        rows.append((test, approach, rng.random() + 0.01, rng.random() * 50 + 1, int(rng.integers(1, 100))))
        if rng.random() < 0.2:
            rows.append((test, approach, 9.0, 9.0, 9))  # a second entry of the pair is ignored
    rows.append(('Q0', 'Zextra', 1.0, 2.0, 3))  # an approach that has no answer trace in the test is skipped
    return np.array(rows, dtype=[('test', 'U8'), ('approach', 'U8'), ('tfft', 'f8'), ('totaltime', 'f8'), ('comp', 'i8')])


@pytest.mark.parametrize('seed', range(6))
@pytest.mark.parametrize('continue_to_end', [True, False])
def test_performance_of_approaches_with_dieft_is_the_same_as_the_one_of_each_test_alone(seed, continue_to_end):
    traces = _random_traces(seed, tests=6, approaches=4)
    metrics = _random_metrics(traces, seed)
    actual = diefpy.performance_of_approaches_with_dieft(traces, metrics, continue_to_end)

    expected = []
    for test in np.unique(metrics['test']):
        dieft = diefpy.dieft(traces, test, continue_to_end=continue_to_end)
        for approach in np.unique(metrics['approach']):
            if approach not in dieft['approach']:
                continue
            row = metrics[(metrics['test'] == test) & (metrics['approach'] == approach)][0]
            expected.append((test, approach, row['tfft'], row['totaltime'], row['comp'],
                             row['comp'] / row['totaltime'], 1 / row['tfft'], 1 / row['totaltime'],
                             dieft[dieft['approach'] == approach]['dieft'][0]))
    assert actual.dtype.names == ('test', 'approach', 'tfft', 'totaltime', 'comp', 'throughput', 'invtfft',
                                  'invtotaltime', 'dieft')
    assert len(actual) == len(expected) > 0
    for row, reference in zip(actual.tolist(), expected):
        assert row[:2] == reference[:2]
        assert row[2:] == pytest.approx(reference[2:], rel=1e-9, abs=1e-9)


def test_performance_of_approaches_with_dieft_only_uses_the_tests_of_the_metrics():
    traces = _random_traces(1, tests=6, approaches=3)
    metrics = _random_metrics(traces, 1)
    only_two = metrics[np.isin(metrics['test'], ['Q1', 'Q3'])]
    actual = diefpy.performance_of_approaches_with_dieft(traces, only_two)
    assert np.unique(actual['test']).tolist() == ['Q1', 'Q3']
    # the point in time until dieft is computed is the end of the slowest approach of the test, not of all tests
    for test in ('Q1', 'Q3'):
        alone = diefpy.dieft(traces, test)
        assert actual[actual['test'] == test]['dieft'].tolist() == pytest.approx(alone['dieft'].tolist())


def test_performance_of_approaches_with_dieft_raises_value_error_for_a_test_that_is_not_in_the_traces():
    traces = _random_traces(1, tests=3, approaches=3)
    metrics = np.array([('Q1', 'A0', 0.1, 1.0, 5), ('Qx', 'A0', 0.1, 1.0, 5)],
                       dtype=[('test', 'U8'), ('approach', 'U8'), ('tfft', 'f8'), ('totaltime', 'f8'), ('comp', 'i8')])
    with pytest.raises(ValueError, match="Test 'Qx' not found"):
        diefpy.performance_of_approaches_with_dieft(traces, metrics)


@pytest.mark.parametrize('seed', range(6))
def test_continuous_efficiency_with_diefk_is_the_same_as_the_one_of_each_test_alone(seed):
    traces = _random_traces(seed, tests=6, approaches=4)
    actual = diefpy.continuous_efficiency_with_diefk(traces)

    expected = []
    for test in np.unique(traces['test']):
        parts = [diefpy.diefk2(traces, test, kp) for kp in (0.25, 0.5, 0.75, 1.0)]
        for index, approach in enumerate(parts[0]['approach']):
            expected.append((test, approach, *[part['diefk'][index] for part in parts]))
    assert actual.dtype.names == ('test', 'approach', 'diefk25', 'diefk50', 'diefk75', 'diefk100')
    assert len(actual) == len(expected) > 0
    for row, reference in zip(actual.tolist(), expected):
        assert row[:2] == reference[:2]
        assert row[2:] == pytest.approx(reference[2:], rel=1e-9, abs=1e-9)


def test_continuous_efficiency_with_diefk_of_an_empty_trace_is_empty():
    empty = np.empty(0, dtype=[('test', 'U2'), ('approach', 'U2'), ('answer', 'i8'), ('time', 'f8')])
    assert len(diefpy.continuous_efficiency_with_diefk(empty)) == 0


# --- plotting traces with many answers ---

def _long_traces(n=30_000):
    rng = np.random.default_rng(0)
    traces = np.empty(2 * n, dtype=[('test', 'U2'), ('approach', 'U2'), ('answer', 'i8'), ('time', 'f8')])
    traces['test'] = 'Q1'
    traces['approach'] = np.repeat(['A', 'B'], n)
    traces['answer'] = np.tile(np.arange(1, n + 1), 2)
    traces['time'] = np.concatenate([np.sort(rng.random(n)) for _ in range(2)])
    return traces


def test_plot_answer_trace_draws_all_answers_by_default():
    traces = _long_traces(1000)
    fig = diefpy.plot_answer_trace(traces, 'Q1')
    assert [len(line.get_xdata()) for line in fig.axes[0].lines] == [1000, 1000]


def test_plot_answer_trace_draws_at_most_max_points_answers_including_the_first_and_the_last():
    traces = _long_traces(30_000)
    fig = diefpy.plot_answer_trace(traces, 'Q1', max_points=500)
    for line, approach in zip(fig.axes[0].lines, ['A', 'B']):
        answers, times = line.get_ydata(), line.get_xdata()
        everything = traces[traces['approach'] == approach]
        assert 400 < len(answers) <= 500
        assert (answers[0], times[0]) == (everything['answer'][0], everything['time'][0])
        assert (answers[-1], times[-1]) == (everything['answer'][-1], everything['time'][-1])
        assert (np.diff(answers) > 0).all()  # evenly spaced, in the order of the trace
        assert np.diff(answers).max() - np.diff(answers).min() <= 1


def test_plot_answer_trace_keeps_all_answers_of_approaches_with_not_more_than_max_points():
    traces = _long_traces(300)
    fig = diefpy.plot_answer_trace(traces, 'Q1', max_points=300)
    assert [len(line.get_xdata()) for line in fig.axes[0].lines] == [300, 300]


def test_downsampling_does_not_change_the_metrics():
    traces = _long_traces(2000)
    before = diefpy.dieft(traces, 'Q1')
    diefpy.plot_answer_trace(traces, 'Q1', max_points=10)
    assert _same(before, diefpy.dieft(traces, 'Q1'))


@pytest.mark.parametrize('max_points', [1, 0, -5])
def test_plot_functions_raise_value_error_for_max_points_below_two(max_points):
    traces = _long_traces(10)
    with pytest.raises(ValueError, match='max_points must be at least 2'):
        diefpy.plot_answer_trace(traces, 'Q1', max_points=max_points)
    with pytest.raises(ValueError, match='max_points must be at least 2'):
        diefpy.plot_all_answer_traces(traces, max_points=max_points)


def test_plot_all_answer_traces_passes_max_points_on():
    figures = diefpy.plot_all_answer_traces(_long_traces(1000), max_points=100)
    assert len(figures) == 1
    assert all(len(line.get_xdata()) <= 100 for line in figures[0].axes[0].lines)


def test_markers_of_many_answers_are_rasterized_and_of_few_answers_are_not():
    many = diefpy.plot_answer_trace(_long_traces(diefpy.RASTERIZE_ABOVE + 1), 'Q1')
    few = diefpy.plot_answer_trace(_long_traces(100), 'Q1')
    assert all(line.get_rasterized() for line in many.axes[0].lines)
    assert not any(line.get_rasterized() for line in few.axes[0].lines)
    capped = diefpy.plot_answer_trace(_long_traces(diefpy.RASTERIZE_ABOVE + 1), 'Q1', max_points=1000)
    assert not any(line.get_rasterized() for line in capped.axes[0].lines)
