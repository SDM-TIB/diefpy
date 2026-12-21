************
Introduction
************

diefpy is a Python package for computing the diefficiency metrics **dief@t** and **dief@k**.

The metrics **dief@t** and **dief@k** allow for measuring the diefficiency during
an elapsed time period *t* or while *k* answers are produced, respectively.
**dief@t** and **dief@k** rely on the computation of the area under the curve (AUC) of
answer traces, and thus capturing the answer rate concentration over a time interval.

This library is a fork of the uncompleted Python 2 project by Maribel Acosta
(`GitHub <https://github.com/maribelacosta/diefpy>`__) and provides a completed Python 3 version.

Description
===========

.. figure:: _images/diefpy-overview.png
   :scale: 90%
   :alt: Overview of Result Plots
   :align: center

   Fig. 1: Overview of Result Plots.

Fig. 1 gives an overview of the result plots that can be produced using the package.
Firstly, the overall *Execution Time* for all the tests and approaches (NotAdaptive, Random and Selective) in the metrics
data can be created as a bar plot.
For evaluating the input tests an answer trace of each approach (NotAdaptive, Random and Selective) can be created which shows how many answers were produced.
Finally, two Radar Plots can be created. The Radar Plot on the left compares **dief@t** with other benchmark metrics in a specific test. The other benchmark metrics being conventional metrics like *total execution time*, *time for the first tuple*, *throughput*, and *number of answers produced*.
The Radar Plot on the right compares **dief@k** at different answer completeness percentages in a specific test by measuring the continuous efficiency of approaches when producing
the first 25%, 50%, 75%, and 100% of the answers.

Installation
============

.. NOTE::
   You most likely want to install diefpy into a virtual environment for the experiments you were running.

You can build and install diefpy from source

.. code::

   git clone git@github.com:SDM-TIB/diefpy.git
   cd diefpy
   python -m pip install -e .

or downloading it from PyPI:

.. code::

   python -m pip install diefpy


Working with Large Traces
=========================

Answer traces can contain millions of rows. The following hints help to keep the run time and the memory usage low:

* :func:`~diefpy.dief.load_trace` and :func:`~diefpy.dief.load_metrics` parse the CSV files with
  :func:`numpy.loadtxt` and read only the columns that are needed. Text columns are stored with the smallest string
  width that fits. Loading 900,000 rows takes about half a second and needs about a quarter of the memory
  that the previous implementation based on :func:`numpy.genfromtxt` needed (measured on a synthetic trace).
* Files that do not have the documented types, e.g., an *answer* column with decimal numbers, are still accepted.
  They are read with the slower :func:`numpy.genfromtxt`, which infers the type of each column.
  Write integers for the columns *answer* and *comp* to benefit from the fast path.
* :func:`~diefpy.dief.dieft`, :func:`~diefpy.dief.diefk`, and :func:`~diefpy.dief.diefk2` determine the rows of each
  approach once and compute the areas under the curve of all approaches with vectorized operations on chunks of rows.
  Their run time therefore hardly depends on the number of approaches that are compared. If the rows of the answer
  trace are sorted by test and approach, as in a file that was written one test and approach after the other,
  the rows are not copied for sorting.
* :func:`~diefpy.dief.performance_of_approaches_with_dieft` and
  :func:`~diefpy.dief.continuous_efficiency_with_diefk` process all tests at once instead of calling
  :func:`~diefpy.dief.dieft`, :func:`~diefpy.dief.diefk`, or :func:`~diefpy.dief.diefk2` for each test.
  Their run time grows with the number of rows, not with the number of tests (for 900,000 rows in 3,000 tests,
  21 s before and 0.35 s now). They need about 70 bytes of memory per row of the answer trace while they run.
  If the memory is the limit, call them for batches of tests and concatenate the results, e.g., with
  ``traces[np.isin(traces['test'], batch)]`` (and the same selection of *metrics* for the first function).
* :func:`~diefpy.dief.plot_answer_trace` and :func:`~diefpy.dief.plot_all_answer_traces` draw one marker per answer.
  For traces with millions of answers, pass ``max_points`` to draw only evenly spaced answers (the first and the last
  one are always drawn), e.g., ``diefpy.plot_answer_trace(traces, "Q9.sparql", max_points=2000)``. The metrics are
  not affected. Independent of ``max_points``, the markers of an approach with more than
  :data:`~diefpy.dief.RASTERIZE_ABOVE` answers are drawn as a raster graphic, which keeps PDF and SVG files small
  (100,000 answers per approach: 1.1 MB instead of 0.02 MB as PDF, 18 MB instead of 0.03 MB as SVG).
