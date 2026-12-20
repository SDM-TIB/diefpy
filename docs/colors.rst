**************
Color Palettes
**************

The plot functions of diefpy use colors to distinguish the approaches.
Many people have a color vision deficiency; for example, up to 8% of men of Northern European ancestry are
red-green color blind :cite:p:`wong`.
Therefore, the default colors of diefpy are taken from a palette that was designed to be color-blind safe.

Available Palettes
==================

.. list-table::
   :header-rows: 1
   :widths: 24 12 10 54

   * - Palette
     - Name
     - Colors
     - Hex codes
   * - ``diefpy.TOL_HIGH_CONTRAST`` (default)
     - ``tol_high_contrast``
     - 3
     - ``#DDAA33`` (yellow), ``#BB5566`` (red), ``#004488`` (blue)
   * - ``diefpy.TOL_BRIGHT``
     - ``tol_bright``
     - 7
     - ``#4477AA``, ``#EE6677``, ``#228833``, ``#CCBB44``, ``#66CCEE``, ``#AA3377``, ``#BBBBBB``
   * - ``diefpy.OKABE_ITO``
     - ``okabe_ito``
     - 8
     - ``#E69F00``, ``#56B4E9``, ``#009E73``, ``#F0E442``, ``#0072B2``, ``#D55E00``, ``#CC79A7``, ``#000000``

The *high-contrast* and *bright* palettes were proposed by Paul Tol :cite:p:`tol` (`Colour Schemes
<https://sronpersonalpages.nl/~pault/data/colourschemes.pdf>`__).
The *Okabe-Ito* palette was proposed by Masataka Okabe and Kei Ito :cite:p:`okabe_ito` (`Color Universal Design
<https://jfly.uni-koeln.de/color/>`__) and is also recommended by Bang Wong :cite:p:`wong`
(`Points of view: Color blindness <https://doi.org/10.1038/nmeth.1618>`__).
The palettes are available as tuples of hex codes. The read-only mapping ``diefpy.PALETTES`` provides them by name.
The plot functions also accept the name of a palette instead of the palette itself.

Choosing a Palette
==================

By default, diefpy uses the high-contrast palette, which has exactly as many colors as the plots of the examples
have approaches. The colors of this palette also differ clearly in lightness, so they remain distinguishable if
a figure is printed in grayscale. If you compare more than three approaches, use the bright or the Okabe-Ito palette.
Some colors of these two palettes have a similar lightness. Consider using different markers or line styles in
addition to the colors if the figures may be printed in grayscale.

If a palette has more colors than there are approaches, the first colors are used. If it has fewer colors, the
colors are reused and diefpy logs a warning.

Usage
=====

Pass a palette or the name of a palette to the parameter ``colors`` of the plot functions:

.. code-block:: python

    import diefpy

    traces = diefpy.load_trace("https://ndownloader.figshare.com/files/9625852")

    # the default: the high-contrast palette of Paul Tol
    diefpy.plot_answer_trace(traces, "Q9.sparql")

    # the bright palette of Paul Tol
    diefpy.plot_answer_trace(traces, "Q9.sparql", diefpy.TOL_BRIGHT)

    # the Okabe-Ito palette, selected by its name
    diefpy.plot_answer_trace(traces, "Q9.sparql", "okabe_ito")

The names are not case-sensitive, and hyphens and spaces are treated like underscores, i.e., ``"Okabe-Ito"`` works
as well. A string that is not the name of a palette raises a :class:`ValueError` that lists the available palettes.
A single color must therefore be passed in a list, e.g., ``["#004488"]``.

You can still pass any other list of colors, e.g., ``["#DDAA33", "#BB5566", "#004488"]``.
