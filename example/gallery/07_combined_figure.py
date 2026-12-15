"""
Combining Plots in One Figure
=============================

By default, the plot functions of diefpy create a new figure, which has a size such that the plots align nicely in a
paper. To combine several plots in one figure, pass an axes to the plot functions with the parameter ``ax``.

The radar plots need a special axes, which is created with ``diefpy.add_radar_subplot``. It takes the number of spokes
of the radar plot, 5 for the radar plot of **dief@t** and 4 for the one of **dief@k**, and the position of the plot in
the figure in the same way as ``Figure.add_subplot``.
"""

from matplotlib.figure import Figure

import diefpy

COLORS = ["#ECC30B", "#D56062", "#84BCDA"]

# Load the answer trace file with the query traces and the file with the other metrics from FigShare.
traces = diefpy.load_trace("https://ndownloader.figshare.com/files/9625852")
metrics = diefpy.load_metrics("https://ndownloader.figshare.com/files/9660316")

# Compute the metrics that are shown in the radar plots.
exp1 = diefpy.performance_of_approaches_with_dieft(traces, metrics)
exp2 = diefpy.continuous_efficiency_with_diefk(traces)

# %%
# Create a figure with three plots next to each other: the answer trace, the radar plot of **dief@t**, and the radar
# plot of **dief@k**.
fig = Figure(figsize=(18, 6))
diefpy.plot_answer_trace(traces, 'Q9.sparql', COLORS, ax=fig.add_subplot(1, 3, 1))
diefpy.plot_performance_of_approaches_with_dieft(exp1, 'Q9.sparql', COLORS,
                                                 ax=diefpy.add_radar_subplot(fig, 5, 1, 3, 2))
diefpy.plot_continuous_efficiency_with_diefk(exp2, 'Q9.sparql', COLORS,
                                             ax=diefpy.add_radar_subplot(fig, 4, 1, 3, 3))

# %%
# If an axes is given, the functions only draw the plot on it. The size and the layout of the figure are up to you.
# Save the figure with ``fig.savefig("combined.pdf")``. The format is derived from the extension, e.g., ``.png``,
# ``.pdf``, or ``.svg``.
