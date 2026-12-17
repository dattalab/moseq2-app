"""Train PCA's scree plot (``_pca/pca_scree.png``): the share of the shape's variation the first k components
capture, k counted from 1."""

import matplotlib
import numpy as np

matplotlib.use("Agg")


def test_the_scree_plot_counts_components_from_one():
    import matplotlib.pyplot as pyplot

    from moseq2_pca.viz import scree_plot

    pyplot.close("all")
    plt = scree_plot(np.array([0.5, 0.3, 0.15, 0.05]), headless=True)
    axes = plt.gca()

    curve, up, across = axes.lines
    assert list(curve.get_xdata()) == [1, 2, 3, 4]
    np.testing.assert_allclose(curve.get_ydata(), [50, 80, 95, 100])
    assert axes.get_xlim()[0] == 1
    # the third component is the first to reach 90%
    assert list(up.get_xdata()) == [3, 3] and list(across.get_xdata()) == [1, 3]
    assert axes.get_title() == "95.00% in 3 pcs"
    pyplot.close("all")
