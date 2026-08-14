"""
data
====

Data loading and generation utilities for the SPX IV surface transport project.

Modules
-------
loader    : Fetch live SPX spot prices and option chains via the Massive API,
            and build implied-volatility surfaces at a standard moneyness grid.
synthetic : Generate synthetic IV surface panels that obey the SSR transport law,
            used for regression validation and sensitivity analysis.
"""
