# GPR Resolution Limits
This repository contains supporting code for the paper "Quantifying Resolution Limits in Pedestal Profile Measurements with Gaussian Process Regression", see [arXiv:2507.05067](https://arxiv.org/abs/2507.05067). Specifically, it contains two Jupyter notebooks for which show minimal examples of how to compute and use the lowpass filter cutoff and Neff metrics.

If you have any questions, feel free to reach out to me! My homepage at https://maplenormandy.github.io/ should always be updated with my latest contact information.

## Using this Repository
This repository assumes you have a Python 3 environment set up with numpy, scipy, and scikit-learn installed. To run the examples, you will also need a Jupyter notebook environment setup.

If you are interested in a minimal implementation of the results of the paper, you will be mostly interested in these two files:
* `lowpass.py` - Functions for computing cutoff frequencies and transfer functions
* `neff.py` - Functions to compute neff, given a GaussianProcessRegressor from scikit-learn. Note the code can be fairly straightforwardly adapted to other GPR packages as well.

If you want to see the results in action, you will want to check out these files, which generate all of the figures in the paper.
* `simple_examples.ipynb` - Figures 1-3; minimal demonstrations of low-pass filter and Neff
* `elm_averaged_fit.ipynb` - Figures 4-6; time-independent fits of pedestal Te
* `elm_conditional_fit.ipynb` - Figures 7-10; time-dependent fits of pedestal pressure

Finally, `utility.py` are some helper functions used for the Jupyter notebooks.
