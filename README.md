# votaudit 1.0.0

Audit the stability of a repeated measure, an existing decision rule and the order of pairs drawn from two groups. All computations are local. No fitted model, MRI input, network service or external archive is required.

## Install and test

Use Python 3.10 or newer with NumPy 1.24 or newer. This source distribution includes the example and tests. From this directory, install in a virtual environment and run the following commands.

    python -m pip install .
    python -m unittest discover -s tests -v
    python examples/synthetic.py --save example.npz
    python -m votaudit example.npz --factors run control processing --out audit.json

The command line refuses to overwrite existing files. The archive is read with pickle disabled. Each input array must have consistent reader order. The tool cannot detect swapped identities by shape alone. The CLI result is aggregate JSON. It uses "infinite" for unreachable targets and null for undefined summaries. The Python API uses float infinity, NaN and None.

## One audit

    import numpy as np
    from votaudit import audit
    with np.load("example.npz", allow_pickle=False) as data:
        results = audit(data["values"], labels=data["labels"],
                        decisions=data["decisions"],
                        factor_names=["run", "control", "processing"],
                        target=0.80, bootstrap=10000, seed=172904)
    print(results["study"]["components"]["P"]["share"])
    print(results["study"]["projections"]["random2"]["runs"])
    print(results["decisions"]["shares"])
    print(results["pairs"]["table_A_rows_B_columns"])

| Input | Dimensions and interpretation |
|---|---|
| values | Finite, complete array [reader, run, control]. At least two runs and exactly two controls. |
| labels | Optional vector of binary labels, one per reader. Group 1 is expected to score lower by default. |
| decisions | Optional complete binary array [reader, factor 1, ..., factor d]. Factor levels may differ from those of the variance study. |
| threshold | Alternative to supplying decisions. A measurement strictly below this fixed value gives 1. With lower=False, strictly above gives 1. Equality gives 0. |

The study, pairs and decision modules can be used independently. If you only have continuous measurements, the D-study follows from these measurements alone. Binary disagreement requires calls or a threshold. A group comparison requires labels.

## Measurement and design

    from votaudit import audit_study
    study = audit_study(values, target=.80, seed=172904, runs=[1,2,5,10])

The common reader component P persists across both axes. H is reader by control, T is reader by run and E includes higher-order interaction and residual error. Each cell mean across readers is removed. For K runs, the four orthogonal mean squares have expectations given by the rows of the matrix below multiplied by (P, H, T, E).

    2K   K   2   1
     0   K   0   1
     0   0   2   1
     0   0   0   1

The module reports raw moments alongside the nonnegative fit obtained by enumerating active sets in mean-square space. A negative estimate triggers a joint projection. Whole-reader percentile intervals use 10,000 draws by default. Use bootstrap=0 for point estimates. Continuous intervals use linear quantiles. Run limits are empirical order statistics with infinite values retained. Each summary reports how many resamples were defined. Degenerate draws with no measurable variance are excluded from the corresponding intervals. An entirely constant input is rejected. If persistent signal and persistent error both vanish, positive run error gives zero reliability for every finite design, and its limiting value is set to zero.

* fixedA, fixedB and fixedmean use the nonnegative part of mean cross-run covariance for the chosen control or fixed control average. The error is mean run variance minus the raw covariance. For two runs this equals half the variance of the run difference.
* random1 and random2 target P with m sampled controls reused over runs. The persistent error is H/m and the run error is T + E/m.
* For signal a, persistent error b and run error c, relative reliability at k runs equals a/(a+b+c/k). The package checks feasibility and returns the minimum integer meeting the target. The decision study extrapolates exchangeable run errors. A reliability target is not a diagnostic accuracy target.

## Binary disagreement

    from votaudit import decompose
    parts = decompose(calls, ["run", "control", "processing"], individual=True)

Set individual=True only when reader-level output can be stored securely. Responses must be binary. Every cell in a complete Cartesian grid receives equal weight. For positive fraction q across K cells the disagreement rate for two distinct settings is 2K q(1-q)/(K-1). The implementation averages and centres along axes, divides each interaction equally among its constituent factors and checks that reader contributions sum to this probability. It returns absolute contributions, normalised shares and interaction totals. Shares are undefined when the mean disagreement is zero. When aggregating multiple repetitions, specify whether each repetition or each discordant comparison should receive equal weight. Combining processing axes before analysis can change the answer. The implementation accepts at most 12 non-singleton factors because the interaction expansion is exponential.

## Pair ordering

    from votaudit import pairs, compare_pairs
    z0 = pairs(x0, y, lower=True)
    z1 = pairs(x1, y, lower=True)
    change = compare_pairs(z0, z1)

Supply [reader, 2] scores or repeated measurements with shape [reader, run, 2]. Repeated inputs are averaged over runs within each control. Each row of the returned table represents incorrect (row 0) or correct (row 1) order under A. Columns give the order under B. The four entries are [[wrong twice, gain], [loss, correct twice]]. If group 1 should score higher, pass lower=False. Ties are rejected by default. The optional ties="exclude" removes any cross-group pair tied under either control and reports how many were excluded. This restricted AUROC concerns untied pairs only.

Use compare_pairs only for identical, equally weighted untied pairs with the same group direction. Input alignment must be verified before analysis. If reversals drop by g, the change in stable wrong pairs as a fraction is g/2 minus the change in mean AUROC. The built-in identity check does not support two tables based on different populations.

## Scope and citation

The calculations describe the supplied measurements, grid and target population. A small disagreement rate can also arise when a rule always makes the same error. Assess accuracy separately. This research software contains no participant observations and makes no clinical recommendations.

Cite the version used in your analysis. Citation metadata are in [CITATION.cff](CITATION.cff). The MIT licence covers the software, examples and tests.
