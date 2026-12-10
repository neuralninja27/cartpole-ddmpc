# LQR vs MPC vs data-driven MPC on a cart-pole

Model-based control (LQR, MPC) compared with a data-driven MPC on the upright cart-pole. The data-driven
MPC never sees the model matrices: it predicts with block-Hankel matrices built from one recorded
input-output experiment (Willems' fundamental lemma).

The implemented controller is the scheme of Berberich, Köhler, Müller, Allgöwer, *Data-Driven Model
Predictive Control with Stability and Robustness Guarantees* (IEEE TAC, 2021). The idea of predicting
directly from Hankel matrices comes from Coulson, Lygeros, Dörfler (ECC 2019). However, this repository does not
implement that scheme. Differences, which are what the stability proofs need, are implementation of terminal equality constraint
on the last n predicted samples, quadratic instead of l1 regularisation, the last n samples as initial
condition and optional n-step application.

**Summary of findings.** On the noise-free linearised plant the data-driven MPC reproduces MPC with a terminal
equality constraint to 1.7e-9. With noise it is much less reliable than LQR: final errors 2.4 to 6.7 times
larger, and 2 of 10 runs drift at the highest noise level. The same runs fail on the linearised plant, so at
0.1 rad this is a property of the scheme, the noise and the data draw, not of the nonlinearity. In
a check on selected draws, the noise-free spread across data draws comes from the ridge weight acting on
poorly conditioned data (see Results). It is far slower than MPC, and it does not demonstrate any advantage over model-based control.

## Scope
- The guarantees of Berberich et al. hold for **LTI** systems: here the linearisation at the upright
  equilibrium. Nominal scheme: exponential stability (Thm 2). Noisy scheme: practical exponential stability
  (Thm 3), **qualitative only** (its bounds are not explicit; Remark 6 calls computing them difficult in practice). **No guarantee is claimed or verified for
  the experiments below**: the regularisation weights are tuned empirically, not chosen by the conditions of
  the theorems.
- The **nonlinear** cart-pole is used as plant, but the controller is linear and nothing nonlinear is
  implemented. At the initial angle of 0.1 rad used for the noise sweep the nonlinear and the linearised plant
  give the same results (control experiment below), so this is not a test of nonlinear control.
- Deviations from the paper: the non-convex constraint (6d) is dropped and logged afterwards
  (`slack_margin`, reported below); `alpha` is reparametrised in the SVD row-space basis of the data (exact,
  removes a degenerate QP); the ridge weight `lam_alpha_eps` (the product lambda_alpha * eps_bar) is held fixed
  across noise levels instead of scaling with eps_bar (in eq. (6a) the weight is lambda_alpha * eps_bar, so it
  vanishes at eps_bar = 0; in the noise sweep it stays at 10 even for noise-free data). `lam_sigma` enters unscaled, as in
  eq. (6a) (arXiv:1906.04679v3); following Remark 3, a large `lam_sigma` (1000) stands in for the dropped (6d), which the paper says
  typically works in practice but does not prove, so the guarantee does not formally cover these runs.
- The controller measures the full state (`y = x`), the same measurement LQR and MPC use. Input limits
  only; no position constraint (the robust scheme has no output constraints).
- Failure criteria (my choices, not from the paper):\
  `diverged`: |theta| > `THETA_FAIL = pi/9` (20 deg), solver failure or non-finite state.\
  `drifted`: not diverged, but the cart leaves |x| < `POS_LIMIT = 1 m` (pole up, cart gone).\
  `ok`: neither. The region-of-attraction sweep uses its own criterion, |theta| < pi/2 (pole stays up), and
  reports the cart excursion separately.

## Setup
The results in `results/` were produced with Python 3.12.3, numpy 2.5.5, scipy 1.18.1, cvxpy 1.9.4, clarabel 0.11.1,
pandas 3.1.2, matplotlib 3.11.2, pytest 9.2.0 (`run_all.sh` writes the exact versions of a run to
`results/environment.txt`). `requirements-tested.txt` lists another tested set (numpy 2.4.4, scipy 1.17.1,
cvxpy 1.8.2, matplotlib 3.10.9). Other versions are untested.
```
pip install -e ".[test]"
pytest -q                                  # theory checks (equivalence, eq. 4, PE, ...)
```

## Reproduce
Everything in one go (10 steps: creates `.venv`, tests, theory check, tuning, ROA, noise sweep, linear-plant
control, seed diagnostic, ridge check, timing, figures; deletes old CSVs, JSONs and PNGs in `results/` first;
`QUICK=1` for a fast plumbing check whose results are not meaningful, `SKIP_TESTS=1`, `WORKERS=n` to set the
parallelism; about 1 hour on 2 cores):
```
./run_all.sh
```
Or step by step:
```
cd experiments
python run_tier1_lti.py                                 # theory validation on the LTI plant
python tune_ddmpc.py --workers 4                        # tuning on seeds 100.., disjoint from the evaluation seeds 0..
python pick_best.py                                     # prints the tuned <lam_alpha_eps> <dither>
python run_roa.py   --workers 4 --t-end 8 --seeds 5 --lam-alpha-eps <tuned> --dither <tuned>
python run_noise.py --workers 4 --t-end 8 --lam-alpha-eps <tuned> --dither <tuned>
python run_noise.py --plant lti --out noise_lti --workers 4 --t-end 8 --lam-alpha-eps <tuned> --dither <tuned>
python seed_diagnostic.py --workers 4 --lam-alpha-eps <tuned> --dither <tuned>
python ridge_check.py --workers 4 --dither <tuned>      # ridge weight on selected noise-free draws (seeds from the diagnostic)
python run_timing.py                                    # run alone: parallel jobs distort timing
python make_figures.py                                  # reads results/*.csv, writes results/fig_*.png
```
Everything except timing is deterministic given the seeds. Timing is machine-specific.

## Fairness rules
Same Q, R, input limit, sampling time and prediction length (MPC horizon = L - n); every controller
applies u = 0 for the first n steps; identical measurement noise per seed; cost scored from step n.

## Results
All numbers are from `./run_all.sh`; the CSVs are in `results/`. Initial angle 0.1 rad unless stated. n = 4,
L = 75, 400 data samples, sampling time 0.02 s, input limit 15 N.

### 1. Theory check, noise-free linearised plant (`tier1_checks.json`)
| Check | Result |
|---|---|
| max abs input difference, data-driven MPC vs MPC (terminal equality) | 1.7e-9 |
| max abs state difference, same pair | 6.8e-11 |
| max abs input difference, LQR vs MPC (LQR terminal cost) | 8.4e-10 |
| max abs input difference, LQR vs MPC (terminal equality) | 3.6 N (different controllers) |
| eq. (4) worst violation | -2.9e-11 (holds) |

![tier 1](results/fig_tier1_trajectories.png)

### 2. Tuning of the robust scheme (nonlinear plant, noise 0.002, 5 seeds 100-104 per cell, 4 s runs)
| lam_alpha_eps | dither [N] | diverged | drifted | median final error |
|---|---|---|---|---|
| 0.3 | 1 | 3/5 | 2/5 | 3.10 |
| 0.3 | 3 | 3/5 | 2/5 | 2.69 |
| 1 | 1 | 0/5 | 0/5 | 0.48 |
| 1 | 3 | 0/5 | 0/5 | 0.26 |
| 3 | 1 | 0/5 | 0/5 | 0.36 |
| 3 | 3 | 0/5 | 0/5 | 0.096 |
| 10 | 1 | 0/5 | 3/5 | 1.32 |
| 10 | 3 | 0/5 | 0/5 | 0.075 |

Selected: lam_alpha_eps = 10, dither 3 (fewest failures, then lowest median error). Weak regularisation
fails in every run. Failure counts alone do not separate the dither levels, but with the same seeds dither 3 gives
a lower final error than dither 1 in 15 of 15 paired comparisons (weights 1, 3, 10; ratio 1.7 to 32). A plausible
reason is a better signal-to-noise ratio of the data (not tested). Final errors here are from 4 s runs and are not
comparable with the 8 s runs below. The tuning is done at one noise level and the setting is then held fixed
across noise levels.

**The selected setting is the one that violates the dropped constraint (6d) most.** Share of solves violating
(6d) (see section 3), dither 3: weight 1: 0%; weight 3: 12 to 45%; weight 10: 29 to 51% (dither 1, weight 10: 35 to
100%). Weight 1 is the only well-performing setting that stays inside (6d) in every solve, at about 3.4 times the
median error of weight 10. I selected by error, not by consistency with the theory.

### 3. Noise sweep (nonlinear plant, 10 seeds, 8 s, eval seeds 0-9)
| noise bound | final error DDMPC | LQR | MPC-TE | DDMPC / LQR | DDMPC runs with error > 0.05 | diverged | drifted | median cost DDMPC / LQR / MPC-TE |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.0037 | 0.0005 | 2.5e-8 | 7.3x | 2/10 | 0 | 0 | 34.1 / 25.3 / 39.6 |
| 0.001 | 0.0054 | 0.0018 | 0.0031 | 3.0x | 2/10 | 0 | 0 | 34.4 / 25.3 / 39.7 |
| 0.002 | 0.0089 | 0.0037 | 0.0061 | 2.4x | 2/10 | 0 | 0 | 35.4 / 25.4 / 40.0 |
| 0.005 | 0.0626 | 0.0093 | 0.0153 | 6.7x | 6/10 | 0 | 2 | 47.1 / 26.1 / 41.9 |

(Final error = RMS state norm over the last second, median over seeds.) LQR, MPC-LQR and MPC-TE have 0 failures
in all 40 runs each. The two drifting runs at 0.005 (seeds 0 and 4) have final errors 1.16 and 1.42. LQR's
noise-free final error is not yet zero after 8 s; it is not a floor.

![noise](results/fig_noise.png)

**Control experiment on the linearised plant** (`noise_lti.csv`, same seeds and settings). Paired over the
40 data-driven runs, the final-error ratio nonlinear / linear has median 1.007 (range 0.99 to 1.07), and the
same two seeds drift. At 0.1 rad the nonlinear plant behaves like its linearisation, so the failures and the
noise sensitivity are not nonlinear effects.

![noise, linear plant](results/fig_noise_lti.png)

**Dropped constraint (6d).** `slack_margin` is logged at every solve (`slack_viol_frac` in the CSVs: share of
solves where the slack exceeds eps_bar (1 + ||alpha||_1)). Averaged over runs: 100% at noise 0 (any nonzero
slack violates it when eps_bar = 0), 73% at 0.001, 23% at 0.002 and 0.4% at 0.005. At the lower noise levels
the optimiser therefore uses more slack than the scheme of the paper allows, so those results are outside
the scheme as written even on the LTI plant. At 0.005 the margin is negative in both drifting runs (seeds 0 and 4:
-0.003, violation share 0), so the omission of (6d) does not explain those failures. At noise 0 the slack is
nonzero (max about 0.05 although eps_bar = 0, growing with the initial angle in the ROA runs), i.e. the ridge
biases the prediction; this is consistent with DDMPC being 7 times worse than LQR there and with 4 of 10
noise-free nonlinear runs not settling within 8 s (a hypothesis, not tested). The margin is computed for the minimum-norm representation of
alpha; a different alpha with the same trajectory could have a smaller l1 norm.

### 4. Why the data draw matters (`seed_diagnostic.csv`, `ridge_check.csv`; linearised plant, 30 seeds)
- **Noise-free, 30 seeds:** final error spans 0.0007 to 1.29, depending only on the dither draw; 1 of 30
  runs drifts (seed 16). Spearman correlation of final error with the smallest singular value of the stacked
  Hankel matrix: -0.84 (all runs with a final error), -0.82 (ok runs only); with its condition number: +0.79;
  with a measure of excitation strength: -0.39.
- **Noise 0.005, 30 seeds:** 4 of 30 runs fail (seeds 0, 4 and 11 drift, seed 16 diverges): 87% success, 95%
  Wilson interval about 70 to 95%. This is a better estimate than the 8/10 of the 10-seed sweep. Passing is a
  weak bar: 14 more runs pass but end with final error above 0.05 (LQR's median at this noise is 0.009), so 18 of
  30 runs are failed or poor. The four failures are exactly the four worst noise-free draws by final error (16,
  11, 4, 0), so the noise-free error predicts which draws fail with noise. The data features do not predict it
  cleanly (seed 1 has a lower noise-free smallest singular value than seeds 4 and 0 and passed). Correlation with the data features is weak at this noise level (|rho| < 0.2): the smallest singular
  value is then at the noise floor and carries no information.
- **Mechanism check on six selected draws** (the four worst and two best noise-free seeds; chosen after
  seeing the results): with lam_alpha_eps = 0.1 or 1 every draw has final error 0.0005 to 0.0017 and peak
  cart position 0.32 to 0.33 m; with lam_alpha_eps = 10 the errors range from 0.0007 to 1.29 (seed 16:
  1.29 and a 1.4 m excursion); table in `ridge_check.csv`, printed by `ridge_check.py`:

  | seed | final error, weight 0.1 | weight 1 | weight 10 | peak cart position, weight 10 [m] |
  |---|---|---|---|---|
  | 16 | 0.0015 | 0.0005 | 1.29 | 1.40 |
  | 11 | 0.0016 | 0.0006 | 0.25 | 0.37 |
  | 4 | 0.0016 | 0.0007 | 0.13 | 0.37 |
  | 0 | 0.0016 | 0.0007 | 0.082 | 0.36 |
  | 5 | 0.0017 | 0.0013 | 0.0007 | 0.35 |
  | 23 | 0.0017 | 0.0015 | 0.0008 | 0.35 |
   So on noise-free data the draw-dependent error is caused by the ridge weight
  of 10 acting on poorly conditioned data (consistent with the ridge shrinking weakly excited directions; not
  tested further). It is not caused by noise or by the nonlinearity.
- **Consequence:** the weight of 10, tuned at noise 0.002, is too strong for the noise-free and low-noise
  cases, and the noise sweep does not scale it with eps_bar as the paper's cost does. The comparison at noise
  0 to 0.002 is therefore pessimistic for the data-driven MPC. A fair sweep would tune the weight per noise
  level (not done).

![seed diagnostic](results/fig_seed_diagnostic.png)

### 5. Region of attraction (noise-free, nonlinear plant, 5 seeds, 8 s)
Share of seeds whose pole stays up (|theta| < pi/2) / median peak cart position [m]:

| initial angle [rad] | LQR | MPC-TE | DDMPC |
|---|---|---|---|
| 0.1 | 100% / 0.24 | 100% / 0.16 | 100% / 0.36 |
| 0.2 | 100% / 0.48 | 100% / 0.34 | 100% / 0.73 |
| 0.3 | 100% / 0.76 | 100% / 0.58 | 100% / 1.14 |
| 0.4 | 100% / 1.14 | 100% / 0.93 | 100% / 1.61 |
| 0.5 | 100% / 1.72 | 0% | 100% / 2.27 |
| 0.6 | 100% / 2.75 | 0% | 100% / 3.65 |
| 0.8 | 0% | 0% | 0% |
| 1.0 | 0% | 0% | 0% |

LQR, MPC with LQR terminal cost and the data-driven MPC keep the pole up through 0.6 rad and fall at 0.8. The cart track is unbounded here: LQR travels
2.75 m at 0.6 rad, and with the 1 m limit used elsewhere the regions would end at 0.3 rad (LQR) and 0.2 rad (DDMPC)
(results for MPC-LQR are in `roa_summary.csv`). MPC with terminal equality aborts from 0.5 rad on (solver
failure at the first solve, presumably infeasibility of the terminal equality under the input limit). The data-driven
MPC needs a larger cart excursion than LQR, and for the poorly conditioned draws it has not converged after
8 s even at 0.3 rad: staying up is not converging. All of these controllers rest on the linearisation, so
matching LQR here says nothing about generalisation. Whether the 15 N limit or the nonlinearity ends the 0.8
rad runs is untested. Every controller applies u = 0 for the first n steps, so at large angles the pole has
already moved when control starts.

![roa](results/fig_roa.png)

### 6. Computation
On my machine the median solve of the data-driven MPC took 0.28, 0.57, 1.55 and 1.84 s at L = 50, 75, 100, 125
(N = 400) against 3 to 6 ms for MPC. At L = 75 the median is 0.41, 0.60, 0.52 and 0.50 s for N = 250, 400,
600, 800. The same setting (L = 75, N = 400) measured twice in one run gave 0.57 and 0.60 s. With n_step = 4 the budget per solve is 80 ms, so it is not
real-time in this implementation at any L tested. The time grows steeply with L. It rises from N = 250 to
N = 400 and then stays between 0.50 and 0.60 s. A possible reason: the rank of the stacked Hankel matrix is
limited by its N - L - n + 1 columns for short data and by its (m + p)(L + n) = 395 rows once N >= 473
(not verified directly). The solve time follows the rank of the data: in the
noise-free linear runs the stacked Hankel matrix has rank 83 and a solve takes about 0.13 to 0.17 s, with noise
(or on the nonlinear plant) the rank is 322 and it takes about 0.5 s (`seed_diagnostic.csv`, `noise.csv`,
`noise_lti.csv`). Timing is machine-specific.

![timing](results/fig_timing.png)

## What this does not show
- That data-driven control is better than model-based control: the model-based baselines have the exact
  model, and there is no identify-then-MPC baseline and no model-mismatch experiment.
- That the stability guarantees hold with noise: the weights are tuned empirically and (6d) is violated in many
  solves at low noise.
- Anything about nonlinear control: the controller is linear and the nonlinear plant at 0.1 rad behaves like
  the linear one.
- Statistics: 5 to 30 seeds, counts rather than confidence intervals, one plant, one initial angle for the
  noise sweep, one horizon, uniform noise only. The 20 deg and 1 m thresholds are my choices.


## References
- J. Berberich, J. Köhler, M. A. Müller, F. Allgöwer, Data-Driven Model Predictive Control with Stability and
  Robustness Guarantees, IEEE Transactions on Automatic Control, 2021.
- J. Coulson, J. Lygeros, F. Dörfler, Data-Enabled Predictive Control: In the Shallows of the DeePC, European
  Control Conference, 2019.
- J. C. Willems, P. Rapisarda, I. Markovsky, B. De Moor, A note on persistency of excitation, Systems &
  Control Letters, 2005.

## License
MIT, see `LICENSE`.
