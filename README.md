# LQR vs MPC vs data-driven MPC on a cart-pole

Three controllers for keeping a cart-pole upright, compared under identical costs and constraints:

- **LQR**: infinite-horizon optimal state feedback from the linearised model.
- **Model-based MPC**: finite-horizon MPC on the linearised model with an input limit, in two variants:
  terminal equality constraint (`mpc_te`) and LQR terminal cost (`mpc_lqr`).
- **Data-driven MPC** (`ddmpc`): the scheme of Berberich, Köhler, Müller, Allgöwer (IEEE TAC, 2021). It never
  sees the model matrices. It predicts with block-Hankel matrices built from one recorded input-output
  experiment of 400 samples (Willems' fundamental lemma).

**Findings.**
1. With noise-free data from the linearised plant, the data-driven MPC produces the same inputs as model-based
   MPC with a terminal equality constraint (largest difference 1.7e-9): 400 recorded samples replace the model.
   Each solve takes about 50 times longer (189 ms against 3.6 ms).
2. With noisy measurements on the nonlinear plant, it degrades much faster than the model-based controllers. At
   the highest noise level its final error is 6.7 times that of LQR, and in 2 of 10 runs the cart drifts more
   than 1 m while the pole stays up. LQR and both MPC variants never fail. With noise, its behaviour depends
   strongly on a regularisation weight that I chose by tuning.
3. It shows no advantage over model-based control here, which is expected: the model-based controllers are
   given the exact linearised model.

## Controllers and guarantees
- The data-driven MPC has two versions, both from the paper. **Noise-free data**: the nominal scheme (eq. 3),
  which on noise-free data from an LTI system is equivalent to model-based MPC with a terminal equality
  constraint; experiment 1 checks this numerically. **Noisy data**: the robust scheme (eq. 6), which adds a
  regularisation on alpha and a slack variable on the predicted outputs. For noisy data the paper proves a
  weaker, practical stability guarantee whose bounds are not explicit (Remark 6 of the paper calls computing
  them difficult in practice). **No guarantee is claimed for the noisy experiments here**: the weights are
  tuned, not derived from the theorem.
- Implementation choices in the robust scheme: the non-convex constraint (6d) is left out (Remark 3 of the paper
  suggests a large slack weight instead, which is what `lam_sigma = 1000` does); the alpha weight is held at a
  fixed value instead of scaling with the noise bound.
- The guarantees concern **LTI** systems, here the linearisation at the upright position. The noisy experiment
  uses the nonlinear cart-pole as plant, but at the initial angle of 0.1 rad it behaves like its linearisation
  (control experiment in section 2), so this is not a study of nonlinear control.
- All controllers measure the full state (`y = x`). Input limit 15 N; no limit on the cart position.
- The cart-pole is open-loop unstable, so the data experiment of the data-driven MPC is run in closed loop:
  the LQR gain plus a random dither (1 N in section 1, 3 N in section 2). The data-driven MPC itself only
  receives the recorded inputs and outputs; a test checks that any stabilising gain gives the same noise-free
  controller.

## Setup
The results in `results/` were produced with Python 3.12.3, numpy 2.5.5, scipy 1.18.1, cvxpy 1.9.4, clarabel 0.11.1,
pandas 3.1.2, matplotlib 3.11.2, pytest 9.2.0 (`run_all.sh` writes the exact versions of a run to
`results/environment.txt`). `requirements-tested.txt` lists another tested set (numpy 2.4.4, scipy 1.17.1,
cvxpy 1.8.2, matplotlib 3.10.9). Other versions are untested.
```
pip install -e ".[test]"
pytest -q                                  # checks: equivalence, persistency of excitation, metrics, ...
```

## Reproduce
```
./run_all.sh
```
runs everything (tests, the three experiments below, figures; about 40 minutes on 2 cores).
`QUICK=1` gives a fast plumbing check whose results are not meaningful; `WORKERS=n` sets the parallelism.
The main steps on their own:
```
cd experiments
python run_tier1_lti.py                                 # 1. noise-free comparison on the linearised plant
python tune_ddmpc.py --workers 4 --seeds 5              # choose the regularisation weight (tuning seeds 100.., disjoint from evaluation seeds)
python pick_best.py                                     # prints the chosen <lam_alpha_eps> <dither>
python run_noise.py --workers 4 --t-end 8 \             # 2. noise sweep
      --lam-alpha-eps <chosen> --dither <chosen>   
python run_noise.py --plant lti --out noise_lti \       # control experiment
      --workers 4 --t-end 8 --lam-alpha-eps <chosen> \
      --dither <chosen>  
python run_timing.py                                    # 3. computation time (run alone: parallel jobs distort timing)
python make_figures.py                                  # writes results/fig_*.png
```

## Fairness rules
Same Q, R, input limit, sampling time and prediction length (MPC horizon = L - n) for every controller; every
controller applies u = 0 for the first n steps (the data-driven MPC needs n past samples to start); identical
measurement noise per seed; cost scored from step n. n = 4 states, L = 75, sampling time 0.02 s.

## Results
All numbers are from `./run_all.sh`; the CSVs are in `results/`. Initial pole angle 0.1 rad.

### 1. Noise-free comparison on the linearised plant (`tier1_metrics.csv`, `tier1_checks.json`, 3 s)
| | LQR | MPC, LQR terminal cost | MPC, terminal equality | data-driven MPC |
|---|---|---|---|---|
| closed-loop cost | 24.9 | 24.9 | 39.2 | 39.2 |
| settling time [s] | not within 3 s | not within 3 s | 2.64 | 2.64 |
| final error (RMS state norm, last 1 s) | 0.128 | 0.128 | 0.011 | 0.011 |
| peak cart position [m] | 0.23 | 0.23 | 0.16 | 0.16 |
| input effort (integral of u^2) | 2.35 | 2.35 | 5.18 | 5.18 |
| median solve time [ms] | <0.01 | 3.7 | 3.6 | 189 |

- **Data-driven MPC = MPC with terminal equality**: largest input difference 1.7e-9, largest state difference
  6.8e-11. This is the equivalence the theory predicts for noise-free LTI data.
- **MPC with LQR terminal cost = LQR** (largest input difference 8.4e-10): the input limit is never reached
  here, so the constraint is inactive and MPC reduces to LQR.
- **Terminal equality vs LQR**: forcing the state to zero within the 1.4 s horizon makes the state converge
  faster (final error 0.011 against 0.128) at a 57% higher cost and twice the input effort. LQR minimises the
  infinite-horizon cost, so no controller can have a lower infinite-horizon cost when the constraints are inactive (the costs in the table are summed over the 3s run) 

![tier 1](results/fig_tier1_trajectories.png)

### 2. Measurement noise on the nonlinear plant (`noise.csv`, 10 seeds per noise level, 8 s)
Noise is uniform in [-eps_bar, eps_bar] on every state measurement, both in the closed loop and in the data
experiment of the data-driven MPC. The data-driven MPC uses the robust scheme with the weight chosen by tuning
(`lam_alpha_eps = 10`, `lam_sigma = 1000`, data recorded with a 3 N dither) at every noise level, including zero,
so at zero noise it does not reproduce MPC as in section 1.

Failure criteria (my choices, not from the paper): **diverged**: pole angle above 20 deg (run stopped);
**drifted**: pole stays within 20 deg, but the cart moves more than 1 m from the origin.

| noise bound eps_bar | final error: data-driven MPC | LQR | MPC, terminal equality | ratio to LQR | data-driven MPC drifted | diverged |
|---|---|---|---|---|---|---|
| 0 | 0.0037 | 0.0005 | 2.5e-8 | 7.3x | 0/10 | 0/10 |
| 0.001 | 0.0054 | 0.0018 | 0.0031 | 3.0x | 0/10 | 0/10 |
| 0.002 | 0.0089 | 0.0037 | 0.0061 | 2.4x | 0/10 | 0/10 |
| 0.005 | 0.0626 | 0.0093 | 0.0153 | 6.7x | 2/10 | 0/10 |

(Final error: RMS state norm over the last second, median over seeds.) LQR and both MPC variants have no
failures in any of their 40 runs each. In the two drifting runs (seeds 0 and 4) the pole never exceeds 6.3 deg,
but the cart reaches 1.25 and 1.52 m and is still far out at the end (final errors 1.16 and 1.42).

**Control experiment** (`noise_lti.csv`): the same sweep on the linearised plant gives nearly the same
final errors (ratio nonlinear / linear: median 1.007, range 0.99 to 1.07 over the 40 data-driven runs), and the
same two runs drift. The failures come from the noise and the recorded data, not from the nonlinearity.

**Choice of the weight** (`tuning.csv`, noise 0.002, separate seeds): the result depends strongly on it. With a
weak weight (0.3) all 10 tuning runs failed; weights 1 and 3 never failed; the chosen weight (10) had the lowest
median error with 3 N dither but failed in 3 of 5 runs with 1 N dither. The weight was chosen by tuning, not by
the conditions of the stability theorem.

![noise](results/fig_noise.png)

### 3. Computation (`timing.csv`)
Median solve time of the data-driven MPC at L = 75 and 400 samples: about 0.6 s with noisy data (0.19 s with noise-free linear data, section 1), against 3 to 6 ms for model-based MPC. With the 0.08 s available per solve (the data-driven MPC re-solves every 4 steps of 0.02 s), it is not real-time in this implementation. Its optimisation problem is dense: every predicted input and output is a combination of all columns of the data matrix, whereas model-based MPC is sparse (each dynamics constraint links only neighbouring time steps), which solvers exploit. With noisy data it also has more variables (322 coefficients plus 316 slack variables, against 359 for model-based MPC). The solve time grows steeply with the horizon L (0.28 s at L = 50, 1.84 s at L = 125). Timing is machine-specific.

![timing](results/fig_timing.png)

## What this does not show
- That data-driven control is better than model-based control: the model-based controllers have the exact
  model, and there is no model-mismatch experiment and no identify-then-MPC baseline.
- That the stability guarantees hold with noise: the weights are tuned, not derived from the theorem.
- Anything about nonlinear control: all controllers are linear, and the nonlinear plant at 0.1 rad behaves like
  the linear one.
- Statistics: 10 seeds per noise level, one plant, one initial angle, one horizon, uniform noise only.

## References
- J. Berberich, J. Köhler, M. A. Müller, F. Allgöwer, Data-Driven Model Predictive Control with Stability and
  Robustness Guarantees, IEEE Transactions on Automatic Control, 2021.
- J. C. Willems, P. Rapisarda, I. Markovsky, B. De Moor, A note on persistency of excitation, Systems &
  Control Letters, 2005.

## License
MIT, see `LICENSE`.