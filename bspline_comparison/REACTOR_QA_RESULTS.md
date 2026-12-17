# Reactor QA with self-consistent bootstrap current: spline vs Zernike radial basis

**Answer.** For the iota profile, which is what the bootstrap current makes hungry for radial resolution, splines get there faster but use more memory. A degree-5 spline with 12 intervals and knots packed toward both the axis and the edge reaches 1.1% iota error in **30 min**. Zernike needs L=24 to beat that (0.8%), which takes **72 min** on the same iteration count (140 min as run), so the spline is about **2.4x faster** for about 1% iota. Zernike L=20 takes 45 min and is still 2.9% off; a degree-3 spline with 16 intervals matches that (2.8%) in 21 min. The spline needs **1.5x the memory** (6.6 GB vs 4.4 GB for Zernike L=24), and Zernike uses less memory at every resolution tested. Zernike L=24 is still the most accurate run below the reference; no spline beat about 1% worst iota error (degree 7 reached 0.97% but with a 5x worse force error).

Flux-surface shape can't decide it: surfaces near rho 0.8 keep moving by several cm with more iterations at constant force error, even with the current held fixed (see "Reference check"). On that metric Zernike L=16 and L=20 sit 1.0 to 1.3 cm from the reference and the splines 2.0 to 2.7 cm, but Zernike L=24 is 5.2 cm off.

Errors are against Zernike L=32. "iota error" is |iota - iota_ref| divided by the reference's largest iota (0.652). Every run agrees with the reference within about 0.005 in iota outside rho 0.3; the differences are near the axis.

| Run | Unknowns | Time (min) | Time, 155-iteration protocol (min) | Peak memory (GB) | Force error | iota error at rho 0.05 | Worst iota error | Surface error rho<0.3 (cm) | Worst surface error (cm) | Bootstrap current error |
|---|---|---|---|---|---|---|---|---|---|---|
| Zernike L=16 | 2877 | 27 | 27 | 3.1 | 5.0e-04 | 4.0% | 4.0% | 1.0 | 1.3 | 0.5% |
| Zernike L=20 | 3743 | 45 | 45 | 3.7 | 3.8e-04 | 2.9% | 2.9% | 0.7 | 1.0 | 0.6% |
| Zernike L=24 | 4609 | 140 | 72 | 4.4 | 3.0e-04 | 0.4% | 0.8% | 0.8 | 5.2 | 1.6% |
| Spline deg 3, 16 intervals, knots packed at axis and edge | 6341 | 21 | 21 | 4.8 | 6.2e-04 | 2.8% | 2.8% | 1.1 | 2.7 | 0.6% |
| Spline deg 5, 12 intervals, knots packed at axis and edge | 5909 | 30 | 30 | 6.6 | 4.2e-04 | 1.1% | 1.1% | 0.7 | 2.0 | 1.0% |
| Spline deg 5, 16 intervals, knots packed at axis and edge | 7182 | 42 | 42 | 7.7 | 3.8e-04 | 1.3% | 1.3% | 0.4 | 2.0 | 0.8% |
| Spline deg 7, 12 intervals, knots packed at axis and edge | 6495 | 48 | 48 | 8.0 | 2.0e-03 | 0.7% | 1.0% | 0.6 | 2.4 | 0.9% |
| Zernike L=32 (reference) | 6341 | 223 | 157 | 6.1 | 3.6e-04 | | | | | |

## Near the axis (rho < 0.3), with the near-axis grid fix

With knots packed toward the axis, the spline matches or beats Zernike L=20 and L=24 inside rho 0.3 on force error and surface shape. Its iota near the axis falls between Zernike L=20 and L=24.

- **Force error at rho 0.05:** spline deg 5, 12 intervals packed at both ends 7.8e-4; deg 5, 16 intervals 6.0e-4. Zernike L=20 2.8e-3, L=24 2.1e-3, L=32 1.3e-3.
- **Surface error inside rho 0.3:** spline 0.4 to 0.7 cm, Zernike L=20 0.7 cm, L=24 0.8 cm.
- **iota at rho 0.05:** spline 12 intervals 0.3302, 16 intervals 0.3317, degree 7 0.3277; Zernike L=20 0.3422, L=24 0.3255, L=32 0.3231.
- **Where the near-axis iota error comes from:** the current profile near the axis matches the reference within about 2% in every run (7.1 to 7.3 kA at rho 0.1), and the part of iota due to the current is about 0.035 everywhere. The difference is in the vacuum (shaping) part of iota, so it is near-axis geometry. At rho 0.05 that part is 0.2884 for L=32, 0.2899 for L=24, 0.3087 for L=20 and 0.2949 for the 12-interval spline.
- **The spline stalls near 1%:** going from 12 to 16 intervals didn't help (1.1% to 1.3%), and neither did turning off the high-m radial cut (identical iota, 10% slower). Degree 7 did help near the axis (0.7%) but has a 5x worse force error and is 1% off at the edge, so the limit follows the spline degree, not the interval count.
- **Without the fix** (the earlier NCSX, ARIES-CS and HELIOTRON comparison), the splines were clearly worse than Zernike near the axis. Here they are not.

## Spline force error at the boundary

Splines are as good as Zernike out to rho 0.95 but about 10x worse on the boundary surface itself with degree 5 or 7, even with knots packed at the edge. Degree 3 is closest (2x).

| Run | rho 0.05 | 0.2 | 0.4 | 0.6 | 0.8 | 0.9 | 0.95 | 0.99 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|
| Zernike L=20 | 2.8e-03 | 5.3e-04 | 2.1e-04 | 2.9e-04 | 3.2e-04 | 5.1e-04 | 5.6e-04 | 7.0e-04 | 1.3e-03 |
| Zernike L=24 | 2.1e-03 | 2.2e-04 | 1.4e-04 | 2.5e-04 | 2.5e-04 | 4.2e-04 | 4.7e-04 | 5.4e-04 | 8.6e-04 |
| Zernike L=32 | 1.3e-03 | 3.1e-04 | 4.0e-04 | 2.9e-04 | 2.8e-04 | 4.4e-04 | 4.9e-04 | 5.5e-04 | 8.6e-04 |
| Spline deg 5, 12 intervals, uniform | 1.2e-03 | 4.1e-04 | 2.7e-04 | 4.2e-04 | 3.3e-04 | 5.8e-04 | 1.6e-03 | 2.0e-03 | 6.9e-02 |
| Spline deg 5, 12 intervals, axis and edge | 7.8e-04 | 3.0e-04 | 1.5e-04 | 3.1e-04 | 2.7e-04 | 4.5e-04 | 5.2e-04 | 2.2e-03 | 9.2e-03 |
| Spline deg 5, 16 intervals, axis and edge | 6.0e-04 | 2.5e-04 | 1.5e-04 | 3.1e-04 | 2.8e-04 | 4.5e-04 | 5.3e-04 | 1.9e-03 | 9.0e-03 |
| Spline deg 7, 12 intervals, axis and edge | 6.7e-04 | 3.0e-04 | 1.5e-04 | 3.2e-04 | 2.7e-04 | 5.8e-04 | 8.2e-04 | 3.2e-02 | 1.7e-01 |
| Spline deg 3, 16 intervals, axis and edge | 1.7e-03 | 8.7e-04 | 3.7e-04 | 4.5e-04 | 4.0e-04 | 7.8e-04 | 8.2e-04 | 1.1e-03 | 2.1e-03 |

(Force error |F| averaged on each surface, divided by the volume average of |grad(|B|^2)|/2mu0.)

## Knot placement

Packing knots toward both the axis and the edge was the best layout. With 12 intervals of degree 5:

- **Uniform:** 2.0% near-axis iota error, boundary force error 6.9e-2.
- **Packed at the edge:** 2.9%, overall force error 3x lower than uniform. (With 8 intervals, edge packing cut the boundary force error 4x, from 2.1e-1 to 5.0e-2.)
- **Packed at axis and edge** (end-to-middle spacing 0.4): 1.1%, best overall force error of the 12-interval runs.

Eight intervals of degree 5 ran slowly (68 to 81 min): with so few intervals the banded solve gains little. Twelve or more intervals run at about 12 s per iteration.

## Reference check

Zernike L=32 is the reference. Zernike L=24 agrees with it within 0.8% in iota but not in surface shape (5.2 cm) or current (1.6%), so L=24 was not used as the reference.

The surface gap is not resolution. Two diagnostic re-solves held L=32's final current fixed:

- Zernike L=24, 100 more iterations: force error 3.0e-4 to 2.8e-4, but the worst surface error grew from 5.2 to 6.6 cm.
- Zernike L=16, 200 more iterations: force error unchanged at 4.9e-4, worst surface error grew from 1.3 to 3.2 cm.

So surfaces near rho 0.8 move by several cm with more iterations while force error and iota stay put. Surface shape at the few-cm level depends on how far each solve ran, not on the basis or resolution. Zernike L=16 and L=20 sit close to L=32 partly because they followed similar iteration paths. Near-axis surfaces (rho < 0.3) are not affected and differ by under 1 cm between the better runs.

## All runs

| Run | Unknowns | Time (min) | Time, 155-iteration protocol (min) | Peak memory (GB) | Force error | iota error at rho 0.05 | Worst iota error | Surface error rho<0.3 (cm) | Worst surface error (cm) | Bootstrap current error |
|---|---|---|---|---|---|---|---|---|---|---|
| Zernike L=8 | 1145 | 3 | 3 | 2.4 | 3.6e-03 | 9.4% | 9.3% | 6.6 | 6.6 | 0.9% |
| Zernike L=12 | 2011 | 12 | 12 | 2.7 | 1.0e-03 | 7.6% | 7.6% | 3.3 | 4.5 | 1.3% |
| Zernike L=16 | 2877 | 27 | 27 | 3.1 | 5.0e-04 | 4.0% | 4.0% | 1.0 | 1.3 | 0.5% |
| Zernike L=20 | 3743 | 45 | 45 | 3.7 | 3.8e-04 | 2.9% | 2.9% | 0.7 | 1.0 | 0.6% |
| Zernike L=24 | 4609 | 140 | 72 | 4.4 | 3.0e-04 | 0.4% | 0.8% | 0.8 | 5.2 | 1.6% |
| Spline deg 5, 8 intervals, uniform knots | 4330 | 68 | 68 | 7.6 | 4.3e-03 | 3.0% | 2.9% | 1.3 | 1.7 | 0.9% |
| Spline deg 5, 8 intervals, knots packed at edge | 4330 | 81 | 81 | 7.5 | 1.1e-03 | 3.4% | 3.4% | 0.8 | 3.0 | 1.3% |
| Spline deg 5, 12 intervals, uniform knots | 5909 | 19 | 19 | 6.4 | 1.4e-03 | 2.0% | 2.0% | 1.1 | 2.4 | 0.2% |
| Spline deg 5, 12 intervals, knots packed at edge | 6062 | 20 | 20 | 5.8 | 5.1e-04 | 2.9% | 2.9% | 1.0 | 2.8 | 0.5% |
| Spline deg 5, 12 intervals, knots packed at axis and edge | 5909 | 30 | 30 | 6.6 | 4.2e-04 | 1.1% | 1.1% | 0.7 | 2.0 | 1.0% |
| Spline deg 5, 12 intervals, knots packed at axis and edge, no radial cut | 6062 | 33 | 33 | 6.3 | 4.1e-04 | 1.1% | 1.1% | 0.7 | 2.0 | 1.0% |
| Spline deg 5, 16 intervals, knots packed at edge | 7641 | 38 | 38 | 8.4 | 3.8e-04 | 1.9% | 1.9% | 0.6 | 2.3 | 0.2% |
| Spline deg 5, 16 intervals, knots packed at axis and edge | 7182 | 42 | 42 | 7.7 | 3.8e-04 | 1.3% | 1.3% | 0.4 | 2.0 | 0.8% |
| Spline deg 7, 12 intervals, knots packed at axis and edge | 6495 | 48 | 48 | 8.0 | 2.0e-03 | 0.7% | 1.0% | 0.6 | 2.4 | 0.9% |
| Spline deg 3, 16 intervals, knots packed at axis and edge | 6341 | 21 | 21 | 4.8 | 6.2e-04 | 2.8% | 2.8% | 1.1 | 2.7 | 0.6% |
| Zernike L=32 (reference) | 6341 | 223 | 157 | 6.1 | 3.6e-04 | | | | | |

## iota profiles

| Run | rho 0.02 | rho 0.05 | rho 0.1 | rho 0.15 | rho 0.2 | rho 0.3 | rho 0.4 | rho 0.5 | rho 0.6 | rho 0.7 | rho 0.8 | rho 0.9 | rho 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Zernike L=32 | 0.3051 | 0.3231 | 0.3593 | 0.3968 | 0.4316 | 0.4886 | 0.5304 | 0.5638 | 0.5945 | 0.6240 | 0.6490 | 0.6522 | 0.6113 |
| Zernike L=8 | 0.3698 | 0.3841 | 0.4108 | 0.4371 | 0.4612 | 0.5020 | 0.5348 | 0.5628 | 0.5888 | 0.6145 | 0.6376 | 0.6478 | 0.6288 |
| Zernike L=12 | 0.3584 | 0.3726 | 0.3996 | 0.4266 | 0.4518 | 0.4952 | 0.5316 | 0.5640 | 0.5941 | 0.6215 | 0.6429 | 0.6465 | 0.6102 |
| Zernike L=16 | 0.3338 | 0.3493 | 0.3792 | 0.4097 | 0.4383 | 0.4882 | 0.5299 | 0.5653 | 0.5965 | 0.6260 | 0.6504 | 0.6532 | 0.6103 |
| Zernike L=20 | 0.3262 | 0.3422 | 0.3734 | 0.4053 | 0.4354 | 0.4879 | 0.5307 | 0.5655 | 0.5962 | 0.6257 | 0.6504 | 0.6538 | 0.6112 |
| Zernike L=24 | 0.3083 | 0.3255 | 0.3592 | 0.3939 | 0.4268 | 0.4842 | 0.5298 | 0.5658 | 0.5973 | 0.6277 | 0.6542 | 0.6570 | 0.6152 |
| Spline deg 5, 8 intervals, uniform knots | 0.3259 | 0.3424 | 0.3746 | 0.4074 | 0.4381 | 0.4911 | 0.5335 | 0.5680 | 0.5985 | 0.6278 | 0.6515 | 0.6536 | 0.6127 |
| Spline deg 5, 8 intervals, knots packed at edge | 0.3290 | 0.3455 | 0.3765 | 0.4077 | 0.4368 | 0.4880 | 0.5311 | 0.5670 | 0.5988 | 0.6288 | 0.6531 | 0.6553 | 0.6118 |
| Spline deg 5, 12 intervals, uniform knots | 0.3190 | 0.3364 | 0.3702 | 0.4047 | 0.4368 | 0.4904 | 0.5318 | 0.5652 | 0.5953 | 0.6244 | 0.6479 | 0.6502 | 0.6118 |
| Spline deg 5, 12 intervals, knots packed at edge | 0.3254 | 0.3418 | 0.3737 | 0.4063 | 0.4372 | 0.4904 | 0.5317 | 0.5647 | 0.5944 | 0.6234 | 0.6466 | 0.6492 | 0.6117 |
| Spline deg 5, 12 intervals, knots packed at axis and edge | 0.3122 | 0.3302 | 0.3655 | 0.4013 | 0.4344 | 0.4899 | 0.5327 | 0.5674 | 0.5985 | 0.6284 | 0.6520 | 0.6536 | 0.6120 |
| Spline deg 5, 12 intervals, knots packed at axis and edge, no radial cut | 0.3120 | 0.3300 | 0.3654 | 0.4013 | 0.4345 | 0.4900 | 0.5328 | 0.5674 | 0.5985 | 0.6283 | 0.6519 | 0.6535 | 0.6120 |
| Spline deg 5, 16 intervals, knots packed at edge | 0.3183 | 0.3354 | 0.3688 | 0.4033 | 0.4360 | 0.4910 | 0.5331 | 0.5666 | 0.5965 | 0.6252 | 0.6488 | 0.6510 | 0.6111 |
| Spline deg 5, 16 intervals, knots packed at axis and edge | 0.3139 | 0.3317 | 0.3661 | 0.4013 | 0.4342 | 0.4896 | 0.5325 | 0.5671 | 0.5980 | 0.6277 | 0.6515 | 0.6531 | 0.6118 |
| Spline deg 7, 12 intervals, knots packed at axis and edge | 0.3091 | 0.3277 | 0.3646 | 0.4015 | 0.4348 | 0.4894 | 0.5322 | 0.5677 | 0.5992 | 0.6285 | 0.6517 | 0.6530 | 0.6176 |
| Spline deg 3, 16 intervals, knots packed at axis and edge | 0.3245 | 0.3416 | 0.3745 | 0.4074 | 0.4379 | 0.4902 | 0.5324 | 0.5680 | 0.5994 | 0.6276 | 0.6491 | 0.6515 | 0.6134 |


## Protocol

- **Case:** DESC's `reactor_QA` (precise QA scaled to ARIES-CS size: NFP 2, R0 about 12.5 m, minor radius about 1.7 m). All runs start from the same stored geometry and use the same pressure, temperature and density profiles. Zernike runs use `L_grid = 2L`; spline runs use `L_grid = nq * intervals` with nq = 3, `spline_axis_power="full"`, banded trust-region solve.
- **Bootstrap current:** self-consistent Redl bootstrap current by Picard iteration. Each update computes `"current Redl"` (helicity (1, 0)) on a 48-surface grid, fits it by least squares to a power-series current profile with the zeroth and first coefficients fixed at 0 (order = the profile's own order, 24 for most runs, 32 for Zernike L=32), and re-solves. Stop when the relative change in the current is below 1e-3 or after 6 updates.
- **Iterations:** first solve 40 iterations, 15 per intermediate update, 40 after the last update (155 total when all 6 updates run). Zernike L=24 was run first with a longer protocol (100 / 20 / 100, 300 iterations) and Zernike L=32 with 100 / 20 / 100 (it stopped after 2 updates, 220 iterations). Times "at 155 iterations" scale those two by seconds per iteration so all runs compare on the same iteration count.
- **Resolution:** M = N = 8 (M_grid = N_grid = 16) for every run, as stored; only the radial basis changes.
- **Reference:** Zernike L=32. Errors are against it.
  - *iota near axis:* |iota - iota_ref| at rho 0.05, divided by max iota (about 0.66). This is where the runs differ; outside rho 0.3 every run agrees with the reference within about 0.005.
  - *worst surface error:* largest closest-point distance between R,Z cross-sections at 6 toroidal planes, over 11 surfaces from rho 0.1 to 1.
  - *force error:* <|F|>_vol / <|grad(|B|^2)|/2mu0>_vol.
- **Machine:** 4 CPU cores, 15 GB RAM, no GPU. Peak memory is the process's peak resident memory.

- **Bootstrap current handling, in short:** the current profile is never prescribed. Every run computes its own Redl bootstrap current from its own equilibrium and iterates to self-consistency, so the current error column compares where each run's own iteration ended up.

## Timing caveats

- Zernike L=24 and L=32 used longer iteration protocols (300 and 220 iterations). The "155-iteration protocol" column scales their wall time to 155 iterations; at that count they might have ended slightly differently.
- Zernike L=12 and L=32 and spline deg 5, 8 intervals packed at edge were interrupted by machine restarts and resumed from checkpoints; their times add the parts and include one extra compile. The 8-interval packed-at-edge run also overlapped a short test run for about 10 minutes.
- Short analysis scripts (about a minute each) sometimes ran beside a solve.
- Runs stop early when the current changes by less than 1e-3 (some splines stopped after 2 updates, at 95 iterations). Their time is the actual time and is not scaled up.

## Files

- `reactor_qa.py`: one run (`python reactor_qa.py LABEL basis=zernike|bspline L=.. [degree nq cut knots=edge:g|ends:g ...]`).
- `reactor_qa_compare.py`: errors against a reference run; `reactor_qa_compare_vs_z_L32.json` holds the results.
- `reactor_qa_runs.json`: one JSON line per run (time, memory, iterations, force error, Picard history).
- `reactor_qa_iota_profiles.json`: iota at the rho values in the table above.
- `make_reactor_qa_tables.py`: prints the tables in this file.
- Equilibria (`rqa_eqs/eq_RQA_*.h5`) are not committed.
