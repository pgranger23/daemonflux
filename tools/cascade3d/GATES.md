# Pre-registered gates, Phase 3 (`cascade3d`)

Stages C0 and C1: written 2026-11-18, before any Phase 3 code or run exists.
Stage C2: written 2026-11-20, before any C2 code or run exists (section C2).
The plan is `PLAN.md`; this file fixes what each gate measures and when it passes.

## Rules

1. A gate is written here before the run that tests it. The commit of this file is the
   time stamp.
2. A failed gate is reported as failed. No gate is redefined after its run without the PI.
3. Each gate has one script that evaluates it and writes one result file. The result file
   quotes the gate text, the numbers, PASS or FAIL, and the exact command.
4. **Freeze before comparison.** The solver's numerical settings (grids, L, sweeps, ray
   sampling, kernel sets) are written to `RESULTS_C1.md` after G1.0 to G1.2 and before the
   solver's 3D output is compared with the Monte Carlo for the first time. Any later change
   is listed there with its reason and the gate is re-run in full.
5. The comparison with the Monte Carlo (G1.3) is run by an agent that did not write the
   solver.

Notation: PHYS and REF are the two populations of `tools/mceq3d/INTEGRATION.md`.
σ_MC is the Monte Carlo statistical error from the tallies' per-primary squared sums,
cross-checked against the spread over independent seeds.

## C0. Foundations

**G0.1 MCEq blocks (gated).** The interaction and decay matrices rebuilt from the extracted
per-(parent, child) blocks equal MCEq's `int_m` and `dec_m`: largest absolute difference
divided by the largest absolute entry ≤ 1e-12, for PHYS and for REF.
The result file names the database file that MCEq actually loaded.

**G0.2 Decay kernels (gated for two-body).** For π± → μν and K± → μν, the l = 0 part of our
decay kernel, binned on MCEq's grid, against MCEq's decay block: for parent energies from
0.1 GeV to 1 TeV, every entry holding more than 1% of its column's sum agrees within 0.5%.
Three-body kaon decays and muon decay: the same table is reported, not gated (flat Dalitz
plots are a known approximation of `tools/mc3d/decays.py`).

**G0.3 Generator yields against MCEq's (reported).** For each projectile class and
secondary, the l = 0 generator kernel against MCEq's block, as spectrum-weighted moments
(Z factors) at projectile energies 3, 10, 30, 100, 1000 GeV. Not gated: this is the known
generator-versus-database difference.

**G0.4 Kernel statistics (reported).** For each (projectile, energy) node, moments from two
disjoint halves of the events; the distribution of the half-difference in units of its
expected error. Feeds G1.4.

## C1. Field off, azimuthally symmetric

**G1.0 JAX set-up (gated, before any physics gate).**
(a) A test fails if 64-bit mode is off.
(b) Measured CPU time over wall time of a solve does not exceed the number of pinned cores.
(c) `jax.jvp` of the straight-ahead solve with respect to one kernel block agrees with a
central finite difference to 1e-6 relative.

**G1.1 Straight-ahead limit against MCEq (gated).** Same database, population, atmosphere,
primary model and observation level in both. Quantities: ν_μ, anti-ν_μ, ν_e, anti-ν_e and
μ+ + μ− at the ground. Energies: every MCEq bin from 0.1 to 100 GeV. Directions:
cos Z = 1, 0.75, 0.5, 0.25, 0.15, 0.05.
- Energy loss off in both: every cell within 0.3%.
- Energy loss on in both: every cell within 2%.

**G1.2 Numerical convergence (gated).** Doubling, one at a time, the altitude grid, the μ
grid, the Legendre order L and the ray sampling moves no G1.1 or G1.3 cell by more than 0.5%.
The same-bin sweep residual is below 1e-4 in every energy bin.

**G1.3 Three-dimensional transport against the Monte Carlo.**
Reference: a field-free run of `tools/mc3d/sky3d.py` (`--no-cutoff --no-bend-primary
--no-muon-field`), about 10^7 primaries, down-going tally `s`. Cells: the four neutrino
species × the Monte Carlo's energy bands inside 0.1 to 10 GeV × its ten cos Z bins from
0 to 1. The solver is averaged over each cell.

Refinement of the plan's wording, made here before any run. The plan compares "3D/1D"
with the Monte Carlo's `s/t`. The Monte Carlo's `t` is not a one-dimensional cascade: it is
the three-dimensional cascade with its neutrinos laid on the primary's line. So the gate is
put on the 3D flux itself, with like-for-like yields:

- **(a) Zenith shape, like for like (gated).** Solver with kernels built from the Monte
  Carlo's own event pools (the directory the reference run reads,
  `/home/pigrange/mc3d_work/pools_fix`; see Corrections), so both use the same events.
  r = Φ_solver / s_MC per cell, divided by its solid-angle-weighted mean over the ten cos Z
  bins of the same species and energy band. Pass: at least 95% of cells within
  max(2%, 2σ_MC) of 1; and for each cos Z row, the mean over species and bands below 1 GeV
  within max(1%, 2σ_MC of that mean) of 1.
- **(b) Level, like for like (reported, with a trigger).** The mean of r before
  normalisation, per species and band. A deviation above 5% triggers one diagnosis cycle
  before decision point 1.
- **(c) Kernel statistics (reported).** (a) and (b) repeated with the 10^5-event kernels.
  The difference from the pool kernels measures the effect of the 2000-event pools on the
  Monte Carlo.
- **(d) Plan wording (reported).** Solver 3D over its own straight-ahead limit, against
  `s/t`, with the caveat above.

Reported cell by cell in every case: rows cos Z 0 to 0.1 and 0.1 to 0.2 below 0.4 GeV (the
engine's E_off v4 is about 8% high there) and the band 0.10 to 0.16 GeV (engine 5 to 9% low).

**G1.4 Kernel statistics in the flux (gated).** Kernels from two disjoint halves of the
10^5-event samples give fluxes within 0.5% in every G1.3 cell. If not, the nodes responsible
are regenerated at 10^6 events and the gate is re-run.

**G1.5 Cost (gated).** One C1 solve, all species, measured: at most 10 core-minutes and 8 GB.

## Decision point 1

After C1 the PI decides on C2. G1.1 or G1.3(a) failing after one diagnosis cycle stops the phase.

## Corrections

- 2026-11-18, before any G1.3 run or solver output existed. G1.3(a) named the pool
  directory `/home/pigrange/mc3d_work/pools`. That is the pre-fix pool set (above 80 GeV
  its n, pbar and nbar events were generated as protons, `tools/mc3d/MILESTONE3_RESULTS.md`
  section 0.1). The reference run, like every physics run since 2026-10-11, reads
  `pools_fix`. The gate's content, "the Monte Carlo's own event pools", is unchanged; only
  the path is corrected.
- 2026-11-18, same status. The reference run uses production B's primary model
  (`--model GSFG:GH`) and `--thresholds chain`. The solver run of G1.3 uses the same
  primary spectrum, taken from `tools/mc3d/primaries.py`. G1.1 keeps H3a in both MCEq and
  the solver; the primary model only sets the initial condition.
- 2026-11-19, after the reference run and before any solver output was compared with it.
  The Notation section takes σ_MC from the per-primary squared sums, "cross-checked against
  the spread over independent seeds". The cross-check fails: the squared-sum error is 3.4
  times smaller than the spread over the ten runs, because the 12 azimuthal copies of a
  primary are correlated. σ_MC of a cell is therefore the chunk-spread estimate
  (`*_err_task` in `c1/mcref/mcref_fieldfree.npz`; its ratio to the seed spread is 0.99 and
  the ten runs scatter about their mean with rms 0.98 in its units). For the row means of
  G1.3(a), σ is the spread over the ten runs of the row mean itself, divided by √10, which
  includes the correlation between cells. Both are wider than the squared sums would give;
  they were fixed without sight of any solver output.
- 2026-11-19, same status. For like-for-like in G1.3 the solver's initial condition is the
  reference run's: GSF proton and neutron fluxes (`primaries.py`, `GSFG:GH`, energy
  convention "total"), kinetic energy per nucleon from 1 to 1000 GeV, nothing outside.
- 2026-11-19, same status. The range in the previous entry is wrong: the reference run
  covers kinetic energy per nucleon from 1 to 3162 GeV. `--nstrata 7` takes the first
  seven strata of `sky.STRATA = logspace(0, 4, 9)`, whose upper edge is 10^3.5
  (`tools/mc3d/sky.py`, `build_tasks`; confirmed by calling it). `PLAN_CONFIG.txt` and
  the reference's report say 1 to 1000; the run itself is what the source says. The
  gate's content, the reference run's own initial condition, is unchanged: the kernel
  sets use 1 to 3162 GeV. Found by the kernel-set builder in the source, without sight
  of any Monte Carlo output. Cutting at 1000 GeV would have lowered the solver by 1.8
  to 3.5% at 3 to 10 GeV (builder's measurement, straight ahead).

## C1 closing cycle

Written 2026-11-20, before any run of the cycle (decision of the PI of 2026-11-20, last
section). The comparison is no longer blind: the solver's cells were compared with the
reference on 2026-11-19. What follows is fixed before the changed code or the changed
kernel sets exist.

**Changes to the frozen state (rule 4), and nothing else.**
1. `solver._interp_log`: where the four stencil values span more than a factor 1e3, the
   log-cubic value is bounded by the smallest and the largest of them
   (`c1/diag_straight/proposed.diff`, as proposed on 2026-11-19).
2. Monte Carlo-matched kernel sets: the cross section of the nucleons, which in the
   Monte Carlo turns on inside the bin of 1.26 to 1.58 GeV. The treatment is derived
   from the Monte Carlo's own interaction-length function and from the distribution
   of the nucleons inside the bin, not from any tally and not from the size of the
   offset seen in G1.3(b). Its check needs no tally: the probability that a nucleon of
   that bin interacts over X g/cm2, kernel set against the direct integration of the
   Monte Carlo's rule, for X from 100 to 10 000 g/cm2 (reported).

Grids, L, sweeps, ray sampling, cell averaging and the reference stay as frozen on
2026-11-19. A gate script changes only in its paths, and `g1_3.py` in the count below.

**Gates.** G1.0, G1.1 and G1.2 are re-run in full, as written, on the changed code. The
new state (commit, kernel sets with their hashes) is then written to `RESULTS_C1.md`,
and G1.3, G1.4 and G1.5 are re-run in full on it, by an agent that wrote neither the
solver nor the kernel sets. All are evaluated as written, with one amendment. No change
of this cycle addresses the failures of G1.1 and G1.2 (ground muons); they are reported
as they come out.

**G1.3(a), amended.** r and its normalisation as written. Pass: at least 373 of the 400
cells within max(2%, 2σ_MC) of 1; and the row-mean condition as written. 373 is the
count that an exactly right solver reaches or exceeds in 95% of the cases with this
reference. It is computed from the reference alone (`c1/close/manager/null_count.py`:
independent Gaussian errors of size σ_MC, 200 000 samples, P(count < 373) = 0.050,
P(count < 380) = 0.36). Resampling the ten runs instead gives a wider distribution and
a lower number (344); the stricter one is taken. The count is also reported against the
380 of the original text. The amendment is made with knowledge of the first result (377
on the state of 2026-11-19).

Reported with G1.3, not gated: the chi2 of the 400 cells, and the part of the shape
difference that is common to the ten runs with its 2σ bound, both as in part A of the
diagnosis cycle.

**Test of the candidate for the level above 0.4 GeV (reported, not a gate).** Candidate:
the energy discretisation of the kernels (parent at the bin centre; `LIKE_FOR_LIKE.md`,
section 3, item 2). Variant kernel sets are built for this test only and used for no
gate: the parent of the interaction and decay channels is spread over its bin with a
weight T^-γ, (A) γ = 2.7, (B) γ = 1, (C) γ per species and bin from the slope of the
production spectrum that the kernel set itself gives for the primary spectrum in use.
Straight-ahead solves, variant against the changed set, for the full primary spectrum
and for the strata of 3.16 to 10, 10 to 31.6 and 31.6 to 100 GeV per nucleon. The
builder reports the change of the flux without sight of any tally. The manager compares
it with the excess over `t` (bands from 0.4 to 10 GeV, cos Z 0.1 to 1, the four species;
in part C: full spectrum +1.74 +- 0.20%, strata +2.2 +- 0.5%, +1.5 +- 0.4%, +0.9 +-
0.5%), re-measured on the changed set with the script of part C. Wording fixed in
advance, on variant (C) and the full spectrum: "explained" if the excess left is within
0.6% of zero; "not explained" if more than two thirds of it is left; "partly explained"
in between. The strata and the variants (A) and (B) are reported next to it. A variant
that cannot be built within the budget of the cycle is reported as not built, and the
candidate stays untested to that extent.

Correction of 2026-11-20, made before any solve on the changed kernel sets was compared
with a tally. The +1.74 +- 0.20% quoted above for the full spectrum was computed with
nine of the ten runs; the three strata values are from all ten. The same statistic with
the ten runs gives +1.52 +- 0.20% on the state of 2026-11-19
(`c1/close/manager/level_stat.py`, which fixes the statistic: per band the flux summed
over the four species and cos Z 0.1 to 1, solver over `t`; mean over the seven bands
from 0.4 to 10 GeV weighted by the inverse variances, the bands taken as independent, so
that its error is a lower limit). The wording does not depend on that number: it refers
to the excess re-measured on the changed set.

**After the cycle** the manager reports to the PI. The recommendation given before the
cycle stands: stop the phase if G1.3(a) as amended fails, or if the level above 0.4 GeV
is "not explained". Compute: about 15 core-h, no new Monte Carlo run.

## C2. Azimuth and the cutoff sky, no bending

Written 2026-11-20, after the PI's decision of that date (last section) and before any
C2 code, Monte Carlo run or solve exists. The plan's text of the stage is `PLAN.md`,
section 4, C2. Rules 1 to 3 apply as written.

- Rule 4 applies with `RESULTS_C2.md`. The settings (grids in μ, φ and location, L,
  sweeps, ray sampling, kernel sets, cutoff skies with their hashes, reference altitude)
  are written there after G2.0, G2.1, G2.2, G2.4 and G2.5, and before the solver's
  output with the cutoff is compared with a Monte Carlo tally for the first time.
- Rule 5 applies to G2.3: it is run by an agent that wrote neither the solver, the
  kernel sets nor the cutoff skies.
- The agents that write the solver and the cutoff skies do not open the reference of
  G2.3 before the freeze. The agent that runs the reference compares nothing with the
  solver.

**Carried from C1.**
- G1.1 and G1.2 are on record as failed for ground muons (accepted by the PI until C3).
  The gates of C2 are on the four neutrino species. Ground muons are reported where a
  gate has them.
- G1.5 is on record as failed. The cost of C2 is measured first (G2.6) and brought to
  the PI.
- Kernel sets: those frozen in the closing cycle (`RESULTS_C1.md`, section 5; parent at
  the bin centre). In an absolute comparison with the Monte Carlo the solver is
  therefore expected about 1.8% high from 0.4 to 10 GeV, as measured in C1. G2.3 is
  gated on quantities in which this level cancels.

**Notation.** Cells: the four neutrino species × the ten energy bands of G1.3 (0.1 to
10 GeV) × ten cos Z bins from 0 to 1 × twelve azimuth bins of 30°, 4800 in all. Zenith
and azimuth are those of `tools/mc3d/scoring.py`: in the local frame of the point where
the neutrino crosses the ground; azimuth of the direction the neutrino comes from, from
north through east. Φ_cut is the flux with the cutoff. Φ_0 is the flux with the
transmission set to 1, averaged over azimuth. K = Φ_cut / Φ_0 is the cutoff factor of a
cell.

**G2.0 Cutoff sky against direct back-tracing (reported, with a trigger).** The
transmission that `boundary.py` gives a primary (nucleus group, kinetic energy per
nucleon, point and direction on the injection sphere) against the verdict of
`tools/mc3d/cutoff.py` (`gate`, then `trace_gated`) for the same state. States: at least
20 000, drawn as the reference run draws its primaries (`cutoff.sample_test_states`),
rigidity below 60 GV; states that the sky does not cover are counted and left out.
Classes: rigidity 0 to 5, 5 to 10, 10 to 20 and 20 to 60 GV × cos of the zenith at
injection 0 to 0.25, 0.25 to 0.5 and 0.5 to 1 × four azimuth quadrants centred on
north, east, south and west. Per class: mean transmission of the sky against the
allowed fraction of the verdicts. A class in which they differ by more than
max(0.02, 2σ), σ the binomial error, triggers a check of the sky before the freeze.

**G2.1 Transmission 1 reproduces C1 (gated).** The C2 solver with the transmission set
to 1 everywhere, assembled exactly as for G2.3 (location grid, interpolation, average
over the 10° cap), against the C1 solve `c1/close/g13/pool2000.npz`: every G1.3 cell, in
each of the twelve azimuth bins, within 0.2%.

**G2.2 Straight-ahead limit with the cutoff against MCEq (gated).** At Kamioka
(36.4267° N, 137.31° E), cos Z = 1, 0.75, 0.5, 0.25, 0.15, 0.05, azimuth 0°, 90°, 180°
and 270° (21 directions; the vertical once). Solver: straight-ahead limit, boundary from
the cutoff sky for that line of sight. MCEq: same zenith, the spectrum of each nucleus
group multiplied by the same binned transmission of that line. Otherwise as G1.1 with
energy loss on (same database, population, atmosphere, H3a, observation level).
Pass: the four neutrino species within 1% in every MCEq bin from 0.1 to 100 GeV.
Ground muons are reported.

**G2.3 Cutoff and azimuth against the Monte Carlo.**

Reference (WP 2.3): `tools/mc3d/sky3d.py` at Kamioka with the cutoff on and no bending.
The command is that of the field-free reference of C1 (`c1/mcref2/scripts/run_all.sh`:
`--model GSFG:GH --nstrata 7 --chunk 10000 --r-thr 0 --no-bend-primary --no-muon-field
--thresholds chain --muon-clock converged`, pools `pools_fix`) without `--no-cutoff`.
- Twenty runs of equal size, seeds 900000000 + 20000000 j, j = 0 to 19 (no seed of an
  earlier run).
- Size: 2×10^5 primaries per run, the plan's 4×10^6 in all. 5×10^5 per run instead if
  a pilot (own seed, not part of the reference) projects at most 55 core-h in total
  for that. The size is chosen on cost alone, before the runs.
- `--upgoing` is added if the pilot shows that it costs less than 10% more.
- Tallies used: `s` (each of the twelve azimuthal copies of a primary with its own
  cutoff verdict) and `n` (no cutoff, copy 0), in the flux measure, in the cap of 10°
  around the site.

Amended on 2026-11-23 by decision of the PI, before any solver output with the cutoff
was compared with a tally: the reference is replaced by twenty runs with the event
plane turned (`--event-roll`, seeds 1500000000 + 20000000 j). The bullets above are
kept as first written. The reasons and the amendment are in "C2, dated entries".

Statistics: `gates/c2_stats.py`, committed with this text. The same functions serve
the reference, the count thresholds and the solver.
- K_MC = `s`(cell) / (Σ_az `n` / 12).
- σ of any statistic: delete-one-run jackknife of that statistic over the twenty runs.

Refinement of the plan's wording, made here before any run. The plan gates "F", the
table factor `s/t`. Two reasons against that, both from C1. The Monte Carlo's `t` is not
what the solver's straight-ahead limit computes (G1.3). And an absolute comparison
carries the 1.8% level and the full sampling error of the cascades. The cutoff factor K
isolates what C2 adds. In the Monte Carlo its numerator and its denominator come from
the same showers, so most of the sampling error cancels. Measured on the field-free
reference of C1 with the azimuth kept, where K is 1 by construction: K scatters over
the 4800 cells with an rms of 1.25% at 10^7 primaries and 2.1% at 4×10^6, against 1 to
10% for the flux of one azimuth cell at 10^7. With the cutoff the cancellation is
weaker; the jackknife measures what is left.

Solver, like for like:
- kernel set `kernels/mc_close/ks_mc_pool2000_L32_losson.npz` (sha256 beginning
  `32b4215d5bf0de6d`);
- initial condition of the reference run: the nucleon fluxes of each nucleus group
  (`tools/mc3d/primaries.py`, `GSFG:GH`), kinetic energy per nucleon from 1 to 3162 GeV,
  superposition, rigidity R = (A/Z) p (`cutoff.rigidity_gv`);
- transmission of a primary line from `tools/mc3d/cutoff.py` with its defaults (IGRF-14
  at 2020-01-01, injection sphere at 100 km, re-entry rule at that sphere), at the state
  where the line enters the injection sphere, as the Monte Carlo tests each copy;
- Earth radius 6371 km;
- flux averaged over the 10° cap, each ground point with its own local frame, and over
  each cell;
- Φ_0 from the same assembly with the transmission set to 1 (the solve of G2.1).

Parts:
- **(a) Cutoff factor per cell (gated).** |K_solver − K_MC| ≤ max(0.03 K_MC, 2σ) in at
  least N_a of the cells counted. A cell is counted if `s` is filled in at least half
  of the runs; the others are listed.
- **(b) East-West (gated).** Per energy band and cos Z row, the four species summed:
  a_c = Σ Φ_cut cos(az) / Σ Φ_cut and a_s = Σ Φ_cut sin(az) / Σ Φ_cut over the twelve
  azimuth bins, az at the bin centres. Both within max(0.01, 2σ) of the Monte Carlo's,
  in at least N_b of the 100 pairs of band and row. The floor of 0.01 is an addition to
  the plan's "within 2σ_MC"; it is a 2% error of the modulation, of the size of the 3%
  of (a).
- **(c) Horizontal over vertical (gated).** Per energy band: H = K(cos Z 0 to 0.2) /
  K(cos Z 0.8 to 1), each K from the sums over the species, the azimuth and the two
  rows. Within max(2%, 2σ) of the Monte Carlo's in at least N_c of the 10 bands.

N_a, N_b and N_c are the counts that an exactly right solver reaches or exceeds in 95%
of the cases. They are computed from the reference alone by `gates/null_count_c2.py`
(committed with this text, before the reference exists): the larger of two null models,
independent Gaussian errors of size σ and resampling of the runs, as in the closing
cycle of C1. The three numbers are written here as a dated entry before any solver
output with the cutoff is compared with a tally. The count of (a) is also reported
against 95% of the cells counted, the plan's wording.

Amended on 2026-11-23, before the reference was combined or compared with anything: the
thresholds are those of a third null model, half of the runs against the other half.
The paragraph above and the one below are kept as first written. The amendment, its
reasons and what it costs are in "C2, dated entries".

What the choice costs. With three gated parts at 95% each, an exactly right solver
fails at least one of them in up to 14% of the cases. Where the two null models
differ, taking the larger number makes a right solver fail that part more often than
5% if resampling is the truer model. Both numbers of each part are reported.

Reported, not gated:
- **(d) Absolute.** r = Φ_cut,solver / `s` per cell, and its mean per species and band
  (expected level: about +1.8% above 0.4 GeV).
- **(e) Level of K per band**, the species, the zenith and the azimuth summed, solver
  against Monte Carlo. A band outside max(2%, 2σ) triggers one diagnosis cycle before
  decision point 2.
- **(f) Plan wording.** Solver 3D with the cutoff over its own straight-ahead limit with
  no cutoff, against `s/t`, with the caveat of G1.3.
- **(g) Smaller cap.** (a) to (c) for the cap of 5°.
- **(h) Up-going rows near the horizon**, if the reference has the tallies `us` and
  `un` and the assembly covers the far side: (a) for cos Z from −0.2 to 0.

**G2.4 Homogeneity (gated).** Halving the spacing of the location grid, and moving the
reference altitude at which a line of sight is attached to a location, each move no
cell of Φ_cut of G2.3 (cap of 10°) by more than 0.5%. The two variations (the spacings,
the altitudes) are fixed here as a dated entry once `DESIGN.md` names the location grid
and the reference altitude, before any C2 solve with the cutoff. Fixed on 2026-11-23
("C2, dated entries"), together with two additions: G2.7 (gated) and G2.8 (reported).

**G2.5 Numerical convergence with the azimuth (gated; an addition to the plan).** At
one location, the grid location nearest the site, with the cutoff, on the ground flux
of that location in the cells of G2.3:
- (a) doubling, one at a time, the φ nodes (or azimuthal modes), the μ grid and the
  Legendre order L moves no cell by more than 0.5%;
- (b) the cutoff sky rotated by 30° about the vertical gives the flux moved by one
  azimuth bin, every cell within 0.5%;
- (c) the same-bin sweep residual is below 1e-4 in every energy bin.

**G2.6 Cost (reported, no threshold).** One location solve with the cutoff, and the full
set of solves of G2.3, in core-minutes and GB (`/usr/bin/time -v`, pinned cores). The
first measurement goes to the PI before the solves of G2.3, with what it projects for
G2.4 and for the global grid of C5.

**Decision point 2.** After C2 the manager reports to the PI, who decides on C3. The
manager's recommendation is fixed in advance: stop the phase if, after one diagnosis
cycle, G2.3(a) fails, or if G2.4 does not converge on a finer location grid (the plan's
stop rule). Compute: the plan's about 100 core-h. What goes materially beyond is brought
to the PI before it is spent.

## C2, dated entries

The entries that section C2 announces ("written here as a dated entry"), and the
amendments of its gates. Each is committed before the run it governs. Files named
`c2/...` are under `/home/pigrange/mc3d_work/runs/native3d/`.

### 2026-11-23. Count thresholds of G2.3 (N_a, N_b, N_c): amendment

**Standing.** The fault was found on 2026-11-20 while the reference ran, and the session
ended before the amendment was written. The twenty runs ended on 2026-11-20 at 19:24.
So this text is committed after the reference exists, which the first text did not
intend. What holds at the time of this commit:
- the runs are not combined, and no file of G2.3 statistics exists;
- the manager, who wrote the amendment and its scripts, has opened no tally of
  `c2/mcref/` (only the progress log, the run script and directory listings);
- no C2 solver code exists.

The PI was given the fault and the rule below and approved it on 2026-11-23 ("Proceed as
proposed"; last section).

**What changes.** N_a, N_b and N_c are the 5th-percentile counts of a third null model,
half of the runs against the other half (`c2_stats.null_split`). They are no longer the
larger of the Gaussian and the resampling numbers. Everything else of G2.3 stands: the
statistics, the tolerances, the cells counted, the 95%, the reported parts.

- For a random half A of the twenty runs and its complement B,
  d = (stat(A) − stat(B)) / 2 stands for the deviation of the reference from the truth.
- The error that goes with it is the jackknife error with d taken out:
  e² = (ν σ² − d²) / (ν − 1), ν = 19.
- One draw counts the items in which a solver at the reference value is inside the
  tolerance of a reference at value + d with error e. 20 000 draws.
- N is the largest count that at most 5% of the draws fall below.

The numbers of the first rule are computed and reported next to the new ones
(`threshold_first_rule`). They decide nothing.

**Why.** Before any tally was opened, the manager tested the first rule on synthetic
references with known truth (`gates/calib_null_c2.py`). A synthetic reference has twenty
runs of Poisson events. The exactly right solver is the truth itself. Three models of
how the twelve azimuth cells of a ring share their primaries: `indep` (not at all),
`corr` (same neutrinos, independent verdicts), `nested` (same neutrinos, verdicts nested
in rigidity, which is what twelve rotated copies of one primary give). The table gives
how often the exactly right solver falls below the threshold of part (a); 5% is
intended. "Events" is the number of events per azimuth cell and run with no cutoff in
the best-filled cell; the counts fall by a factor 100 over the ten bands. 200 references
per line unless stated. A negative number in the last column: the threshold could be
raised by that much.

| Model, events | Cells on the 3% floor | First rule | Half against half | Cells to lower it for 5% |
|---|---|---|---|---|
| indep, 300 | 0.1% | 100% | 6.0% | 2 |
| indep, 1500 | 14% | 99% | 3.0% | −3 |
| corr, 60 | 14% | 100% | 38% | 20 |
| corr, 300 | 72% | 39% | 3.5% | −1 |
| nested, 60 | 14% | 88% | 11.5% | 12 |
| nested, 150 | 44% | 66% | 5.5% | 6 |
| nested, 300 | 72% | 43% | 5.5% | 2 |
| nested, 1000 | 99% | 16% | 7.5% | 4 |
| nested, counts of the dry run (300 references) | 36% | 82% | 13.3% | 22 |
| nested, the same with counts 29% too high (300) | 44% | 72% | 11.0% | 22 |
| corr, the same with counts 29% too high (150) | 44% | 95% | 24% | 13 |

"Counts of the dry run": the event counts per ring of the field-free reference of C1
with the azimuth kept (10^7 primaries, the size of the reference of G2.3), with a
synthetic cutoff factor. The first of the three lines is the nearest to what the
reference is expected to be. The other two were run with an estimate of the counts that
is too high by 29% on average (corrected since in `calib_null_c2.py`). Statistical
error of a rate: 1.5 to 3 points.

Causes of the first rule's failure:
1. The Gaussian null model treats σ as known. It is a jackknife estimate with 19 degrees
   of freedom, and 2σ then covers 94.0%, not 95.45%.
2. With independent items the null model understates the spread of the count when the
   twelve azimuth cells of a ring share their primaries.
3. In part (a) the resampling number never exceeded the Gaussian one, in any reference.
   "The larger of the two" was always the Gaussian number.

**What is left in the amended rule.** At the expected event counts an exactly right
solver fails part (a) in about 13% of the cases with the `nested` model, not in 5%. In
cells with few events and a cutoff factor near 1, the deviation of a cell and its error
estimate are correlated (skewed counts). The half-against-half model makes them
independent and counts about 12 cells of about 4770 as inside too often. A threshold
about 20 cells lower would give 5%. Parts (b) and (c): 0 to 4% in every test.

**Calibration at the reference's own event counts (reported).** The strictness that is
left is measured on the reference and reported. It is not corrected. Commands, fixed
here before the reference is combined (REF is the combined reference):

    calib_null_c2.py nested 0 0 150 SEED OUT_SEED.json REF.npz ref    SEED = 51 52 53 54
    calib_null_c2.py --calib CALIB.json OUT_51.json OUT_52.json OUT_53.json OUT_54.json
    null_count_c2.py REF.npz --outdir DIR --calib CALIB.json

That is 600 synthetic references of twenty runs, model `nested`, drawn at the event
counts and the cutoff factors estimated from the reference (cap of 10°), with 400 draws
of each null model per reference. Output: the rate at which the exactly right solver
falls below the half-against-half threshold, and Δ_a, the smallest number of cells by
which the threshold would have to be lowered for a rate of at most 5%.

How it is read, fixed here:
- The gate decides on N_a of the half-against-half model of the reference itself. The
  calibration changes no threshold.
- A count of (a) below N_a and at or above N_a − Δ_a is a FAIL. It goes to the PI with
  Δ_a and the measured rate.
- If the measured rate is above 10%, or if there is no calibration, the result of (a)
  carries that as a caveat, pass or fail.
- Parts (b) and (c), and the thresholds of the 5° cap (part g, reported): no
  calibration.

Validation of the calibration (2026-11-23, `c2/manager/calib/valid/`). Truth known,
`nested`, counts of the dry run: rate 13.3 ± 2.0%, 22 ± 7 cells for 5% (300
references). The calibration was then run on three synthetic references drawn from that
truth, from their tallies alone, 150 references each: 12.7%, 9.3% and 17.3% (each ± 3
points; pooled 13.1 ± 1.6%), Δ_a = 26, 10 and 20. It recovers the rate within the
statistics. Δ_a from 150 references is uncertain by 5 to 14 cells; with the 600 fixed
above about 4 are expected. Not modelled by the calibration: event weights, and several
neutrinos of one shower falling in different cells. The half-against-half model itself
works on the runs and keeps both.

**What N_a detects.** Fraction of synthetic references on which a wrong solver fails
(`nested`, 150 to 1000 events, 60 references each):
- cutoff factor 1% too high everywhere: (a) fails in 95 to 97%;
- 2% or more too high: 100%;
- East-West error of 2% cos(az): (a) and (b) 100%;
- horizon 2% too high, falling to 0 at the vertical: (a) 100%, (c) 93%.

The plan's wording, 95% of the cells counted, detects a uniform error of about 2%. N_a
is about twice as strict. `g2_3.py` reports both counts. The gate is N_a.

**What the choice costs, restated.** With (a) at about 13% and (b) and (c) at up to 4%
each, an exactly right solver fails at least one gated part in 15 to 20% of the cases.
The first text said up to 14%.

**Check on real tallies.** The scripts were run on the field-free reference of C1 with
the azimuth kept (`c2/manager/dryrun_fieldfree_az.npz`, ten runs; K = 1 by construction;
not the reference of G2.3). The solver K = 1 counts 4766 of 4800 cells. Half against
half: median 4768, N5 4758. First rule: 4750. In this file 86% of the cells are on the
3% floor, where both rules behave.

### 2026-11-23. Entries before the first C2 solve with the cutoff

The design of C2 is `DESIGN_C2.md` (the design agent's note of 2026-11-20 as delivered,
sha256 beginning `d56a0733ff04f05a`). The manager's review is `REVIEW_DESIGN_C2.md`. The
design is accepted with the conditions below. Where the note and this section differ,
this section holds.

In short: azimuth as Fourier orders m = 0 to M about the local vertical. The flux with
the cutoff is the C1 solve minus a linear map of the boundary deficit,
Φ_cut = Φ_C1 − J[D], D = B⁰ − B. J is the tangent of the C1 scheme with guarded
derivative rules. The cap average is one boundary. The cutoff skies come from
`cutoff.trace_gated`, per location of a grid about the site.

**G2.7 Linearisation (gated; an addition to the plan).** The exact derivative of the C1
solve is unstable below 1.6 GeV (`DESIGN_C2.md`, 1.6; measured on a reduced geometry).
The guarded tangent is not the exact derivative of anything, so its accuracy is known
only against nonlinear solves. Test, on the full geometry and settings of the frozen C1
solve (`RESULTS_C1.md`, section 5; kernel set of G2.3), with two deficits that the
nonlinear C1 scheme can solve because they are symmetric in azimuth:
1. the isotropic step of the design's test 1: a smooth step in rigidity at 11.5 GV, 15%
   wide, R = p for protons and 2p for neutrons;
2. the azimuth average (order m = 0) of the deficit of the cutoff sky at the site, from
   `boundary.py`.

For each, Φ_lin = Φ_C1 − J[D] against Φ_nl, the nonlinear solve with the boundary
B⁰ − D, in the 400 cells of G1.3. Pass, for both deficits:
- (i) |Φ_lin − Φ_nl| ≤ 0.005 Φ_nl in every cell;
- (ii) |Φ_lin − Φ_nl| ≤ 0.01 (Φ_C1 − Φ_nl) in every cell with Φ_nl ≤ 0.95 Φ_C1.

Ground muons are reported. First setting: the prototype's (ρ = 0.1 on the source shape,
the source integral and the loss interpolation; the Simpson correction not guarded). On
the reduced geometry it gave 0.42% for (i) and 0.23% for (ii), so the margin of (i) is
small.

If it fails: one tuning cycle (guard on the Simpson correction; ρ per piece). Every
variant is run in full on both deficits and every result is reported. The setting that
passes is frozen in `RESULTS_C2.md`. If none passes, the gate is reported as failed. The
fallback of the design (chains in φ, two to three times the cost per boundary) is not
started without the PI. No solve of the mode path with a cutoff sky is run before
G2.7 has passed.

**G2.8 Mode path in the straight-ahead limit (reported, with a trigger; an addition).**
The orders m ≥ 1 have no nonlinear counterpart on the same code path. This check tests
their bookkeeping (frames, signs, phases, normalisation of the deficit). At the site,
the six zenith lines of G2.2 × 36 azimuth sectors of 10°, straight-ahead limit:
- path A: the nonlinear solve of each direction with that direction's own boundary (the
  path of G2.2);
- path B: the mode path with M = 18, which holds 36 sector values exactly, synthesised
  at the sector centres.

A difference above 1% for any of the four neutrino species, in any MCEq bin from 0.1 to
100 GeV, triggers a check of the mode path before the freeze. The check does not test
the kernel moments of order m ≥ 1: in the straight-ahead limit every order has the same
transport. If the mode path cannot be run in the straight-ahead limit at reasonable
cost, the agent says so and the check is reported as not done.

**G2.0, the draw and the frames.** The gate text leaves two points open.
- Draw: `cutoff.sample_test_states(seed, n)` with its default (`cap_deg=None`),
  rigidity below 60 GV. With `cap_deg=10` the lines that miss the ground would be left
  out, and they have their own code path in `boundary.py`.
- Location of a state: its line's first ground crossing or, for a line that misses the
  ground, the point under its tangent point. A state is covered if that location is
  within 10° of the site. Only covered states are traced. The others are counted.
- Size: at least 20 000 covered states, of which at least 2 000 on lines that miss the
  ground.
- Quadrants: in the local frame of the injection point.
- The classes and the trigger of the gate are evaluated on all covered states and,
  separately, on those that hit and those that miss the ground. For the last subset the
  classes are the four rigidity classes only.
- Reported in addition: 500 states above 60 GV on lines that miss the ground, traced.

**G2.4, the two variations.**
- (a) Spacing of the location grid: 5° (25 nodes on [−10°, 10°]² in azimuthal
  equidistant coordinates about the site) against 2.5° (81 nodes, which contain the 25).
- (b) Reference altitude: h_ref = 0 (a line of sight belongs to the location under its
  ground point) against h_ref = 15 km with the displaced location (the location of a
  ground cell is the point under its line's crossing of 15 km). Evaluated as in
  `DESIGN_C2.md`, 3.4: six shifted cap averages (shift 0, ±4° east, ±4° north, and 4°
  east with 4° north), interpolated quadratically in the shift, from sky tables at
  15 km on a 5° grid over [−15°, 15°]².
- Before the solves of (b), the interpolation error of the six-shift stencil is
  measured on the deficit itself, with no solve, against deficits built directly at the
  displacement of a set of test directions. If it exceeds 0.001 of the no-cutoff
  boundary anywhere, shifts are added first.

Pass for each, as the gate says: no cell of Φ_cut of G2.3 (cap of 10°, 4800 cells)
moves by more than 0.5%.

**G2.5(a), how "doubling the φ nodes (or azimuthal modes)" is read.** M against 2M,
from the partial sums of one run at 2M. In the design the orders are independent. The
agent shows this once on a reduced geometry: a run at M equals the partial sum of a run
at 2M to 1e-8. The μ grid and L are doubled in separate runs. The first solve (the
site, M = 12) gives the test for M = 6. If M = 6 fails it, M = 12 for all solves takes
C2 to or beyond the plan's compute and goes to the PI with G2.6.

**G2.1 and G2.5(b)** hold by construction in this design (D = 0 returns the C1 solve;
a rotation of the sky is a phase of the orders). They are run as written and test the
bookkeeping of the assembly only. G2.7 is the test of the m = 0 part.

**G2.2, how "H3a" is read.** The boundary of this gate uses the group weights of H3a,
as G1.1 did, on both sides. The solver side is the straight-ahead nonlinear path, one
chain per direction, not the mode path.

**G2.3(h)** is not evaluated in C2. The assembly does not cover the far side
(`DESIGN_C2.md`, 3.5).

**Conventions.** Transmission 0 on the lines of the ray family that never reach the
injection sphere. Transmission 1 above 60 GV. The azimuth of the cells is the arrival
azimuth of `tools/mc3d/scoring.py`.

**Reported with the skies:** the singular values of the deficits of the grid locations
(no solve). They say how many independent boundaries a set of locations needs, which
sets the cost of C5.

**Order.** G2.7, then the first solve with the full sky (the site, M = 12), whose cost
goes to the PI (G2.6) before the solves of G2.3. G2.0 is evaluated on the skies before
that solve.

### 2026-11-23. The reference of G2.3 and its count thresholds

**Reference.** `c2/mcref/c2ref_cutoff.npz`, sha256
`d293001c5e766f7ae0dadeb0a9b5ea2962185b796e2ab9431612322c01de0d39`, combined on
2026-11-23 from the twenty runs (report: `c2/mcref/WP23_REPORT.md`).
- Size: 5×10^5 primaries per run, 10^7 in all, with `--upgoing`. Cost: 36.93 core-h of
  CPU.
- Level of `n` against the field-free reference of C1 (`c1/mcref2`, tally `s`):
  0.9997 ± 0.0043.
- Cutoff factor per band, cap of 10°: 0.4135, 0.4657, 0.5449, 0.6327, 0.7103, 0.7866,
  0.8681, 0.9354, 0.9653, 0.9948 (errors 0.0014 to 0.0034; band 8: 0.0105).

**Thresholds.** Computed from the reference alone with the commands fixed in the
amendment above. Files in `c2/manager/thresholds/`: `calib.json` (sha256 beginning
`b8cbf29302ad1441`), `cap10/null_count_c2.json` (`c75056921859f12d`),
`cap5/null_count_c2.json` (`5e7ff953009ad9fb`).

| Part | Items counted | Threshold | First rule (decides nothing) |
|---|---|---|---|
| (a) cutoff factor per cell | 4800 | **N_a = 4639** | 4655 |
| (b) East-West harmonic per band and row | 100 | **N_b = 98** | 97 |
| (c) horizontal over vertical per band | 10 | **N_c = 8** | 8 |

Reported parts, cap of 10°: (d) 4504 of 4800, (f) 391 of 400. Cap of 5° (part g): (a)
4533 of 4776, (b) 95 of 100, (c) 8 of 10. In part (a), 2562 of the 4800 cells have the
3% floor as their tolerance.

**Calibration of (a) at the reference's own event counts.** 600 synthetic references,
model `nested`. An exactly right solver falls below N_a in 14.3 ± 1.4% of them (5%
intended; first rule 60.2%). Δ_a = 13: at 4626 the rate is 4.2%. As fixed in the
amendment:
- the gate decides on N_a = 4639;
- the rate is above 10%, so the result of (a) carries it as a caveat, pass or fail;
- a count from 4626 to 4638 is a FAIL that goes to the PI with these numbers.

**Standing.** These thresholds belong to this reference file. If the reference is
replaced (next entry), they are recomputed for the new file with the same commands,
before any comparison.
- The commands were fixed in commit `529b596`, before the reference was combined. The
  numbers follow from them and from the file.
- The threshold files were written between 15:31 and 15:38. The first solver output
  with a cutoff, a nonlinear solve of G2.7, was written at 15:43. This entry is
  committed after G2.7 (results log), so the file times are the record of that order.
- No output of the C2 solver has been compared with a tally. The manager opened the
  reference after commit `529b596` and has since read the result of G2.7. The manager
  compares neither with the other.
- This entry and the next hold more of the reference than the three counts (the cap
  radius, the azimuth of `n`, the effect of the roll). The solver agent is told not to
  read them before the freeze.

**Cap radius (reported).** The cutoff factor of the 10° cap is higher than that of the
smaller caps below 1 GeV: by 4.6 ± 1.2%, 3.8 ± 0.8% and 2.1 ± 0.3% against the caps of
2.5°, 5° and 7.5° in the lowest band, and by nothing above 1 GeV. The three ratios
follow the square of the cap radius in every band (χ² 0.1 to 2.1 for two degrees of
freedom; `c2/manager/dipole/caps.out`). That is what the average of a smooth, convex
function of the location gives: with K ∝ R_c^-1.7 and R_c ∝ cos⁴ of the geomagnetic
latitude, the estimate for the 10° cap is about 5%. Read as physical. It says that the
solver's cap average must carry the second order in the location, which G2.4 (a) tests.

### 2026-11-23. Azimuth artefact of the Monte Carlo: the event plane was not turned

**Found.** With no cutoff and no bending the flux at the site is flat in azimuth. The
tally `n` of the reference (copy 0 of each primary) is not. Sine component of `n`,
species and rows summed, cap of 10°, mean of the twenty runs:
- per band from 0.1 GeV up: −0.0507 ± 0.0027, −0.0360 ± 0.0031, −0.0163 ± 0.0031,
  −0.0064 ± 0.0034, −0.0070 ± 0.0036; the cosine component is zero within the errors;
- pooled over the three lowest bands: −0.0361 ± 0.0020 for all rows, −0.0552 ± 0.0039
  for cos Z 0 to 0.3.

More flux arrives from the west, most of all near the horizon and below 0.4 GeV
(`c2/manager/dipole/roll_test_before.out`, `rows.out`).

**Cause.** The event generators return every event with the same reaction plane, and
the Monte Carlo did not turn it.
- In the event pools the sum of the meson p_x per event is negative in every group of
  DPMJET-III pools (5 to 15 standard deviations per group) and for the meson
  projectiles of SIBYLL above 100 GeV (22 to 31). The sum of p_y is zero within the
  errors. The mean cos φ of the mesons about the beam goes down to −0.086 for
  DPMJET-III and to −0.013 for SIBYLL
  (`c2/manager/dipole/pool_azimuth_pools_fix_full.out`).
- `lorentz.rotate_to` puts the generator x axis on a fixed geographic direction: the
  cross product of the Earth's axis and the projectile direction. Every interaction
  therefore pushes its mesons toward the same side.
- This is an error of `tools/mc3d`. No run before today turned the events.

**Test, with its criterion written before the run was read**
(`c2/manager/dipole/CRITERION.md`). One run with the new option `--event-roll`: seed
1500000000, 5×10^5 primaries, otherwise the command of the reference; 2.64 core-h of
CPU; `c2/mcref_roll/sky/c2roll_s00_total.npz`, sha256 beginning `4c55f4eca615bb06`.
Statistic S: the sine component of `n` pooled over the three lowest bands. One run
without the roll scatters by 0.0090. Criterion: confirmed if |S| ≤ 0.018.
- Result: S = −0.0085, which is 0.9 standard deviations from zero and 3.1 from the mean
  without the roll. **Confirmed.**
- Reported: cos Z 0 to 0.3, −0.0159 (0.9 from zero, 2.3 from the mean without the
  roll); the lowest band alone, −0.0221 (1.8 from zero, 2.4 from the mean without the
  roll).
- What one run shows: the roll removes most or all of the dipole. The remainder is
  0.24 ± 0.25 of the value without the roll (`roll_test_after.out`).

**Effect on G2.3.** `n` enters G2.3 only through its azimuth mean, so its dipole does
not enter. `s` is filled from twelve copies of each shower, turned about the vertical of
the site. By argument, not measured: over the copies the sideways push averages out
except for a turn about the vertical (proportional to the sine of the latitude, 0.59),
which turns the East-West pattern of `s` by a small angle.
- Estimated size: 0.002 to 0.005 in the cosine component near the horizon below
  0.4 GeV (floor of (b): 0.01); up to about 1% in the cutoff factor of a cell there
  (floor of (a): 3%); a few to about ten cells in the count of (a). For comparison:
  Δ_a = 13, and the median of the null count is 28 cells above N_a.
- Measured with the one run (reported, no criterion; `roll_s_after.out`; in brackets the
  standard deviations of one run). Cosine component of `s` pooled over the three lowest
  bands, roll minus no roll: −0.0019 (1.8) for all rows, −0.0020 (0.7) for cos Z 0 to
  0.3. Sine component: −0.0017 (1.1) and +0.0034 (0.8). Cutoff factor per band: no band
  beyond 1.6. Horizontal over vertical: no band beyond 1.5. The sign and the size of the
  cosine shift are those of the estimate. It is not significant: one run cannot measure
  an effect of this size, and these deviations are wider than Gaussian (rms 1.15 to
  1.22 on the reference runs).
- Flux level of the run with the roll in the band 4 to 6.3 GeV: 23% (`n`) and 26% (`s`)
  above the mean of the reference runs (2.1 and 3.5 standard deviations). The cutoff
  factor does not move (0.7). The reference has one run 34% above its mean in `n` in
  that band. Read as rare heavy showers, not as an effect of the roll. Not followed up.

**Where the artefact is and where it is not.**
- Not in the solver. Its kernel sets are Legendre moments about the projectile
  (`kernelset_mc.py`), which is the average over the angle about the beam. The
  reference and the solver therefore differ by this artefact.
- Not at first order in the comparisons of C1. They used azimuth averages, and a turn
  about the vertical does not change an azimuth average (argument, not measured).
- In every tally with azimuth bins that `tools/mc3d` has produced, among them the Monte
  Carlo behind the product table `kamioka_3D_v2l.npz`. Its size there is not measured
  and is expected to be that of the estimate above. It becomes a known limitation in
  `tools/mceq3d/INTEGRATION.md` once it is measured.

**Code.** `sky3d.py --event-roll` (`pool.EventPool(roll=True)`): every drawn event is
turned by a random angle about its projectile. Off by default: every earlier run, its
signature and its random stream are unchanged. Test:
`test_pool.py::test_event_roll_is_a_rigid_random_rotation_about_the_beam`.

**Standing of the reference: open, for the PI.** The gate text names the twenty seeds
of the reference, and a second Monte Carlo reference is beyond the compute authorised.
Put to the PI on 2026-11-23:
- (A) keep the reference, with the artefact on record at its estimated size;
- (B) replace it by twenty runs with `--event-roll` (seeds 1500000000 + 20000000 j; the
  run above is j = 0). The thresholds are then recomputed with the same commands before
  any comparison. The present reference is kept and is compared with nothing but the
  new one.

Until the PI has answered, no solver output with the cutoff is compared with a tally.

### 2026-11-23. Reference of G2.3 replaced: twenty runs with the event plane turned

Decision of the PI of 2026-11-23 (last section), on the entry above. Written before the
runs j = 1 to 19 exist and before any solver output with the cutoff is compared with a
tally.

**What changes in G2.3.** Only the reference.
- Command: that of the first reference with `--event-roll` added
  (`c2/mcref_roll/scripts/run_roll.sh`). Code: the snapshot `c2/mcref_roll/code/`, equal
  file by file to `tools/mc3d` at commit `97a87be`.
- Twenty runs of 5×10^5 primaries, seeds 1500000000 + 20000000 j, j = 0 to 19. No
  seed of an earlier run: the task seeds of a run lie within 5×10^6 above its seed
  (`sky3d.build_tasks`), and the first reference ends at 1280000000.
- The tallies, the statistics, the parts (a) to (g) and their floors are unchanged.

**Run j = 0** is the run of the test in the entry above. It was made with this command
and this seed before this amendment, and the manager has read its tallies (same entry).
It enters as it is. No run is left out or repeated for what it contains. A run that
ends with an error is repeated with its seed.

**Runs j = 1 to 19:** `run_roll.sh 1 19 8-11,20,22-23 7`. Run 0 used six processes
and these use seven. By the code the number of processes sets no random stream: the
seed of a task is fixed by the seed of the run, the nucleus group, the stratum and the
chunk.

**Combination and checks.** `c2/mcref_roll/scripts/combine_roll.py` is `combine_c2.py`
of the first reference with the paths, tags, seeds and command of this one. Output:
`c2/mcref_roll/c2roll_cutoff.npz`, same arrays and units. Checks as for the first
reference: integrity of the twenty totals, the number of showers, the level of `n`
against the field-free reference of C1.

**Thresholds.** N_a, N_b and N_c are recomputed on the new file with the commands of
the amendment of 2026-11-23, outputs in `c2/manager/thresholds_roll/`. They are written
here as a dated entry before any comparison. The thresholds of the first reference no
longer gate anything and stay on record.

**The first reference** (`c2/mcref/c2ref_cutoff.npz`) is kept. No solver output is
compared with it. It is compared with the new one only, as follows.

**The two references compared (reported, not a gate; fixed here).** By the manager,
script `c2/manager/dipole/two_refs.py`, cap of 10°. Error of a difference: the
jackknife errors of the two references in quadrature.
1. `n`, the species summed: sine and cosine components per band and pooled over the
   three lowest bands, for all rows and for cos Z 0 to 0.3, in both references. The
   roll is said to remove the artefact if the pooled sine component of the new
   reference is within two errors of zero in both sets of rows. Otherwise the remainder
   is reported as unexplained.
2. `s`: a_c and a_s pooled over the three lowest bands, for all rows and for cos Z 0
   to 0.3, new minus first. This is the size of the artefact in the quantity of
   part (b). It is set against the estimate of the entry above (sign and size).
3. Per band and row: the differences of a_c and a_s. Reported: the largest, the number
   above the floor of 0.01, and the rms of the differences over their errors.
4. K per cell: the rms of the differences over their errors, the number beyond 2 and
   beyond 3, the number of cells that differ by more than 3% of K, and the mean
   relative difference per band for cos Z 0 to 0.3.
5. K per band and H per band (the statistics of (e) and (c)): the differences over
   their errors.

**Product table.** Items 2 to 4 measure the artefact in this configuration (cutoff on,
no bending). For `kamioka_3D_v2l.npz`, made with bending, they are an estimate and not
a measurement. The entry in `tools/mceq3d/INTEGRATION.md` is written with them.

**Compute.** 39 to 50 core-h for the nineteen runs and about 2 for the thresholds,
authorised by the decision. C2 then stands at about 112 to 135 core-h at the design's
solve costs, against the plan's about 100. The cost of the solves is open (G2.6).

**Blindness.** The agents that write the solver and the cutoff skies do not open
`c2/mcref_roll/` before the freeze, as for `c2/mcref/`.

### 2026-11-23. G2.0 triggered: the check of the sky before the freeze

**Outcome of G2.0: TRIGGER in one class of 100** (solver agent, milestone B; result
file `c2/solver/gates/G2.0/G2.0.md`, sha256 beginning `298f839300be9ea1`).
- 64 916 covered states below 60 GV, 2 000 of them on lines that miss the ground. All
  states: sky 0.1741, verdicts 0.1718.
- The class: 5 to 10 GV, cos Z at injection 0.25 to 0.5, south, 659 states. Sky
  0.1062, verdicts 0.0774, difference +0.0288, tolerance 0.0208.
- The gate text asks for a check of the sky before the freeze. The agent stopped there
  and handed back.

**Checked by the manager** (`c2/manager/g20/recheck.out`, from the stored states; no
tracing). The class table of the agent is reproduced. The difference is not one
fluctuation. Mean of d = sky − verdict over the states, with the error of that mean:
- 4 to 5 GV +0.0037 ± 0.0007; 5 to 10 GV +0.0108 ± 0.0017, positive in 10 of 12
  classes; 10 to 20 GV −0.0020 ± 0.0025; 20 to 60 GV −0.0015 ± 0.0010.
- In counts: the sky allows about 150 states more than the 11 150 of the verdicts
  (+1.3%), about +170 at 4 to 9 GV and −20 above. At 5 to 10 GV it is +7.4%.
- Where the sky gives a value between 0.1 and 1, the verdicts are lower by 0.04 to
  0.06.
- These errors hold the test sample only. The draws of the tables (one azimuth and one
  rigidity per cell, the same at every location) are a second source of scatter that
  is frozen in the sky. Its size is not known.

**Question of the check.** Is the excess at the foot of the cutoff edge (a) a bias of
the interpolation between locations, (b) a bias of another interpolation, (c) the
frozen scatter of the table draws? How large is it in the quantity the solver uses?
- Why (a) is the first suspect: at fixed direction and rigidity the transmission is a
  step in the location. The cutoff rigidity changes by about 18% over 5° of latitude.
  The bilinear value between two tables is a ramp over that range, so the edge is
  smeared: too much transmission at its foot, too little at its top.

**Steps, each written down before it was run** (`c2/manager/g20/CHECK.md`: steps A to
C before step A; step D after step A). This entry is committed before the tables of
B, C and D are read.
- **A. Stored states, no tracing.** Least squares of d on c_x = 4 t_x (1 − t_x), c_y
  and c_n for 4 to 10 GV, with robust errors; t_x, t_y the weights of the state's
  location on the grid, t_n its weight between two line nodes. Predicted slope on c_y
  if the latitude makes all of the excess: about 0.013. Expected errors about 0.005.
  A can point; it cannot decide.
- **B. Five tables at mid locations**, with the draws of the base tables (same seed,
  nodes, sectors, ladder; h_ref = 0): (0, ±2.5°), (±2.5°, 0), (2.5°, 2.5°). The
  bilinear value of the 5° tables against the direct table, state by state.
  - B1: allowed count over the ground line nodes and the sectors,
    E = N_bilinear / N_direct − 1, error by a jackknife over the 36 sectors. Ranges:
    foot 4.27 to 10.73 GV, middle 10.73 to 19.07 GV, top 19.07 to 60 GV, all. Tangent
    nodes apart.
  - Prediction if (a) makes the excess: about +11% in the foot range at (2.5°, 2.5°),
    negative at the top. A scale, not a value: the weights of G2.0 and of this count
    differ.
  - **Criterion.** E_foot at (2.5°, 2.5°) of +5.5% or more and at least two errors
    from zero: (a) explains the excess. Below +2.75%: it does not. Between: in part.
  - B2, reported: the same comparison in the solver's quantity. Transmission of the
    proton group per energy bin (group weights of the solver, mean over the sectors),
    bilinear over direct minus 1, mean over the ground line nodes, per location. Read
    against 0.5% (G2.4) and 3% (floor of G2.3(a)).
- **C. A second realisation of the site table**, seed 20261124. Against the base site
  table: the allowed count per range of B1 and the quantity of B2. The difference over
  √2 is the scatter of one realisation at one location. Reported. It does not say
  whether the excess of G2.0 is frozen scatter; that needs a second set of 25 tables
  (2.4 core-h), built only if B says (a) does not explain the excess.
- **D. A site table on the midpoints of the line nodes**, seed 20261125: the 30
  midpoints in ground zenith angle (the horizon included) and the 14 midpoints in
  tangent altitude. For each midpoint, the mean of its two neighbours in the base site
  table against the direct table.
  - E = N_interpolated / N_direct − 1 over the ground midpoints, in the ranges of B1
    and for ground zenith 0 to 60°, 60° to 80° and 80° to 90°; jackknife over the
    sectors. The draws of different nodes are independent, so the expected error is
    about 0.3% for all ranges together.
  - If the line-node term of step A (below) is a bias of the interpolation: E_all
    about −3%. If |E_all| is below 1% and within two errors of zero, the term is read
    as chance. Reported, with the quantity of B2.
- The seven tables are built by the manager with `boundary.py build` as committed
  (`c2/manager/g20/sky/`, `sky_seed2/`, `sky_mid/`), about 0.7 core-h. They are check
  tables. No solve uses them.

**What follows, fixed before the steps.**
- G2.0 stays on record as TRIGGER whatever the check finds.
- If (a) explains the excess: the 56 further tables of the 2.5° grid are built now
  (planned for G2.4(a), 5.4 core-h), by the solver agent. G2.0 is evaluated again on
  the 2.5° grid with the same stored states and verdicts, no tracing, and reported
  next to the first. Prediction: the excess at 5 to 10 GV falls to half or less. The
  cap-averaged deficits of the two grids are compared with no solve. The spacing for
  the solves is chosen on that comparison and goes to the PI with the cost (G2.6).
  The cost of a solve does not depend on the spacing. G2.4(a) is run as written in
  any case.
- If (a) does not explain it: a second set of tables with another seed, then the line
  nodes. Written down before it is run.
- The solve of the site at M = 12 waits for the outcome. The cost measurements on
  short runs do not depend on the content of the sky and go on.
- The manager has opened the reference of G2.3. Nothing in this check uses it: every
  comparison is between the sky and direct back-tracing.

**Step A, result** (`c2/manager/g20/step_a.out`, `step_a2.out`). The sky value
recomputed from the tables equals the stored one.
- 4 to 10 GV, 19 132 states, mean d +0.0088 ± 0.0013. Slopes: c_y +0.0141 ± 0.0041,
  c_x +0.0044 ± 0.0044, c_n −0.0085 ± 0.0043; constant +0.0019 ± 0.0052.
- d by the place between two locations in y: +0.0033 ± 0.0020 near a location,
  +0.0100 ± 0.0023 between, +0.0127 ± 0.0024 at mid distance.
- The allowed fraction of the verdicts against y is strongly convex: 0.0034, 0.0159,
  0.0337, 0.0813, 0.1504, 0.2622 in bands of 2.5° from −7.5° to +7.5°.
- Reading: A points to the latitude. The slope on c_y is the predicted one and the
  constant is compatible with zero. B decides.
- Not predicted: the slope on c_n is negative, −0.0085 ± 0.0043 at 4 to 10 GV,
  −0.0219 ± 0.0083 at 10 to 20 GV, −0.0049 ± 0.0015 over all states. Near a line node
  the sky is 0.010 above the verdicts, between the nodes 0.004. Not understood. The
  errors leave out the frozen draws of the tables, which states near the same node
  share. Step D was added to measure it.
- d against the place in the rigidity half-interval, 4 to 10 GV, in quarters from low
  to high: +0.0288, +0.0156, −0.0001, −0.0091 (± 0.0026). A gradient is expected with
  one draw per half-interval, since the transmission rises with rigidity. Its mean is
  the excess.

### 2026-11-23. The new reference of G2.3 (event roll) and its count thresholds

**Reference.** `c2/mcref_roll/c2roll_cutoff.npz`, sha256
`fb226760abacc2f40963d5e48f8264830a5349baf47a9b589592965c9775fc50`, combined on
2026-11-23 at 22:06 from the twenty runs with `--event-roll`
(`c2/mcref_roll/scripts/combine_roll.py`). From here on it is the reference of G2.3.
- Runs 1 to 19 ended at 22:05, each with exit 0. Size: 5×10^5 primaries per run, 10^7
  in all, with `--upgoing`. Cost: 37.14 core-h of CPU for the twenty (run 0: 2.64;
  runs 1 to 19: 34.50, against the 39 to 50 of the entry above).
- Integrity (`scripts/roll_integrity.py`, output `logs/roll_integrity.out`): twenty
  totals of 47350185 bytes with the same keys, shapes and edges; seeds 1500000000 +
  20000000 j; 500000 showers and 312 tasks in each; no two totals equal; all tallies
  finite; `event_roll` set in the twenty manifests, the other options as in the first
  reference (no bending of the primaries, no field on the muons).
- Level of `n` against the field-free reference of C1 (`c1/mcref2`, tally `s`), cap of
  10°: 1.0031 ± 0.0045 (`logs/roll_checks.out`). Per band, nine of ten are within 1.5
  errors of 1. The band 0.63 to 1 GeV is at 0.9798 ± 0.0063 (−3.2 errors). Over the 400
  cells of species, band and row: rms of the pulls 1.11, one beyond 3 (+3.19). Smaller
  caps: 0.9980 ± 0.0063 (7.5°), 0.9932 ± 0.0114 (5°), 0.9882 ± 0.0200 (2.5°).
- Cutoff factor per band, cap of 10°: 0.4144, 0.4669, 0.5439, 0.6263, 0.7141, 0.7884,
  0.8699, 0.9434, 0.9760, 0.9929 (errors 0.0013 to 0.0037).

**Thresholds.** Computed from the reference alone with the commands fixed in the
amendment of 2026-11-23 (`c2/manager/thresholds_roll.sh`). Files in
`c2/manager/thresholds_roll/`: `calib.json` (sha256 beginning `b3596e8d2f53be08`),
`cap10/null_count_c2.json` (`a18f7d8c73d1783a`), `cap5/null_count_c2.json`
(`db22225063607e27`).

| Part | Items counted | Threshold | First rule (decides nothing) |
|---|---|---|---|
| (a) cutoff factor per cell | 4800 | **N_a = 4640** | 4654 |
| (b) East-West harmonic per band and row | 100 | **N_b = 97** | 97 |
| (c) horizontal over vertical per band | 10 | **N_c = 8** | 9 |

Reported parts, cap of 10°: (d) 4499 of 4800, (f) 391 of 400. Cap of 5° (part g): (a)
4543 of 4788, (b) 94 of 100, (c) 8 of 10; twelve cells of the 5° cap are filled in
fewer than half of the runs and are not counted. In part (a), 2631 of the 4800 cells
have the 3% floor as their tolerance. The thresholds of the first reference were 4639,
98 and 8.

**Calibration of (a) at the reference's own event counts.** 600 synthetic references,
model `nested`. An exactly right solver falls below N_a in 17.3 ± 1.5% of them (5%
intended; first rule 61.0%). Δ_a = 18: at 4622 the rate is 4.8%. As fixed in the
amendment:
- the gate decides on N_a = 4640;
- the rate is above 10%, so the result of (a) carries it as a caveat, pass or fail;
- a count from 4622 to 4639 is a FAIL that goes to the PI with these numbers.

**Standing.**
- The commands were fixed in commit `529b596`. `gates/c2_stats.py`,
  `gates/null_count_c2.py` and `gates/calib_null_c2.py` were at their committed state
  (sha256 beginning `0b54bc056c47b405`, `fe9160e1fa9d78bc`, `0baedfc127e49f44`; working
  tree clean at `5f586a8`). The numbers follow from them and from the file. Run from
  22:08:32 to 22:12:26, 0.2 core-h.
- What the manager had read of the new reference before the thresholds existed: the
  tallies of run 0 (entry on the artefact), the integrity check and the checks of
  `logs/roll_checks.out` and `logs/roll_azcheck.out`. While the threshold commands ran,
  the manager looked at the azimuth of `n` and of the up-going tallies per row
  (`c2/manager/dipole/roll_n_rows.out`, `roll_n_rows_up.out`; results log). None of
  this enters a threshold.
- Solver outputs with the cutoff that exist at the time of this entry: the solves of
  G2.7, the sky values of G2.0 and of the check of the sky, and the tangent solves of
  the site at M = 12 (three batches of five written, the fourth running). None has
  been compared with a tally of either reference. The manager has read the results of
  G2.7 and of G2.0. Of the site solve the manager has read the log of times only.
- The two references have not yet been compared by `two_refs.py`. That comparison is
  run after the commit of this entry.
- This entry holds content of the reference. The solver agent is told not to read it
  before the freeze.

### 2026-11-24. After the site solve: azimuth order, location grid, G2.4(a), two stages

Decision of the PI of 2026-11-24 (last section), on the Results-log entry of 2026-11-23
"Site solve at M = 12". Committed before every run it governs. At this commit there is
no tangent of an order above 12, no cap solve, no run of G2.1, G2.2, G2.4, G2.5(b) or
G2.8, and no table of a new grid node in the solver's sky directory. (The manager's
check tables of step E at (0, ±1.25°) exist; they serve as a cross-check below.) The
entries of 2026-11-23 hold where this one does not change them.

**1. Azimuth order: M = 8 for every solve of C2.**
- G2.5(a) on the orders stays FAILED at M = 6 (0.507% against 0.5%). M = 6 is not used.
- The test of M = 8 is the gate's, as read on 2026-11-23: M = 8 against M = 16 at the
  site, from the partial sums of one run at 16. That run is the site solve of
  2026-11-23 (orders 0 to 12, kept as it is) plus the eight tangents of the orders 13
  to 16: same solver code (unchanged since commit d7ede51), same settings, same sky
  table (sha256 beginning `0a382659062ef54d`).
- Cells and evaluation as on 2026-11-23: `gates/g2_5.py orders --M 16`. The script is
  committed with this entry. With `--M 12` it gives the numbers of the result file of
  2026-11-23 again.
- Pass: no cell of the 4800 moves by more than 0.5% between M = 8 and M = 16.
- If it fails, it is reported as failed, and no cap solve is run before the PI has
  decided.
- What was seen before this entry: the partial sums of the site run up to order 12.
  M = 8 against 12 moves at most 0.137%, and the choice of 8 was made with that in
  view. The orders 13 to 16 are not solved yet. Expected for the test, from the entry
  of 2026-11-23: 0.16 to 0.30%, most of it draw noise of the table.
- What the test does not cover: the sector width of the sky tables (36 sectors of 10°,
  orders up to 18). No gate doubles it. On record for it: G2.0 by quadrant, G2.8 at
  M = 18, and the three seeds of the site table (in the boundary no signal above the
  draw noise beyond order 10).
- A boundary at M = 8 has 17 tangents.

**2. Location grid of the cap solves: 5° in x (east), 1.25° in y (north).**
- Grid B: x = −10, −5, 0, 5, 10 and y from −10 to 10 in steps of 1.25, in the
  azimuthal equidistant coordinates about the site; 85 nodes. 45 of its tables exist
  (those of the 2.5° grid at these x). 40 are built: the same seed (the same draws),
  h_ref = 0, the same line nodes, sectors and rungs as the 81.
- Reason (entry "G2.0 triggered" and the Results log of 2026-11-23): only the spacing
  in latitude counts. By the square law the cap-averaged proton boundary of the 2.5°
  grid is off by about 0.55% by number (cap of 10°) and that of grid B by about 0.14%.
- `LocationGrid` takes one spacing per axis. With equal spacings it gives the weights
  of the present class (unit test).
- Checks by the manager: the cap weights of grid B against his own quadrature
  (`c2/manager/g20/cap_compare.py`); the new tables at (0, ±1.25°) against those of
  step E (equal allowed arrays expected).
- G2.0 is evaluated again on grid B from the stored states and verdicts of the gate
  (no tracing), classes and trigger as written. The evaluation on the 5° grid
  (TRIGGER) stays on record.
- Reported with the tables: the singular values of the 85 deficits.

**3. G2.4(a): the pair is replaced before its run.**
- Not run: 5° against 2.5° (entry of 2026-11-23). G2.0 triggered on the 5° grid, the
  cap-averaged proton boundaries of the two differ by 1.65% ± 0.12% by number (cap of
  10°), so a failure was foreseen; and no solve uses the 5° grid.
- The pair now: grid A (5° in x, 2.5° in y, 45 nodes) against grid B (85 nodes, which
  contain the 45). Cap of 10°, M = 8, everything else equal.
- Pass, as the gate says: no cell of Φ_cut of G2.3 (4800 cells) moves by more than
  0.5% between A and B.
- Reading. B is the finer grid of the pair and the grid of the solves. If the error
  goes with the square of the spacing (step E supports this roughly), the error of B
  is a third of the move.
- Expected, written before the run: the cap-averaged boundaries of A and B differ by
  about 0.4% by number. The largest cell may come close to 0.5%.
- A FAIL is reported as failed and goes to the PI (stop rule of decision point 2). The
  next finer grid, 0.625° in y, would need 80 more tables.
- The spacing in x is not tested by a solve. On record for it, at the level of the
  boundary only: 5° against 2.5° in x, at 2.5° in y, moves the cap-averaged proton
  boundary by −0.027% ± 0.026% by number (cap of 10°). This narrows "halving the
  spacing of the location grid" to the latitude. The PI was asked in these words
  ("2.5° against 1.25° in latitude").

**4. Order of the work: two stages.** From here on this replaces the paragraph "Order"
of 2026-11-23, and it amends the bullet of section C2 on rule 4.
- Stage 1, released by the decision, in this order:
  1. the orders 13 to 16 at the site, and G2.5(a) on the orders for M = 8;
  2. the grid code, the 40 tables, G2.0 on grid B, the report of the skies; G2.2 and
     G2.8, which need no cap solve;
  3. if 1 passed, the cap solves at M = 8: cap of 10° on B (G2.3), cap of 5° on B
     (G2.3(g)), cap of 10° on A (G2.4(a)); with them G2.1, G2.4(a), G2.5(b), G2.5(c)
     for every solve, and G2.6;
  4. the freeze, `RESULTS_C2.md`;
  5. G2.3, by an agent that wrote neither the solver, the kernel sets nor the skies.
- Stage 2, not released: G2.4(b) (the reference altitude) and the doublings of the μ
  grid and of L of G2.5(a). The PI decides on it with the result of G2.3. Until they
  have run, G2.4 and G2.5 are incomplete and are reported as such.
- Rule 4, as amended. The settings are written in `RESULTS_C2.md` after G2.0, G2.1,
  G2.2, G2.4(a), G2.5(a) on the orders, G2.5(b), G2.5(c), G2.7 and G2.8, and before the
  solver's output with the cutoff is compared with a Monte Carlo tally for the first
  time. G2.4(b) and the two doublings are run on the frozen state. If one of them
  fails and a setting is changed, the change is listed there with its reason and G2.3
  is re-run in full.
- What the staging costs. G2.3 is first evaluated on a state whose μ grid, L and
  reference altitude are tested without the cutoff only (C1, G1.2: every neutrino cell
  within 0.16%). A re-run of G2.3 after a change is a second comparison with the same
  reference. Both results are then reported.
- Guard. The agents that write the solver and the skies do not open the reference,
  its thresholds or the result files of G2.3 until stage 2 has run, unless the PI
  decides otherwise. A setting changed after the freeze follows from the numerical
  gate that failed and from nothing else.
- After G2.3 the manager reports to the PI before anything else is run (stage 2, or a
  diagnosis cycle).
- Compute of stage 1: about 17 to 18 core-h (orders 1.7; tables 3.9; three cap
  boundaries of 17 tangents 10.5; the other checks 1 to 2). C2 then stands at about
  116 core-h. What stage 1 needs beyond 20 core-h goes to the PI before it is spent.

**5. Not changed.** G2.1, G2.2, G2.3, G2.5(b), G2.5(c), G2.6, G2.7 and G2.8 as written.
The kernel sets, h_ref = 0, the line nodes, the 36 sectors. One draw per state in each
table: the draw noise measured on 2026-11-23 is accepted for C2. It is small against
the 3% floor of G2.3(a), and the tables of grids A and B hold the same draws.

### 2026-11-24. Before the cap solves: G2.8 read; G2.1, G2.4(a), G2.5(b); the G2.3 file

Written by the manager after the hand-back of the first part of stage 1 (Results log,
"Stage 1, first part") and committed before every run it governs. At this commit there
is no cap solve, no run of G2.1, G2.4(a) or G2.5(b), and no output of the solver with
the cutoff has been compared with a Monte Carlo tally. The entry "After the site
solve" holds. This one fixes what the gate texts leave open. No pass criterion is
changed.

**1. G2.8: triggered under its text; the check it asks for is done.**
- The text says: "the mode path with M = 18, which holds 36 sector values exactly,
  synthesised at the sector centres". The two halves do not agree.
  `boundary.fourier_sectors` gives the orders of the function whose means over the 36
  sectors are the 36 table values (each order is divided by the sinc of the sector
  average). The means of the series over the sectors hold the 36 values exactly. Its
  point values at the sector centres do not.
- Result (Results log): the sector means against path A, 0.040%; the point values at
  the sector centres, 4.7%. Under the words "at the sector centres" the second number
  counts. It is above 1%: the trigger fired and is recorded as fired. The agent's
  result file says "no trigger" under the first reading and gives both numbers. The
  file is kept as written.
- The check of the mode path (the manager, `c2/manager/stage1/check_g28.py`): path A,
  which has no orders, solved with the boundary of the point values.
  - It moves by −4.66% in the cell where path B at the point values is at −4.68% (nue,
    cos Z 1, sector 32, 0.112 GeV), by +3.4% in sector 7 and by +1.5% in sector 20.
  - The point values are another boundary. They differ from the sector values by up
    to 0.158 of the uncut boundary, and their transmission runs from −0.14 to 1.15.
  - So the 4.7% is the response of the transport to that other boundary. The frames,
    signs, phases and normalisation of the mode path, which G2.8 is for, are tested by
    the sector means, at 0.040%.
- For the solves. A sector value of a table estimates a sector mean (one draw per
  state, the azimuth drawn within the sector). The cells integrate the series over
  each azimuth bin of 30° (`bin_mean_basis`): means, in the convention of the orders.
  No code is changed.
- Untested, as the gate says: the kernel moments of the orders m ≥ 1.
- The text of G2.8 stands, with this record. A rewording is for the PI.

**2. G2.1: "transmission 1 everywhere".**
- Read as: transmission 1 on every chain of the family. That includes the 11 tangent
  chains that never reach the injection sphere (tangent altitudes 100 to 112.8 km).
  In the solves with the cutoff they have transmission 0, as the conventions say.
  The deficit is then zero everywhere and Φ_0 is the C1 solve.
- The script (`gates/g2_1.py`) builds this boundary through the assembly of the cap
  of 10° on grid B: the 85 tables with every state allowed, the cap weights, the chain
  interpolation. It checks that the deficit and every order are exactly zero, solves
  no tangent, and compares the cells of the primal of the cap solve with
  `c1/close/g13/pool2000.npz`. This tests the bookkeeping only (entry of 2026-11-23).
- Φ_0 of G2.3 is this flux. The tally `n` of the Monte Carlo has no primary on a line
  that never reaches the injection sphere; Φ_0 has the uncut boundary there. Along
  such a line the air above 100 km is of the order of 1e-4 of an interaction length,
  and the 11 chains are a small part of the family. The manager's estimate of their
  share of a ground cell is below 1e-4. Estimated, not measured.

**3. G2.4(a): the measure of the move.** |Φ_A − Φ_B| / Φ_B per cell; B is the grid of
the solves. The same with Φ_A in the denominator is reported. Pass as written ("After
the site solve", item 3).

**4. G2.5(b): where and how.**
- At the site (0, 0), at M = 8, on the tangents of the site solve (the orders 0 to 8
  of the run at 16, code state d7ede51). The sky is turned by three sectors (30°).
- The script (`gates/g2_5.py rotation`) takes the orders of the turned table and
  checks that they are the orders of the unturned one with their phases turned (to
  1e-12 of the largest order). The flux of the turned sky is then the same
  combination of the solved tangents. No new solve.
- Pass as written: every cell within 0.5% of the unturned flux moved by one azimuth
  bin. It holds by construction (entry of 2026-11-23). No cap solve is turned: its
  boundary is a weighted sum of tables and turns in the same way.

**5. G2.5(c) for a cap solve.** `gates/g2_5.py residual`: the largest same-bin sweep
residual of the primal and of every tangent of the solve, below 1e-4 in every energy
bin. Run for each of the three cap solves.

**6. The solver file of G2.3.**
- `gates/g2_3_file.py` stacks the cells of the cap of 10° on B and of the cap of 5° on
  B on the cap axis of the tallies (2.5°, 5°, 7.5°, 10°). The caps of 2.5° and 7.5°
  are not solved and are NaN. It checks the cap, the grid, M, the guard and the kernel
  set of each solve, and that Φ_0 is the same array in both. It reads no reference
  and compares nothing.
- `gates/g2_3.py`, one change, in its input check: a negative or non-finite value is
  refused in the caps the script reads (10° and 5°), no longer in the two others.
  Reason: the script was written before it was known which caps would be solved. No
  statistic, threshold or part is touched. Test: with the two other caps NaN the
  result equals that with all caps filled.
- Part (f) takes the straight-ahead flux with no cutoff from the C1 solve
  `c1/close/g13/pool2000_straight.npz` (the same kernel set, checked by its sha256).
- Part (h), the up-going rows, is not evaluated: the cells of the solver are the ten
  down-going rows. It is a reported part.
- The file is made, and G2.3 is run, by the agent of G2.3 after the freeze.

**7. Code state of the cap solves.**
- They run from an exported copy of this commit (`git archive`), as the orders 13 to
  16 ran from a copy of d7ede51, with `gates/run_caps_M8.sh`: three boundaries of 17
  tangents, each in processes of 5, 4, 4 and 4 tangents, one process at a time on
  four cores.
- Solver code changed since d7ede51, the state of the site solve:
  - `boundary.LocationGrid`: one spacing per axis. Equal spacings give bit-identical
    nodes and weights (test against weights stored from d7ede51).
  - `assemble3d.grid_deficit`: checks the stored xy of every table.
  - `solver3d.TangentSolver.modal_ops`: a kernel set without angular channels gets
    zero operators (needed by G2.8). The path with angular channels is unchanged.
- So G2.5(a) on the orders and G2.5(b) stand on d7ede51, the cap solves on this
  commit.

**8. Compute.** Stage 1 so far: about 7.2 core-h (agent 6.8, manager 0.4). Projected:
the cap solves 10.9 (3.6 per boundary), their evaluations and G2.3 minutes. About
18.3 in all, under the ceiling of 20. If a boundary costs more than 4.2 core-h the run
stops there, and the manager decides before the next one starts.

### 2026-11-30. G2.4(b) before its run: tables, base, stencil check, order

The PI released G2.4(b) on 2026-11-30, ahead of the two doublings of G2.5(a), which
stay not released. This entry fixes what the text of 2026-11-23 left open and what has
changed since. It is written before any table at 15 km and before any solve of (b).

**1. Grid of the tables at 15 km: 5° in x by 2.5° in y, not 5° by 5°.**
- The text of 2026-11-23 puts the tables at h_ref = 15 km on a 5° grid over
  [−15°, 15°]². Since then G2.0 triggered on the 5° grid (cap-averaged proton
  boundary 1.65% ± 0.12% off by number, carried by the spacing in y), and no solve
  uses that grid. Its base, a cap solve at h_ref = 0 on the 5° grid, does not exist.
- Now: nodes at multiples of 5° in x and of 2.5° in y inside [−15°, 15°]² (grid A of
  2026-11-24, widened: 91 nodes). All 91 are built. 84 of them have a non-zero weight
  in one of the six shifted caps. Same seed 20261123, line nodes, sectors and rungs
  as all tables; h_ref = 15 km. A new directory; no existing table is touched.
- Why not the grid of the solves (1.25° in y): 155 tables for the six caps, about
  14 core-h, against about 8.5 for the 91. The base on grid A exists (`cap10_A`,
  h_ref = 0, M = 8), so the comparison is like for like in the grid, and G2.4(a)
  bounds what the grid adds (A against B: no cell above 0.392%).

**2. The comparison.**
- Variant V_A: h_ref = 15 km with the displaced location, cap of 10°, M = 8, the
  tables of section 1, evaluated as in `DESIGN_C2.md`, 3.4: shifted cap averages
  (shifts 0, ±4° east, ±4° north, (4°, 4°), unless section 3 changes the set),
  interpolated in the shift; each ground direction uses its own displacement inside
  the cell average.
- Base A: `caps_M8/cap10_A/cells_M8.npz` (h_ref = 0, grid A, M = 8; sha256
  5a7fa191…, the file of G2.4(a)).
- **Pass: max |V_A − A| / A ≤ 0.005 over the 4800 cells of Φ_cut of G2.3.**
- Reported: the same with V_A as the denominator; the cells above 0.1%, 0.3%, 0.5%,
  1%, 2%, 5%; the worst cell per band and per cos Z row; the mean move per (band,
  row) and its first harmonic in azimuth (cosine and sine parts); V_A against the
  frozen `cap10_B`.
- Displacement of a ground direction (cos Z = c, arrival azimuth φ, north through
  east): the angle at the Earth's centre α(c) = Z − asin(sin Z · R / (R + h)), with
  Z = acos c, R = 6371 km, h = 15 km (3.93° at c = 0, 2.00° at 0.05, 1.21° at 0.1,
  0.85° at 0.15, 0.51° at 0.25, 0.23° at 0.5), towards φ: d = α (sin φ, cos φ) in the
  map coordinates (x east, y north). It is applied as the flat shift of
  `LocationGrid.cap_weights` (code of the freeze). What this leaves out against the
  displacement on the sphere, in the frame of each cap point, is estimated and
  reported.
- The solves: the frozen settings of `RESULTS_C2.md`; only the sky directory, h_ref
  and the shift are new. The changed code reproduces `cap10_A`: its boundary (or, if
  none is stored, one tangent solved again) and, from the stored tangents, its cells
  bit for bit.

**3. Before the solves (no solve). Reported to the manager, who releases the solves.**
- The design's first check for (b): the cap deficit at h_ref = 15 km (shift 0, and
  with the displacement of the test directions below) against that at h_ref = 0,
  both on grid A, in units of the no-cutoff boundary. Reported, not gated.
- The stencil check of 2026-11-23, read as follows. Test displacements: α(c) for
  c = 0, 0.05, 0.1, 0.15, 0.25, 0.5, towards twelve azimuths (15°, 45°, …, 345°).
  For each, the cap deficit built directly with that shift against the interpolation
  from the stencil. "The deficit itself" is the deficit as the solver receives it:
  per chain, energy bin, nucleon and azimuth order 0 to 8, cosine and sine parts
  (`assemble3d.order_tangents`). Measure: the largest |difference| divided by the
  no-cutoff boundary of that bin and nucleon. **Limit 0.001.**
- Reported next to it: the same per sector before the Fourier sum; the rms; the
  error of the nucleon boundary summed over the bins by number, per chain; and the
  ratio of the stencil's error to the altitude effect itself (the difference between
  shift d and shift 0).
- If the six shifts exceed the limit: no solve. The agent reports, by the same
  measure, which added or moved shifts bring the error under the limit (all inside
  ±5°, so on the 91 tables). The stencil is then fixed in a dated addition to this
  entry before any solve. More than six boundaries, or a limit that no affordable
  stencil meets, goes to the PI with the numbers.

**4. After (b).** Rule 4 as amended on 2026-11-24 applies. If (b) passes, no setting
changes. If (b) fails, the reference altitude is not converged at the gate's limit,
and a state at 15 km goes to a second evaluation of G2.3 by an agent that wrote
neither the solver, the kernel sets nor the skies.
- The state: V = B + (V_A − A) cell by cell, with B the frozen `cap10_B`. The solve
  is linear in the boundary, so V is the solve of the grid-B boundary plus the
  altitude variation of the boundary measured on grid A. V_A itself is evaluated
  next to it and reported.
- The gate does not say which altitude is right. 15 km is the one the design named
  ("typical production altitude") before any solve. No second altitude is tested.
- The first result of G2.3 stays as it is. Both are reported.

**5. Order and compute.**
1. Code and tests; the frozen results reproduced.
2. The 91 tables.
3. The checks of section 3; report to the manager.
4. The boundaries at M = 8, one process at a time, by a script that the manager
   starts.
5. V_A; `g2_4.py b`; the result file `G2.4b.md`; report to the manager.
- Projected: the tables 8.1 to 8.8 core-h; six boundaries 20.9; the checks below
  0.5. About 30 core-h, against the "about 26" of the report to the PI (which had
  the 49 tables of the 5° grid). C2 then stands at about 146 core-h. What goes
  beyond 32 goes to the PI before it is spent.
- The agents of this work do not open the reference of G2.3, its thresholds or its
  result files, as before.

**Addition of 2026-11-30, after the checks of section 3 and the decision of the PI,
before any solve.**
- The stencil check failed (results log, 2026-11-30): 8.94e-03 for the six shifts
  against 0.001, and no stencil of up to ten shifts meets the limit. The check
  stays recorded as failed. Its limit is not reworded.
- The PI was given the numbers and three options (six solves as registered; eight;
  stop the cycle) and answered: "Go with option 1". The stencil is the six shifts
  of the gate, (0, 0), (0, ±4), (±4, 0), (4, 4), quadratic in the shift. Section 2
  stands as written: the pass rule, the base, the flat shift, what is reported.
- The band. At the boundary the interpolation error of the six is at most about
  10% of the altitude effect itself (results log: largest entry 7.9%, rms 10.1%,
  nucleon number 7.4%; each the largest over the test directions). The variation
  is therefore reported with a band: V_A(λ) = A + λ (V_A − A) with λ = 0.9, 1 and
  1.1. The verdict of (b) is read at λ = 1. The largest move scales with λ: if it
  lies between 0.00455 and 0.00556, the verdict of (b) is inside the band, and the
  result file and the report to the PI say so.
- The second evaluation of G2.3 (section 4) is read on V at λ = 1, as written.
  Next to it the same script evaluates V(λ) = B + λ (V_A − A) at λ = 0.9 and 1.1.
  If the verdict of part (a) differs inside the band, the manager goes back to the
  PI before calling it.
- The rotation of the local frame. The flat shift does not turn the frame of the
  displaced point (results log: up to 4.1° at cos Z 0, 3.0e-02 per order, 13% of
  the altitude effect at the boundary). The gate's V_A stays the flat one. Next to
  it, reported and not gated, V_A^rot: the same assembly with the field of every
  shifted solve read at the azimuth φ + δ(c, φ) in place of φ.
  - δ is the bearing, at the displaced point, of the great circle that leaves the
    site at the bearing φ and reaches that point after the angle α(c), minus φ
    (bearings from north through east; to first order δ = α tan(latitude) sin φ).
  - δ is taken at the site. Its spread over the points of the cap is left out; what
    that leaves is estimated at the boundary and reported.
  - The sign is tested against the direct construction of the flat-shift estimate
    (`g2_4b_pre.py`). With δ forced to 0 the assembly returns V_A bit for bit.
  - V^rot = B + (V_A^rot − A) goes to the second evaluation of G2.3 next to V and
    is reported. If V and V^rot differ in the verdict of a part, both are reported
    to the PI as such.
- The solves: the six boundaries by the driver `gates/run_caps15_M8.sh` in its
  default order, started by the manager on the code state of the commit that holds
  this addition. Before it the manager built the six boundaries once without a
  solve, by `run_solve3d.run_boundary` with the driver's options: 45, 48, 48, 50,
  50 and 54 tables, weights summing to 1, all values finite.
- Compute: the cycle stands at 10.6 core-h. Six boundaries are projected at 20.9;
  with the evaluations about 32, the ceiling of section 5. What goes beyond goes
  to the PI before it is spent.

## Results log

Result files are under `/home/pigrange/mc3d_work/runs/native3d/` (`c0/gates/`, `c1/gates/`).

- **G0.1: PASS** (2026-11-18). Rebuilt `int_m` and `dec_m` equal MCEq's exactly (relative
  difference 0), PHYS and REF. Command: `gates/g0_1.py`.
- **G0.2: FAIL** (2026-11-18, reproduced twice). 1502 of 4678 gated entries differ by more
  than 0.5%, up to 100%. All failures are at low parent energy: pions above 10 GeV and
  kaons above 100 GeV pass (largest deviation 0.036% and 0.055%).
  Diagnosis: MCEq's decay tables treat the parent as ultra-relativistic (momentum set equal
  to total energy, ultra-relativistic muon polarisation) and use rounded masses; our kernels
  use exact kinematics, as the Monte Carlo does. With MCEq's approximations switched on in
  our code, 0 of 4572 analytic entries differ by more than 0.5% (largest 0.012%).
  Independent check: the plateau of MCEq's π+ → ν_μ column gives a parent momentum equal to
  T + m to four digits at every energy, 20% above the true momentum at T = 0.11 GeV and
  0.9% above at 0.89 GeV.
  The gate is not redefined. How it is treated is the PI's decision. Command: `gates/g0_2.py`.
- **G0.3: reported** (2026-11-19, kernel set `gen_fresh1e5`, 10^5 events per node, 708
  nodes). 553 channel rows with Z above 0.001: median generator/MCEq 0.969, 67% within 10%,
  81% within 20%. At 3, 9, 28 and 890 GeV the main nucleon and pion channels agree within
  1 to 6%. At 89 GeV, next to the generator switch at 80 GeV, they differ by up to 17%
  (π → π) and 40% (π → nucleon); the database file in use is interpolated across that
  region. The pool kernels agree with the 10^5-event kernels within their errors (pull rms
  1.005). Command: `gates/g0_3.py --tag fresh1e5 --also pool2000`.
- **G0.4: reported** (2026-11-19, `gen_fresh1e5`). Half-sample differences in units of their
  expected error: rms 0.998 to 1.002 for l = 0 to 64 (276 213 entries with at least 200
  particles), fraction beyond 3: 0.0024 to 0.0028, per-node rms from 0.87 to 1.11. The
  quoted kernel errors are therefore reliable. Median relative error of such an entry:
  2.4% (l = 0), 2.6% (l = 1). Command: `gates/g0_4.py --tag fresh1e5`.
- **G1.0: PASS** (2026-11-19). (a) The test fails when 64-bit mode is off. (b) CPU time
  over wall time 1.77 on 2 pinned cores. (c) `jax.jvp` against a central finite difference:
  1.2e-7 relative. Command: `gates/g1_0.py`.
- **G1.1: FAIL** (2026-11-19, PHYS and REF alike; solver settings of `DESIGN.md`).
  Neutrinos: all 720 cells of each case inside the tolerance (worst −0.28% with loss off,
  ν_e at 89 GeV; −0.30% with loss on, ν_e at 4.5 GeV).
  Muons, loss on (2%): 1 cell of 180 outside, +2.04% (PHYS) and +2.03% (REF), vertical,
  0.141 GeV. Muons, loss off (0.3%): 107 cells of 180 outside, in every direction, worst
  +101% at cos Z = 0.05, 0.112 GeV (+2.3% at the vertical). Command: `gates/g1_1.py`.
  Diagnosis cycle (one, by the solver's author; `c1/WP12_REPORT.md`): MCEq's references are
  not converged in MCEq's own step size, and the solver is compared with that step error.
  Independent check by the manager, with MCEq's own solver and its two step controls
  divided by 4 and 16 (PHYS; cos Z = 1, 0.25, 0.05; `gates/mceq_step_check.py`, result
  files `c1/review/mceq_step_PHYS_*.md`):
  - the stored references sit below their own step limit by 2.3%, 11.0% and 35.2% for
    loss-off muons at 0.112 GeV (cos Z = 1, 0.25, 0.05), by 1.45% in the failing loss-on
    cell, and above it by 0.22 to 0.28% for neutrinos at 89 GeV;
  - against the step limit the solver is within 0.01% (loss off) and 0.10% (loss on) for
    neutrinos, within 0.78% for loss-on muons, and for loss-off muons within 0.02% at the
    vertical and 0.20% at cos Z = 0.25;
  - a solver error remains: loss-off muons at cos Z = 0.05 are above the step limit by 30%
    at 0.112 GeV, 6.5% at 0.18 GeV, 0.8% at 0.36 GeV and less than 0.3% above 0.5 GeV
    (the limit itself is known to 2.6% at 0.112 GeV). It shrinks with a finer altitude
    grid (see G1.2).
  Not checked independently: REF, and cos Z = 0.75, 0.5, 0.15.
  The gate is not redefined. Under decision point 1 the phase stops here until the PI
  decides; nothing of stage B or G1.3 has been run.
- **G1.2: FAIL** (2026-11-19; G1.1 cells only, no G1.3 cell exists yet). Largest move of a
  cell under each doubling, against 0.5%:
  - straight-ahead, loss on: altitude grid 0.02%, ray sampling 0.02% (inside);
  - straight-ahead, loss off: altitude grid −20% (muons, cos Z = 0.05, 0.112 GeV), ray
    sampling 0.07%;
  - synthetic angular kernels (Gaussian p_T of 0.35 GeV, L = 32, loss on): altitude grid
    0.07%, ray sampling 0.70% (muons, cos Z = 0.05, 0.18 GeV), μ grid (line family) −8.4%
    (muons, vertical, 3.5 GeV; neutrinos −6 to −7%), Legendre order L +30% (muons,
    vertical, 8.9 GeV).
  Same-bin sweep residual 4.5e-7 (inside 1e-4). Cause of the two large moves, from the
  author's follow-up runs: near the vertical the ground lines are 0.065 rad apart, too
  coarse for L = 32; with 96 and 192 ground lines the vertical cells move by −6 to −8% and
  then −1.3 to −1.9%. Directions at cos Z ≤ 0.5 are converged to 0.2%.
  Command: `gates/g1_2.py`.
- **Not gates, same date.** Three-dimensional toy problem against direct integration
  (`test_toy3d.py`, reproduced by the manager): worst −0.043% over 11 points, including
  1° above the horizon and up-going directions at 15 and 30 km. Cost of one angular solve
  on the default grid, synthetic kernels: 9.8 core-minutes, 4.7 GB (G1.5, to be measured on
  the real kernel set, allows 10 and 8); with 192 ground lines 17.5 core-minutes, 7.1 GB.
- **Open before G1.3 (2026-11-19; found by the kernel-set builder in the source, nothing
  compared yet).** The Monte Carlo's muon transport (`shower.transport_muon`, and
  likewise `bend.transport_muons`) advances the decay clock of a step with βγ at the
  start of the step, in steps of up to 30 g/cm². A slowing muon ages too slowly, so it
  decays later and at lower energy. Manager's check, the Monte Carlo's own function
  against a fine integration of the same stopping power and atmosphere
  (`gates/mc_muon_clock_check.py`, `c1/review/mc_muon_clock.md`): neutrinos above
  0.1 GeV per muon, Monte Carlo below exact by 1.2, 1.8, 2.9 and 3.9% for vertical muons
  of kinetic energy 1.2, 0.6, 0.3 and 0.15 GeV starting at 15 km; by 2.1, 3.4, 6.0 and
  9.2% starting at 8 km; by 0.2 to 0.5% starting at 25 km; by 0.5, 1.0, 2.0 and 3.5% at
  15 km and cos θ = 0.3. The effect on the reference flux is not measured. The builder
  estimates the reference 1 to 4% low at 0.1 to 1 GeV, with a zenith dependence of up to
  1%, the size of the row tolerance of G1.3(a). The reference is compared with nothing
  until the PI has decided how to treat this.
- **Kernel sets for G1.3 and G1.4 (2026-11-19, not a gate).** `kernelset_mc.py` builds
  them from the generator and decay kernels with the Monte Carlo's own functions for
  rates, thresholds, stopping power and primaries; rule-by-rule table in
  `c1/LIKE_FOR_LIKE.md`. Its 23 tests pass (re-run by the manager). The independent
  dense straight-ahead reference `gates/ref1d_dense.py` agrees with step-converged MCEq
  within 6.2e-5 for neutrinos (0.1 to 100 GeV, cos Z 1, 0.25, 0.05). Straight ahead, the
  two half-sample sets differ by up to 0.6% per bin at 1 to 10 GeV (G1.4 allows 0.5% per
  cell; not yet run).
- **Monte Carlo muon clock, acceptance met (2026-11-19, not a gate; decision of the PI
  below).** `tools/mc3d` has the opt-in clock `converged`: the step is shortened until
  the muon loses at most 5% of its momentum, the proper time of a step is the mean of
  1/(βγ) for a momentum linear in the path, the decay point inside a step is the inverse
  of the same law, and the energy there gets the mid-point correction of a full step.
  - Acceptance as written, `gates/mc_muon_clock_check.py 4000 converged`: largest
    deviation 0.07% over the 160 entries, against 0.2% (`c1/review/mc_muon_clock_converged.md`).
    Two earlier schemes failed it and the criterion was not changed: trapezoid rule 0.28%,
    logarithmic mean 0.25%. The cause was the decay point, which both still interpolated
    linearly inside the step.
  - Default unchanged. The check table of the default clock is byte-identical to the one
    made with the code before the change (largest deviation 9.19%). A run of 60 000
    primaries with the reference's options gives the same bits with the code at af178e2
    and with the new code and no switch, in every array of the 62 output files; only the
    run-time entries differ (`c1/mcref2/pilot/CMP_before_vs_legacy.txt`).
  - Tests: `tools/mc3d/test_muclock.py` (17: defaults, run signature, the default clock
    pinned to numbers from af178e2, both transports against a fine integration within
    0.2% in path and kinetic energy, scalar against vectorised). All 171 tests of
    `tools/mc3d` pass.
  - Cost, same pilot: 588 CPU s with the switch against 531 without (1.11). The re-run of
    the reference is therefore about 27 core-h, not 25.
- **Second solver cycle: G1.0 to G1.2 re-run in full, as written (2026-11-19; results in
  `c1/cycle2/gates/`, author's report `c1/WP12_CYCLE2_REPORT.md`).** Changes of the cycle:
  extra passes for up-scatter into transported species; Legendre moments of the
  piecewise-linear interpolant in μ at each level; 48 ground lines uniform in zenith
  angle; loss step 5 g/cm² (was 10); an error in the mid-point of the loss step
  corrected; highest bin marched set from the primaries; L = 32. The 18 unit tests pass
  (re-run by the manager), among them the three-dimensional toy (worst +0.05% over 11
  points).
  - **G1.0: PASS.** `jax.jvp` against a finite difference 1.4e-7; CPU over wall 2.60 on
    4 pinned cores.
  - **G1.1: FAIL**, unchanged in substance. Neutrinos inside in the four cases (worst
    −0.28% loss off, −0.30% loss on). Muons, loss on: worst +2.035% (PHYS) and +2.028%
    (REF), vertical, 0.141 GeV, against 2%. Muons, loss off: worst +101% at cos Z = 0.05,
    0.112 GeV, against 0.3%. Not a gate, against step-converged MCEq: neutrinos within
    1.5e-4 (loss off) and 1.1e-3 (loss on), loss-on muons within 0.79%, loss-off muons
    within 0.07% at the vertical, 0.65% at cos Z = 0.25 (0.02% and 0.17% against the
    manager's own step limit) and still +30% at cos Z = 0.05, 0.112 GeV (the limit
    documented under the PI's decision of this date, point 2).
    The header of `G1.1.md` gives the loss step as 10 g/cm²; the run used 5 (the label
    in the script was not updated).
  - **G1.2: FAIL as a whole.** Largest move of a cell under each doubling, against 0.5%:
    - A, straight ahead, loss on: inside (at most 0.02%). Loss off: altitude grid −20.3%
      (muons, cos Z = 0.05, 0.112 GeV), ray sampling 0.11%.
    - B, synthetic angular kernels, G1.1 cells: inside under the four doublings
      (altitude grid 0.03%, line family 0.27%, L 0.05%, ray sampling 0.42%). In the first
      cycle the family and L moved cells by 8% and 30%.
    - C, the Monte Carlo-matched kernel set (`pool2000`). G1.3 cells (four neutrino
      species, ten bands, ten cos Z bins): inside, at most 0.16% (altitude grid 0.02%,
      line family 0.16%, L 0.08%, ray sampling 0.05%). G1.1 neutrino cells: inside, at
      most 0.38% (ν_e, vertical, 71 GeV, under the L doubling). G1.1 muon cells: outside
      at cos Z = 0.05 (altitude grid +0.72%, 3 cells of 180; line family −3.19%, 7 cells;
      L +2.29%, 8 cells; ray sampling +1.07%, 6 cells), up to 0.7 GeV, and in one cell at
      cos Z = 0.15 below 0.2 GeV. Recomputed by the manager from the stored solver
      outputs (`c1/cycle2/g12/C_*.npz`).
    - Same-bin sweep residual 4.5e-7 (1.5e-8 on the real set), against 1e-4.
    What fails is therefore muons at the ground near the horizon below 0.7 GeV, with and
    without loss; every neutrino cell of G1.1 and G1.3 is inside. The gate is not
    redefined.
  - Cost of one solve in the configuration of G1.5 (not the gate's run): 11.9
    core-minutes, 5.0 GB; G1.5 allows 10 and 8.
- **Solver cycle 2b: cost, a diagnostic near the horizon, G1.0 to G1.2 re-run on the
  final code (2026-11-19; results in `c1/cycle2b/`, author's report
  `c1/WP12_CYCLE2B_REPORT.md`).** Decided by the manager inside the PI's "Continue", bounded
  at 8 core-h (used: about 8). No numerical setting was changed.
  - Adopted: the push contraction is restricted to the parents that have channels and the
    children that receive one (the terms dropped are exact zeros). Acceptance, fixed
    before the change: every stored quantity of the four base runs within 1e-9 relative
    of the cycle-2 file, zeros staying zero. Met: worst 1.0e-13 (recomputed by the
    manager); before and after on the same code are identical. The 90 unit tests of
    `tools/cascade3d` pass (re-run by the manager).
  - G1.0 to G1.2 re-run in full on the final code: **G1.0 PASS** (1.4e-7), **G1.1 FAIL**
    and **G1.2 FAIL**, with the numbers of the second cycle. The 19 runs of G1.2 reproduce
    the second cycle's fluxes to 3e-11, except the altitude doubling of part C (8e-8):
    that run of the second cycle was made before the levels below the top were included
    in the doubling (335 levels then, 341 in the committed code). `G1.1.md` now prints the
    settings read from the run's own objects (loss step 5 g/cm²).
  - Diagnostic, not adopted: a ground layer of levels (10, 30, 100, 300 m) on the Monte
    Carlo-matched set, base and the four doublings. It does not bring the muon cells
    inside 0.5%: largest moves at cos Z = 0.05 are +1.74% (altitude grid), −0.76% (line
    family), +0.65% (L), +0.80% (ray sampling), against +0.72%, −3.19%, +2.29%, +1.07%
    on the default grid; and the base itself moves by +14% at cos Z = 0.05, 0.112 GeV.
    The ground muon flux near the horizon below about 0.4 GeV is therefore not converged
    on either grid, with loss on. Neutrinos do not see it: the ground layer moves the
    neutrino cells of G1.1 by at most 4e-6 and the G1.3 cells by 1e-5, and under the
    doublings the G1.3 cells stay within 0.16%. A second candidate (tangent lines passed
    through below 2 km) was not run, for the budget.
  - Cost of one solve in the configuration of G1.5, cold, on four cores while the node
    was shared with the reference re-run: 15.3 core-minutes before the change and 14.0
    after (−8%), 5.0 GB; a second solve in the same process 12.4. The same code before
    the change measured 11.9 in the second cycle on a quieter node. G1.5 is measured as
    written by the agent that runs G1.3; the expectation is that it fails.
- **Freeze (2026-11-19).** The settings and the code state are written to
  `RESULTS_C1.md`, before any solver output is compared with the Monte Carlo. G1.3 to
  G1.5 go ahead with G1.1 and G1.2 on record as failed: the PI's "Continue" covers G1.1;
  G1.2 failing again after it, on ground muons near the horizon only, is carried forward
  on the manager's reading of the same decision and is reported to the PI as such.

- **G1.4, and the evaluation of G1.3 fixed before the reference existed (2026-11-19;
  agent that wrote neither the solver nor the kernel sets; report `c1/WP14_REPORT.md`,
  results in `c1/g13/`).** Done without opening any Monte Carlo tally: the combined
  reference file did not exist yet.
  - **G1.4 PASS**, with little margin: the two half-sample sets differ by at most 0.479%
    in the 400 cells (0.5% allowed; recomputed by the manager from `h0.npz` and
    `h1.npz`). The largest differences are one level per band (anti-nu_e, 2.5 to 4 GeV,
    +0.47 to +0.48% in every cos Z bin). Each half is within 0.24% of the full set. No
    kernel regeneration.
  - `gates/g1_3.py` (sha256 `2c8a2edd55cca63b...`) is committed in this state before the
    reference is combined. It was run on synthetic references built from the solver's
    own cells: it recovers the distortion put in and returns FAIL for a 2% zenith tilt,
    for +8% in the lowest cos Z row below 0.4 GeV and for 1.5% of cell-to-cell scatter.
  - Like for like, from the source with file and line: the tally `s` and
    `assemble.cell_averages` are the same quantity (mean dN/dE over the band, mean over
    2 pi dcos Z, weight 1/cos psi with a floor of 1e-6 only, cap area on the 6371 km
    sphere, total energy, same species order). No conversion factor. Not checked yet:
    the reference's own `meta_*` strings, and its caps against each other.
  - The solve of the G1.3(a) configuration (`c1/g13/pool2000.npz`) is identical in all
    400 cells to `c1/cycle2b/g12/C_base.npz`.
  - 10^5-event kernels against the 2000-event pools (solver only, part of G1.3(c)):
    levels per species and band differ by up to 1.4% (rms 0.5%); after division by the
    cos Z mean, at most 0.36% (rms 0.08%, largest in the lowest cos Z row).
  - **Defect found: `run_solve.py --straight` with the full line family is wrong at the
    horizontal node.** Its cells of the row cos Z 0 to 0.1 below 1.6 GeV are 10^3 to
    10^12 times too large (the ground lines from cos Z 0.033 up are normal; the
    up-scatter passes of that run do not converge: 1, 1, 4e-3). G1.1 does not use this
    path (six lines, no horizontal node), and the 3D solves are not affected (the 3D
    horizontal node agrees with the doubled line family to four digits). Consequence:
    G1.3(d) has no valid number in that row. Not diagnosed yet; nothing changed.
  - The sweep residual of the `h1` solve is 2.6e-5 (the other 3D solves: 1.5e-8 to
    2.9e-8; G1.2 allows 1e-4).
  - Cost of the 3D solves on the shared node: 13.1 to 15.4 core-minutes, 5.1 GB.

- **Straight-ahead defect diagnosed; nothing adopted (2026-11-19; diagnosis by the
  solver's author on reduced problems, record `c1/diag_straight/MANAGER_NOTE.md`,
  written by the manager from the author's messages; exposure of the 3D solve recomputed
  by the manager).**
  - Cause: muons are interpolated in energy with a log-cubic stencil
    (`solver._interp_log`). In the up-scatter passes of a straight-ahead run the solution
    on grazing lines consists only of up-scatter from parents that are extinct after
    about 36 000 g/cm2; neighbouring muon bins then differ by tens to hundreds of
    decades, the cubic extrapolates without bound and the march compounds it. With
    linear interpolation, or with the cubic bounded by its own stencil values, the
    horizontal node agrees with the neighbouring ground line to 3e-4.
  - Extent in the straight-ahead run: the lines tangent up to about 10 km are wrong (at
    29 km: 4e-4); the ground lines from cos Z 0.033 up are right to 2e-4. So its cells for cos Z 0.1 to 1
    stand, and the row cos Z 0 to 0.1 does not.
  - Exposure of the frozen 3D solve, measured with a bound that acts only where the four
    stencil values span more than a factor 1000 (`c1/diag_straight/C_base_wide.npz`
    against `c1/cycle2b/g12/C_base.npz`): ground muons 4.4e-4, nu_e on the ground lines
    2.8e-4, the G1.3 cells 2.5e-4, the zenith-normalised cells that G1.3(a) gates
    1.0e-4 (2% allowed).
  - The fix (`c1/diag_straight/proposed.diff`) is **not adopted before G1.3**: the 3D
    results would not be bit-identical, so rule 4 would require G1.0 to G1.5 to be
    re-run in full, for 1.0e-4 in the gated quantity. G1.3 to G1.5 run on the frozen
    code. Adopting it afterwards, with the full re-run, is put to the PI at decision
    point 1. An unconditional bound is not a correct fix (it caps genuine maxima of the
    muon spectrum: 3.2% in the ground muons).
  - G1.3(d) therefore has no valid number in the row cos Z 0 to 0.1 on the frozen code.
    A supplement, labelled as such and not a gate: one straight-ahead solve with the
    bound, in the diagnostic copy of the code (`c1/diag_straight/straight_wide.npz`).
    Its up-scatter passes converge (0.11, 1.8e-4, 1.4e-9), it agrees with the frozen
    straight-ahead run within 2.5e-4 for cos Z 0.1 to 1, and its ratio to the 3D solve
    in the row cos Z 0 to 0.1 for nu_mu runs from 0.43 at 0.10 to 0.16 GeV to 0.996 at
    6.3 to 10 GeV.
- **Reference re-run complete (2026-11-19, 14:44).** Ten runs of 10^6 primaries with
  `--muon-clock converged`, seeds and settings of the first run, all with exit status 0;
  29.8 core-h (25 quoted; the node was shared), 0.45 GB per process. Combined into
  `c1/mcref2/mcref2_fieldfree.npz` (sha256 `2bc6afe7ceec46f6...`): same arrays as the
  first run plus `meta_muon_clock`, no empty cell in the 10 degree cap, 52 fallback
  (group, stratum) pairs per run as in the first run. The comparison of the two
  references (the clock's effect) is kept with the manager until G1.3 has run.
- **G1.3 and G1.5 (2026-11-19; the same independent agent, after the reference was
  complete; report `c1/WP14_REPORT.md`, results `c1/g13/G1.3.md`, `G1.3.json`,
  `c1/g13/g15/G1.5.md`).** `gates/g1_3.py` ran unchanged (sha256 `2c8a2edd55cca63b...`,
  checked by the manager) on `c1/mcref2/mcref2_fieldfree.npz`, 10 degree cap. The count,
  the row means and the levels below were recomputed by the manager with a separate script
  (`c1/g13/manager/recheck_g13.py`) and agree.
  - **G1.3(a) FAIL.** 377 of the 400 cells are within max(2%, 2 sigma_MC) of 1; 380 are
    needed. The second condition is met: the ten row means below 1 GeV differ from 1 by
    -0.73% to +0.53%, each inside max(1%, 2 sigma). Cells outside, by species (nu_e,
    anti-nu_e, nu_mu, anti-nu_mu): 2, 12, 3, 6; by band from 0.10 GeV up: 3, 4, 2, 2, 0, 1,
    1, 7, 1, 2; by cos Z row from the horizon up: 2, 1, 3, 1, 1, 6, 3, 2, 2, 2. The largest:
    2.51 to 3.98 GeV, cos Z 0 to 0.1, anti-nu_e +46% (3.1 sigma) and anti-nu_mu +42%
    (4.2 sigma). The 2% floor is the tolerance in 46 cells; elsewhere it is 2 sigma_MC
    (median sigma_MC per band: 1.0% at 0.10 GeV to 11% at 6.3 to 10 GeV).
  - **G1.3(b): the trigger fired.** The mean of r - 1 per species and band is above 5% in 4
    of the 40: nu_e at 0.10 to 0.16 GeV, +5.08 +- 0.49%; anti-nu_e at 2.51 to 3.98 GeV,
    +7.4 +- 4.3%; nu_e at 6.31 to 10 GeV, +10.9 +- 8.9%; anti-nu_mu at 6.31 to 10 GeV,
    +6.7 +- 2.7% (errors from the ten runs). The solver is above the Monte Carlo in 36 of
    the 40: by +4.2 to +5.1% in the four species at 0.10 to 0.16 GeV, +2.8 to +3.3% at 0.16
    to 0.25 GeV, -0.5 to +2.2% from 0.25 to 1 GeV (errors 0.2 to 1.4%), and -1.5 to +11%
    above 1 GeV (errors 0.8 to 9%).
  - G1.3(c), reported: with the 10^5-event kernels 379 of 400, ten rows of ten, and the
    trigger fires as well. Levels against the pool kernels: -1.4% to +0.8%; normalised
    shape within 0.36%.
  - G1.3(d), reported: (3D / straight-ahead) against s/t. Frozen code: 349 of 400 inside
    the tolerance of (a); the row cos Z 0 to 0.1 has no valid number (straight-ahead
    defect, entry above); rows 0.1 to 1: mean +0.17%, rms 3.5%. Supplement with the
    bounded interpolation, in the diagnostic copy and not the frozen code: 373 of 400; row
    cos Z 0 to 0.1 below 1 GeV -4.5% on average. With the bound the count of (a) is 377
    as well.
  - Not gates: the 7.5 and 10 degree caps of the reference agree (chi2 467.5 for 400
    cells); no shift by one bin and no factor cos Z between solver and reference (fitted
    power of cos Z -0.006 +- 0.0015); the quadrature of the cell mean in the lowest cos Z
    bin is good to 4e-4.
  - **G1.5 FAIL.** One cold solve of the G1.3(a) configuration in a fresh process on four
    cores: 13.23 core-minutes (user 710.5 s, system 83.6 s; 10 allowed), peak memory
    5.38 GB (8 allowed), 5 min 13 s elapsed. Load average of the node 5.3 before, 9.6
    after. A second solve in the same process: 12.20 core-minutes (not the gate).
    `gates/g1_5.py` is the agent's; the manager corrected its reading of the elapsed time
    (the result file shows "None" there) and checked that the edited script rebuilds the
    stored result file from the stored measurement, that cell and the paths apart.
  - After the run, lines over 88 characters in `gates/g1_3.py`, `g1_4.py` and
    `test_g1_3.py` were wrapped. The syntax trees are identical to the versions that ran,
    two docstrings of `g1_3.py` apart; the quoted gate texts keep their long lines.
    `g1_3.py` is now sha256 `7531abb540b8af99...`; the version that ran is in commit `512a119`.
- **Diagnosis cycle after G1.3, parts A and B (2026-11-19, manager; scripts and outputs in
  `c1/g13/manager/`).** The gate text gives one diagnosis cycle to a failed G1.3(a) and to
  a fired trigger of (b). Nothing was changed in the solver, and no gate is redefined.
  - A, on the count of (a). The error model of the reference holds: the spread of the ten
    runs squared over sigma_MC squared, averaged over the cells, is 0.996 +- 0.024. With
    it, a solver that is exactly right was put through the gate 4000 times: it gives 380.8
    +- 4.8 cells inside for Gaussian errors and 379.5 +- 18 when the ten runs are
    resampled, and it reaches 380 in 62% and 60% of the cases. **The count criterion as
    written by the manager is failed by a perfect solver four times in ten**; 377 is
    inside that distribution (24% and 36% of the cases give 377 or fewer). The chi2 of the
    400 cells is 489.5 against 423 +- 54 expected (p = 0.06 Gaussian, 0.28 resampled); the
    rms of (r - 1)/sigma is 1.105 against 1.03 expected. This says the count does not
    discriminate; it does not turn the verdict into a pass.
  - A, what the data do bound. The part of the shape difference that is common to the ten
    runs (noise subtracted, error by jackknife over the runs): below 1 GeV and cos Z 0.1
    to 1 (180 cells), rms 0.41%, below 1.06% at 2 sigma; with the lowest row (200 cells)
    below 1.3%; the lowest row alone below 3.1%; 1 to 10 GeV below 5.9%, where the noise
    is 7.4%. Per species below 1 GeV, cos Z 0.1 to 1: below 1.2%, 2.2%, 0.9%, 1.4%. The row
    means show a small tilt: +0.3 to +0.5% for cos Z 0.1 to 0.6, -0.4 to -0.7% for 0.6
    to 1.
  - B, on the level of (b). Flux summed over cos Z 0.1 to 1, the four species together,
    solver / Monte Carlo - 1 per band from 0.10 GeV up, in %: the 3D solve against `s`,
    +4.8, +2.9, +1.0, +1.1, +1.4, +2.4, +1.8, +1.2, +1.8, +1.9 (errors 0.2 to 0.5 below
    1 GeV, 0.3 to 2.1 above); the straight-ahead solve against `t`, +4.9, +3.1, +0.7,
    +1.3, +1.5, +1.8, +1.7, +0.9, +1.8, +1.8. Their ratio run by run differs from 1 by
    at most 0.6 +- 0.4%. **The level offset is the same in the straight-ahead and in the
    3D calculation: it is in the yields they share, not in the angular transport, and it
    cancels in a ratio of 3D to straight-ahead.** It is the same for the four species
    ((nu_mu + anti-nu_mu)/(nu_e + anti-nu_e), solver over Monte Carlo: +0.6 +- 1.2% in
    the lowest band), so its origin is upstream of the muon decay, and it depends little
    on cos Z (lowest band: +5.4% inclined, +3.8% vertical).
  - Excluded as the cause: kernel statistics (10^5-event kernels: +4.6% in the lowest
    band), the Monte Carlo's muon clock (the reference has the corrected one), hadron
    energy loss (none on either side), a cause in the muon chain alone (flavour ratio).
    The builder's prior estimates (`c1/LIKE_FOR_LIKE.md`, section 3) do not add up to +5%.
- **Diagnosis cycle after G1.3, part C: cause of the level offset (2026-11-19; the
  independent agent, brief `c1/g13/LEVEL_BRIEF.md`, report
  `c1/g13/diag_level/REPORT.md`; the numbers below recomputed by the manager,
  `c1/g13/manager/check_c_rate.py`, `check_c_var.py`, `check_c_shape.py`).** Nothing
  frozen was changed and no fix was applied.
  - Where, by primary energy. The reference was rebuilt per primary-energy stratum from
    its per-task files (the strata sum to the combined file to 1e-15, in `s` and in `t`;
    all ten runs), and the frozen straight-ahead solve was repeated with the primary
    spectrum restricted to one stratum. Excess of the solver over `t`, cos Z 0.1 to 1,
    the four species, in the bands 0.10 to 0.16, 0.16 to 0.25 and 0.25 to 0.40 GeV:
    primaries of 1 to 3.16 GeV per nucleon +11.6 +- 0.5%, +9.2 +- 0.5%, +3.3 +- 0.8%
    (they make 24%, 17% and 10% of the band); 3.16 to 10 GeV +3.6 +- 0.4%, +2.5 +- 0.3%,
    +1.1 +- 0.5%; 10 to 31.6 GeV +2.2 +- 0.6%, +1.5 +- 0.7%, +0.0 +- 0.5%; 31.6 to 100
    GeV +1.1 +- 0.9%, +0.6 +- 0.9%, -1.3 +- 0.9%. The seven stratum solves add up to the
    full solve within -0.39% to +0.17%: the solve is not exactly linear in the primary
    flux (the interpolations in log space, read from the code, not tested).
  - **Cause in the two lowest bands, measured: the nucleon cross section turns on inside
    one energy bin.** The Monte Carlo interpolates its table (MCEq's, log-log, zero at
    the node 1.12 GeV, full at 1.41 GeV): a nucleon interacts only above a kinetic
    energy of about 1.39 GeV. The kernel set gives the whole bin 1.26 to 1.58 GeV the
    rate of its centre. Over 1030 g/cm2, 58% of the nucleons of that bin interact in the
    Monte Carlo (61% over 3000 g/cm2) and all of them in the solver. Two diagnostic
    straight-ahead solves on a copy of the set, with the interaction yields of protons
    and neutrons in that bin scaled by f = 0.60 and f = 0.54 (rate kept), change the
    flux by -4.7% and -5.4% at 0.10 to 0.16 GeV, -2.9% and -3.3% at 0.16 to 0.25 GeV,
    -1.1% and -1.3% at 0.25 to 0.40 GeV, -0.2% at 0.40 to 0.63 GeV and nothing above.
    With f = 0.60 the level against `t` becomes -0.0%, +0.2%, -0.5% in the three lowest
    bands (errors 0.2%), and each species is within 1.4%. f is the interacting fraction
    read from the table (0.54 to 0.65 according to the path), not a fit.
  - The builder's estimate of this effect (`c1/LIKE_FOR_LIKE.md`, section 3, item 3: at
    most 0.45%) was too low by a factor of ten.
  - What it is and is not. It is a difference between the two calculations in where the
    nucleon interactions stop inside one bin (1.26 against 1.39 GeV), not an error of
    the transport; neither cut is physical. It shows how much the lowest band depends on
    that cut in a field-free sky: nucleons of 1.26 to 1.58 GeV make about 12% of the
    flux at 0.10 to 0.16 GeV in the solver [from the two variants: 4.7% / 0.40 and 5.4%
    / 0.46]. Interactions below the cut are absent from the solver, from the Monte Carlo
    and from MCEq.
  - Shape. The variant's change depends little on cos Z (lowest band: -5.0% at cos Z 0.1
    to 0.2, -4.4% at 0.9 to 1). Applied cell by cell to the frozen 3D cells (an
    estimate: no 3D solve of the variant was made), the count of G1.3(a) is 378 with f =
    0.60 and 380 with f = 0.54, and the row means move by less than 0.2 points. No
    verdict follows: this is the scatter of the count shown in part A.
  - **Not explained: the level of +1 to +2% above 0.4 GeV**, which the variants do not
    change. By stratum, mean over the bands above 0.4 GeV: +2.2 +- 0.5% for primaries of
    3.16 to 10 GeV per nucleon, +1.5 +- 0.4% for 10 to 31.6 GeV, +0.9 +- 0.5% for 31.6
    to 100 GeV, -0.5 +- 0.7% for 100 to 316 GeV, -0.7 +- 0.7% for 316 to 1000 GeV and
    -2.6 +- 1.3% above. The bands are taken as independent although they share showers,
    so the errors are lower limits (above 100 GeV the error of one band is 2 to 3). The
    excess falls with the primary energy; the strata above 100 GeV are each compatible
    with zero. A candidate, not tested here: the energy discretisation of the kernels
    (parent at the bin centre), for which the builder gave +-1 to 2% in level before the
    comparison (`c1/LIKE_FOR_LIKE.md`, section 3, item 2). For the two-body decays the
    builder measured it: the centre in place of a parent spread over the bin raises nu_e
    and anti-nu_e by 0.6 to 2.2% and nu_mu and anti-nu_mu by 0.3 to 1.2% at 0.4 to 10
    GeV (row 7); for the interactions it is an estimate. A decay effect would not depend
    on the primary energy. MCEq has the same discretisation.
  - Deviations of the agent: two errors in its rebuild script (wall time lost, no data),
    one process wait with `pgrep -f` (read only). 45 core-minutes.
- **The muon clock's effect, from the two references (2026-11-19, manager;
  `c1/mcref2/CLOCK_PAIR.md`, `CLOCK_NOTE.md`).** Opened after G1.3 had run. Corrected
  clock over legacy clock, field free, 0.10 to 1 GeV, the four species together: `s`
  +0.84 +- 0.30%, `t` +0.34 +- 0.22% (nu_e and anti-nu_e +1.4 +- 0.6% in `s`). The
  quantity the product table uses, s/t, moves by less than 0.3%, 0.5% and 0.8% (value plus
  2 sigma) in cos Z 0.6 to 1, 0.3 to 0.6 and 0.1 to 0.3; per cell the two runs agree
  within noise. The row cos Z 0 to 0.1 is bounded only at 3 to 11%, and the field-on and
  up-going cases are not covered by the pair. The first run was not compared with the
  solver.
- **C1 closing cycle, before the comparison (2026-11-20, manager; outputs in
  `c1/close/`).**
  - Change 1, commit `1e5d2d8`: the bound in `solver._interp_log`, as proposed, with a
    unit test.
  - Change 2, commit `ab8bda7`: rule M3 of `kernelset_mc.py` and six new sets in
    `kernels/mc_close/` (hashes in `RESULTS_C1.md`, section 5). Built by an agent that
    opened no tally, from a brief that fixed the rule before any set existed
    (`c1/close/K_BRIEF.md`, report `WP_K1_REPORT.md`). For protons and neutrons in the
    bin of 1.26 to 1.58 GeV: sources into the bin times the fraction that interacts over
    2000 g/cm2 (primaries 0.602, 0.594; secondaries 0.605, 0.607), rate 9.46e-3 and
    9.62e-3 cm2/g. Manager's check (`c1/close/manager/check_k1.txt`): each set differs
    from its predecessor in those entries only, by those factors; own quadrature agrees
    to 4e-11.
  - The check fixed above, set against direct integration of the Monte Carlo's rule,
    probability to interact over X: exact at 2000 g/cm2; +4.2%, +6.4%, +6.4%, +3.2% at
    100, 200, 500, 1030 g/cm2; -4.1%, -7.0% at 5000 and 10 000 g/cm2 (the old sets:
    +55 to +87%). One fraction per bin does not follow the depth.
  - Straight-ahead solve, new set over old, no tally: -4.71%, -2.89%, -1.13%, -0.23%,
    -0.02% in the bands from 0.10 to 1 GeV, nothing above.
  - Not treated, reported by the builder: the same kind of bin for the other
    projectiles and the part of two bins that the Monte Carlo serves and the sets leave
    empty; at most 0.03% per band and 0.06% per cell on variants of the set.
  - **G1.0 PASS** (`c1/close/gates/G1.0.md`).
  - **G1.1 FAIL**, with the numbers of 2026-11-19: +2.035% (mu, vertical, 0.141 GeV,
    loss on) and +101% (mu, cos Z 0.05, 0.112 GeV, loss off).
  - **G1.2 FAIL.** Parts A and B as on 2026-11-19 (A fails in the loss-off muon cell at
    cos Z 0.05, B is inside). Part C on the new sets: G1.1 muon cells at cos Z 0.05 move
    by up to 3.2% (family), 2.3% (L), 1.1% (sampling), 0.7% (levels); the G1.3 cells by
    at most 0.16%. Base run of part C: 14.0 core-minutes, 5.1 GB.
  - G1.0, G1.1 and G1.2 A and B ran on `1e5d2d8`, G1.2 C on `ab8bda7`; nothing that
    those solves import differs between the two. Unit tests on `ab8bda7`: 116 passed.
  - Variants of the candidate test, built and solved before the freeze, compared with
    the base solve only (`c1/close/WP_K2_REPORT.md`): (C) changes the straight-ahead
    flux by -1.2 to -2.5% per band from 0.4 to 10 GeV and by +0.3% or less below; mean
    of the seven bands (C) -1.89%, (A) -3.21%, (B) -0.02%. With the parent at the bin
    centre the builder's assembly reproduces the base set to 7e-16. Sixteen points per
    bin against eight: at most 0.12% in a cell.
  - The builder's stop condition "a variant changes the flux by more than 5%" fired: two
    cells of (A) at 5.2%, and the strata near their kinematic end (up to 132% where the
    stratum makes 0.04% of the flux). Read by the manager as binning, not as an error,
    for the reasons above.
  - Manager's check of the variants (`c1/close/manager/k2check/CHECK.txt`). The
    residual of 8.3e-3 that the builder reported for the stratum of 10 to 31.6 GeV is in
    the stratum's top bin alone; twelve sweeps in place of six bring it to 1e-14 and
    change no cell beyond 3e-13. The builder changed the slope of (C) in the turn-on bin
    once, before any (C) solve had finished; its first version differs by at most 0.03%
    in a band and by 0.002 points in the mean above 0.4 GeV.
  - Second freeze written to `RESULTS_C1.md`, section 5. No solve on the changed sets
    had been compared with a tally.
- **G1.3 to G1.5 on the second frozen state (2026-11-20; an agent that wrote neither the
  solver nor the kernel sets; report `c1/close/WP_G13_REPORT.md`, results
  `c1/close/g13/G1.3.md`, `G1.3.json`, `G1.4.md`, `g15/G1.5.md`).** The agent checked
  before its runs: HEAD `b77b065`, clean tree, code of `tools/cascade3d` equal to
  `ab8bda7` (the diff lists this file and `RESULTS_C1.md` only), the six kernel sets and
  the reference by sha256. `gates/g1_3.py` ran as committed (sha256
  `9cab9b3cc7d10773...`) with `--count-min 373`. Its pool solve is bit-identical to the
  manager's `c1/close/g12/C_base.npz`. The manager recomputed the counts, the row means,
  the levels and G1.4 from the stored cells with separate scripts
  (`c1/close/manager/recheck_pool2000.txt`, `recheck_fresh1e5.txt`,
  `recheck_g14_close.txt`): they agree. After the run the tree is clean and the kernel
  sets verify against their hashes.
  - **G1.3(a) as amended: PASS.** 380 of the 400 cells are within max(2%, 2 sigma_MC)
    of 1; 373 are needed. The 380 of the original text is reached with no margin. The
    ten row means below 1 GeV differ from 1 by -0.70% to +0.45%, each inside
    max(1%, 2 sigma). On the state of 2026-11-19 the count was 377. Cells outside, by
    species (nu_e, anti-nu_e, nu_mu, anti-nu_mu): 2, 10, 3, 5; by band from 0.10 GeV up:
    2, 2, 2, 2, 0, 1, 1, 7, 1, 2; by cos Z row from the horizon up: 2, 1, 2, 1, 1, 5, 3,
    2, 1, 2. The net change against 2026-11-19 is in the two bands below 0.25 GeV.
  - Reported with (a), not gated (`c1/close/manager/diag_a_pool2000.txt`): chi2 of the
    400 shape pulls 466.3 (489.5 on 2026-11-19). An exactly right solver gives a larger
    chi2 in 12% of the cases with Gaussian errors and in 33% when the ten runs are
    resampled, and it reaches 380 cells or more in about six cases of ten. Shape
    difference common to the ten runs, noise subtracted: not different from zero in any
    block; 2 sigma bounds 0.98% below 1 GeV at cos Z 0.1 to 1, 3.1% below 1 GeV in the
    row cos Z 0 to 0.1, 5.9% from 1 to 10 GeV. The agent's report gives 467.5 for the
    chi2 of the pulls; that number is the agreement of the two caps of the reference
    (`G1.3.md`, "Not gates"), the solver's is 466.3.
  - **G1.3(b): the trigger fired.** The mean of r - 1 per species and band is above 5%
    in 3 of the 40: anti-nu_e at 2.51 to 3.98 GeV, +7.4 +- 4.3%; nu_e at 6.31 to 10 GeV,
    +10.9 +- 8.9%; anti-nu_mu at 6.31 to 10 GeV, +6.7 +- 2.7%. These are the values of
    2026-11-19: the changes of this cycle do not act above 1 GeV. The fourth of
    2026-11-19, nu_e at 0.10 to 0.16 GeV, is now +0.45 +- 0.47%. The four species
    together, per band from 0.10 GeV up: +0.26, +0.20, -0.19, +0.62, +1.09, +2.66,
    +1.79, +3.72, +1.54, +4.53%. In the anti-nu_e mean the cell of the row cos Z 0 to
    0.1 stands at +57% (error from the ten runs 13%); the nine other rows give
    +1.8%. No diagnosis was
    started: the one cycle that the gate text gives was used on 2026-11-19, and this
    closing cycle is what the PI added to it.
  - The level in the statistic of `level_stat.py`, 3D solve over `s`
    (`c1/close/manager/level3d_close.txt`; computed by the manager after the run): bands
    below 0.4 GeV +0.22 +- 0.20%, +0.17 +- 0.31%, -0.07 +- 0.23% (2026-11-19: +4.75,
    +2.94, +0.98%); mean of the bands from 0.4 to 10 GeV +1.77 +- 0.18% (+1.83 +-
    0.18%). With the 10^5-event kernels +1.23 +- 0.18%.
  - G1.3(c), reported: with the 10^5-event kernels 382 of 400, ten rows of ten, the
    trigger fires as in (b); normalised shape within 0.37% of the pool kernels.
  - G1.3(d), reported: 372 of 400 inside the tolerance of (a) (349 on 2026-11-19, 373
    there with the bound in a diagnostic copy). The row cos Z 0 to 0.1 holds valid
    numbers: q from 0.63 to 1.42. With the fluxes summed over the four species (manager,
    after the run, not fixed in advance; `c1/close/manager/ratio_d_close.txt`):
    (3D / straight-ahead) over s/t differs from 1 by -0.13 to +0.56% per band at cos Z
    0.1 to 1 (errors 0.2 to 0.8%); in the row cos Z 0 to 0.1 by -1.7 +- 2.9% below 1 GeV
    and -5 +- 11% above. By zenith below 1 GeV: -0.9 +- 0.8% (cos Z 0.1 to 0.3), +0.76
    +- 0.29% (0.3 to 0.6), +0.34 +- 0.14% (0.6 to 1).
  - **G1.4 PASS**, with the margin of 2026-11-19: 400 of 400 cells within 0.5%, largest
    0.4788% (anti-nu_e, 2.51 to 3.98 GeV).
  - **G1.5 FAIL.** Cold solve on four cores: 12.48 core-minutes (user 688 s, system
    61 s; 10 allowed), peak memory 5.48 GB (8 allowed), 4 min 20 s elapsed. Load average
    of the node 1.8 before, 4.5 after. A second solve in a warm process: 12.09
    core-minutes (not the gate). 2026-11-19: 13.23. No work was done on the cost.
  - The five solves: 710 to 864 CPU seconds each, 4.8 to 5.4 GB, largest sweep residual
    2.6e-5 (second half-sample set; the others 3e-8 or less); every cell finite and
    positive. Compute of the agent: about 1.75 core-h.
- **Test of the candidate for the level above 0.4 GeV (2026-11-20, manager; run after
  the freeze commit; `c1/close/manager/candidate_cmp.py`, output `candidate_cmp.txt`,
  per species `candidate_species.txt`).** Straight-ahead solve over `t`, statistic of
  `level_stat.py`, ten runs.
  - Changed set (parent at the bin centre): +1.44 +- 0.20% (2026-11-19: +1.52 +-
    0.20%).
  - Variant (C): -0.18 +- 0.20%. By the wording fixed in advance the level is
    **"explained"**: the excess left is within 0.6% of zero.
  - Variant (A), slope 2.7: -1.73 +- 0.19%. Variant (B), slope 1: +1.16 +- 0.20%.
  - Strata, changed set and (C): 3.16 to 10 GeV per nucleon +2.14 +- 0.55% and +0.57 +-
    0.54%; 10 to 31.6: +1.48 +- 0.37% and +0.58 +- 0.37%; 31.6 to 100: +0.88 +- 0.48%
    and +0.07 +- 0.48%.
  - Per species, changed set and (C): nu_e +0.96 +- 0.37% and -0.77 +- 0.36%; anti-nu_e
    +1.64 +- 0.43% and -0.34 +- 0.42%; nu_mu +1.48 +- 0.29% and +0.11 +- 0.28%;
    anti-nu_mu +1.59 +- 0.33% and -0.02 +- 0.33%.
  - Bands below 0.4 GeV on the changed set: -0.04 +- 0.18%, +0.17 +- 0.24%, -0.48 +-
    0.23% (2026-11-19: +4.91, +3.14, +0.66%). The turn-on rule removed that offset.
  - Limits. The test is straight-ahead: no 3D solve of a variant exists. The errors take
    the bands as independent and are lower limits. The outcome depends on the slope: (A)
    over-corrects by more than the excess and (B) leaves four fifths of it, so
    "explained" rests on the slopes that the set itself gives. The sets of the gates
    keep the parent at the bin centre and carry the excess (3D over `s`: +1.77 +-
    0.18%).
- **Compute of the closing cycle:** about 10 core-h of the 15 (kernel sets and variants
  about 3, G1.0 to G1.2 and unit tests about 5, G1.3 to G1.5 1.75, checks 0.3). No
  Monte Carlo was run.
- **G2.7: PASS on the first setting** (2026-11-23; solver agent, milestone A; result
  file `c2/solver/gates/G2.7/G2.7.md`, sha256 beginning `7a94fbd6f5d97ec3`; report
  `c2/solver/WP_SOLVER_REPORT_A.md`). Guard: ρ = 0.1 on the source shape, the source
  integral and the loss interpolation; the Simpson correction not guarded. The tuning
  cycle was not run.
  - Deficit 1 (isotropic step): (i) 0.439% against 0.5%; (ii) 0.237% against 1%, over
    291 cells. Deficit 2 (site sky, order 0): (i) 0.386%; (ii) 0.237%, over 308 cells.
    Every worst value is in one cell: anti-nu_e, 0.10 to 0.16 GeV, cos Z 0 to 0.1.
  - The margin of (i) is small, as the gate text expected. Only the two lowest bands
    are above 0.011%.
  - Ground muons (reported): up to 4.9% and 4.0% of the flux, 7.6% and 7.7% of the
    deficit, both at 0.224 GeV and cos Z 0.05.
  - Checked by the manager. Both criteria recomputed from the stored cells give the
    same numbers. The C1 cells of the gate files equal the stored cells of the frozen
    C1 solve bit for bit. The 26 unit tests pass in the agent's log; the manager re-ran
    the eleven of `test_boundary.py`. The manager did not re-run the solves.
  - Deviations from the design, as the agent reports them: three up-scatter passes in
    the tangent (design: two); Φ_lin in the cells built as in section 3.3 of the
    design; the deficit clipped to [0, B⁰] against a rounding excess of 1e-15.
  - Cost. Nonlinear solves: 17.5 core-min and 5.2 GB each. Tangent run (primal and two
    tangents): 47.9 core-min and 11.3 GB, about 15 core-min per tangent. The design had
    0.33 to 0.41 of a C1 solve per tangent (4 to 5 core-min). To be measured at the
    batch size of the full-sky solve (G2.6). Site sky table: 50 220 states, 290 core-s.
    Compute of the agent: about 2.5 core-h of 4.
  - The setting goes into `RESULTS_C2.md` at the freeze.
- **2026-11-23. G2.0: TRIGGER in one class of 100** (solver agent, milestone B; result
  file `c2/solver/gates/G2.0/G2.0.md`, sha256 beginning `298f839300be9ea1`; report
  `c2/solver/WP_SOLVER_REPORT_B.md`).
  - 64 916 covered states below 60 GV: 62 916 hit the ground, 2 000 miss it. Sky
    0.1741, verdicts 0.1718.
  - Trigger: 5 to 10 GV, cos Z at injection 0.25 to 0.5, south, 659 states. Sky
    0.1062, verdicts 0.0774, difference +0.0288, tolerance 0.0208. The same class
    triggers among the states that hit. No class triggers among those that miss.
  - 500 states above 60 GV on lines that miss the ground: all allowed.
  - Checked by the manager. The class table recomputed from the stored states gives
    the same numbers. The difference is systematic at the foot of the cutoff edge:
    +0.0108 ± 0.0017 at 5 to 10 GV. The manager did not trace the states again.
  - The check of the sky that the gate text asks for is the dated entry "G2.0
    triggered". The solve of the site at M = 12 waits for it.
  - Milestone B so far, besides the gate: the 25 sky tables of the 5° grid
    (`c2/solver/sky/`, `SKIES.md`); `assemble3d.py` with six tests, which the manager
    ran again (6 passed); timing output and a compilation cache in `solver3d.py`.
    `test_solver3d.py` has not been run in full since that change.
- **2026-11-23. Check of the sky after G2.0: the 5° spacing in latitude makes the
  excess** (manager; `c2/manager/g20/step_bcd.out`, sha256 beginning
  `e8de2c38d91fc9f4`; steps and criterion in the dated entry "G2.0 triggered",
  committed at 16:55 before any check table was read; the last table was finished at
  17:00). Seven check tables, built with `boundary.py build` as committed, 0.5 core-h.
  Nothing here uses the reference or a solve.
  - **B1, the criterion.** Bilinear value of the 5° tables against the direct table
    with the same draws: allowed count at 4.27 to 10.73 GV over the ground line nodes.
    At (2.5°, 2.5°): +15.3% ± 3.1%, 4.9 errors from zero. The criterion was +5.5% and
    two errors: **(a) explains the excess.** The prediction was about +11%.
  - It is the latitude. (0, +2.5°): +15.6% ± 3.2%. (0, −2.5°): +22% ± 7%.
    (+2.5°, 0): −1.3% ± 0.7%. (−2.5°, 0): +1.0% ± 0.9%.
  - Above the foot, at (2.5°, 2.5°): +0.8% ± 1.0% at 10.73 to 19.07 GV and
    −0.05% ± 0.12% above. The predicted deficit at the top of the edge is not seen.
    Tangent line nodes at the foot: +3.1% ± 2.4%.
  - **B2, in the solver's quantity**: transmission of the proton boundary per energy
    bin, mean over the ground line nodes and the sectors. At (0, +2.5°) the bilinear
    value is too high by 9% to 23% per bin from 3.2 to 7.9 GeV (errors 3% to 5%), by
    4% ± 3% at 7.9 to 10 GeV and by less than 1.3% above. Below 3.2 GeV, where the
    transmission is 2% or less, by 29% ± 10% and more.
  - B2 summed over the bins below 60 GV, by number and by energy. (0, +2.5°):
    +6.2% ± 0.8% and +2.7% ± 0.5% (neutrons +5.9% and +2.3%). (0, −2.5°):
    +3.3% ± 0.7% and +1.3% ± 0.4%. (+2.5°, 0): −0.45% ± 0.16% by number.
    (−2.5°, 0): +0.27% ± 0.24%.
  - Read against the scales (estimate, not measured). The error is zero at a table
    and largest half-way, so a cap average carries about two thirds of the mean of
    north and south: about 3% by number and 1.3% by energy at 5°. That is above the
    0.5% of G2.4 and of the size of the 3% floor of G2.3(a). The 5° grid is not fine
    enough in latitude. The comparison of the two grids below measures it.
  - **C, a second realisation of the site table** (seed 20261124) against the base:
    foot count −2.1% ± 2.0%, all rigidities −0.18% ± 0.20%, boundary by number
    −0.5% ± 0.5%. The frozen draws of a table are not the cause.
  - **D, the line nodes.** Mean of two neighbouring ground nodes against the direct
    table on the 30 midpoints: allowed count −0.07% ± 0.20% over all rigidities,
    −1.3% ± 2.5% at the foot. By the reading fixed before, the line-node term of
    step A is chance. Tangent midpoints: −7.0% ± 2.8% at the foot (2.5 errors),
    −0.5% ± 0.3% over all rigidities. Noted, not followed up yet.
  - **Consequence, as fixed before.** G2.0 stays TRIGGER. The solver agent was told
    the outcome at 17:03 and builds the 56 further tables of the 2.5° grid. G2.0 is
    then evaluated again on that grid from the stored states, and the cap-averaged
    deficits of the two grids are compared with no solve. The spacing for the solves
    goes to the PI with G2.6. The site solve at M = 12 waits.
  - **Step E, added before it was run** (`c2/manager/g20/CHECK.md`, sha256 beginning
    `d37e86f5845ed30d`): the error of the spacings 2.5° and 1.25° in latitude, from
    direct tables at (0, ±1.25°) and (0, ±0.625°) with the draws of the base tables.
    Prediction: a quarter and a sixteenth of the values at 5°. Reported, no criterion.
- **2026-11-23. Step E of the check of the sky: the error falls with the square of
  the spacing in latitude** (manager; `c2/manager/g20/step_e.out`, sha256 beginning
  `d6acd04ad15ff097`; `step_e.py`). Four direct tables at (0, ±1.25°) and
  (0, ±0.625°) in `c2/manager/g20/sky_fine/` (sha256 beginning `a5d082b223b54158`,
  `1702ab39e18fd879`, `b0ff59aeb6145aaf`, `74c7e6b5400f9060`), with the draws of the
  base tables, 0.32 core-h. No reference, no solve. Compared: the mean of two tables
  one spacing apart in latitude against the direct table half-way, ground line nodes.
  - Control: the rows of 5° repeat step B (+15.6% and +22% at the foot).
  - Allowed count at 4.27 to 10.73 GV. Spacing 2.5°: +3.1% ± 1.6% north and
    +6.2% ± 2.4% south (predicted +4% and +5.5%). Spacing 1.25°: +1.9% ± 2.1% north
    and −0.9% ± 1.8% south (predicted +1% and +1.4%).
  - Proton boundary summed over the bins below 60 GV, by number. Spacing 2.5°:
    +0.72% ± 0.44% north and +1.47% ± 0.48% south (predicted +1.5% and +0.8%).
    Spacing 1.25°: +0.48% ± 0.55% north and +0.21% ± 0.38% south (predicted +0.4%
    and +0.2%).
  - Mean of north and south, by number and by energy. 5°: +4.75% ± 0.54% and
    +1.97% ± 0.29%. 2.5°: +1.10% ± 0.33% and +0.49% ± 0.15%. 1.25°: +0.35% ± 0.34%
    and +0.16% ± 0.15%. Ratios to 5° by number: 0.23 and 0.07, against 0.25 and
    0.0625 predicted.
  - Reading. The mean of the two sides follows the square law. Taken alone at 2.5°,
    the north is 1.7 errors below its prediction and the south 1.3 errors above. At
    1.25° no value differs from zero: the tables bound the error there at about 1%
    (two errors); the 0.3% is the square law carried down from 5°, not a
    measurement.
  - Per energy bin at 2.5°, 3.2 to 10 GeV: between −0.4% and +3.3% in the north
    (errors 1.2% to 2.5%), between −1.9% and +13% in the south (errors 1.1% to
    4.2%; the +13% ± 4% is the bin of 3.2 to 4.0 GeV, transmission 0.02). Above
    10 GeV 0.6% or less on both sides.
  - Tangent line nodes at the foot, 2.5°: −3.4% ± 1.4% north, +2.9% ± 2.9% south;
    1.25°: −1.0% ± 2.0% and −3.6% ± 1.7%. No common sign.
  - Estimate for a cap average (two thirds of the mean of the two sides; not
    measured), by number and by energy: 5° 3.2% and 1.3%; 2.5° 0.7% and 0.3%; 1.25°
    in latitude 0.2% and 0.1% by the square law. The 2.5° grid is at the 0.5% of
    G2.4, not clearly under it. The comparison of the cap averages on the 81 tables
    measures the difference between 5° and 2.5°.
  - State. The usage limit stopped the session and the solver agent from about
    17:25 to 20:15. None of the 56 tables of the 2.5° grid existed then. The agent
    was told at 20:15 to build them and was given the numbers above (they hold
    nothing of the reference). Its cost runs with 1, 2 and 4 tangents had ended
    before the stop and are not yet in its report.
- **2026-11-23. Step F of the check of the sky: the tangent nodes stay; the errors
  of the ground nodes hold** (manager; `c2/manager/g20/step_f.out`, sha256 beginning
  `481dc91db566509a`; `step_f.py`, `2a811c6cc60e1392`, written while the first of
  its tables was built; fixed before in `CHECK.md`, section of 20:20, sha256 of the
  file beginning `ac3716c319f04e6e`). Three more tables, 0.22 core-h on one core:
  the midpoints of the line nodes with seeds 20261126 and 20261127 (`sky_mid/`,
  sha256 beginning `b36863d4bceeaf0d`, `13bd1189cf0ff32a`) and the site with seed
  20261128 (`sky_seed3/`, `28d30df71977bbec`). With the tables of C and D: three
  realisations of the site table and three of the midpoint table. No reference, no
  solve.
  - F2, tangent midpoints at 4.27 to 10.73 GV: interpolated 412.8 counts against
    426.3 direct, −3.2% ± 1.4% (error from the scatter of the three, as fixed). The
    reading fixed before asks for beyond −4% and beyond two errors: not met. The
    node set stays; no further table waits on it.
  - What that reading does not say. The value is two errors from zero and has the
    sign of D. Over all rigidities the tangent midpoints give −0.42% ± 0.17%, at 19
    to 60 GV −0.26% ± 0.13% (errors from the states, below). A small error of the
    linear value in the tangent altitude is likely, about 3% of the count at the
    foot at the midpoints. The −7.0% of D was that and chance. Ground midpoints:
    +0.8% ± 1.3% at the foot, 0.00% ± 0.10% over all rigidities.
  - F1 as written cannot decide: the scatter of three totals has two degrees of
    freedom. Against the jackknife it gives 1.7 and 1.8 for the ground nodes at the
    foot in the two sets, 1.1 and 1.0 for the tangent nodes at the foot, 0.1 and
    0.5 for the ground nodes at 10.73 to 19.07 GV.
  - Two additions, written after `step_f.out` was read (not in `CHECK.md`):
    `step_f_add.py`, the same test on the proton boundary sums (1.3 to 1.7;
    `step_f_add.out`, `5cfa6242ed586926`), and `step_f_add2.py`
    (`step_f_add2.out`, `28b71a1ccf0e2e5e`). The second takes the variance of a
    count from the states. The draws of a state are independent of all others, so
    the variance is the sum of p (1 − p), estimated for each state from its three
    realisations: thousands of states in place of two degrees of freedom.
  - Jackknife over the sectors against the value from the states. Ground nodes:
    0.89 to 1.08 for the counts in the three ranges, 0.91 to 0.99 for the proton
    boundary sums. Tangent nodes: 0.75 to 0.90. Scatter of the three totals against
    the states: mean square 1.17 over the twelve sets, 1 ± 0.29 expected; the 1.5
    and 1.9 of the ground nodes at the foot are the largest of them.
  - Reading. The jackknife is right for the ground nodes to about 10%. The errors
    of B, C, D and E for the ground nodes stand; nothing is requoted. For the
    tangent nodes it is 10% to 25% too small: the tangent values of C, D and E are
    read with errors larger by that. Step C, tangent nodes at the foot: +3.7% with
    ± 2.7% from the states, 1.3 errors.
  - F2 with the errors from the states (`step_f_add3.out`, `e7bab89eb4fac938`), at
    the foot, at 10.73 to 19.07 GV, above, and over all. Tangent: −3.2% ± 1.6%,
    −0.03% ± 0.37%, −0.26% ± 0.13%, −0.42% ± 0.17%. Ground: +0.8% ± 1.3%,
    −0.21% ± 0.21%, 0.00% ± 0.05%, 0.00% ± 0.10%.
  - Consequences (manager). The check of the tables themselves is closed: they are
    right at their locations and nodes, the ground line nodes interpolate within
    the errors, the tangent nodes within the bound fixed before. What is left of
    the check is the spacing in latitude (the 81 tables, the cap comparison), which
    goes to the PI. The effect of the line nodes on the flux belongs to G2.5(a),
    the doubling of the μ grid. The solver agent is asked how that doubling treats
    the tangent altitudes; a refinement, if one is needed, is written as a dated
    entry before that run.
  - The site solve at M = 12 is released (manager, after step F). It was held on
    2026-11-23 until the check of the sky. It reads the site table alone, with
    weight 1 (`c2/solver/b4cost/B1.log`), so it does not depend on the spacing of
    the location grid. Its cost goes to the PI (G2.6) with the spacing, before any
    solve of G2.3.
- **2026-11-23. G2.0 evaluated again on the 2.5° grid: no trigger. The cap averages
  of the two grids: only the spacing in latitude counts** (manager;
  `c2/manager/g20/g20_2p5.out`, sha256 beginning `19a594b5feed018c`, script
  `g20_grid.py` `08a353691db69185`, values `g20_2p5_states.npz` `7c156cfe48280211`;
  `cap_compare.out` `df8f6fddc42d8907`, script `cap_compare.py` `fd158d79afb8c3f1`).
  No tracing, no solve, no reference; one core, minutes.
  - The tables. The solver agent built the 56 further tables of the 2.5° grid
    between 20:15 and 20:40 (4.98 core-h; `c2/solver/sky/SKIES_2p5.md`), with the
    seed and settings of the 25. All 81 load with seed 20261123 and h_ref = 0. At
    the five locations of the manager's check tables (`c2/manager/g20/sky/`) the
    arrays `allowed`, `R` and `az` are equal to the agent's.
  - G2.0 stays on record as TRIGGER: the gate was evaluated on the skies of the 5°
    grid. What follows is the evaluation fixed in the bullet of the check of the
    sky, with the 64 916 stored states and verdicts of the gate. Control: the stored sky
    value recomputed on the 5° grid for 1755 states, largest difference 0.
  - On the 2.5° grid no class triggers (5°: one). Largest |difference| over
    tolerance 0.93, in the class that triggered: R 5 to 10 GV, cos Z at injection
    0.25 to 0.5, S, n = 659, +0.0194 against 0.0208 (5°: +0.0288).
  - Prediction fixed before (the excess at 5 to 10 GV falls to half or less): met.
    Mean of (sky − verdict): +0.0108 ± 0.0017 at 5°, +0.0032 ± 0.0016 at 2.5°,
    ratio 0.29 (square law: 0.25). At 4 to 10 GV: +0.0088 ± 0.0013 and
    +0.0027 ± 0.0012.
  - By the place between the 5° locations in latitude, 4 to 10 GV, near a node,
    between, half-way: +0.0014, +0.0069, +0.0117 at 5°; +0.0025, +0.0031, +0.0026
    at 2.5° (errors 0.0016 to 0.0028). The dependence on the place is gone.
  - Not predicted. At 10 to 20 GV the 2.5° grid gives −0.0047 ± 0.0022 (5°:
    −0.0020 ± 0.0025). One class carries it: W, cos Z 0.5 to 1, n = 1218,
    −0.0149 ± 0.0068, and −0.0154 on the 5° grid, so it is not the spacing. It is
    2.2 errors in one class of about a hundred, and one of twelve rigidity ranges
    printed. Noted, not followed; the cap comparison below shows no difference
    between the grids in that range (−0.17% ± 0.18%).
  - Cap averages (`cap_compare.out`). The boundary of a cap is linear in the
    `allowed` arrays, so the cap-averaged array of a test grid is compared with
    that of the 2.5° grid; ground line nodes; the draws are the same in all
    tables; errors by the jackknife over the 36 sectors. The cap weights were
    checked against `LocationGrid.cap_weights` for both grids. Test over 2.5°
    grid minus 1: allowed count at 4.27 to 10.73 GV, proton boundary by number,
    by energy.

    | cap | test grid, east × north | foot count | by number | by energy |
    |---|---|---|---|---|
    | 10° | 5° × 5° | +3.86% ± 0.51% | +1.65% ± 0.12% | +0.51% ± 0.07% |
    | 10° | 5° × 2.5° | −0.06% ± 0.08% | −0.03% ± 0.03% | −0.03% ± 0.01% |
    | 10° | 2.5° × 5° | +3.95% ± 0.51% | +1.69% ± 0.11% | +0.55% ± 0.07% |
    | 5° | 5° × 5° | +8.4% ± 1.5% | +2.50% ± 0.29% | +1.01% ± 0.17% |
    | 5° | 5° × 2.5° | −0.26% ± 0.23% | −0.09% ± 0.06% | −0.05% ± 0.03% |
    | 5° | 2.5° × 5° | +8.6% ± 1.5% | +2.59% ± 0.30% | +1.07% ± 0.17% |
    | 2.5° | 5° × 5° | +7.4% ± 1.4% | +2.09% ± 0.25% | +0.83% ± 0.15% |
    | 2.5° | 5° × 2.5° | −0.15% ± 0.22% | −0.05% ± 0.06% | −0.04% ± 0.03% |
    | 2.5° | 2.5° × 5° | +7.5% ± 1.4% | +2.15% ± 0.25% | +0.87% ± 0.14% |

  - Cap of 10°, 5° grid against 2.5° grid, further numbers. Neutron boundary:
    +1.47% ± 0.11% by number, +0.40% ± 0.07% by energy. Proton transmission per
    energy bin: +4% to +9% at 2.5 to 6.3 GeV (transmission 0.02 to 0.17), +1.3% at
    6.3 to 7.9 GeV, +0.6% at 7.9 to 10 GeV, within 0.25% above. Tangent line
    nodes at the foot: +1.2% ± 0.8%. First harmonic over the sectors of the
    proton boundary by number, sine part: −0.5130 against −0.5180, difference
    +0.0049 (cap of 5°: +0.0167; cap of 2.5°: +0.0132); with 5° × 2.5° the
    differences are −0.0004 to −0.0008. No error was computed for the harmonics.
  - Reading. The spacing in longitude does nothing at this level: 5° in the east
    direction reproduces the 2.5° grid to 0.03% (cap of 10°) and 0.09% (cap of 5°).
    The whole difference comes from the spacing in latitude. For the cap of 10° it
    is 1.65% by number, below the 2.4% that the estimate of step E gave (three
    quarters of 3.2%); the measurement replaces the estimate.
  - Error of the 2.5° grid itself, by the square law of step E (a third of the
    difference; not measured): cap of 10°, 0.55% by number and 0.17% by energy;
    cap of 5°, 0.83% and 0.34%. With 1.25° in latitude (a twelfth): 0.14% and
    0.04%; 0.21% and 0.08%. These are numbers of the boundary, not of the flux
    cells of G2.4.
  - Consequences (manager). G2.4(a) as written, 5° against 2.5°, is expected to
    fail; it is run as written and reported as it comes. The 2.5° grid is not shown
    to be under 0.5%. The spacing for the cap solves goes to the PI with the cost
    (G2.6). The options: the 2.5° grid as built; or 1.25° in latitude with 5° in
    longitude (85 tables, 40 of them new, about 3.9 core-h, and a change of
    `LocationGrid` that the solver agent puts at half a day), with a convergence
    test of its own written here before its run. No table finer than 2.5° is
    built and the grid code is not changed before that decision.
- **2026-11-23. Milestone B after the trigger: cost split from short runs; the site
  solve at M = 12 started** (solver agent, hand-back at 20:43;
  `c2/solver/WP_SOLVER_REPORT_B.md`, sections after "Continuation"). Code
  checkpoint `d7ede51` (`assemble3d.grid_deficit`, `run_solve3d.py --cap/--spacing`,
  a test on 81 mock tables); no solve with the full sky in it.
  - Tests: `test_solver3d.py` 15 passed (762.83 s); `test_assemble3d.py` 7 passed
    (288.85 s).
  - Cost runs at M = 12 with 1, 2 and 4 tangent-linear solves in a batch, one
    process on 4 cores, site table, frozen C1 geometry and kernel set, guard of
    G2.7 (`c2/solver/b4cost/`): 23.1, 31.9 and 52.1 core-min; 8.6, 11.6 and
    17.2 GB. Sweep residual 1.5e-8 or below.
  - Split: 13.3 core-min fixed per process (the primal march and the compilation),
    9.7 core-min per tangent, 5.7 GB plus 2.9 GB per tangent. The design had 0.33
    to 0.41 of a C1 solve per tangent; measured 0.78. Four cores per process are
    about 1.5 times as efficient as eight. The primal is recomputed by each batch.
  - Projected, not measured: the site solve at M = 12 (25 tangents) about 5 core-h,
    at M = 6 about 2.5; the same for each cap boundary, whatever the number of
    tables. All solves of C2 without G2.8: about 34 core-h at M = 6 and 68 at
    M = 12, against 10 to 20 in the plan. G2.4(b) alone (six caps at 15 km) is 15
    to 31. This is the first input to G2.6 and goes to the PI with the measured
    site solve.
  - Released to the agent at 20:46 (manager): the site solve at M = 12 in batches
    of 5 on 4 cores (stop above 8 core-h or 24 GB per process); G2.5(a) for the
    azimuthal orders (M = 6 against 12 from the partial sums) and G2.5(c), with a
    script written before the fluxes are read; the report with G2.6. Not
    released: the doubled μ grid and L, G2.5(b), G2.8, any cap solve, G2.3, G2.4.
  - Asked, for the report: how the doubling of the μ grid treats the tangent
    altitudes of the sky table; whether tests that compare two boundaries about
    1% apart can solve the difference alone at lower cost with a known error.
- **2026-11-23. The two references of G2.3 compared: the roll removes the artefact
  from `n`; in `s` it moves a_c by −0.002 below 0.4 GeV and nothing else is seen**
  (manager; `c2/manager/dipole/two_refs.py`, output `two_refs.out`, run at 22:17
  after commit `80db4c7`; the fixed list of the entry "Reference of G2.3 replaced";
  cap of 10°; reported, not a gate). First reference `c2/mcref/c2ref_cutoff.npz`, new
  reference `c2/mcref_roll/c2roll_cutoff.npz`, twenty runs each. No solver output was
  read. This bullet holds content of the references: the solver agent is told not to
  read it before the freeze.
  - Item 1, `n`, pooled over the three lowest bands. All rows: sine −0.0360 ± 0.0020
    in the first reference and −0.0021 ± 0.0022 in the new one (1.0 errors from zero).
    cos Z 0 to 0.3: −0.0550 ± 0.0039 and −0.0024 ± 0.0042 (0.6). **The criterion is met
    in both sets of rows: the roll removes the artefact.** New minus first:
    +0.0339 ± 0.0030 and +0.0526 ± 0.0057. The cosine component is within 1.1 errors
    of zero in both references. Per band in the new reference, all rows, from 0.1 GeV
    up: sine −0.0031 ± 0.0029, +0.0025 ± 0.0043, −0.0055 ± 0.0048, +0.0060 ± 0.0056,
    +0.0023 ± 0.0033.
  - Item 2, `s`, pooled over the three lowest bands, new minus first. a_c:
    −0.00213 ± 0.00041 for all rows (5.2 errors) and −0.00250 ± 0.00090 for cos Z 0 to
    0.3 (2.8). a_s: −0.00030 ± 0.00063 and +0.00072 ± 0.00146. The shift of a_c has the
    sign and the size of the estimate (0.002 to 0.005) and of the one-run measure
    (−0.0019 and −0.0020). It is a fifth to a quarter of the floor of part (b).
  - Item 3, per band and row, new minus first. a_c: largest 0.0143 ± 0.0067 (band 4,
    row 0); rms of the differences over their errors 1.27; 4 above 0.01, 2.3 expected.
    a_s: largest 0.0212 ± 0.0074 (band 8, row 1); rms 0.85; 4 above 0.01, 6.0 expected.
    Either component above 0.01: 7 pairs of 100. The excess of a_c is in the three
    lowest bands: the sum of the squared differences over their errors is 87.0 for 30
    pairs there (mean −1.25) and 73.1 for 70 pairs above (`two_refs_tails.out`). That
    is the shift of item 2 seen pair by pair.
  - Item 4, K per cell, 4800 cells counted in both. Rms of the differences over their
    errors 1.036; beyond 2: 250; beyond 3: 24. Gaussian errors give 218 and 13.0;
    errors from two sets of twenty runs (Student t, 38 degrees of freedom) give rms
    1.027, 253 and 22.8. Cells that differ by more than 3% of K: 1107 (1073 expected).
    Mean relative difference per band for cos Z 0 to 0.3, from 0.1 GeV up:
    −0.07 ± 0.70%, +1.02 ± 1.26%, −0.25 ± 1.05%, −1.64 ± 1.44%, +2.28 ± 1.23%,
    +0.42 ± 1.54%, +0.76 ± 1.47%, +1.51 ± 1.01%, +1.93 ± 2.10%, +0.05 ± 0.44%. No band
    is beyond 2 errors. The estimate "up to about 1% in the cutoff factor of a cell"
    below 0.4 GeV is neither seen nor excluded: the errors there are 0.7 to 1.3%.
  - Item 5, differences over their errors per band. K: +0.5, +0.4, −0.4, −1.7, +1.2,
    +0.4, +0.4, +2.1, +1.0, −0.9 (sum of squares 11.2 for 10). H: −0.2, +0.1, −0.5,
    −1.1, +2.2, +0.8, −0.1, +1.7, +1.1, −1.1 (12.5 for 10).
  - Outside the fixed list: flux level, new over first, cap of 10° (`roll_levels.out`).
    `n` 1.0034 ± 0.0042 and `s` 1.0047 ± 0.0048 over all bands; per band nothing beyond
    1.9 errors (sums of squares 10.1 and 12.9 for 10).
  - Reading. The artefact was a dipole of 3.6% (5.5% near the horizon) in a tally the
    gate uses only through its azimuth mean. In the tally the gate compares cell by
    cell it is a shift of a_c by 0.002 below 0.4 GeV. No change of a_s, K, H or the
    level is seen at the precision of two references of this size. G2.3 is evaluated
    against the new reference only, as decided.
  - **Two observations outside the fixed list, on the references alone.** They were
    found by looking through 100 pairs of band and row in several tallies after the
    data were seen. Their significances are overstated by that choice.
    1. Sine component of `n` near the vertical in the new reference
       (`roll_n_rows.out`, `roll_n_rows_up.out`). Pooled over the bands: row 9 (cos Z
       0.9 to 1) −0.0065 ± 0.0016, row 8 −0.0059 ± 0.0024; rows 0 to 7 within 1.4
       errors of zero. It sits above 0.25 GeV (rows 8 and 9, bands 2 to 9: −0.0096
       and −0.0106, 3.0 and 5.2 errors). At row 9 the sign is the same in all eight
       bands from 0.25 GeV up; the one significant band is 0.25 to 0.4 GeV
       (−0.0099 ± 0.0024, negative in 17 of 20 runs). The bands share their showers,
       so the common sign is weaker evidence than eight independent values. Nothing
       in the two lowest bands, where the artefact was largest. The first reference
       shows nothing there: row 9, bands 2 to 9, −0.0024 ± 0.0033 against
       −0.0115 ± 0.0025 in the new one with the same weights (`roll_s_rows.out`); new
       minus first is 2.2 errors.
       - Read of the code of the run (`c2/mcref_roll/code/tools/mc3d/pool.py`,
         `decays.py`): the roll angle is uniform and drawn independently of the
         event; the decays are isotropic about the parent. With the roll, no cutoff
         and no bending, the set-up is mirror symmetric about the meridian of the
         site, so a sine component of `n` has no source that we know.
       - Test that bears on the gate (`roll_s_rows.out`): `s`, filled from twelve
         turned copies of each shower, does not carry it. a_s of `s`, new minus first,
         bands 2 to 9: −0.0005 ± 0.0009 at row 8 and −0.0002 ± 0.0007 at row 9. No row
         from 5 to 9 is beyond 1.2 errors in either group of bands.
       - Standing: a fluctuation (of the order of 1 to 2% after the choice of the row,
         by a rough count) or unexplained. It does not reach a quantity of G2.3: `n`
         enters only through its azimuth mean. A second set of runs would settle it
         (about 37 core-h). Not proposed.
    2. North-south component of the up-going tally without cutoff, `un`, at its edge
       row 6 (cos Z −0.4 to −0.3), in both references (`roll_un_caps.out`). Cosine
       component, three lowest bands, caps of 2.5, 5, 7.5 and 10°: new
       −0.0077 ± 0.0169, −0.0015 ± 0.0079, +0.0193 ± 0.0063, +0.0273 ± 0.0040; first
       −0.0125 ± 0.0239, −0.0049 ± 0.0104, +0.0085 ± 0.0058, +0.0207 ± 0.0037. It
       grows with the radius of the cap, compatible with its square. Row 7 at 10°:
       +0.0050 ± 0.0020 (new), −0.0008 ± 0.0017 (first).
       - Rows 8 and 9, the rows part (h) uses, cap of 10°: cosine −0.0041 ± 0.0043
         (new) and −0.0057 ± 0.0055 (first); sine −0.0612 ± 0.0048 in the first
         reference (the artefact) and −0.0043 ± 0.0044 in the new one.
       - Reading, plausible and not established: the injection patch ends 40° from the
         site, and a neutrino of |cos Z| 0.35 entered the Earth 41° away. Row 6 sits
         on the edge of the patch, and a ground point off the site then loses a part
         of its sky that depends on the azimuth. It is not an effect of the roll.
       - Rows 6 and 7 of the up-going tallies are used by no part of G2.3. They are
         not to be used for a statement on the azimuth. Rows 8 and 9 are inside the
         patch.
  - The known limitation for the product table is written in
    `tools/mceq3d/INTEGRATION.md`, section 18.7, with items 2 to 4 as an estimate.
  - Compute: single-core minutes.
- **2026-11-23. Site solve at M = 12: first measurement of G2.6; G2.5(a) on the
  azimuthal orders FAIL at M = 6; G2.5(c) PASS; the orders above about 8 of one sky
  table are draw noise** (solver agent, hand-back at 22:50;
  `c2/solver/WP_SOLVER_REPORT_C.md`, sha256 `cba66113…`; the manager's checks in
  `c2/manager/g25/`). No repository file was changed by the agent.
  - Solve: the location (0, 0) with its own sky table (seed 20261123, sha256
    `0a382659…`), mode path, the 25 tangents of the orders 0 to 12, five processes
    of five tangents one after the other on cores 0 to 3, frozen C1 geometry and
    kernel set, guard of G2.7, code state `d7ede51`. Output `c2/solver/site_M12/`
    (`tangents_b1.npz` to `tangents_b5.npz`, logs, `batches.out`). Command of a
    batch:

        taskset -c 0-3 /usr/bin/time -v $PY tools/cascade3d/gates/run_solve3d.py \
            run $N3/c2/solver/site_M12 --xy 0,0 --M 12 --orders <five orders> \
            --batch 5 --tag b<i>

  - **G2.6, first measurement** (`/usr/bin/time -v`, user plus system time):

    | batch | orders | core-min | wall | peak memory |
    |---|---|---|---|---|
    | b1 | 0c 1c 1s 2c 2s | 60.4 | 24:33 | 19 861 112 kB |
    | b2 | 3c 3s 4c 4s 5c | 55.8 | 22:56 | 19 888 492 kB |
    | b3 | 5s 6c 6s 7c 7s | 54.9 | 22:36 | 19 969 476 kB |
    | b4 | 8c 8s 9c 9s 10c | 56.2 | 22:59 | 19 895 004 kB |
    | b5 | 10s 11c 11s 12c 12s | 65.0 | 26:54 | 19 995 640 kB |

    Total 292.3 core-min = **4.87 core-h**, peak **20.0 GB**, wall 2 h 00 (20:47 to
    22:47). Batch b5 ran while other projects loaded the node (load average 32 to
    48); b2 to b4 are the quiet numbers, about 56 core-min for five tangents. The
    split of the short runs holds: it gives 61.8 core-min and 20.2 GB for a batch
    of five. G1.5 asked for 2 core-min and 2 GB per location.
  - **G2.5(a), azimuthal orders: FAIL.** M = 6 (partial sum) against M = 12 on the
    4800 cells at the site: largest relative move **5.067e-3** (limit 0.005), at
    nue, 1.58 to 2.51 GeV, cos Z 0.5 to 0.6, azimuth 30° to 60°. It is the only
    cell above 0.5%; 700 cells are above 0.1%. Worst per band, 0.1 to 10 GeV:
    2.7e-4, 7.3e-4, 1.7e-3, 3.0e-3, 4.1e-3, 4.8e-3, 5.1e-3, 4.0e-3, 2.4e-3, 1.2e-3.
    Reported: the order 0 alone against M = 12 moves a cell by up to 0.911.
    Result file `c2/solver/gates/G2.5/G2.5_orders.md` (sha256 `a457a7ab…`; `.json`
    `185f1970…`; cells `G2.5_orders_cells.npz` `dd97120f…`). Script `g2_5.py` of
    commit `5f586a8` (sha256 `49cc3381…`, checked before the run), run once, exit
    status 1:

        $PY tools/cascade3d/gates/g2_5.py orders --solve-dir $N3/c2/solver/site_M12 \
            --tags b1,b2,b3,b4,b5 --outdir $N3/c2/solver/gates/G2.5 \
            --g27 $N3/c2/solver/gates/G2.7/cells_s0.1_i0.1_l0.1_mx_D2.npz

  - **G2.5(c): PASS.** Largest same-bin sweep residual 1.49e-8 (energy bin 22;
    primal 1.49e-8, tangents 1.28e-8; limit 1e-4 in every bin).
  - Reported check of the path: the order-0 tangent gives the linearised cells of
    deficit 2 of G2.7 to 4.4e-16, and the C1 cells exactly.
  - The μ grid and L doublings of (a) and part (b) are not run. G2.5 as a whole is
    failed by its part (a) on the orders at M = 6.
  - Checks of the manager, no solve and nothing of the reference
    (`c2/manager/g25/orders_series.py`, `boundary_orders.py` and their `.out`):
    1. The comparison again from `G2.5_orders_cells.npz`: the same cell, 5.0668e-3.
       Cells above 0.5%, 0.4%, 0.3%, 0.1%: 1, 12, 53, 700. Root mean square of the
       move over the cells 8.0e-4. Largest per species: nue 5.07e-3, antinue
       3.73e-3, numu 4.19e-3, antinumu 4.35e-3.
    2. Every partial sum 0..M against 0..12, from the stored tangents:

       | M | largest move | cells > 0.5% | cells > 0.1% | largest step from M − 1 |
       |---|---|---|---|---|
       | 4 | 1.41e-2 | 200 | 1791 | 1.14e-2 |
       | 5 | 7.21e-3 | 18 | 1271 | 7.4e-3 |
       | 6 | 5.07e-3 | 1 | 700 | 4.6e-3 |
       | 7 | 3.37e-3 | 0 | 151 | 3.9e-3 |
       | 8 | 1.37e-3 | 0 | 19 | 2.1e-3 |
       | 9 | 8.8e-4 | 0 | 0 | 8.9e-4 |
       | 10 | 2.8e-4 | 0 | 0 | 6.5e-4 |
       | 11 | 0 | 0 | 0 | 2.8e-4 |

       The agent's reported numbers for M = 8 and M = 10 (1.37e-3, 2.8e-4) are
       confirmed.
    3. The order 12 does not reach the cells: the mean of cos 12φ and of sin 12φ
       over a bin of 30° is zero. "M = 12" on these cells is M = 11. The bins also
       weight the orders: largest bin mean 0.51 at order 7, 0.41 at 8, 0.21 at 9,
       0.19 at 10, 0.09 at 11, 0 at 12, then 0.07, 0.14, 0.13, 0.21, 0.21 at the
       orders 13 to 17. The small steps at the orders 10 and 11 come from these
       weights, not from the series.
    4. Amplitude of an order in a cell before the bin average, over the azimuth
       mean of the cell, largest cell: 4.6e-1, 8.6e-2, 4.4e-2, 1.0e-2, 9.1e-3,
       6.6e-3, 5.2e-3, 4.1e-3, 2.1e-3, 2.7e-3, 2.8e-3, 3.0e-3 at the orders 1 to 12
       (99th percentile from order 9: 1.8e-3, 2.2e-3, 2.5e-3, 2.5e-3). The series
       stops falling at order 9.
    5. The sky tables hold 36 sectors of 10°, so their largest order is 18
       (`fourier_sectors` refuses more). A test of M = 12 against M = 24 cannot be
       made with them; the agent's projection row for it would need a table with
       48 sectors or more. M = 8 against 16 can be made.
    6. Signal against draw noise in the boundary, from three realisations of the
       site table (seeds 20261123, 20261124, 20261128; the last two were built for
       the sky check, `c2/manager/g20/sky_seed2/`, `sky_seed3/`). A table holds one
       draw per line node, sector and rigidity rung (45 × 36 × 31). Quantity: the
       forbidden share of the proton boundary summed by number over the 18 energy
       bins the cutoff touches, order m over the sectors, root mean square over
       the 30 ground line nodes; signal from the products of two seeds, noise from
       the rest:

       | order | signal | noise |
       |---|---|---|
       | 0 | 0.886 | 0.0025 |
       | 1 | 0.0774 | 0.0048 |
       | 2 | 0.0150 | 0.0051 |
       | 3 | 0.0125 | 0.0050 |
       | 4 | 0.0059 | 0.0048 |
       | 5 | 0.0034 | 0.0046 |
       | 6 | 0.0025 | 0.0052 |
       | 7 | 0.0022 | 0.0056 |
       | 8 | 0.0027 | 0.0050 |
       | 9 | 0.0012 | 0.0052 |

       From order 10 to 18 the signal is zero within its scatter (−0.0020 to
       +0.0022) and the noise is 0.0039 to 0.0078. The noise is flat in the
       order, apart from the factor that undoes the sector average (1.5 at order
       17), as for independent draws per sector. It exceeds the signal from
       order 5 on. Per energy bin the signal falls more slowly (0.0115 at order 7,
       0.0060 at order 12, noise 0.017 to 0.019) and is below the noise from
       order 6 on. Tangent nodes: signal above the noise to order 6, about equal
       to it from 7 to 10.
    7. Reading. The move of 0.507% between M = 6 and M = 12 is mostly the draw
       noise that the orders 7 to 11 of one table carry, not azimuthal structure
       of the cutoff. With the signal share of the power at the orders 7 and 8
       (13 to 31%), the truncation of the true series at M = 6 is about 0.1 to
       0.25% in the worst cell, and below 0.1% at M = 8. This is an estimate with
       an error of its own size. It changes no verdict: G2.5(a) on the orders is
       failed at M = 6 as written.
    8. What follows for a test of M against 2M at one location with one table:
       the orders M + 1 to 2M add noise of 0.2 to 0.3% of a cell (largest cells)
       times the bin weights. Expected for M = 8 against 16: 0.16 to 0.30%, from
       the measured 0.137% to order 12 and the orders 13 to 16. The agent's
       "factor 3.6" of margin for M = 8 is against M = 12 only.
    9. The same noise is in every order the solves use, the order 0 included
       (0.0025 of the boundary by number at the site, on a transmitted share of
       0.114). Its size in a cap average is not measured: the tables of a grid
       hold the same draws, so it does not fall as for independent tables. More
       draws per table lower it at about 0.1 core-h per table and realisation;
       the solve cost does not change (the boundary is linear in the tables).
  - Consequence by the dated entry on G2.5(a): "If M = 6 fails it, M = 12 for all
    solves takes C2 to or beyond the plan's compute and goes to the PI with
    G2.6." The order for the solves of G2.3 and G2.4 goes to the PI with this
    entry. No cap solve, no solve of G2.3 or G2.4 and no new table before the
    decision.
  - Projected, not measured (agent's table with the measured batch; core-h at
    M = 6 and at M = 12): one boundary 2.6 and 4.87 (measured); G2.3, caps of 10°
    and 5°, 5.2 and 9.8; G2.4(a) 2.6 and 4.9 plus tables; G2.4(b), six shifted
    caps at 15 km, 15.4 and 29.3 plus 49 tables (about 4.7); the μ grid doubled
    6.7 and 12.1 (1.9 times the CPU and 1.75 times the memory per tangent,
    batches of 3); L doubled about 3 and 5 to 6; G2.5(b) none if assembled from
    the orders (a phase), else one solve; G2.8 at M = 18 about 6.6 for the full
    line family. All solves of C2 still to run at M = 12: about 78 core-h.
    At M = 8 (manager, derived from the split: 17 tangents, about 3.5 core-h per
    boundary): about 57 core-h. One process of five tangents fills 20 GB, so the
    solves run one after the other under the memory cap.
  - Global grid of C5, projected: 2.6 (M = 6), 3.5 (M = 8), 4.9 (M = 12) core-h
    per location on CPU; 1450 locations are about 3800, 5100 and 7100 core-h.
  - Answers of the agent to the manager's questions (report, section "Answers"):
    - The doubled μ grid reads the same 45 line nodes of the sky table by
      interpolation. It does not test the spacing of the line nodes. Step F of
      the sky check and the ground midpoints are the only tests of it. A doubled
      set of tangent altitudes costs about 1.5 core-min per location (about 2
      core-h for 81) and a few lines of code.
    - The map from the boundary to the flux is linear, so a test of two
      boundaries about 1% apart can solve their difference alone, at a lower
      order with its own truncation bound: G2.4(a) at 2.6 core-h, G2.4(b) at
      about 15, or 5 to 8 with two or three singular vectors and a bound that
      needs a positivity test. Such a reading has to be written here before its
      run. Not decided.
    - Batches of 6 or 7 tangents save at most 4% and peak near 26 GB. Not run.
  - Blindness, one disclosure. In check 1 the manager printed the solver's
    azimuth mean of the cutoff factor per band for one row at the site. The
    level of the reference per band was known to the manager from the threshold
    report. No comparison was made or written, nothing of it went to the solver
    agent, and the recommendations to the PI were formed before it, on cost and
    convergence alone.
  - Compute: milestone B about 9.7 core-h of 12 released, the site solve
    included; the manager's checks single-core minutes. C2 so far about 98 to 99
    core-h of the plan's 100.
- **2026-11-24. Stage 1, first part: G2.5(a) on the orders PASS at M = 8 (0.183%);
  the 40 tables of grid B; G2.0 on grid B, no trigger; G2.2 PASS (0.30%); G2.8
  triggered under its text, its check done** (solver agent, hand-back at 11:55;
  `c2/solver/WP_SOLVER_REPORT_D.md`, sha256 `0a36c8ba…`; the manager's checks in
  `c2/manager/stage1/`). The agent committed nothing. Its changes of the repository
  were read by the manager and are committed with this entry.
  - Orders 13 to 16 at the site: two processes of four tangents (b6, b7) from an
    exported copy of d7ede51 (`c2/solver/code_d7ede51/`), 52.0 and 48.3 core-min,
    peak 17.1 GB. Output `c2/solver/site_M16/` (`tangents_b6.npz` sha256
    `d94e13fa…`, `tangents_b7.npz` `d9044451…`; b1 to b5 are links to `site_M12`).
    The tangent inputs of the orders 0 to 12 are bit-identical for M = 12 and 16.
  - **G2.5(a), azimuthal orders, M = 8 against M = 16: PASS.** Largest move 0.183%
    (limit 0.5%; expected 0.16 to 0.30%), at nue, 2.51 to 3.98 GeV, cos Z 0 to 0.1,
    azimuth 90 to 120°. 61 cells of 4800 move by more than 0.1%. Result
    `c2/solver/gates/G2.5/G2.5_orders_M8.md` (sha256 `cec49c19…`). Command:

        $PY tools/cascade3d/gates/g2_5.py orders --solve-dir $N3/c2/solver/site_M16 \
            --tags b1,b2,b3,b4,b5,b6,b7 --M 16 --outdir $N3/c2/solver/gates/G2.5 \
            --g27 $N3/c2/solver/gates/G2.7/cells_s0.1_i0.1_l0.1_mx_D2.npz

    - Partial sums against 16 (reported): M = 8 1.83e-3, 9 1.64e-3, 10 1.24e-3, 11
      1.17e-3, 12 1.17e-3, 13 9.6e-4, 14 7.3e-4, 15 4.3e-4.
    - The manager's own sum of the tangents gives the gate's cells again (difference
      0) and 1.8283e-3 (`check_abd.out`).
    - M = 6 against 16 is 0.491%; against 12 it was 0.507%. The gate at M = 6 was
      run against 12 and stays FAILED as recorded. M = 6 is not used.
  - G2.5(c) of the site solve with the orders up to 16: 1.49e-8, PASS.
  - Grid code and the 40 tables of grid B: 3.50 core-h, the builder of the d7ede51
    copy, seed 20261123, h_ref 0. 121 tables are now in `c2/solver/sky/`; nothing
    was overwritten. Report of the 85 nodes: `sky/SKIES_5x1p25.md` (sha256
    `06f5cfe1…`). Singular values of the 85 deficits, relative to the largest: 3
    above 1e-2, 51 above 1e-3, 85 above 1e-4; with the mean removed 76 above 1e-2.
    Checks by the manager (`check_tables.out`, `check_abd.out`):
    - the 81 older tables have their sha256 of before;
    - the 85 tables of grid B are those of the report;
    - the 40 new tables hold the same draws, line nodes, sectors and rungs;
    - the tables at (0, ±1.25°) have the allowed arrays of the step-E tables;
    - the cap weights of grids A and B (10° and 5°) equal the manager's quadrature
      to 6.4e-16.
  - **G2.0 on grid B: no trigger** (`c2/solver/gates/G2.0/G2.0_gridB.md`, sha256
    `cfe3fb73…`; stored states and verdicts, nothing traced). Largest |difference| /
    tolerance 0.78, in the class 10 to 20 GV, cos Z 0.5 to 1, W (sky 0.9237, allowed
    0.9392). All covered states: sky 0.1716, allowed 0.1718. The manager's own
    evaluation (`g20_gridB.py`) agrees. That class is at −0.0154 on the 5° grid and
    −0.0155 on grid B: it does not come from the location grid. The evaluation on the
    5° grid (TRIGGER) stays on record.
  - **G2.2: PASS.** Worst neutrino cell −0.302% (antinue, cos Z 1, azimuth 0,
    4.47 GeV; limit 1%). Ground muons, reported: worst +1.56% (cos Z 1, 0.141 GeV).
    Result `c2/solver/gates/G2.2/G2.2.md` (sha256 `9343ea98…`), 20.4 core-min.
    - How it is built. MCEq: H3a with the flux of each nucleus group multiplied by
      T_g(k), the group's flux-weighted mean over bin k of the table's verdict at the
      rung of its rigidity. Solver: the straight-ahead kernel set, one nonlinear
      solve per direction, top boundary `phi_top` times the ratio of MCEq's nucleon
      spectrum with and without the transmission.
    - The lines at azimuth 0, 90, 180 and 270° lie on sector edges. Both sides take
      the sector floor(azimuth / 10°), the rule of `sky_transmission`.
    - Sanity checks of the agent: with T = 1 the wrapper gives the MCEq reference of
      G1.1 to 6e-15; with the cutoff, MCEq's numu at cos Z 0.5, azimuth 90° is 0.28
      of the uncut value at 0.28 GeV and 1.000 at 28 GeV.
    - Limit. The step from the nucleus groups to the nucleon boundary is the same
      code on both sides (crflux). The gate tests the transport of a cut spectrum.
      It does not exercise `boundary.GroupWeights` nor the cap assembly.
    - That part, checked by the manager (`check_gw.py`, `check_gw.out`): the group
      shares per rung against a direct sum with its own rigidity formula, within
      3.7e-5 (GSFG:GH and H3a); the deficit of each of the three cap boundaries (cap
      of 10° on B, cap of 5° on B, cap of 10° on A) against a second computation
      (own cap weights, own chain interpolation), within 2.8e-5 of the uncut
      boundary, the resolution of the direct sum. No solve, no reference.
  - **G2.8: the trigger fired under the text of the gate.** Path B (M = 18) against
    path A (36 nonlinear solves per line), the four neutrino species, MCEq bins 0.1
    to 100 GeV. Result `c2/solver/gates/G2.8/G2.8.md` (sha256 `fc6e55bb…`),
    30.5 core-min.
    - Means of the series over each sector: largest −0.040% (nue, cos Z 0.5, sector
      7, 1.41 GeV); ground muons −0.15%.
    - Point values of the series at the sector centres, the words of the gate:
      largest −4.68% (nue, cos Z 1, sector 32, 0.112 GeV); ground muons −1.9%.
    - The agent evaluated the trigger on the means, wrote "no trigger" in the result
      file, reported the point values and asked for the reading.
    - Reading and check: dated entry "Before the cap solves", item 1
      (`check_g28.out`, 2.9 core-min). The point values belong to another boundary;
      path A with that boundary gives −4.66% in the same cell. No fault of the mode
      path was found.
    - A code fix came with the gate: `TangentSolver.modal_ops` for a kernel set
      without angular channels, with a test.
  - Prepared by the agent and not run: `gates/g2_1.py` (sha256 `21ea5a6e…`),
    `gates/g2_4.py` (`daf3a611…`), `gates/g2_5.py` with `rotation` and `residual`
    (`4388530d…`), `gates/run_caps_M8.sh` (`cf3ac534…`). Read by the manager in
    full. Their readings are fixed in the dated entry "Before the cap solves".
  - Unit tests. Agent: `test_solver3d.py` 16 passed; the six other test files 48
    passed. Manager, on the working tree: `test_boundary.py`, `test_assemble3d.py`,
    `gates/test_g2_3.py`, `gates/test_c2_stats.py` 33 passed; `test_solver3d.py`
    16 passed; `gates/test_g2_3.py` after the change of the dated entry (item 6)
    5 passed.
  - Blindness. Nothing of the reference went to the solver agent. The manager's
    checks of this entry read no reference and compare no solver output with a
    tally.
  - Compute: agent 6.8 core-h of 8.5 released for this part (orders 1.67, tables
    3.50, G2.2 0.35, G2.8 0.71, G2.0 0.04, evaluations 0.1, unit tests 0.45);
    manager about 0.4. Stage 1 so far about 7.2 of its ceiling of 20; C2 about 106.

- **2026-11-24. Stage 1, the cap solves at M = 8: three boundaries solved; G2.1 PASS;
  G2.4(a) PASS (0.392%); G2.5(b) PASS; G2.5(c) PASS for each solve; G2.6 measured;
  the settings frozen in `RESULTS_C2.md`** (solver agent until about 14:07, then the
  manager; the manager's checks in `c2/manager/stage1/check_caps.*`). The agent
  changed no repository file.
  - Who did what.
    - The solver agent exported commit 954abfb with `git archive` to
      `c2/solver/code_954abfb/` and started the driver from that copy at 12:29
      (`c2/solver/caps_M8/run_caps_M8_export.sh`: the committed `run_caps_M8.sh` with
      the paths of the copy and the stop at 4.2 core-h per boundary). It ran G2.5(b),
      and after the first solve G2.1 and G2.5(c).
    - The agent stopped on a usage limit at about 14:07. It wrote no report. Its
      driver went on alone.
    - The driver stopped at 15:44:11. The second process of `cap10_A` failed at
      import after 1.3 s (`No module named 'numpy.core._multiarray_umath'`): the AFS
      token of the session had expired, and numpy is read from the repository's
      `.venv` on AFS. A failure of the environment. The failed process wrote no
      output.
    - The manager renewed the token (`aklog`), kept the two logs of the failed
      attempt (`cap10_A/b2_failed_154411.*`) and started the same driver again for
      `cap10_A` at 16:19:40 (`caps_M8/caps_restart.out`). It kept the first process
      (exit 0 at 15:44:10) and ran the three others. No setting, script or input was
      changed.
    - The agent was not started again, to save usage. The manager ran what was left
      with the committed scripts, from the exported copy: G2.5(c) of `cap5_B` and of
      `cap10_A`, and G2.4(a). Rule 5 concerns G2.3, which the manager does not run.
  - Code state. The manager compared 15 modules of the exported copy with commit
    954abfb: all equal. `git_head.txt` of each solve: 954abfb, clean tree.
  - The solves (`c2/solver/caps_M8/`; `/usr/bin/time -v`, user plus system, cores 0
    to 3, one process at a time; peak memory in 10^6 kB):

    | solve | cap, grid | b1 (5 tangents) | b2 | b3 | b4 | total | peak |
    |---|---|---|---|---|---|---|---|
    | `cap10_B` | 10°, B | 64.3 core-min | 48.5 | 47.8 | 48.4 | 208.9 = 3.48 core-h | 19.7 GB |
    | `cap5_B` | 5°, B | 57.8 | 45.5 | 46.5 | 46.9 | 196.8 = 3.28 core-h | 20.9 GB |
    | `cap10_A` | 10°, A | 57.6 | 49.5 | 47.8 | 47.5 | 202.3 = 3.37 core-h | 19.8 GB |

    Wall: 12:29 to 14:04, 14:04 to 15:20, and 15:20 to 15:44 with 16:19 to 17:12.
    The three: 608.0 core-min = **10.13 core-h** (projected 10.9). No boundary came
    near the stop at 4.2 core-h. sha256 of the three `cells_M8.npz`: `f653022c…`,
    `7cb9e8a1…`, `5a7fa191…`; of the twelve tangents files:
    `c2/manager/stage1/check_caps.sha256`.
  - **G2.1: PASS.** The assembly of the cap of 10° on grid B with every state allowed
    gives a deficit and orders of exactly zero. Φ_0 of `cap10_B` equals the cells of
    `c1/close/g13/pool2000.npz` (largest relative difference 0.0; limit 0.2%). No
    tangent is solved: the bookkeeping only, as fixed. Result
    `c2/solver/gates/G2.1/G2.1.md` (sha256 `54492ef4…`), run by the agent.
  - **G2.4(a): PASS.** Grid A against grid B, cap of 10°, M = 8. Largest move
    |Φ_A − Φ_B| / Φ_B 0.392% (limit 0.5%), at nue, 0.251 to 0.398 GeV, cos Z 0 to
    0.1, azimuth 60 to 90°. With Φ_A as the denominator: 0.390%. Result
    `c2/solver/gates/G2.4/G2.4a.md` (sha256 `fcba652c…`), run by the manager. Command:

        $PY gates/g2_4.py a --cells-b $C/cap10_B/cells_M8.npz \
            --cells-a $C/cap10_A/cells_M8.npz --solve-b $C/cap10_B --solve-a $C/cap10_A

    (`gates/` of the exported copy; `$C` = `$N3/c2/solver/caps_M8`.)
    - Cells above 0.1%: 1767 of 4800; above 0.3%: 133; above 0.5%: none.
    - Worst cell per band, 0.1 to 10 GeV: 0.35, 0.38, 0.39, 0.37, 0.33, 0.27, 0.19,
      0.15, 0.12, 0.06%.
    - Written before the run: "The largest cell may come close to 0.5%." The margin
      is 0.11 points.
    - Reading, as fixed: if the error goes with the square of the spacing, the error
      of grid B is a third of the move, about 0.13%. The square law was supported
      "roughly" by step E, at the level of the boundary.
    - The gate is one half of G2.4. G2.4(b), the reference altitude, is stage 2 and
      has not run. The spacing in x is not tested by a solve.
  - **G2.5(b): PASS.** At the site, M = 8, tangents of `site_M16`, the sky turned by
    three sectors: every cell within 7.8e-16 of the unturned flux moved by one
    azimuth bin (limit 0.5%). The orders of the turned table equal the unturned
    orders with their phases turned to 1.2e-15. By construction, as fixed. Result
    `c2/solver/gates/G2.5/G2.5_rotation.md` (sha256 `20db81ac…`), run by the agent.
  - **G2.5(c): PASS for each cap solve.** Largest same-bin sweep residual of the
    primal and of the 17 tangents: 1.49e-8 in each of the three (energy bin 22;
    limit 1e-4). Results `c2/solver/gates/G2.5/G2.5_c_cap10_B.md` (`10e360ec…`,
    agent), `G2.5_c_cap5_B.md` (`f789cc90…`, manager), `G2.5_c_cap10_A.md`
    (`f051bc8d…`, manager).
  - **G2.6.** One boundary of 17 tangents at M = 8: 3.3 to 3.5 core-h, 20 to 21 GB at
    the peak (the process of five tangents), 1 h 16 to 1 h 35 of wall on four cores
    with the node shared. A process of four tangents: 45 to 50 core-min, 17 GB. The
    set of solves of G2.3 (`cap10_B`, `cap5_B`): 405.7 core-min = 6.76 core-h. One
    location solve costs the same as one cap boundary. G1.5 asked for 2 core-min and
    2 GB per location.
  - Checks by the manager (`check_caps.py`, `check_caps.out`; no solve, no tracing,
    nothing of the reference):
    - the twelve tangents files hold the settings as fixed: cap, spacings, M = 8,
      kernel set `32b4215d…`, guard, cores 0 to 3, each of the 17 tangents once;
    - 81, 27 and 45 tables carry weight (`cap10_B`, `cap5_B`, `cap10_A`); each file on
      disk has the sha256 stored at the solve; the weights equal the manager's
      quadrature to 1.4e-16;
    - the manager's own sum of the tangents gives each `cells_M8.npz` exactly;
    - Φ_0 equals the C1 cells exactly, and the primal is the same array in the three;
    - the cutoff factor is finite and positive in the 4800 cells of each solve, and
      above 1 by at most 5.0e-5;
    - the manager's own difference of the cells of A and B gives the numbers of
      G2.4(a) again (3.9198e-3; 1767, 133, 0);
    - reported: the cap of 5° against the cap of 10° on grid B differs by up to 13.9%
      in a cell, median 0.74%.
  - Freeze. `RESULTS_C2.md`, section 1, committed with this entry: code state
    954abfb, the settings, the three solves with their hashes, the commands of the
    G2.3 file and of G2.3. Stage 2 has not run: G2.4 and G2.5 are incomplete.
  - Blindness. Nothing of the reference went to the solver agent. The manager's
    checks of this entry read no reference and compare no solver output with a
    tally. The result file of G2.4(a) prints the smallest and the largest cutoff
    factor of the 4800 cells on grid B; the manager read it and set it against
    nothing.
  - Compute: the cap solves 10.13 core-h; the gate evaluations and the manager's
    checks under a core-minute. Stage 1 so far about 17.4 of its ceiling of 20; C2
    about 116.
  - Next, as fixed: G2.3 by an agent that wrote neither the solver, the kernel sets
    nor the skies, on the frozen state; then the report to the PI before anything
    else is run.
- **2026-11-24. Stage 1, item 5: G2.3 on the frozen state, FAIL. (a) 4481 of 4800
  cells inside, 4640 needed: FAIL; (b) 88 of 100 pairs, 97 needed: FAIL; (c) 9 of 10
  bands, 8 needed: PASS. Nothing else has been run; the result goes to the PI**
  (an independent agent ran the gate at 17:18; the manager's verification and
  description in `c2/manager/g23/`). This entry holds content of the reference and
  of the result of G2.3: a solver agent does not read it.
  - Who ran it. A new agent (Sonnet) that wrote nothing of the solver, of the kernel
    sets or of the skies (rule 5). It ran the two commands of `RESULTS_C2.md`
    ("The file of G2.3") from the exported code state 954abfb, on cores 21 to 23,
    and changed no file of the repository. Exit status 0 for the file of G2.3 and 1
    for the gate. The manager did not run the gate.
  - Files in `c2/g23/` (sha256): `solver_g23.npz` `9d829947…`; `G2.3.md`
    `9ba59497…`, the same bytes as `g23.log`; `G2.3.json` `f335e3b4…`;
    `g23_file.log` `a446205d…`. Reference and thresholds as hashed in the freeze.
  - Gated parts, cap of 10°.
    - (a) cutoff factor per cell: 4481 of 4800 inside max(3%, 2σ); needed 4640:
      **FAIL**. Every cell is counted. Under the first rule: 4654 needed, fail. The
      plan's wording, 95% of the cells: 4560 needed, not met.
    - (b) the two harmonics per band and row: 88 of 100 inside max(0.01, 2σ); needed
      97: **FAIL**. Under the first rule: 97, fail.
    - (c) horizontal over vertical per band: 9 of 10 inside max(2%, 2σ); needed 8:
      **PASS**. Under the first rule: 9, pass. The band outside is 0.631 to 1 GeV:
      0.8739 against 0.8996 ± 0.0064.
  - The caveat on the threshold of (a) (entry of 2026-11-23) does not bear on this
    result. An exactly right solver has 4675 ± 22 cells inside and falls below 4640
    in 17.3% of the cases; a count from 4622 to 4639 was to go to the PI with that
    number. The count is 4481, 8.7 standard deviations below 4675.
  - Reported parts.
    - (d) Φ_cut of the solver over `s`: 4404 of 4800 within max(3%, 2σ).
    - (e) level of K per band: the ten bands inside max(2%, 2σ); the trigger did not
      fire. The solver is below the Monte Carlo in all ten: by 0.06 to 0.74% (at
      most 1.7 errors) in eight, by 1.38% (6.3 errors) at 0.631 to 1 GeV and by
      1.08% (4.4 errors) at 2.51 to 3.98 GeV.
    - (f) plan wording: 4369 of 4800.
    - (g) cap of 5°: (a) 4420 of 4788, needed 4543; (b) 84 of 100, needed 94; (c) 9
      of 10, needed 8. The same picture as the cap of 10°.
    - (h) not evaluated, as fixed.
  - Verification by the manager (`c2/manager/g23/verify_g23.py`, `.out`; it reads
    files, no solve, no tracing).
    - The file of G2.3 holds the frozen cells of `cap10_B` and `cap5_B` exactly.
    - `G2.3.md` and `G2.3.json` agree.
    - The manager's own formulas on the runs of the reference (K_MC, the jackknife,
      the harmonics) give (a) 4481 inside with no flag differing from the gate's,
      and (b) 88 inside with no pair differing.
  - Where it fails (description of the result file: `describe_a.py`,
    `describe_b.py` and their `.out` in the same directory).
    - 319 cells outside; an exactly right solver has 125. The solver is below the
      Monte Carlo in 238 of them and above in 81. Beyond 1.25, 1.5, 2 and 3 times
      the tolerance: 164, 93, 29 and 3 cells. Mean of K_solver / K_MC − 1 over the
      4800 cells: −0.40%.
    - Expected numbers per region, below, are a per-cell estimate with Student's t
      on the jackknife error. It gives 176 for all cells where the calibration
      gives 125, so each is quoted as a range: 125/176 of the estimate, to the
      estimate.
    - By cos Z row: 108, 84 and 37 outside in the rows 0 to 0.1, 0.1 to 0.2 and 0.2
      to 0.3, together 229 of 1440. In the seven rows above 0.3: 90 of 3360, with
      70 to 99 expected; the solver is below the Monte Carlo in 72 of the 90.
    - Below 1 GeV with cos Z below 0.3: 160 outside of 864 cells, with 33 to 47
      expected.
    - North against south, below 0.4 GeV. In the row 0 to 0.1 the solver is 6 to
      9.5% below the Monte Carlo for the northern half of the azimuth (270° to 90°)
      and 5 to 9% above it for the southern half; in the row 0.1 to 0.2, 3 to 4%
      below and 1 to 5% above. The two halves cancel in the mean over the azimuth,
      which is why the level of (e) is inside.
    - (b): of the 12 pairs outside, 11 are outside by the cosine (north-south)
      component and 1 by the sine (East-West) component; 8 lie in the row 0 to 0.1,
      3 in 0.1 to 0.2, 1 in 0.2 to 0.3. The cosine component of the Monte Carlo at
      0.1 to 0.158 GeV is +0.062, +0.027 and +0.010 in the three lowest rows; in the
      row 0 to 0.1 it falls with the energy to +0.004 near 1 GeV. The solver has
      −0.012 to 0 in all pairs. The sine component (Monte Carlo from −0.207 to 0)
      agrees: rms of the difference 1.04 errors over the 100 pairs, against 3.73
      for the cosine.
    - Above 1 GeV with cos Z below 0.3: 69 outside of 576 cells, with 22 to 30
      expected. No clear north-south pattern there.
    - The two bands that are low in (e), 0.631 to 1 GeV and 2.51 to 3.98 GeV: mean
      over their cells −1.12% and −0.95%; in the row 0 to 0.1, −3.6% and −3.3%.
      They hold 31 and 35 of the cells outside.
  - Reading of the manager. A hypothesis; nothing was run to test it.
    - The north-south component of the Monte Carlo is not in its tally `n` (entry
      "the two references of G2.3 compared": cosine of `n` within 1.1 errors of
      zero). It comes with the cutoff.
    - In the solver one map, the same at every location, takes the cap-averaged
      sky to the flux, and a line of sight belongs to the location under its ground
      point (h_ref = 0). The primary on the line of sight itself is exact. The
      primaries at an angle to it are given the sky of the ground point, not the
      sky above the point where the neutrino is born. A horizontal neutrino born at
      15 km is born 437 km from the site (design, 3.4), 3.9° of latitude when it
      comes from the north, where the cutoff is lower.
    - Size, by hand. R_c ∝ cos⁴ of the dipole latitude (about 28° at the site)
      gives about 3.7% per degree, so about 14% over 3.9°. With K ∝ R_c^−p, p from
      0.5 to 1.7 (1.7 was used in the entry on the cap radius), the part of the
      flux that comes from primaries at an angle is 7 to 24% higher from the north
      and as much lower from the south. Seen, on the whole flux of the row 0 to 0.1
      below 0.4 GeV: 6 to 9.5% and 5 to 9%. Same sign, same order of magnitude; a
      hand estimate says no more.
    - The fall over the three lowest rows at 0.1 to 0.158 GeV (1 : 0.44 : 0.16 in
      the cosine component) goes roughly with the displacement at 15 km: 222 and
      94 km at cos Z 0.05 and 0.15 (design), about 57 km at 0.25 (manager), that
      is 1 : 0.42 : 0.26.
    - The effect is of first order in the location and odd in the azimuth. The
      cap average of G2.4(a) and the level of (e) do not see it.
    - This is the homogeneity approximation of the design. Its risk note names it
      ("genuine risk in the rows 0 to 0.2 below 0.5 GeV; that is the homogeneity
      question itself"), and G2.4(b), the reference altitude with the displaced
      location, is the gate written to test it. G2.4(b) is in stage 2 and has not
      run. The staging was the manager's recommendation of 2026-11-24; with it the
      one gate that tests this approximation came after G2.3.
    - Not explained by this reading: the level of the two bands (0.631 to 1 GeV and
      2.51 to 3.98 GeV), 4 to 6 errors low; the cells outside above 1 GeV near the
      horizon; the solver being low by 0.3% on average above cos Z 0.3.
  - Not run: stage 2, a diagnosis cycle, any solve, any table. No setting was
    changed; `RESULTS_C2.md`, section 2, stays "None". Section 3 there records the
    result.
  - Blindness. No solver agent is running. This entry, `RESULTS_C2.md` section 3,
    `c2/g23/` and `c2/manager/g23/` are closed to an agent that writes the solver
    or the skies until the PI decides otherwise.
  - Compute: seconds. Stage 1 about 17.4 of its ceiling of 20 core-h; C2 about 116.
  - Next: the report to the PI (decision point 2). The recommendation fixed in
    advance reads: "stop the phase if, after one diagnosis cycle, G2.3(a) fails".
    The diagnosis cycle has not been opened.
- **2026-11-30. G2.4(b), items 1 to 3 of its order: code, the 91 tables at 15 km,
  the checks before the solves. The stencil check FAILS: 8.94e-03 for the six
  shifts against the limit 0.001, and no stencil of up to ten shifts inside ±5°
  meets the limit. No solve has been run; by section 3 of the entry this goes to
  the PI** (a new solver agent, blind as before; its report
  `c2/solver/WP_SOLVER_REPORT_E.md`; result files `stencil.md`, `tables.md` and
  their `.json` in `c2/solver/gates/G2.4b_pre/`).
  - Code, committed with this entry: `gates/run_solve3d.py` takes the sky
    directory, h_ref, the shift and the half-width of the location grid, all
    defaulting to the frozen values; `gates/shift_cells.py` assembles V_A;
    `gates/g2_4.py b` evaluates the gate; `gates/g2_4b_pre.py` holds the checks of
    this entry; the driver `gates/run_caps15_M8.sh` has not been started.
  - The changed code reproduces `cap10_A`: the boundary bit for bit against the
    code of the freeze; one tangent (2s) solved again to 2.5e-16 relative, the
    primal bit for bit; the cells from the stored tangents bit for bit. Tests: 61
    passed (the manager ran the 11 new ones again: 11 passed).
  - Assembly of V_A: bin means in azimuth by 16 Gauss-Legendre nodes per bin
    (16 against 32 nodes: 7e-16). Row cos Z 0–0.1: the ground nodes 0, 0.0327,
    0.05, 0.0654 and 0.1, each with its own displacement (3.928°, 2.477°, 1.995°,
    1.678°, 1.212°). Tests without a solve: copies of one solve return its cells
    (6.9e-16); displacement 0 returns the shift-0 cells (6.2e-16); a field
    quadratic in the shift is returned at any displacement (below 1e-10).
  - Tables: 91 of 91 in `c2/solver/sky15/`, built by an exported copy of b3b5ff1,
    seed 20261123; no existing table touched. At the 45 nodes shared with the
    tables at h_ref = 0 the tangent line nodes and the vertical ground node are
    equal bit for bit (draws, states, verdicts). The line at 15 km over P is the
    ground line of the point at the angle α from P against the arrival direction,
    to 1.6e-06 cm (252 cases). 84 of the 91 nodes carry weight in one of the six
    caps.
  - First check of the design (reported), in units of the no-cutoff boundary of
    the bin and nucleon. Cap deficit at 15 km against h_ref = 0, shift 0: up to
    7.9e-02 per order, 0.22 per sector, rms 1.3e-03, 4.4e-02 of the nucleon
    number of a chain. With the displacements of the test directions: up to 0.23
    at cos Z 0, then 0.12, 0.10, 0.096, 0.089, 0.083 at cos Z 0.05, 0.1, 0.15,
    0.25, 0.5.
  - Stencil check, the measure of section 3 over the 72 test displacements, per
    stencil: the largest value, then the largest per cos Z of the test (0, 0.05,
    0.1, 0.15, 0.25, 0.5). Every space was checked unisolvent (rank; condition
    numbers 8 to 45).
    - The six of the gate: **8.9e-03**; 8.9e-03, 7.6e-03, 5.6e-03, 4.1e-03,
      2.6e-03, 1.2e-03.
    - Six and (0, ±2), 8 boundaries: 4.9e-03; 4.9e-03, 1.7e-03, 1.3e-03, 1.0e-03,
      6.8e-04, 3.2e-04.
    - Six, (0, ±2) and (±2, 0), 10 boundaries: 5.1e-03; 5.1e-03, 1.3e-03, 8.7e-04,
      7.5e-04, 5.5e-04, 2.7e-04.
    - (0, 0), (±4, 0), (0, ±2), (0, ±4), 7 boundaries: 6.4e-03.
    - The 3 × 3 set on {−4, 0, 4}², 9 boundaries: 7.5e-03.
    - Four other sets of six, with (0, ±2) or without the cross term: 9.1e-03 to
      2.0e-02.
  - Where the error sits: the nucleon bins of 2 to 6 GeV, on ground chains of all
    zeniths, at a similar level in the orders 0 to 8. The agent's reading: the edge
    of the cap, not a cubic term. The error of the six falls by 7.4 where the
    displacement falls by 17; 75 to 95% of the error of the weights lies on nodes
    within one cell of the cap edge; ten shifts are no better than eight.
  - The manager's reading, by hand: in a bin whose cutoff front lies at the edge
    of the cap, the cap average moves with the shift like the area of a circular
    segment, with the power 3/2 of the penetration. No polynomial of low degree
    follows that, and a few more shifts help little. The limit of 0.001 on the
    single entry was the manager's choice of 2026-11-30. It is not reworded here.
  - Next to the altitude effect itself (same measure, same test direction, both
    from `stencil.json`; the largest ratio at cos Z 0, 0.05, 0.1, 0.15, 0.25, 0.5):
    - The six: largest entry 7.9, 6.5, 6.7, 6.0, 3.5, 1.5%; rms 10.1, 8.6, 8.0,
      7.7, 7.3, 5.3%; nucleon number of a chain 7.4, 5.8, 4.8, 4.2, 3.2, 1.6%.
    - Six and (0, ±2): largest entry 3.2, 2.5, 1.8, 1.4, 0.9, 0.4%; rms 4.9, 3.8,
      3.5, 2.9, 2.1, 1.1%; number 6.1, 4.1, 3.2, 2.3, 1.3, 0.6%.
  - Flat shift against the displacement on the sphere (reported): the position
    differs by up to 0.54° at cos Z 0, which is 1.5e-03 per order. The local frame
    of the displaced point is turned by up to 4.1° at cos Z 0 (2.1°, 1.2°, 0.9°,
    0.5°, 0.2° at the other test cos Z). The flat shift of section 2 does not
    apply this rotation: 3.0e-02 per order at cos Z 0, 13% of the altitude effect.
  - Compute: the tables 9.75 core-h, above the 9.5 given to the agent and the 8.1
    to 8.8 projected (the north-east tables cost up to 19.9 core-min each); the
    regression tangent 0.45; the rest 0.39. The cycle so far 10.6 core-h; six
    boundaries would bring it to about 31.5, eight to about 38.5. C2 about 127.
  - Not run: any cap solve; `g2_4.py b` on real cells. The check is recorded as
    failed. No solve starts before the PI has decided.
  - Blindness: the agent reports that it opened no closed file. This entry holds
    nothing of the reference and is open.
- **2026-11-30. G2.4(b), while the six solves run: the rotated assembly, the band and
  the chain after the solves on record before any result (code and tests, no solve).
  What the single δ of the site leaves out at the boundary: 3.6e-03, 13% of the
  rotation effect, 6% of the altitude effect.**
  - Who: the solver agent of the entry above (blind as before), resumed after the
    addition of 2026-11-30; report `c2/solver/WP_SOLVER_REPORT_F.md` (sha256
    aec1c7b6…). The manager committed the code.
  - `gates/shift_cells.py --rotate` (off by default; off returns the flat cells bit
    for bit): every shifted solve is read at φ + δ(c, φ), the interpolation weights
    and the quadrature stay at φ. δ is exact on the sphere at `boundary.SITE`:
    largest 2.908° at the horizontal node (2.90° to first order). The azimuth rule
    doubles from 16 nodes per bin until the cells change by less than 1e-06.
  - `gates/g2_4b_pre.py rotation` (no solve; `c2/solver/gates/G2.4b_rot/rotation.md`,
    sha256 93d8f086…): the cap deficit with every cap point turned by its own δ
    against the same deficit turned once by the δ of the site, both at the exact
    displaced positions; the measures of the stencil check, units of the no-cutoff
    boundary; largest over the twelve azimuths per test cos Z.

    | cos Z | δ site [deg] | δ over the cap [deg] | orders | sectors | rms | number |
    |---|---|---|---|---|---|---|
    | 0 | 2.87 | ±4.09 | 3.6e-03 | 1.1e-02 | 4.8e-04 | 3.2e-03 |
    | 0.05 | 1.44 | ±2.05 | 1.9e-03 | 5.3e-03 | 2.4e-04 | 1.7e-03 |
    | 0.1 | 0.87 | ±1.24 | 1.1e-03 | 3.2e-03 | 1.4e-04 | 1.0e-03 |
    | 0.15 | 0.61 | ±0.86 | 8.0e-04 | 2.2e-03 | 1.0e-04 | 6.9e-04 |
    | 0.25 | 0.37 | ±0.52 | 4.8e-04 | 1.3e-03 | 6.1e-05 | 4.2e-04 |
    | 0.5 | 0.17 | ±0.24 | 2.2e-04 | 6.0e-04 | 2.7e-05 | 1.9e-04 |

    At every test cos Z this is 12.6% of the rotation effect itself (2.99e-02 per
    order at cos Z 0) and 5.6 to 5.7% of the altitude effect (0.230). The direct
    construction on the sphere against the boundary that V_A^rot uses (flat shift,
    one δ): 3.9e-03 per order at cos Z 0, 1.3e-02 per sector, 4.3e-03 by number.
  - The manager's reading, per order at cos Z 0, in units of the no-cutoff boundary.
    Against the construction on the sphere the flat boundary of V_A is off by
    3.0e-02, that of V_A^rot by 3.9e-03. The interpolation of the six shifts adds
    up to 8.9e-03 to either (the failed stencil check). The altitude effect is
    0.230. So the rotation is the largest known error of the gate's V_A, and the
    stencil that of V_A^rot. The gate's quantity stays the flat V_A, as registered;
    V_A^rot is reported next to it.
  - `gates/g2_4.py b`: quotes the addition; next to the verdict at λ = 1 the largest
    move at λ = 0.9 and 1.1 and the line "inside the band" (edges 0.00455 and
    0.00556 as written; the exact edges 0.005/1.1 and 0.005/0.9 differ in the
    fourth digit, and the verdicts at 0.9 and 1.1 are printed next to the line).
    `--cells-v-rot`: the reported quantities for V_A^rot, and V_A^rot against V_A.
    The pass rule and part (a) are unchanged.
  - `gates/g24b_states.py` (new): cells files B + λ (X − A) with the keys of
    `combine`, X = V_A or V_A^rot, Φ_0 checked equal, λ and the hashes of the three
    inputs in the file; `--as-is` for V_A itself. `gates/g2_3_file.py --cap10-cells`:
    the cap-10 slot from such a file; the base checks stay those of `cap10_B`; the
    cap-5 slot stays the frozen `cap5_B` (h_ref = 0), and the file says so
    (`mixed_states`). With the old options the script returns the solver file of the
    first evaluation byte for byte (sha256 9d829947…; checked by the manager against
    the file on disk, in a scratch directory).
  - `gates/run_g24b_post.sh` (new, started by the manager after the solves): V_A and
    V_A^rot, `g2_4.py b` into `c2/solver/gates/G2.4b/`, then five states and their
    solver files into `c2/solver/caps15_M8/states/`: V at λ = 1, 0.9 and 1.1, V^rot,
    and V_A as it is. It refuses unless the six boundaries are complete, overwrites
    nothing, stops at the first failing step. Run by the agent on stand-in solves in
    `c2/solver/scratch/f/` only. By section 4 the states are evaluated only if (b)
    fails.
  - Tests: 18 passed (11 of the entry above, 7 new in `gates/test_g24b_post.py`),
    run again by the manager. Among them: δ forced to 0 gives the flat cells bit for
    bit; δ against the direct construction on the sphere to 1e-09° with its sign; a
    known first harmonic read at φ + δ; the band; the arithmetic of the states.
  - The solves and the working tree. The driver was started at 16:25 on ee7d2b1 with
    a clean tree (`caps15_M8/s00/git_head.txt`). The agent edited four gate scripts
    and added three files between 16:30 and 16:44, while the first process ran.
    None of them is on the path of the solves: `run_solve3d.py run` and `combine`
    import `assemble3d`, `boundary`, `g2_7`, `solver3d`, `kernelset`, `assemble`,
    and through them `grid`, `rays`, `solver`; no file of that list changed. The
    later boundaries record the commit of this entry.
  - Under `c2/` nothing changed outside `caps15_M8/` (the driver), `gates/G2.4b_rot/`,
    `scratch/f/`, a test log and the report (checked by file dates).
  - Compute: the agent about 10 core-min, the manager's checks about 8. The cycle
    without the solves: 10.9 core-h.
  - Blindness: the agent was given the closed ranges of ee7d2b1 and told to read
    nothing from "Decisions of the PI" on. This entry holds nothing of the reference
    and is open.
- **2026-11-30. G2.4(b): FAIL. Moving the reference altitude from 0 to 15 km moves a
  cell of Φ_cut by up to 12.6% (limit 0.5%); 786 of the 4800 cells move by more than
  0.5%, all of them below cos Z 0.5. The verdict is not inside the band. By section 4
  a state at 15 km goes to a second evaluation of G2.3.**
  - The six boundaries. Driver `gates/run_caps15_M8.sh`, started by the manager at
    16:25, done at 23:55; 24 processes, all exit 0, one at a time on cores 0 to 3.
    Cost (`/usr/bin/time -v`, user plus system): 208.5, 204.4, 201.9, 199.5, 192.3
    and 190.0 core-min for the shifts (0, 0), (0, 4), (0, −4), (4, 0), (−4, 0) and
    (4, 4): 19.94 core-h (projected 20.9). Peak 19.8 in units of 10^6 kB.
  - Code state of the solves: (0, 0) on ee7d2b1, the other five on 1dc1bd1, clean
    trees (`git_head.txt` in each directory). Between the two commits only gate
    scripts and this file changed (`git diff --stat`); no file on the path of the
    solves.
  - The solves against the frozen `cap10_A`: the primal is the same bit for bit in
    all six; the stored residuals of the tangents are at its level (energy residual
    1.3e-08 in all; the residual of the passes 1.5 to 3.0 against 3.0, same units).
    17 tangents each.
  - After the solves the manager started `gates/run_g24b_post.sh` on 1dc1bd1, clean
    tree (23:56, 38 s; log `c2/solver/logs/run_g24b_post_20261130.log`). It wrote
    `caps15_M8/V_A/cells_M8.npz` (sha256 58cc2faa…), `caps15_M8/V_A_rot/cells_M8.npz`
    (75713275…), the result files of the gate and the states (below).
  - **The gate** (`c2/solver/gates/G2.4b/G2.4b.md`, sha256 2c9bbf66…; `.json`
    5b2450d8…): largest |V_A − A| / A = **0.1263** at ν_e, 0.1 to 0.158 GeV, cos Z 0
    to 0.1, azimuth 0 to 30°. Limit 0.005: **FAIL**.
    - Cells above 0.1%, 0.3%, 0.5%, 1%, 2%, 5%: 1541, 993, 786, 534, 318, 113.
    - Cells above 0.5% by cos Z row, from the horizon: 360, 229, 118, 56, 23, then
      none. By band, from 0.1 GeV: 191, 157, 116, 100, 79, 58, 38, 31, 15, 1.
    - Worst cell per row: 12.6%, 4.1%, 2.0%, 1.1%, 0.65%, 0.43%, 0.29%, 0.20%, 0.14%,
      0.09%. Per band: 12.6%, 11.6%, 9.8%, 7.7%, 6.7%, 5.4%, 3.9%, 2.5%, 1.3%, 0.58%.
    - The band: at λ = 0.9, 1, 1.1 the largest move is 0.1137, 0.1263, 0.1389: FAIL
      at all three. The verdict is not inside the band.
  - The shape of the move. It is a north–south harmonic that grows towards the
    horizon and towards low energy. Mean of (V_A − A) / A over the species, the
    horizon row, in %:

    | band [GeV] | 0.1–0.16 | 0.16–0.25 | 0.25–0.4 | 0.4–0.63 | 0.63–1 | 1–1.6 |
    |---|---|---|---|---|---|---|
    | north half (270° to 90°) | +7.5 | +6.8 | +5.5 | +4.2 | +3.0 | +2.1 |
    | south half | −6.5 | −5.9 | −5.1 | −4.2 | −3.4 | −2.5 |
    | first harmonic, cosine part | +10.8 | +9.7 | +8.0 | +6.3 | +4.8 | +3.4 |
    | first harmonic, sine part | −0.1 | −0.2 | −0.3 | −0.4 | −0.4 | −0.4 |
    | mean over the azimuth | +0.5 | +0.4 | +0.2 | −0.0 | −0.2 | −0.2 |

    Above 1.6 GeV the cosine part falls to 2.2, 1.2, 0.5 and 0.2%. In the rows 0.1
    to 0.2 and 0.2 to 0.3 at the lowest band it is 3.7% and 1.8%. The mean over the
    azimuth moves by at most 0.52% in any band and row.
  - The altitude without the displacement (the solve of the shift (0, 0) against A)
    moves a cell by up to 2.2%. The rest comes from the displacement.
  - V_A against the frozen `cap10_B`: largest 0.1294.
  - **V_A^rot (reported, not gated):** largest |V_A^rot − A| / A = 0.1243, same cell;
    cells above 0.5%: 771. V_A^rot against V_A: largest 0.0100 (ν_e, 0.631 to 1 GeV,
    horizon row, azimuth 120 to 150°); 47 cells above 0.5%, none above 1%. The
    rotation changes the cosine part of the horizon row by −0.08 to −0.17 (in % of
    the cell) and the sine part by +0.05 to +0.15. It does not bear on the verdict.
  - What the failed stencil check means here. The interpolation error was at most
    about 10% of the altitude effect at the boundary. The gate fails by a factor of
    25, so the verdict does not depend on it. The size of the move does: read it
    as 0.126 with the band 0.114 to 0.139.
  - Verification by the manager (`c2/manager/g24b/verify_g24b.py`, `.out`): the
    numbers of the result file again from the four cell files with formulas written
    there (largest move, counts, band, rows, bands: all equal). An assembly written
    by the manager from the six cell files of the solves, with one displacement per
    point of a 40 by 12 rule inside each cell and no use of `shift_cells.py`: the
    moves correlate with those of V_A at 1.0000 with slope 0.948; largest
    difference 0.65% of a cell, in the horizon row (it interpolates row means, V_A
    the nodes in cos Z). Sign and size confirmed.
  - **What follows, by section 4 of the entry of 2026-11-30.** (b) fails: the
    reference altitude is not converged at the gate's limit. The gate does not say
    which altitude is right. No setting of the solver is changed. The state
    V = B + (V_A − A) goes to a second evaluation of G2.3 by an agent that wrote
    neither the solver, the kernel sets nor the skies. The first result stays.
  - The files of that evaluation, written by the same script into
    `caps15_M8/states/` (hashes in `products.sha256`): `solver_g23_V_lam1.npz` (the
    one that is read), `solver_g23_V_lam0p9.npz`, `solver_g23_V_lam1p1.npz`,
    `solver_g23_Vrot_lam1.npz`, `solver_g23_V_A_as_is.npz`. Checked by the manager:
    each state equals its definition exactly; the slot of the cap of 10° holds the
    state, the slot of 5° the frozen `cap5_B` (h_ref = 0, so part (g) of that
    evaluation is unchanged and says nothing new); Φ_0, axes and keys are those of
    the file of the first evaluation.
  - Compute: the six boundaries 19.94 core-h; the steps after them and the
    manager's checks below 0.1. The cycle stands at 30.9 core-h against the ceiling
    of 32; C2 at about 147. The second evaluation needs no solve.
  - Blindness: the solver agent has not been resumed since its report F. The script
    after the solves was started by the manager, who wrote none of it. This entry
    holds nothing of the reference and is open.
- **2026-12-01. Second evaluation of G2.3, on the state at 15 km: FAIL. (a) 4572 of
  4800 cells inside, 4640 needed: FAIL; (b) 98 of 100 pairs, 97 needed: PASS; (c) 8
  of 10 bands, 8 needed: PASS. The first result (4481, 88, 9) stays; both are
  reported. Nothing else has been run; the result goes to the PI** (an independent
  agent ran the gate at 00:00:48, after the commit 298494c of 00:00:01; the
  manager's verification and description in `c2/manager/g23b/`). This entry holds
  content of the reference and of the result of G2.3: a solver agent does not read
  it.
  - Who ran it. A new agent (Sonnet) that wrote nothing of the solver, of the kernel
    sets or of the skies (rule 5). It ran `gates/g2_3.py` (sha256 `a410685b…`,
    unchanged since the freeze) with the reference and the two threshold files of
    the first evaluation, from the clean tree at 298494c, on cores 21 to 23, once
    per solver file of the entry above, each into its own directory
    `c2/g23b/<name>/`. It changed no file of the repository and wrote nothing into
    `c2/g23/`. Exit status 1 for the five. The manager did not run the gate.
  - Files (sha256 of `G2.3.md`, the same bytes as `g23.log`; of `G2.3.json`):
    `V_lam1` `e33a09ae…`, `9507f752…`; `V_lam0p9` `191ef62d…`, `ae163d8a…`;
    `V_lam1p1` `fbb36cda…`, `aee0bbf8…`; `Vrot_lam1` `f9ea2080…`, `9f9af175…`;
    `V_A_as_is` `0a238bba…`, `3c207401…`. `code_state.txt` `3f3d7ca9…` (the hashes
    of the script, of `c2_stats.py`, of the reference, of the thresholds and of the
    five solver files, all as recorded before); the agent's `REPORT.md` `5fe8ad41…`.
  - Gated parts, cap of 10°, on V = B + (V_A − A) at λ = 1, the state that is read.
    - (a) cutoff factor per cell: 4572 of 4800 inside max(3%, 2σ); needed 4640:
      **FAIL**. Under the first rule: 4654 needed, fail. The plan's wording, 95% of
      the cells: 4560 needed, met (not met in the first evaluation).
    - (b) the two harmonics per band and row: 98 of 100 inside max(0.01, 2σ); needed
      97: **PASS**. Under the first rule: 97, pass. The two pairs outside were
      outside before: row 0 to 0.1 at 0.251 to 0.398 GeV (cosine part +0.033 against
      +0.051 ± 0.007) and at 2.51 to 3.98 GeV (sine part −0.075 against −0.050 ±
      0.009). Four more pairs are inside by 0.0002 to 0.0006 of a tolerance of 0.01;
      two of them are cosine parts that the variant has moved.
    - (c) horizontal over vertical per band: 8 of 10 inside max(2%, 2σ); needed 8:
      **PASS**, at the threshold. Under the first rule: 9, fail. Outside: 0.631 to
      1 GeV (0.8733 against 0.8996 ± 0.0064, as before) and now 2.51 to 3.98 GeV
      (0.9288 against 0.9479 ± 0.0077: outside by 0.0001; it was 0.9295 and inside).
  - The five states. Inside for (a), (b), (c); the first evaluation in the last line.

    | State | (a), 4640 needed | (b), 97 needed | (c), 8 needed |
    |---|---|---|---|
    | V, λ = 1 (read) | 4572 FAIL | 98 PASS | 8 PASS |
    | V, λ = 0.9 | 4570 FAIL | 95 FAIL | 8 PASS |
    | V, λ = 1.1 | 4576 FAIL | 99 PASS | 8 PASS |
    | V^rot, λ = 1 | 4569 FAIL | 98 PASS | 9 PASS |
    | V_A as is | 4582 FAIL | 98 PASS | 8 PASS |
    | Frozen state, 2026-11-24 | 4481 FAIL | 88 FAIL | 9 PASS |

    - The band (addition of 2026-11-30). The verdict of (a) is the same at the three
      λ: the manager calls (a) failed. The verdict of (b) is not: at λ = 0.9 three
      more cosine parts go outside (bands below 0.251 GeV, rows cos Z 0 to 0.2),
      which gives 95. With an interpolation error of up to 10% the pass of (b) at
      λ = 1 is therefore not established. This goes to the PI as such.
    - V and V^rot have the same verdict in each part.
    - G2.3 fails in the five.
  - The caveat on the threshold of (a) (entry of 2026-11-23) does not bear on this
    result either. An exactly right solver has 4675 ± 22 cells inside; a count from
    4622 to 4639 was to go to the PI with the false-fail rate. The count is 4572,
    4.6 standard deviations below 4675 (first evaluation: 8.7).
  - Reported parts, V at λ = 1 (first evaluation in brackets).
    - (d) Φ_cut of the solver over `s`: 4480 of 4800 (4404).
    - (e) level of K per band: the ten bands inside, the trigger did not fire. The
      solver is below the Monte Carlo in all ten: by 0.06 to 0.67% (at most 1.6
      errors) in eight, by 1.41% (6.4 errors) at 0.631 to 1 GeV and by 1.10% (4.5
      errors) at 2.51 to 3.98 GeV. No level moved by more than 0.12%.
    - (f) plan wording: 4421 of 4800 (4369).
    - (g) cap of 5°: (a) 4420 of 4788, (b) 84, (c) 9: the numbers of the first
      evaluation, as they must be (the slot holds the frozen `cap5_B`).
    - (h) not evaluated, as before.
  - Verification by the manager (`verify_g23b.py` `dbd41219…`, one output per
    state; files read, nothing solved). Each solver file holds its state exactly in
    the slot of 10° and `cap5_B` in the slot of 5°. The manager's own formulas on
    the runs of the reference give the same counts of (a) and (b) for the five with
    no flag differing. K and σ of the reference in the result files are those of the
    first evaluation. The repository is clean at 298494c; the three files of
    `c2/g23/` have the hashes of 2026-11-24.
  - What moved between the two evaluations (V at λ = 1).
    - Cells outside: 319 before, 228 now; 215 in both; 104 newly inside, 92 of them
      in the rows cos Z 0 to 0.2 and 92 in the bands below 0.4 GeV; 13 newly
      outside, none by more than 1.27 of its tolerance.
    - Outside per row from the horizon, before: 108, 84, 37, 22, 13, 10, 5, 12, 11,
      17; now: 59, 49, 30, 23, 12, 9, 6, 12, 11, 17.
    - Outside per band from 0.1 GeV, before: 62, 39, 32, 7, 31, 17, 40, 35, 28, 28;
      now: 15, 13, 18, 3, 32, 16, 40, 35, 28, 28.
    - Horizon row, K of the solver over the Monte Carlo, north half and south half,
      three lowest bands: before −8.3 and +7.9%, −9.5 and +4.7%, −6.2 and +8.7%;
      now −1.5 and +0.8%, −3.5 and −1.6%, −1.1 and +3.0%.
    - Cosine part of (b), horizon row, six lowest bands: solver +0.053, +0.045,
      +0.033, +0.021, +0.011, +0.004; reference +0.062, +0.055, +0.050, +0.020,
      +0.004, +0.004; before −0.001, −0.002, −0.005, −0.009, −0.011, −0.012. Below
      0.4 GeV the variant gives 85, 82 and 66% of the reference.
    - Pairs of (b) outside: 12 before, 2 now, both among the 12.
  - What remains outside (`describe_g23b.py` `fd2cc01d…`, output `b3c93720…`; a
    description, not a gate). With Gaussian errors per cell an exactly right solver
    leaves 127 ± 11 cells outside (the calibration of the threshold: 125 ± 22); 228
    are outside, the solver below the Monte Carlo in 188 of them. The ± of the
    table are for independent cells; by the calibration they may be twice as large.

    | Region (cells) | Exactly right | Now | Before |
    |---|---|---|---|
    | cos Z 0 to 0.3, 0.1 to 0.631 GeV (576) | 22 ± 5 | 40 | 130 |
    | cos Z 0 to 0.3, 0.631 to 10 GeV (864) | 35 ± 6 | 98 | 99 |
    | cos Z 0.3 to 1, 0.1 to 0.631 GeV (1344) | 16 ± 4 | 9 | 10 |
    | cos Z 0.3 to 1, 0.631 to 10 GeV (2016) | 54 ± 7 | 81 | 80 |

    - Above 0.631 GeV the count is the same: 179 cells outside now, 179 before,
      about 89 for an exactly right solver. Most of the excess is in the three rows
      next to the horizon.
    - Per species, outside (exactly right): ν_e 84 (40.9), anti-ν_e 61 (40.2), ν_μ
      52 (22.5), anti-ν_μ 31 (23.5).
    - Mean of K_s / K_MC − 1 over the cells −0.43% (before −0.40%), rms 2.9%
      (3.35%). Sum of the squared differences in units of σ: 6790 over 4799 cells
      (8099 before); about 5400 for an exactly right solver with errors from twenty
      runs. Per band 428 to 838 for 480 cells, about 540 expected: above it in
      eight of the ten bands (not at 0.398 to 0.631 and 1 to 1.58 GeV).
    - What-if counts of (a), with factors fitted to the reference, so descriptions
      only: the level of each band matched, 4602; the level of the two bands 0.631
      to 1 and 2.51 to 3.98 GeV alone, 4584; the azimuth mean per species, band and
      row matched (400 factors), 4694. On the frozen state: 4500, 4493, 4585.
  - The predictions of 2026-11-30 against the outcome.
    1. G2.4(b): in the entry above. Right, but for "above 2.5 GeV no cell moves by
       more than 2%" (2.48%).
    2. Cosine part, row 0 to 0.1, 0.1 to 0.158 GeV: +0.02 to +0.07 said, +0.053
       found. Fall over the three lowest rows: 1 : 0.4 : 0.2 said, 1 : 0.33 : 0.15
       found (reference 1 : 0.43 : 0.16). Right.
    3. Sine part: largest change 0.0024 (0.005 said). Level per band: within 0.12%
       (0.3% said); the two bands stay 1.41 and 1.10% low (1.0 to 1.5% said). Right.
       Part (c) "not moved": its values moved by at most 0.4% and its verdict
       holds, but one band crossed its tolerance and the count fell from 9 to 8.
       Wrong for the count.
    4. (b) 93 to 98 said, 98 found; (a) 4540 to 4640 said, 4572 found; a FAIL of (a)
       said more likely. Right.
    5. Neither of the two outcomes named against the reading occurred.
    - Outside the written predictions: the manager told the PI on 2026-11-30 that a
      perfect fix of the north–south effect would bring (a) to about 4600 to 4645.
      The count is 4572. The variant is not a perfect fix (66 to 85% of the cosine
      part below 0.4 GeV), and the outlook was too high or the fix too partial; the
      result does not say which.
  - The manager's reading.
    - Confirmed, for what it claimed: the north–south harmonic missing in the
      frozen state comes from giving every primary the sky of the ground point.
      With the sky of the point where the line of sight is at 15 km, the harmonic
      appears with the right sign and most of its size, and 104 cells come inside.
    - It does not carry (a). The cells outside above 0.631 GeV are not touched by
      the variant. They differ from the reference in the azimuth mean of K per
      species, band and row, not in the shape in azimuth: with that mean matched
      the count would be 4694.
    - The cause of what remains is not known. The manager has no tested reading of
      it, and no test of it is registered. Named, untested: the level of the two
      bands 0.631 to 1 and 2.51 to 3.98 GeV (6.4 and 4.5 errors low; matching them
      alone brings 12 cells); the part of the altitude effect that one altitude does
      not give; the horizon row above 1 GeV, where the frozen state already failed.
    - 15 km is not a converged setting. G2.4(b) failed 25 times over its limit, and
      the gate does not say which altitude is right. V is a state built for this
      diagnosis from six shifted solves, with a failed stencil check. It is not a
      solver that could be frozen as it is.
  - What follows. Decision point 2: "stop the phase if, after one diagnosis cycle,
    G2.3(a) fails". The cycle is done and (a) fails, at the three λ of the band and
    with the rotated assembly. The manager's recommendation, fixed in advance, is
    to stop phase 3. The decision is the PI's. No setting of the solver has been
    changed. Not run and not decided: the doublings of the μ grid and of L, a
    second cycle, a second altitude, an order above 8, more draws per table, the
    fallback of G2.7, anything of C3.
  - Compute: the five evaluations took seconds and no solve. The cycle stands at
    30.9 core-h against the ceiling of 32; C2 at about 147 against the plan's 100.
  - Blindness: the solver agent has not been resumed since its report F and has
    seen nothing of this. The agent of the evaluation wrote no code. This entry is
    closed to an agent that writes the solver or the skies.

## Decisions of the PI

- **2026-11-19, after the report of G1.0 to G1.2 (interim use of decision point 1).** The PI
  was given the failed G1.1 and G1.2, the manager's check, and three recommendations, and
  answered "Continue". The manager reads this as acceptance of the three:
  1. C1 continues. G1.1 stays on record as failed and is not redefined.
  2. The solver's error for loss-off muons near the horizon below 0.3 GeV is documented as
     a known limit of an unphysical configuration; no grid nodes are spent on it.
  3. Next: a second solver cycle (near-vertical angular grid, up-scatter into transported
     species, cost), the Monte Carlo-matched kernel sets, the freeze of rule 4, then G1.3
     and G1.4 by an agent that wrote neither.
  After the second cycle G1.0 to G1.2 are re-run in full, as written. The comparison with
  step-converged MCEq is reported next to G1.1 and is not a gate.
- **2026-11-19, after the report of the kernel sets and of the Monte Carlo's muon decay
  clock.** The PI was given the finding, its estimated effect on the G1.3 reference and on
  the product table, and the manager's recommendation, and answered "Follow your
  recommendations". That is:
  1. The clock is corrected behind an opt-in switch of `tools/mc3d`
     (`Config(mu_clock="converged")`, `sky3d.py --muon-clock converged`); the default
     stays bit-identical to every earlier run. Acceptance, fixed here before the code is
     written: `gates/mc_muon_clock_check.py 4000 converged`, every entry within 0.2%.
  2. The field-free reference is re-run with the switch on, same settings and seeds
     (about 25 core-h, into `c1/mcref2/`). The re-run becomes the reference of G1.3. The
     first run is kept and is not compared with the solver.
  3. The pair of runs measures the clock's effect per cell. Whether the product table
     needs a correction is put to the PI after that.
  The compute of C0 and C1 rises from about 110 to about 115 core-h.
- **2026-11-20, after the decision-point-1 report.** The PI was given the verdicts of
  G1.3 to G1.5, the diagnosis cycle and three options (stop the phase; one closing
  cycle of C1; go on to C2), and answered "Go ahead with option 2." Option 2 as it was
  put: apply the two fixes that were not applied (the bound of the energy
  interpolation; the cross-section turn-on in the kernel sets), test the candidate for
  the level above 0.4 GeV, and re-run G1.0 to G1.5 in full; about 15 core-h, no new
  Monte Carlo; the comparison no longer blind; the criterion of G1.3(a) to be set
  before the re-run, for which the manager proposed the row means as written plus a
  count at or above the 5th percentile of a correct solver; and the manager's
  recommendation to stop if the re-run fails again or the level stays unexplained. The
  manager reads the answer as acceptance of the proposed criterion as well, and said so
  to the PI at the start of the cycle. The section "C1 closing cycle" fixes it. Not
  decided by this answer and left as they are: G1.5 (cost), the muon clock in the
  product table, the form of G2.3.
- **2026-11-20, after the report of the closing cycle (decision point 1).** The PI was
  given the gates on the second frozen state (G1.0 pass; G1.1 and G1.2 fail on ground
  muons as before; G1.3(a) as amended pass with 380 of 400 against 373; the trigger of
  G1.3(b) fired above 2.5 GeV; G1.4 pass; G1.5 fail at 12.48 core-minutes), the
  manager's reading and six points, and answered "Follow your recommendations". Point
  by point:
  1. **C2 is authorised.** The manager recommended going on, since neither of his stop
     conditions occurred. Budget as in the plan: about 100 core-h, of which about 60 for
     one new Monte Carlo run, over one to two weeks. A PI decision follows C2; C3 is not
     authorised.
  2. G1.1 is accepted as a known limit for ground muons until C3, where muon intensities
     are used. It stays on record as failed and is not redefined.
  3. G2.3: its thresholds are fixed from the reference alone, before any solver output
     with the cutoff exists (section C2).
  4. G1.5: the cost is accepted for now and stays on record as failed. The cost of a C2
     solve is measured at the start of C2 and brought back to the PI.
  5. Kernel sets for C2: the report put two options (keep the parent at the bin centre
     and carry the level of +1.8%; or switch to the spread-parent variant after one 3D
     check solve) and gave **no recommendation**, so the answer decides nothing here.
     The manager takes the option that changes nothing: C2 uses the kernel sets frozen
     in the closing cycle. No check solve is run, and the spread-parent variant stays an
     open item. This default is said to the PI as such.
  6. Muon clock: `kamioka_3D_v2l.npz` is left as it is, with one documentation entry
     (`tools/mceq3d/INTEGRATION.md`, 18.7). New Monte Carlo runs use
     `--muon-clock converged`.
- **2026-11-23, after the manager's report on the count thresholds of G2.3.** The PI was
  given three findings, the manager's intended rule and five remaining steps.
  - Findings: the threshold rule of the first text fails an exactly right solver in 68
    to 95% of synthetic references at the expected event counts; the half-against-half
    rule gives about 11% there in the most realistic model and 24% in a less realistic
    one; and the threshold from a null model detects a uniform error of 1% of the
    cutoff factor, where the plan's "95% of the cells" detects about 2%.
  - Rule: the half-against-half threshold decides. The calibration at the reference's
    own event counts is reported next to it. A failure by fewer cells than the measured
    bias is still a FAIL and is brought to the PI with that number.
  - Steps: the dated amendment; the calibration wired into `null_count_c2.py` and
    `g2_3.py`, with tests and one validation on a synthetic reference; commit and push;
    the entries before the first solve (G2.7, G2.8, the draw of G2.0, the variations of
    G2.4); a new solver agent.

  The PI answered "Proceed as proposed". Recorded as approval of the rule and of the
  five steps. The report also said that the amendment could no longer be committed
  before the reference was complete, and why. Not decided by this answer: M = 12 for all
  solves, the fallback of G2.7, the far side, anything of C3.
- **2026-11-23, after the manager's report on the azimuth artefact of the Monte Carlo.**
  The PI was given the finding and its test, the estimated effect on G2.3, and three
  options: (A) keep the reference with the artefact on record; (B1) nineteen more runs
  with `--event-roll` at the same size, 39 to 50 core-h; (B2) twenty runs at the plan's
  first size of 2×10^5 primaries, 17 to 21 core-h. The manager recommended B1 and said
  that it takes C2 beyond the plan's compute: about 112 to 135 core-h at the design's
  solve costs, and near 100 to 135 even without it if the measured cost of the
  linearised solves holds (three to four times the design's estimate; G2.6).

  The PI answered "GO with B1 as recommended". Recorded as: the reference of G2.3 is
  replaced as in the dated entry "Reference of G2.3 replaced", and its compute is
  authorised. Not decided by this answer: the cost of the solves (G2.6 goes to the
  PI before the solves of G2.3, as before), M = 12 for all solves, the fallback of
  G2.7, anything of C3, anything about the product table.
- **2026-11-24, after the manager's report on the site solve (G2.6) and on G2.5(a).**
  The PI was given:
  - the measured cost: 4.87 core-h and 20 GB for one location at M = 12, about four
    times the design's estimate; about 2.6 core-h at M = 6 and 3.5 at M = 8 (derived);
  - G2.5(a) on the orders FAILED at M = 6 (0.507% against 0.5%, one cell of 4800),
    with the manager's reading (mostly draw noise of one sky table; true truncation
    estimated at 0.1 to 0.25%) and the fact that M = 12 cannot be tested by doubling
    with tables of 36 sectors;
  - the compute used, about 98 to 99 of the plan's 100 core-h;
  - the outlook for C5 (1450 locations, about 5000 core-h on CPU at M = 8), the table
    noise, and the disclosure on blindness of the Results-log entry of 2026-11-23.

  Three recommendations were put:
  1. M = 8 for all solves, tested as the gate reads against M = 16 at the site (1.7
     core-h; expected move 0.16 to 0.30%); if it fails, back to the PI.
  2. Location grid of 5° in longitude by 1.25° in latitude (40 new tables, about 3.9
     core-h). The pair of G2.4(a) replaced, before its run, by 2.5° against 1.25° in
     latitude; otherwise the pair as written would be run and its foreseen failure
     recorded.
  3. Two stages. Stage 1: the new tables, the test of the orders, the two cap solves,
     the grid test, the cheap checks, then G2.3 by an independent agent; 17 to 18
     core-h, C2 at about 116. Stage 2: G2.4(b) and the doublings of the μ grid and of
     L; 30 to 38 core-h; decided with the result of G2.3. The catch was said: if a test
     of stage 2 later forces a change, G2.3 is re-run in full.

  The PI answered "Follow your recommendations". Recorded as approval of the three,
  with the pair of G2.4(a) replaced. The dated entry of 2026-11-24 fixes the details.
  Not decided by this answer: stage 2, an order above 8, more draws per table, the
  fallback of G2.7, anything of C3, anything about the product table.
- **2026-11-30, after the manager's report on G2.3 (decision point 2).** The PI was
  given:
  - G2.3 on the frozen state: FAIL ((a) 4481 of 4800 cells inside, 4640 needed; (b)
    88 of 100 pairs, 97 needed; (c) 9 of 10 bands, 8 needed: PASS); (a) 8.7 standard
    deviations below the count of an exactly right solver, so the false-fail rate of
    the threshold does not bear; the manager's recomputation; the cap of 5° the same;
  - where it agrees (the level per band, the East–West harmonic, the rows above
    cos Z 0.3) and where it fails (229 of the 319 cells outside at cos Z below 0.3;
    in the horizon row below 0.4 GeV the north half 6 to 9.5% low and the south half
    5 to 9% high; 11 of the 12 failing pairs of (b) in the north–south component);
  - the manager's reading, said to be untested: every primary gets the sky of the
    ground point, and a horizontal neutrino is born about 4° of latitude away; the
    design named this risk; its test, G2.4(b), came after G2.3 by the staging the
    manager had recommended, "in hindsight that was the wrong order";
  - what the reading does not explain (two bands 1.1 and 1.4% low, in one of which
    it is the Monte Carlo level that looks irregular; horizon cells above 1 GeV), and
    the outlook that a perfect fix of the north–south effect brings (a) to about 4600
    to 4645 against 4640;
  - three options: (1) one diagnosis cycle: G2.4(b) as pre-registered, then G2.3
    evaluated again on that variant by an independent agent; about 26 core-h, C2 at
    about 142 against the plan's 100; the predictions written before the run; the
    solver agent kept blind to the result of G2.3; (2) all of stage 2, 30 to 38
    core-h; (3) stop phase 3 now. The manager recommended (1) and repeated the
    recommendation fixed in advance: stop the phase if G2.3(a) still fails after the
    cycle.

  The PI answered "Go ahead with the option 1 that you recommended". Recorded as: one
  diagnosis cycle is authorised, that is G2.4(b) and a second evaluation of G2.3 on
  its variant by an agent that wrote neither the solver, the kernel sets nor the
  skies; about 26 core-h. Not decided by this answer: the doublings of the μ grid and
  of L, a second cycle, a second reference altitude, an order above 8, more draws per
  table, the fallback of G2.7, anything of C3, anything about the product table.

  Not put to the PI, and fixed by the manager in the dated entry of 2026-11-30 before
  any run: the tables at 15 km on the 5° × 2.5° grid in place of the 5° grid (which
  triggered G2.0 after the gate was written and has no base solve); the state that
  goes to the second evaluation; the reading of the stencil check. With them the
  projection is about 30 core-h in place of 26. The manager knew the result of G2.3
  when fixing them. This goes into the next report to the PI. If (b) passes, the
  second evaluation is still made, as authorised, and reported.

  Predictions of the manager, by hand, written before any table at 15 km exists.
  Closed to the agents of the solver and the skies.
  1. G2.4(b) FAILS. The largest moves are in the rows cos Z 0 to 0.2 below 1 GeV,
     north bins up and south bins down. Row 0 to 0.1 below 0.4 GeV: the north half up
     by 2 to 9%, the south half down by about as much. Above cos Z 0.5 no cell moves
     by more than 1%. Above 2.5 GeV no cell moves by more than 2%.
  2. Cosine component of part (b) of G2.3 in the variant, row 0 to 0.1, band 0.1 to
     0.158 GeV: +0.02 to +0.07 (reference +0.062; frozen state between −0.012 and 0).
     Over the three lowest rows it falls about as 1 : 0.4 : 0.2.
  3. Not moved by the variant: the sine component (within 0.005); the level per band
     of part (e) (within 0.3%, so the bands 0.631 to 1 GeV and 2.51 to 3.98 GeV stay
     1.0 to 1.5% low); part (c).
  4. Second evaluation of G2.3: (b) 93 to 98 pairs inside (97 needed); (a) 4540 to
     4640 cells inside (4640 needed). For (a) a FAIL is more likely than a PASS.
  5. Against the reading: (b) of G2.4 passes; or the cosine component of the variant
     in the row 0 to 0.1 at 0.1 to 0.158 GeV stays below +0.015.

  How the sizes were got: cutoff ∝ cos⁴ of the dipole latitude, 3.7% per degree at
  28°; K ∝ cutoff^−p with p from 0.5 to 1.7; mean displacement of the row 0 to 0.1
  at 15 km about 2.2°. This does not fix where in its range the variant lands.
  Neutrinos near the horizon are born above 15 km and farther out (a horizontal line
  is at 30 km after 619 km), so the variant may give only part of the effect.

**2026-11-30, after the manager's report on the stencil check of G2.4(b).**
- What the PI was given.
  - The check failed: the six shifts give 8.9e-03 against the limit 0.001, eight
    give 4.9e-03, ten give 5.1e-03; nothing affordable meets the limit.
  - The cause: energy bins whose cutoff edge sits at the rim of the cap.
  - The size next to the effect measured: with six shifts at most about 10% of the
    altitude effect at the boundary, with eight about 5 to 6%.
  - That the limit was the manager's own choice.
  - Three options. 1 (recommended): six solves as registered; the failed check
    stays on record as failed; G2.4(b) and the second G2.3 are reported with a
    band of ±10% on the altitude effect, G2.3 being evaluated also with the
    variation scaled by 0.9 and 1.1; if the verdict of part (a) changes inside the
    band, the manager comes back to the PI; cycle about 32 core-h, C2 about 148.
    2: eight solves; about 39 and 155. 3: stop the cycle with G2.3 failed and its
    cause untested; 10.6 core-h spent, C2 about 127.
  - Also: the tables cost 9.75 core-h against the 9.5 handed to the agent. The
    flat shift leaves out a rotation of the local frame (up to 4° at the horizon,
    about 13% of the altitude effect at the boundary); the manager's plan is to
    keep the registered quantity as the gate's and to report the rotated one next
    to it. The changed code reproduces the frozen solve bit for bit.
- The answer: "Go with option 1".
- Recorded as: the six boundaries of the gate are released, with the readings of
  the addition of 2026-11-30 to the entry of that day (the band, the rotation
  reported next to the gate's quantity). The stencil check stays failed.
- Not decided by this answer: more than six boundaries; a further solve as a
  direct check of the interpolation at the level of the cells; the doublings of the
  μ grid and of L; a second cycle; a second reference altitude; anything of C3.
- This entry holds nothing of the reference and is open.

**2026-12-01, after the manager's report on the diagnosis cycle (decision point 2).**
- What the PI was given.
  - G2.4(b): FAIL. A cell moves by up to 12.6% against the limit of 0.5% (11.4 to
    13.9% over the band, 12.4% with the rotated assembly).
  - The second evaluation of G2.3, on the state at 15 km, by an independent agent:
    FAIL. (a) 4572 of 4800 cells inside, 4640 needed, failed at the three values of
    the band; (b) 98 of 100 pairs, 97 needed, but 95 with the variation scaled by
    0.9, so the manager did not count the pass as established; (c) 8 of 10 bands, 8
    needed. The five states of the results entry of 2026-12-01 and the first result
    (4481, 88, 9) next to them. 4572 is 4.6 standard deviations below the count of
    an exactly right solver (the first was 8.7 below).
  - That the plan's first wording of (a), 95% of the cells (4560), is met, and that
    the registered threshold of 4640 is not.
  - What the cycle showed: the missing north–south harmonic came from giving every
    primary the sky of the ground point (cells outside from 319 to 228; below
    0.4 GeV the harmonic back at 66 to 85% of the Monte Carlo); above 0.63 GeV 179
    cells outside in both evaluations where an exactly right solver leaves about
    89; the remainder is a difference of level (the azimuth mean of the cutoff
    factor low by 0.5 to 1%, up to 4% in the horizon row), "I do not know its
    cause"; 15 km is not a usable setting (the altitude test failed 25 times over
    its limit, the state is assembled from six shifted solves with a failed
    interpolation check).
  - The predictions against the outcome: right on (a), on (b) and on the size and
    fall of the harmonic; wrong on one cell above 2.5 GeV (2.48% against "at most
    2%") and on (c) (9 to 8 against "unchanged"); the outlook of 2026-11-30 (a
    perfect fix brings (a) to 4600 to 4645) too optimistic.
  - The recommendation fixed in advance: stop phase 3, its condition met ((a)
    fails after one diagnosis cycle). What stopping leaves: the product
    `daemonflux_1D × F` with the Monte Carlo table of Kamioka; the hadronic
    uncertainties at the 1D propagation; the derivative of the 3D factor not
    reached.
  - Compute: six solves 19.9 core-h, the cycle at 30.9 of 32, C2 at about 147
    against the plan's 100. What the manager had fixed without asking (the grid of
    the tables at 15 km, the evaluated state, the band edges as written, one angle
    for the rotation, a solve run while gate scripts were edited).
  - On questions of the PI, the same day: a recap in plain words (93.4%, then
    95.3% of the cells against 96.7% needed); costs per site (13 core-min and 5 GB
    without the field, measured; 3.4 core-h and 20 GB with the cutoff, measured;
    about 20 core-h with the six solves of the altitude variation, measured, "not a
    final design"; bending unknown; derivatives for 26 parameters about 90 core-h,
    "my extrapolation, not measured"; the Monte Carlo table about 200 to 240
    core-h, a planned figure); that with derivatives the solver is of the same
    order as the Monte Carlo, so that "the solver's gain would not be speed; it
    would be noise-free derivatives"; no optimisation pass and no GPU run made.
  - Three options. 1 (recommended): stop phase 3 and keep today's product, with
    two possible follow-ups by the Monte Carlo (more sites; the hadronic
    uncertainty of the 3D factor), neither costed. 2: continue phase 3 with a
    second diagnosis cycle: a redesign of how the solver treats altitude and a
    search for the level difference, "for which I have no lead"; at least the 31
    core-h of the first cycle, the number of cycles unknown; bending, derivatives
    and production still after it; advised against. 3: lower the bar to the plan's
    95% and move to the next stage: a gate changed after its result, on a state
    that is "a patch, not a solver to build on"; advised against.
- The answer: "Ok, so I think it is worth keeping pursuing to have the 3D solver
  working".
- Recorded as: phase 3 is not stopped. The PI overrules the recommendation the
  manager had fixed in advance, which is the PI's decision to take. The manager
  reads the answer as option 2 and not as option 3, and said so in reply: "the aim
  is a solver that passes the registered test, not a lower bar". G2.3 is not
  redefined; its two results and the failed G2.4(b) and stencil check stand.
- Not decided by this answer: any compute (the cycle's 32 core-h are not raised;
  30.9 are used); the content of the next cycle; a third evaluation of G2.3 and
  the reference it is taken on; the doublings of the μ grid and of L; a second
  reference altitude; an order above 8; anything of C3 and later; the follow-ups
  by the Monte Carlo; anything about the product table.
- What the manager told the PI comes next: "Nothing that costs core-hours will run
  before you have seen a plan with its budget." Until then, from files that exist:
  1. a description by the manager of the level difference that remains (the
     result files of the two evaluations, the solver states, the twenty runs of
     the reference). It is not a gate and decides nothing; each hypothesis it
     names gets its test written here before the test is run; nothing of it goes
     to an agent of the solver or the skies;
  2. a design note on the altitude treatment by a new agent that is blind to G2.3,
     from G2.4(b) and the stencil check alone (rule on blindness): a treatment
     whose result does not hang on an unconverged reference altitude, its
     convergence gate inside the solver, its cost per site. No solve;
  3. the plan of the cycle for the PI: steps, gates written before the runs, a
     compute envelope, a stop rule.
- Carried into that plan: the reference `c2/mcref_roll/c2roll_cutoff.npz` has been
  compared twice, and the manager knows its residuals per cell and will know more
  after item 1. A third evaluation on the same file is no longer the test the
  first was. The plan says on which reference the next verdict is taken (a new
  Monte Carlo reference, a second site, or the same file with that caveat) and
  what it costs.
- A correction to the report: "for which I have no lead" was said of a tested
  lead. An untested observation was on record since the entry of 2026-11-30 (in
  the band 0.631 to 1 GeV it is the level of the Monte Carlo that looks
  irregular); item 1 starts from it.
- This entry holds results of G2.3 and is closed to the agents of the solver and
  the skies.

**2026-12-01, item 1: the manager's description of the level difference, and the
tests it leads to, written before they are run.**
- What was done. One script, `c2/manager/level/describe_level.py`, on files that
  exist: the two result files of G2.3, the two solver states, the twenty runs of
  the reference, the field-free Monte Carlo of C1 (`c1/mcref2`). Seconds of one
  core; no solve, no table, no Monte Carlo. Output `describe_level.out`, checksums
  in `SHA256SUMS` there. It is not a gate and decides nothing.
- Two facts read in the code first.
  - The kernel set of the solver (`ks_mc_pool2000_L32_losson.npz`) is built from
    the event pools of the Monte Carlo itself (`pools_fix`). Noise of the pools is
    shared by the reference and the solver; C1 measured the pool kernels within
    0.4 to 0.5% of kernels from fresh events. The reading "noise of the pools in
    the reference alone" is dropped.
  - In the Monte Carlo the tally without cutoff, `n`, is filled from one of the
    twelve turned copies of a shower; `s` (with cutoff) and `t` (straight line,
    no cutoff) from all twelve.
- What the description finds (cap of 10 degrees; K = flux with cutoff over flux
  without; "share" = (K_MC - K_s) / (1 - K_MC), the part by which the solver's
  deficit is the larger one; bands listed from 0.1 GeV up).
  1. The altitude variant does not move the level. Share per band, state at
     15 km: +0.3, +0.6, +0.3, +0.4, +3.5 +- 0.6, +1.8, +3.0, +18.3 +- 4.1, +11.9,
     +8.7%; frozen state: the same within 0.1 point. Pulls (K_s - K_MC) / err:
     -1.3 -1.5 -0.9 -0.4 -6.4 -1.6 -1.2 -4.5 -0.8 -0.4.
  2. A small offset of one sign nearly everywhere. Rows cos Z 0.3 to 1, the disc
     0 to 5 degrees and the ring 5 to 10 degrees taken apart (they share no
     entry; frozen state): K_s is below K_MC in every band below 4 GeV in both
     regions (16 of 16), by 0.0004 to 0.008, pulls -0.2 to -3.5. Of the azimuth
     means that carry an error (374 of 400) the mean pull is -0.54 with an rms of
     1.43; 14 are beyond 3, all 14 below.
  3. Two bumps on top of it, in the bands 0.631 to 1 GeV and 2.512 to 3.981 GeV,
     stronger near the horizon and in the ring. Band 0.631 to 1 GeV: share
     +5.6 +- 1.0% in the rows cos Z 0 to 0.3, +1.8 +- 0.6% above; pull -4.4 in
     the ring, -2.2 in the disc. Band 2.512 to 3.981 GeV: +24 +- 7% and
     +12 +- 4%; pull -4.9 in the ring, -1.5 in the disc.
  4. In the band 0.631 to 1 GeV, rows 0 to 0.3, the reference's own flux without
     cutoff is low against the field-free Monte Carlo of C1: `n` / `mcref2` =
     0.944 +- 0.016 (ring 0.933 +- 0.015, disc 0.979 +- 0.045); in the rows 0.3
     to 0.6 and 0.6 to 1: 1.003 +- 0.009 and 0.998 +- 0.007. The solver without
     cutoff in that corner: 1.004 +- 0.012 of `mcref2`, 1.063 +- 0.013 of `n`.
     With cutoff the solver over `s` is 1.017 +- 0.005 in that band, the level
     expected from C1 (about 1.8%). In this corner the two Monte Carlo samples
     differ by 3.5 standard deviations and the solver sides with the one of C1.
  5. The twenty runs show no outlier in K: the spread of the runs equals the
     jackknife error in every band, the largest deviation of a run is 3.0 of its
     standard deviations.
  6. 26 of the 400 azimuth means have no cut entry in any run (K_MC = 1 with
     error 0); the solver's K there is below 1 by up to 0.022. In fits weighted
     by 1 / err^2 the cells with almost no cut entry dominate the two top bands
     (deficit of the solver scaled by 0.59 and 0.11); these two factors are not
     trusted.
  7. No description with few parameters reaches the count needed (4640;
     evaluated 4572; an exactly right solver 4675 +- 22): deficit scaled per band
     4629, K scaled per band 4609, per band and species 4656, per band and row
     4664.
- Hypotheses. None is tested.
  - H1' (replaces H1). In the band 0.631 to 1 GeV near the horizon it is a Monte
    Carlo sample that is off, not the solver: `n` of the reference is low (or
    `mcref2` high) by a fluctuation that the run-to-run error does not cover
    (rare heavy entries), or by an effect of the event roll or of the code state
    between the two. If the entries missing from `n` are mostly those of cut
    primaries, K_MC is high there by the amount of item 3.
  - H3a. The offset of item 2 comes from the energy grid of the boundary term.
    Inside a bin of primary energy (ten per decade) the cut share is averaged
    with the spectrum alone, and the kernels sit at the bin centre. The yield
    rises through the bin, so the part that is cut is the part of low yield, and
    the solver's deficit comes out too large by about beta L^2 r / 12: of order
    0.002 in K (L = 0.23 the bin width in ln E, beta the logarithmic slope of the
    yield, r the response density at the cutoff). Right sign and size; estimated
    by hand, not computed.
  - O1. The means of item 6: a solver that cuts where the Monte Carlo cuts
    nothing, or a Monte Carlo with too few entries for one cut entry to be
    expected.
  - H4 and H5 (the eleven tangent chains set to zero; the cap weights in the
    horizon row) stay as lesser candidates. No test is written for them here.
- Tests registered now. They read files that exist, compare Monte Carlo with
  Monte Carlo, cost seconds of one core, and are run by the manager after the
  commit of this entry. The first reference of C2 (`c2/mcref`, no event roll,
  seeds 9.0e8 to 1.28e9, twenty runs of 5e5 primaries) enters as a third Monte
  Carlo sample. It is not compared with the solver, and its status for G2.3 does
  not change.
  - T1 (`c2/manager/level/t1_mc.py`, output `t1_mc.out`). Per band, for the rows
    cos Z 0 to 0.3 and 0.3 to 1, for the cap of 10 degrees, the disc and the
    ring, summed over species and azimuth, errors from the spread of the runs:
    q1 = n(roll) / s(mcref2); q2 = n(first) / s(mcref2); q3 = n(roll) / n(first);
    q4 = t(roll) / t(mcref2); q5 = t(first) / t(mcref2); q6 = n / t in the two
    references and s / t in `mcref2`; q7 = K(roll) - K(first).
    Reading, fixed now, for 0.631 to 1 GeV, rows 0 to 0.3, cap of 10 degrees:
    (i) q2 within 2 standard deviations of 1 and q3 below 1 by more than 2: the
    shortfall belongs to the roll reference alone. q4 then says where it sits:
    q4 low as well, in the sample of primaries; q4 at 1 with q6 low, in the 3D
    part (the roll, or the one copy that fills `n`).
    (ii) q2 below 1 by more than 2 and q3 within 2 of 1: both runs of C2 are low
    against C1. It is then no fluctuation of one reference; the question moves
    to what changed in the Monte Carlo between the code states, and to why the
    solver follows C1.
    (iii) anything else: not decided at this sample size. H1' stays open, and
    only a new Monte Carlo run can decide it.
    q7 is reported for every band and row group. In the corner of (i), more than
    2 standard deviations above 0 counts for H1', within 1 against it. Caveat
    fixed now: the first reference lacks the roll, whose effect on the level is
    not known, so q7 alone decides nothing.
  - T2 (`c2/manager/level/t2_runs.py`, output `t2_runs.out`), on the per-run
    files of the three samples (with the squared sums per primary).
    (a) `n` (in `mcref2`: `s`) of each run in the corner of T1: mean, spread,
    skewness, largest run. A sample whose largest run stands more than 3.5
    standard deviations of the other runs above their mean, or whose skewness is
    above 1.5, is marked as holding a heavy entry; its mean in the corner is
    then not trusted over the others.
    (b) the effective number of primaries (sum w)^2 / sum w^2 per run in the
    corner, from the squared sums (an upper bound: the sum over cells neglects
    the correlation between the cells of one primary). Below 100 marks heavy
    entries.
    (c) for the 26 means of item 6: the effective number of `n` and the number
    of cut entries expected if the solver's K were right, N_eff (1 - K_s). Below
    3 in a mean: the zero of the Monte Carlo says nothing there. If that holds
    for all 26, O1 is dropped. Above 10 in five means or more: O1 stands as a
    difference of the solver.
    (d) reported without a reading: n(roll) / n(first) on the fine energy grid
    of the run files in the rows 0 to 0.3, to see whether the shortfall follows
    the band edges.
- Not run, because it needs the solver: a test of H3a. It is a convergence gate
  inside the solver (the boundary term on a finer grid of primary energy, or
  with the cut share weighted inside the bin), to be written as a gate before
  its run, with its cost, in the plan that goes to the PI. Said openly: the
  manager proposes this gate knowing the residuals of G2.3. The gate itself uses
  nothing of the reference, and a change of setting would follow from its
  failure alone.
- This entry holds results of G2.3 and is closed to the agents of the solver and
  the skies.

**2026-12-01, a breach of the rule on blindness, found by the manager and
reported to the PI.**
- The design agent of item 2 (the altitude note) stated in its hand-back that
  its starting context held the outcomes of both evaluations of G2.3: the counts
  of the three parts and one line on the misfit. The source is the index of the
  manager's own memory notes (`MEMORY.md`), which the harness loads into every
  agent it starts. The manager wrote results into that index from 2026-11-24 on.
- Who was reached: every agent started after the first result of 2026-11-24.
  That is the agents of the altitude tables and of G2.4(b) (reports E and F) and
  the design agent. The agents of the two evaluations of G2.3 are evaluators and
  are not bound by the rule.
- What was not in the index: no content of the reference, no cell, no threshold
  file, no result file. The three counts needed by G2.3 (4640, 97, 8) were in it
  as well; since when is not reconstructed here (2026-11-24 at the latest).
- What it touches. G2.4(b) was written before the first evaluation, its settings
  were fixed by the manager in the entries of 2026-11-30 (known and on record),
  and it failed; the second evaluation failed. No pass rests on work by an agent
  that was reached. The design note (`c2/solver/DESIGN_NOTE_ALTITUDE.md`) was
  written by an agent that had the outcomes in its context; it states that it
  used none of them and argues from G2.4(b), the stencil check and three checks
  of its own. It is kept with this caveat; whether it is redone by a blind agent
  is put to the PI.
- Repaired the same day: the index holds no result any more; the brief of every
  agent of the solver or the skies now forbids the memory directory.
- This entry names no result and no content of the reference.

**2026-12-01, results of T1 and T2 (run after the commit 9a0d218).**
- Run by the manager on one core, seconds each. Scripts and outputs in
  `c2/manager/level/` (`t1_mc.py`, `t1_mc.out`, `t2_runs.py`, `t2_runs.out`),
  checksums in `SHA256SUMS`. A first run of T2 printed the tallies of part (a)
  divided once too often by the number of primaries (the two references came out
  twice too high against `mcref2`); no statistic of a reading depends on it; the
  first output is kept as `t2_runs_firstrun.out`.
- T1, the corner 0.631 to 1 GeV, rows cos Z 0 to 0.3, cap of 10 degrees (in
  brackets the distance from 1, for q7 from 0, in standard deviations):
  q1 = 0.944 +- 0.016 (-3.5); q2 = 0.971 +- 0.019 (-1.5); q3 = 0.972 +- 0.019
  (-1.5); q4 = 1.021 +- 0.034 (+0.6); q6, roll over `mcref2`: 0.925 +- 0.033
  (-2.3), first over `mcref2`: 0.942 +- 0.033 (-1.7); q7 = +0.0143 +- 0.0073
  (+1.98).
  **Reading: case (iii), not decided at this sample size. q7 lies between the
  two limits and counts neither way. H1' stays open.**
- Reported next to it, without a reading.
  - q7 in the rows 0 to 0.3, per band: +0.2 +0.2 -0.4 -1.0 +2.0 +0.7 +0.0 +1.8
    +1.1 -0.4 standard deviations; the two bands of item 3 are the two largest
    (+0.0143 +- 0.0073 and +0.0154 +- 0.0087). In the rows 0.3 to 1 the band
    0.398 to 0.631 GeV has -0.0051 +- 0.0016 (-3.3). Over the twenty values
    (ten bands, two row groups) chi2 = 32.2: the two references differ somewhat
    more than their errors say. The roll is one possible reason.
- T2.
  - (a) No sample is marked. Skewness of the runs -0.96 (`mcref2`), +0.62
    (first), +0.45 (roll); largest run 1.2, 2.8 and 2.8 standard deviations of
    the others above their mean. Runs below the mean of `mcref2`: 13 of 20
    (first), 17 of 20 (roll).
  - (b) Effective primaries per run in the corner: median 608 (`mcref2`), 302
    (first), 310 (roll); none below 100. The error from the squared sums and the
    run-to-run error agree within 0.79 to 1.11. The errors of the three samples
    in the corner are sound.
  - The three means, 1.000 +- 0.012, 0.971 +- 0.015 and 0.944 +- 0.011, have
    chi2 = 11.9 about their weighted mean 0.970 (2 degrees of freedom). The
    corner was picked as the largest difference among about thirty, so this is
    not a finding by itself.
  - (c) N_eff (1 - K_s) is below 3 in 26 of 26 means (largest 1.8). **Reading:
    O1 is dropped**; the zero of the Monte Carlo says nothing there. Two remarks
    with no reading: these means rest on 14 to 468 effective primaries each over
    the twenty runs, so the reference is thin in the two top bands; and `s` has
    twelve copies of a primary, so the registered number understates the chance
    of seeing a cut entry (the sum over the 26 means is 14.8, on means selected
    for their zero).
  - (d) n(roll) over s(`mcref2`) in the four fine bins of the band: 0.917 +-
    0.028, 0.966 +- 0.041, 0.944 +- 0.044, 0.958 +- 0.056; first: 0.991, 0.988,
    0.969, 0.922. The four bins below (0.398 to 0.631 GeV): roll 0.956, 1.004,
    0.959, 0.982; first 1.063, 0.942, 0.959, 0.964. No edge at the band limits:
    both samples of C2 lie mildly below `mcref2` from 0.4 to 1 GeV near the
    horizon, the roll sample more.
- What follows for the plan.
  - H1' as "the error of the reference is too small" is not supported: no heavy
    entries, sound errors. H1' as "a fluctuation of 3.5 standard deviations, or
    a small difference between code states of the Monte Carlo" is open, and only
    a new Monte Carlo run decides it. The level difference of item 3 also shows
    in the rows 0.3 to 1 (share +1.8 +- 0.6%), where `n` agrees with `mcref2`:
    the reference cannot be the whole of it.
  - A third evaluation of G2.3 needs a new reference in any case (decision entry
    of 2026-12-01). Its `n` is compared with the three samples before it is
    used, and it is made larger where this one is thin (the corner; the two top
    bands).
  - O1 is dropped. H3a is untested and needs the solver.
- This entry holds results of G2.3 and is closed to the agents of the solver and
  the skies.

**2026-12-01, the PI's answer on the plan of the second cycle: stage A released.**
- What the PI was given (message of the manager of 2026-12-01; the plan is kept in
  `c2/manager/diag/plan_cycle2_2026-12-01.md`).
  - The breach of the rule on blindness (entry above), its repair, what it touches.
  - The groundwork. The design of the altitude treatment and its cost: 50 to 125
    core-h per site, perhaps twice that, more than the Monte Carlo reference of a
    site (37 core-h). The level difference and its two candidate causes, neither
    established: the energy grid of the boundary term (testable inside the
    solver), and a corner where the Monte Carlo samples disagree (T1 not decided).
    O1 dropped. The two references of C2 differ somewhat more than their errors
    say. The manager's estimate: removing the level difference alone takes the
    count of (a) from 4572 to about 4610 to 4660, against 4640; the altitude
    treatment is the rest.
  - The plan. Stage A, up to 26 core-h: the test of the energy grid inside the
    solver, the first code of the altitude scheme with its free check, the
    emissivity profile, ground tables on a wider grid (they give the size of the
    basis). Stage B, 55 to 105 core-h, up to twice: the basis solves and the gate
    of the altitude scheme. Stage C, 40 to 75 core-h: a new, larger reference and
    the third evaluation of G2.3 by a new independent agent. In all about 120 to
    200 core-h; C2 stands at about 147 against the plan's 100. Stop rules: a basis
    larger than 30; the altitude scheme does not converge by its own gate;
    G2.3(a) fails a third time.
  - Two questions: release stage A (up to 26 core-h)? Keep the design note with
    its caveat (recommended), or have it redone by a blind agent?
- The PI's answer, in full: "GO ahead".
- How the manager reads it (and tells the PI so): stage A is released with its
  envelope of 26 core-h; the design note is kept with its caveat. Not released:
  stage B, stage C, any solve with the cutoff beyond the two of G2.9, the doublings
  of the μ grid and of L, C3, M above 8.
- Stage A is written as gates in the entry that follows. That entry is open to the
  agent of the solver, who gets it as a copy; it holds nothing of the reference.
  The agent is a new one: its context never held an outcome of G2.3.
- On the limit of G2.9, said openly. The manager fixes it knowing the residuals of
  G2.3. His estimate by hand of the effect (entry of item 1) is about 0.002 in K:
  above the limit chosen (0.001) and below the 0.5% of G2.4 and G2.5. If the
  estimate is right, the choice of the limit decides the outcome. The reasons for
  0.001 do not rest on the reference: (1) the error has one sign in every cell, so
  it does not average out in the sums that G2.3 (b) and (c) test, and a limit made
  for an error cell by cell is not the one to use; (2) 0.001 of the no-cutoff
  quantity is the limit in use since 2026-11-23 for an error made in building the
  deficit; (3) the gate can only move the solver towards the limit of its own
  equations at fine bins, which no reference enters. The comparison with a new
  reference, by an independent agent, stays the test.
- Compute: stage A opens at 0 of 26 core-h.
- This entry holds results of G2.3 and is closed to the agents of the solver and
  the skies.

**2026-12-01, stage A of the second cycle: gates and reports, written before their
runs.** Released by the PI on 2026-12-01 with an envelope of 26 core-h. This entry
holds nothing of the reference of G2.3. The agent of the solver gets it as a copy
(`c2/solver/stageA/GATES_STAGE_A.md`).

**G2.9 Energy grid of the boundary term (gated; an addition).**
- What is tested. The boundary term gives every bin of primary energy (kinetic
  energy per nucleon, ten bins per decade) one cut share, averaged over the bin
  with the primary spectrum alone (`GroupWeights.C`), and the whole bin uses the
  kernels of that bin. Where the cutoff of a line of sight lies inside a bin, the
  error of this is of first order in the bin width. G2.5(a) does not cover it (it
  doubles the azimuthal orders, the μ grid and L).
- The variation. A sequence of levels. Level 0 is the present scheme. Level n + 1
  refines the treatment of primary energy inside a bin against level n (for
  example sub-bins with their own cut shares and with kernels interpolated between
  the bins; the agent names it). Φ_0 is treated alike, or the agent shows that it
  makes no difference to K. The agent's note `c2/solver/stageA/G2.9_variation.md`
  says what the sequence converges to, with which order, and which error it cannot
  show (the grid of the kernels themselves). The variation is fixed here as a
  dated entry from that note, before the first boundary solve of this gate.
- Where. K = Φ_cut / Φ_0 in the 4800 cells of G2.3 (cap of 10°), from the boundary
  of the cap of 10° at the site with h_ref = 0 on grid B, M = 8. Level 0 exists: the
  frozen `caps_M8/cap10_B`. Before the solves, the levels in the straight-ahead
  limit (the path of G2.2) on the 21 directions of G2.2: reported, minutes.
- Pass. Level n is converged if level n + 1 moves the K of no cell by more than
  0.001. Why this limit: the error has one sign in every cell (the cut part of a
  bin is its part of low energy, where the yield is lower), so it does not average
  out in the sums over cells that G2.3 (b) and (c) test, and the 0.5% of G2.4 and
  G2.5, a limit for an error cell by cell, is not the one to use; 0.001 of the
  no-cutoff quantity is the limit already in use for an error made in building the
  deficit (G2.4(b), the check before the solves). Reported next to it: the largest
  move against 0.5% of Φ_cut, and the mean signed move in each energy band.
- What follows. Level 0 converged: PASS, nothing is changed. Level 0 not converged
  and level 1 converged (level 2 against level 1): the gate is FAILED at level 0
  and reported as failed; level 1 becomes the setting of the boundary term, as the
  change that follows from this gate (rule 4); G2.1 and G2.2 are then re-run as
  written and reported; the re-run of G2.3 that rule 4 asks for is not released.
  Neither level converged: FAILED, no setting is changed, back to the PI.
- The no-cutoff flux is not the subject of this gate. If a level moves Φ_0 of a
  cell by more than 0.5%, the agent reports it to the manager before any solve.
- Compute: at most two boundary solves of the cap (about 3.4 core-h each, 20 GB,
  one process at a time) and minutes: 7 core-h.

**G2.10 Column identity (gated; step 1 of `c2/solver/DESIGN_NOTE_ALTITUDE.md`).**
`boundary.column_deficit(X, h)`: the deficit of the column at altitude h above X,
built from the ground tables alone.
- (a) h = 0 returns the table of the node bit for bit.
- (b) The columns at 15 km on the points |x|, |y| ≤ 5° of `sky15/`, rebuilt from
  the ground tables of `sky/`, against the traced tables of `sky15/`, in the
  measure of the stencil check of G2.4(b): every entry within 0.001 of B0.
- (c) A synthetic sky of order m = 1 pointing north gives the analytic phase at a
  displaced point.
- If (b) fails, the agent reports where, and whether the interpolation between
  locations (G2.4(a)) or the identity is the cause. The wide tables are not built
  before (a), (b) and (c) pass or the manager has answered.
- Compute: minutes.

**Emissivity profile in altitude (reported).** One C1 primal with the emissivity
saved (about 13 core-min, 5.4 GB): for each band and ground node, the share of the
emissivity of the line of sight above each node altitude. From it the agent
proposes h_max and the extent and spacing of the wide ground tables in
`c2/solver/stageA/TABLES_PLAN.md`: the share of the emissivity above h_max, the
number of new tables, their cost. Fixed here as a dated entry before the build. A
build that does not fit in 18 core-h goes back to the manager before it starts.

**Wide ground tables (build; cost reported).** In a new directory
`c2/solver/sky_wide/`, with the settings of the tables of `sky/`. No existing table
is touched or rebuilt.

**G2.11 Size of the reduced basis (at the boundary, no solve; reported, with a stop
rule).** Part (0) of the gate that the design note proposes.
- The joint family (shifts, altitudes, and the attachment offsets of 12.5, 25 and
  50 km in six directions), its training members, its held-out members and the
  metric are fixed by the agent in `c2/solver/stageA/G2.11_family.md` before the
  family is built, and entered here as a dated entry.
- r is the smallest rank at which every entry of every held-out member is within
  0.001 of B0. Reported with it: the rank at 0.003, the singular values, the worst
  entry against the rank.
- Stop rule: r > 30 goes to the PI before any solve. r of 30 or less goes to the
  PI as well, with the cost of stage B that follows from it. Stage B is not
  released.
- Compute: about 1 core-h.

**Limits of stage A.** 26 core-h in all, counted with `/usr/bin/time -v` on pinned
cores: G2.9 at most 7, the wide tables at most 18, the rest at most 1. At most 20
cores and 30 GB at any time. No Monte Carlo. No solve with the cutoff other than
the two of G2.9. No table outside `sky_wide/`. Each gate has one script and one
result file (rule 3), and the script refuses to overwrite. What does not fit goes
back to the manager before it is spent.

**2026-12-01, stage A, phase 1: results, G2.10 FAILED on (b), the manager's answers,
and the order of phase 1b, written before its runs.** This entry holds nothing of
the reference of G2.3. The agent of the solver gets it as a copy
(`c2/solver/stageA/GATES_STAGE_A_1b.md`). The agent's report is
`c2/solver/WP_SOLVER_REPORT_G.md` (sha256 4b0f4ced…); its notes are in
`c2/solver/stageA/`. No boundary solve with the cutoff has run. No table has been
built.

**G2.10: FAILED on (b).** Result file `c2/solver/gates/G2.10/G2.10.md` (sha256
4bbff702…), script `gates/g2_10.py` (sha256 299aa23f…), run by the agent.
- (a) PASS. 121 tables, both modes, 332 checks, bit for bit.
- (b) FAIL. Largest entry **0.162 of B0** against 0.001, at the point (−5, 5),
  ground cos Z 0.6, order 6 (sine part), 2.5 to 3.2 GeV, n. The 15 points range
  from 0.078 to 0.162. The rms over the entries is 3.5e-3. Tangent chains: 0.
- (c) PASS. The arrival azimuth agrees with the formulas to 5.9e-11°. The agent
  calls its own check of the phase weak: a displacement moves the phase of order 1
  by nothing to first order. A sharper check on the orders 0 and 2 agrees to
  2.7e-4 of B0.
- The cause, as the gate asks. It is not the identity: 2000 of 2000 sampled states
  of the tables traced at 15 km, traced again as the ground lines that the
  identity names, give the same verdict. It is the interpolation of the tables. A
  node of `sky/` rebuilt at h = 0 from its neighbours differs from its own table
  by up to 0.26 of B0 (2.5° in y) and 0.215 (5° in x). A table holds one drawn
  verdict per sector and rung, so two tables differ entry by entry far above
  0.001.
- After a cap average of 5° (reported): rebuilt against traced 4.1e-2 (rms
  1.5e-3); the control at h = 0, the 2.5° grid against grid A, 2.2e-2 (rms
  9.3e-4); the effect of the altitude itself 8.8e-2 (rms 2.0e-3).
- Reproduced by the manager into `c2/manager/stageA_check/G2.10_rerun/` with the
  present `boundary.py` (sha256 5efab741…; the agent's run used 80fc2afd…, before
  `EnergyLevels` was appended): the same numbers, digit for digit, in (a), (b),
  (b1), (b2), (b3) and (c).
- What it means. The gate is failed and it is not redefined (rule 2). The limit
  did not suit this comparison, and that error is the manager's: he took it from
  the design note ("within 1e-3 of B0"), which is wrong by two orders. 0.001 of B0
  per entry suits two cap averages over the same tables (the stencil check). Two
  table sets interpolated independently cannot meet it. At the level of the cells
  the same interpolation is small: between the grids A and B no cell moved by
  more than 0.392% (G2.4(a)), against 12.63% for the altitude (G2.4(b)). So the
  identity stands and the scheme of the design note is not refuted. Its claims of
  accuracy per entry are refuted.
- **The manager's answer on the wide tables: not yet.** G2.11 reads the rank in
  the same measure per entry. If the granularity of the tables sets that rank, r
  is above 30 whatever the tables, the stop rule sends the matter to the PI, and
  14 to 18 core-h of tables are spent before that is known. Phase 1b (below) looks
  at this on the existing tables first.

**Emissivity profile (reported).** `c2/solver/stageA/emis/`, 12.7 core-min. The
ground intensities equal the stored primal of `caps_M8/cap10_B` bit for bit.
- Share of the emissivity of a line of sight above h, worst case (the horizontal
  line, 2.5 to 4 GeV): 49% above 30 km, 14.9% above 40 km, 3.8% above 50 km, 0.9%
  above 60 km. The 30 to 40 km of the design note is too low.
- The agent proposes h_max = 50 km. With the cap of 10° this gives a disk of
  24.76° about the site. Three plans for the new tables (`TABLES_PLAN.md`, sha256
  c60f7644…): A, 5° × 2.5° everywhere, 162 tables, 22 to 30 core-h; R15, 130
  tables, 16.9 to 21.7; R10 (y every 5° beyond |y| = 10°), 108 tables, 13.6 to
  18.4. A new table costs about 8 core-min, not the 6.4 of the design note: the new
  tables lie mostly north.
- Not fixed yet. h_max = 50 km is the working value. The grid is chosen after
  phase 1b, on a number at the level of the cells (item T3).

**G2.9: the levels in the straight-ahead limit (reported), the flag on Φ_0, the
manager's answer.** Note `G2.9_variation.md` (sha256 99e3d76b…); numbers in
`stageA/g2_9_levels/straight_ahead.md`.
- The agent's sequence. 4^n sub-bins per bin, each with its own cut shares; the
  content of a sub-bin is put on the two neighbouring bins of the kernel set, with
  the weights of a linear interpolation in ln T at the sub-bin's midpoint.
- Straight ahead, 21 directions, Φ_0 alike, per halving of the sub-bin (1 to 2, 2
  to 4, 4 to 8, 8 to 16 sub-bins):
  - largest |dK|: 4.5e-3, 1.0e-3, 3.0e-4, 7.9e-5;
  - mean signed dK: −1.2e-3, +2.7e-4, +6.8e-5, +1.9e-5;
  - largest move of Φ_0: +0.89%, then −0.22%, −0.055%, −0.014%.
  Gate level 1 against 0 (4 sub-bins against 1): 4.0e-3. Level 2 against 1: 3.4e-4.
- The flag (rule of the gate). Φ_0 moves by more than 0.5%: +1.03% at most on the
  C2 cells with 2 sub-bins (270 of 400 cells above 0.5%); about 0.8% and 0.7%
  estimated at the gate's levels.
- **The manager's answer: `PHI0_OK` is not given, and the variation is not fixed
  from this note.** The reasons are the gate text and the agent's own numbers. The
  manager knows the results of G2.3; none of them enters here.
  1. The gate tests the cut share inside a bin. Its text names the mechanism, and
     with it the sign: the cut part of a bin is its low-energy part, where the
     yield is lower, so the present scheme makes the deficit too large and a
     refinement raises K. The first halving lowers K (mean −1.2e-3). Every later
     one raises it (+2.7e-4, +6.8e-5, +1.9e-5), with sizes in the ratio 4. The
     first step is not a member of the sequence that the later ones form. It is
     the step that turns the interpolation of the kernels on.
  2. That interpolation changes the flux with no cutoff at all, by 0.6 to 1%, with
     one sign. The manager's reading, to be tested: a yield that is convex in ln T
     is overestimated by a linear interpolation between the bin nodes. This is an
     error of second order of the interpolation. It is not a refinement of the
     no-cutoff flux, which C1 and G2.2 tested at level 0. In K it cancels only in
     part, because the cut part is the part where the yield is steepest.
  3. With this sequence the outcome "level 0 not converged, level 1 converged"
     would make a setting of a scheme whose own error (the first item of the
     note's list of what it cannot show) may be as large as the effect under
     test, with a sign that is not known.
- What is asked: item T4 of phase 1b. The two boundary solves of G2.9 stay
  unreleased until the variation is fixed here.
- If level 1 becomes the setting, the gate does not say which Φ_cut is reported.
  The agent recommends K of level 1 times the Φ_0 of C1. This is decided together
  with the variation.

**G2.11: the family (note `G2.11_family.md`, sha256 467684d0…).** Training 931
members, held out 228; cap of 10°, altitudes 0 to 50 km, offsets none, 12.5, 25 and
50 km in six directions; a member is a vector of 53 550 entries; r as in the gate.
- Not fixed yet: phase 1b comes first.
- Cost. At 6.3 s per member the family costs 2.0 core-h, against "about 1" in the
  gate. The agent will vectorise the code and measure again before the run.
- Stage B would cost (r + 1) boundary solves of 3.5 core-h each.

**Gaps of the design note found by the agent (on record, for the plan of stage B).**
- A tangent chain has two nodes at each altitude above its tangent height. Their
  attachment points are up to 14° apart at 50 km. One member per (c, φ, h, o) cannot
  hold both. At 15 km above the site, the tangent chains with a tangent height
  below 15 km carry 13.3% of the cap deficit.
- The note's test "a sky linear in the location gives rank 3" holds for pure
  shifts only.
- The cost of a table (above).

**Checks by the manager.**
- The four touched test files, run again (`c2/manager/stageA_check/`): 41 passed.
- G2.10 reproduced (above).
- Files written under `c2/` since stage A opened lie only in `solver/stageA/`,
  `solver/gates/G2.10/`, `solver/scratch/g/`, `solver/logs/`, `solver/pytest_tmp/`
  and the manager's check directory. `sky_wide/` and `caps_G29/` do not exist.
- Working tree: four files changed, with additions only, except the optional
  argument `top_c` of `run_tangents` and the option `--e-sub` of `run_solve3d.py`
  (default: the frozen path). Ten new files.

**Compute.** Phase 1: 0.82 core-h (the agent's `time -v` files), peak 5.4 GB. The
manager's checks: 0.13 core-h at most. Stage A stands at 0.95 of 26 core-h.

**The split of the envelope is changed. The total is not.** "The rest at most 1"
cannot hold phase 1, phase 1b, the family and the checks. New split of the 26
core-h: G2.9 at most 7; the wide tables at most 16; all the rest at most 3. The PI
is told.

**Phase 1b (the order; written before its runs).** At most 1 core-h in all, at most
20 cores and 30 GB. Existing tables only: no table is built, no solve with the
cutoff is run, no Monte Carlo. Before any run of an item, the agent writes what the
item will compute in `c2/solver/stageA/PHASE_1B_PLAN.md`. All of it is reported, not
gated. The gates of stage A are not changed by it: r of G2.11 is read in the
registered measure, and other measures are reported next to it.
- **T1. A measure in units of K that needs no cap solve.** For the difference of
  two cap deficits, an estimate of the move of K in the cells or directions. The
  agent defines it (for instance from the yields per primary bin of the
  straight-ahead limit) and says what it neglects and whether it is an upper bound.
  It is calibrated on the two results on record at the level of the cells: the
  pair of G2.4(a) (grid A against grid B; the solver gave 0.392% at most) and the
  pair of G2.4(b) (h_ref = 0 against 15 km; 12.63% at most, 786 cells above 0.5%).
  Reported: the estimate against the solver for both pairs, the largest move and
  the pattern over rows and bands.
- **T2. A pilot of G2.11 on the tables of `sky/`.** A reduced family that these
  tables can hold (cap radius, altitudes, offsets, training and held-out members:
  fixed in the plan note before it is built). Reported: the singular values; the
  worst held-out entry against the rank in the registered measure (per entry, in
  units of B0) and in the measure of T1; the ranks at 0.001 and 0.003 per entry
  and at 0.001 and 0.005 in K; a control that separates the granularity of the
  tables from the smooth dependence on shift and altitude, if one can be had
  without new tables; what the pilot says about the full family.
- **T3. The outer spacing.** In the measure of T1, the effect of a spacing of 5°
  in y against 2.5° for columns at altitude, emulated on `sky/` by leaving rows
  out. So that R10, R15 and A are chosen on a number.
- **T4. G2.9.**
  - What a kernel of the set is: the yield of a bin with which spectrum inside
    the bin.
  - A sequence in which a bin with no cutoff inside puts exactly its own content
    on its own kernels at every level. Φ_0 is then unchanged by construction, and
    only content next to a cutoff moves between bins. The agent names the
    construction, its order and its limit. Level 0 stays the present scheme.
  - The straight-ahead table for it, next to the present one, with the mean
    signed dK of every step.
  - A number for the error of interpolating the kernels linearly in ln T (for
    instance every bin predicted from its two neighbours, straight ahead).
  - The note `G2.9_variation.md` revised; the first version is kept beside it.
- **T5. Tangent chains.** Half a page: what an attachment by branch needs in
  stage B, and what it adds to the cost.
- Code that the later runs need (the family vectorised, the rectilinear grid) may
  be written and tested. The family of G2.11 is not built.
- Hand-back: `c2/solver/WP_SOLVER_REPORT_H.md`, then the agent stops.

**2026-12-01, stage A, phase 1b: results; the variation of G2.9 fixed before its
first boundary solve; what goes to the PI; the order of phase 1c, written before
its runs.** This entry holds nothing of the reference of G2.3. The agent of the
solver gets it as a copy (`c2/solver/stageA/GATES_STAGE_A_1c.md`). The agent's
report is `c2/solver/WP_SOLVER_REPORT_H.md` (sha256 7840fa5e…); its plan note,
with two corrections and one addition appended with their reasons, is
`stageA/PHASE_1B_PLAN.md` (391ab2ed…). No table has been built. No boundary solve
with the cutoff has run. All of phase 1b is reported, not gated.

**T1. A measure in units of K without a cap solve: it fails its calibration.**
`stageA/t1/t1_calib.md` (6f900340…). The measure follows a cell's own line only
(straight-ahead yields per primary bin).
- Pair of G2.4(a), grid A against grid B: estimate 0.876% at most, 170 cells above
  0.5%; the solver gave 0.392% and no cell. High by a factor of 2.2.
- Pair of G2.4(b), h_ref = 15 km against 0: estimate 1.47% at most; the solver gave
  12.63%. Low by a factor of 8.6, and no pattern in common (correlation 0.03 over
  the rows below cos Z 0.5).
- Why. On a cell's own line the column at 15 km is the same physical line as at
  the ground. The move of G2.4(b) is carried by the other lines. A straight-ahead
  measure cannot see it.
- The agent did not tune it. What is left of it: a rough upper estimate (about
  twice too high) for two deficits with the same attachment. It is not used for
  altitude or offset differences.

**T2. Pilot of G2.11 on the tables of `sky/`** (`stageA/pilot/t2.json`,
3869f9fa…). Reduced family: cap of 2°, altitudes 0 to 12 km, offsets of 25 km; 630
training members, 303 held out; the vector of the registered measure. The
entries are those of the held-out members, in units of B0; "(T1)" is the
measure of T1.

| quantity | raw tables | control (smoothed tables) |
|---|---|---|
| worst entry at r = 10, 20, 30 | 2.2e-2, 1.6e-2, 1.2e-2 | 4.0e-3, 8.4e-4, 3.8e-4 |
| the same at r = 50, 100, 200 | 9.1e-3, 8.7e-3, 5.8e-3 | 1.9e-4, 7.0e-5, 3.0e-5 |
| r at 0.001 / 0.003 per entry | none up to 200 / none | 19 / 13 |
| worst \|dK\| (T1), r = 20, 41, 100 | 1.0e-2, 4.7e-3, 2.9e-3 | 2.6e-4, 8.7e-5, 2.9e-5 |

- The agent's reading. With the raw tables a floor of about 6e-3 of B0 per entry
  stays at any rank: the one-draw granularity. For the full family (cap of 10°) it
  estimates the floor at about 1.5e-3, from the fall between the caps of 0 and 5°
  in G2.10. That is above 0.001. So r in the registered measure would be set by
  the granularity and come out above 30.
- The manager's caveat. The control fits a cubic in (x, y) to every entry. That
  removes the granularity, and it also removes any real structure sharper than a
  cubic over 20°: a cutoff edge that moves with the location is such a structure.
  The 19 and 13 of the control are therefore a lower bound of the smooth rank. The
  pilot does not give its size. Between the control and the raw tables the true
  rank at the level of the cells is open. Phase 1c asks for a control that does
  not smooth (item C2).
- G2.11 is not changed. Its text sends r to the PI in every case, with the cost
  of stage B. What changes is what the PI is told before the tables are paid for:
  the registered r is expected above 30 for a reason that is not the cost of stage
  B, and the size of stage B will have to be read from the rank at 0.003 and from
  the curve, which the gate already reports.

**T3. The outer spacing** (`stageA/pilot/t3.json`, `t3_cap10.json`). Measure of
T1, used as a ratio between pairs of the same kind (where it is high by about 2).
- Cap of 10°, h = 0: 5° against 2.5° in y moves cells by 3.46% in that measure,
  3.95 times the pair of G2.4(a) (0.88% in the same measure, 0.392% in the solver).
  On the scale of the cells: about 1.5% for a column that reads the 5° rows only.
  5° against 2.5° in x: 0.56 times the pair of G2.4(a), about 0.2%.
- The manager's estimate of the weight of the coarse rows. A cap of 10° whose
  centre is moved north or south by α(0, h) has this share of its area beyond
  |y| = 10° (plan R10) and beyond |y| = 15° (plan R15):

  | h (km) | α | R10 | R15 |
  |---|---|---|---|
  | 6 | 2.5° | 7% | 0 |
  | 15 | 3.9° | 14% | 0 |
  | 25 | 5.1° | 20% | 0 |
  | 30 | 5.6° | 23% | 0.8% |
  | 40 | 6.4° | 28% | 3% |
  | 50 | 7.2° | 32% | 6% |

  With about 1.5% on the coarse rows, R10 leaves about 0.3% in the cells of the
  horizon to the north and south: at the level of the 0.5% of G2.4. R15 leaves
  less than 0.1% on the ground lines. For the tangent chains (centre moved by up to
  2α) R15 has 9 to 46% of the cap on coarse rows above 15 km.
- R10 fits the 16 core-h of the tables (13.6 to 18.4). R15 does not (16.9 to
  21.7). Plan A does not (22 to 30). The choice goes to the PI with the envelope.

**T4. G2.9** (`stageA/g2_9_v2/g2_9_v2_sa.md`, 4d352b05…; note
`stageA/G2.9_variation_v2.md`, d706c2ee…).
- A kernel of the set is a point value at the log-centre of its bin, in both
  kernel sets (the turn-on bin excepted). It is not a bin mean.
- The first halving of the first sequence, in two parts (straight ahead, 21
  directions): the interpolation of the kernels switched on with the shares of
  level 0 kept: mean dK −1.85e-3, Φ_0 +0.89%; the cut shares refined: mean dK
  +6.4e-4, Φ_0 unchanged. The two add to the −1.21e-3 of phase 1. The manager's
  reading of the entry above is confirmed. The agent withdraws its sentence that
  the first step had the sign of the gate text.
- The error of the linear interpolation, each bin predicted from its two
  neighbours and weighted by its share of the flux of a band: +7% at 0.1 GeV
  rising to about +50% at 10 GeV, positive in every bin with a weight. The yields are
  convex in ln T.
- The new sequence, straight ahead: level 1 against 0 moves K by up to 3.6e-3
  (mean +9.1e-4; +1.5e-3 below 1 GeV); level 2 against 1 by up to 1.5e-4 (mean
  −1.2e-5); Φ_0 moves by 1.5e-16 of b0.
- Two constructions now agree on the size of the error of level 0: the refined
  shares of the first sequence, summed over its steps, give about +1.0e-3 in the
  mean; the moments give +9.1e-4.

**T5. Tangent chains.** An attachment by branch needs no further solve for a given
basis. It needs the layers resolved by branch and the members in both conventions,
which raises the rank by a few to 10 (the agent's estimate), each rank one solve
of 3.5 core-h. If the convention of the tables is kept, the agent estimates 1 to 2%
in the rows of the horizon.

**Checks by the manager.**
- Working tree against the checkpoint 06a94fa: 315 lines added, one changed (the
  signature of `EnergyLevels`, a new keyword whose default is the old path). Five
  new scripts in `gates/`. `run_solve3d.py`, `assemble3d.py` and `solver3d.py`
  untouched.
- `test_boundary.py`, `test_family.py`, `test_assemble3d.py`, `gates/test_g2_9.py`
  run again (`c2/manager/stageA_check/pytest_manager_1b.log`): 48 passed.
- `EnergyMoments` read: order 0 returns the weights of `GroupWeights`; the deficit
  is not clipped, as a linear scheme needs.

**Compute.** Phase 1b: 0.85 core-h (the agent's `time -v` files), peak 3.9 GB. The
manager's check: 0.08. Stage A stands at 1.88 of 26 core-h.

**2026-12-01. G2.9: the variation, fixed here before the first boundary solve of
the gate.**
- The sequence: moments about the content centroid (`boundary.EnergyMoments`;
  `boundary.py` sha256 548acbcb…). With u = ln T, inside bin k the yield of a
  nucleon is taken as
  G(u) = G_k + g_k (u − ū_k) + ½ c_k [(u − u_k)² − ⟨(u − u_k)²⟩_k].
  u_k is the node of the bin, ū_k the centroid of the whole content of the bin,
  ⟨⟩_k the mean over that content, g_k and c_k the central first and second
  differences of the kernels of the bins k − 1, k and k + 1.
- Level 0: g = c = 0. This is the present scheme and the frozen
  `caps_M8/cap10_B`. Level 1: g. Level 2: g and c. No level above 2 is defined.
- The two boundary solves of the gate are level 1 and level 2 on the state of
  `cap10_B`, with nothing else changed (grid B, h_ref = 0, M = 8, the same kernel
  set, tables and cap).
- Φ_0. A bin with no cutoff inside and a bin that is cut in full put exactly their
  own content on their own kernels at every level. The boundary with no cutoff is
  unchanged (measured: 1.5e-16 of b0). The gate script checks that the primal of
  each solve equals the frozen primal bit for bit and stops if it does not. The
  flag on Φ_0 cannot arise, and Φ_cut of a level is the solve's own.
- Reading. K in the 4800 cells. Level 0 is converged if level 1 moves no K by
  more than the limit; level 1 is converged if level 2 moves no K by more than
  the limit. What follows is as the gate says.
- What the sequence cannot show: the kernel grid itself (point values at the bin
  centres; their differences carry the error of the grid and the noise of the
  pools); the offset between centroid and node, common to cut and uncut content;
  the rigidity resolution of the tables; the other grids.
- The first sequence (`G2.9_variation.md`) is on record and is not used: its
  first step tests the interpolation of the kernels, not the cut share.
- The manager knows the results of G2.3. None of them enters this choice: it
  rests on the gate text (the mechanism and its sign; Φ_0 is not the subject of
  the gate) and on the agent's decomposition.
- **The limit, and why the solves wait.** The registered limit is 0.001. The
  manager set it knowing the results of G2.3, said so (entry of the PI's answer),
  named 0.5% as the alternative and told the PI that no solve runs before the PI
  has answered. Since then the straight-ahead numbers exist: 3.6e-3 for level 1
  against 0, 1.5e-4 for level 2 against 1. With 0.001 the expected outcome is
  "FAILED at level 0, level 1 becomes the setting". With 0.5% it is PASS, and
  nothing changes. The choice of the limit now decides the expected outcome, so
  it is put to the PI again with these numbers. The registered 0.001 stands
  unless the PI changes it. The solves do not start before the answer.

**The split of the envelope.** Total 26 core-h, unchanged. G2.9 at most 7.5 (two
solves projected at 6.96); all the rest at most 3.5; the wide tables at most 15,
which only R10 may fit. The tables wait for the PI.

**To the PI.**
1. The limit of G2.9 (above).
2. The tables. R15 with the envelope of stage A raised (about 22 core-h for the
   tables), R10 inside the envelope with about 0.3% left in the horizon cells
   north and south, or plan A (up to 30 core-h).
3. G2.11. The registered r is expected above 30 because of the granularity of
   the tables. The gate stays as written. The size of stage B is then read from
   the rank at 0.003 and the curve, and the truncation gets a gate of its own at
   the level of the cells in the plan of stage B. The pilot does not bound the
   rank from above: stage B may cost more than the 55 to 105 core-h of the plan,
   and the tangent chains add to it.

**Phase 1c (the order; written before its runs).** At most 0.7 core-h in all, at
most 20 cores and 30 GB. Existing tables only: no table is built, no boundary
solve with the cutoff is run, no Monte Carlo. Reported, not gated. Before the run
of an item the agent writes what it will compute in
`c2/solver/stageA/PHASE_1C_PLAN.md`.
- **C1. The code of the two solves of G2.9, not the solves.** `run_solve3d.py`
  with an option for the level of the moments (default: the frozen path, bit for
  bit); `g2_9.py` reading the levels 0, 1, 2 as fixed above, with the check of the
  primal and with the limit quoted from the gate; `run_caps_G29.sh` for the levels
  1 and 2 into `c2/solver/caps_G29/`, one process at a time on four cores, with a
  stop if the primal differs and a guard at 7.5 core-h; tests. A dry run that
  builds the two boundaries of `cap10_B` without solving and reports their largest
  move against level 0 is allowed. The manager starts the driver on a committed
  tree.
- **C2. The floor against the cap radius, and a control that does not smooth.**
  The pilot of T2 repeated for larger caps that `sky/` can hold (the agent fixes
  radii, altitudes and members in the plan note), raw tables: the worst held-out
  entry against the rank and the floor. And, if the tables allow it, a control
  from two independent table sets of the same spacing (the two interleaved sets
  of rows of `sky/`): members of one set projected on the basis of the other,
  which separates the granularity from the smooth part without a fit. Reported
  with what it implies for the cap of 10°: the floor, the rank at 0.003, and the
  range of the rank that the pilot allows.
- **C3. Tangent chains.** The pilot of T2 with the members in both branch
  conventions: by how much the rank grows.
- **C4.** The time per member of the vectorised family at the settings of
  `G2.11_family.md`; the rectilinear grid of the wide tables with its test.
- Hand-back: `c2/solver/WP_SOLVER_REPORT_I.md`, then the agent stops.

**2026-12-01, stage A, phase 1c: results; the code of the two solves of G2.9
checked, no solve run; the order of phase 1d, written before its runs.** This
entry holds nothing of the reference of G2.3. The agent of the solver gets it as a
copy (`c2/solver/stageA/GATES_STAGE_A_1d.md`). The agent's report is
`c2/solver/WP_SOLVER_REPORT_I.md` (sha256 c36f55d8…); its plan note, with one
correction, one addition and one stop appended with their reasons, is
`stageA/PHASE_1C_PLAN.md` (ea98880a…). No table has been built. No boundary solve
with the cutoff has run. All of phase 1c is reported, not gated.

**C1. The code of the two solves of G2.9.**
- `gates/run_solve3d.py run --e-moments N` (931c81c2…). No option and N = 0 run
  the frozen path. N = 1 and 2 take the deficit of `EnergyMoments(N)` on the
  chains, without clipping. The primal is not touched.
- `gates/g2_9.py` (5edb9b51…). Levels 0, 1, 2 as fixed above; level 0 is the
  frozen `caps_M8/cap10_B`. It stops unless the primal of every file of the levels
  1 and 2 equals the frozen primal bit for bit. The limit is one constant, 0.001,
  and the script refuses to run if its sentence is not in the gate text. One
  result file, never overwritten. Next to the verdict it gives, per step, the
  largest |dK|, the mean signed dK and the cells above 0.001 and above 0.005.
- `gates/run_caps_G29.sh` (190da6d7…). The levels 1 and 2 into
  `c2/solver/caps_G29/`, one process at a time on four cores, a stop if a primal
  differs, a guard at 7.5 core-h, then the gate script. Its solve command is that
  of `run_caps_M8.sh` for `cap10_B` with the option added (compared by the
  manager).
- Dry run: the two boundaries built, not solved. In units of B0 per entry: level
  1 against 0 moves the deficit by 6.6e-2 at most, mean signed −6.6e-4 (less
  deficit); level 2 against 1 by 1.6e-2 at most, mean +3e-6.
- At the levels 1 and 2 the deficit of an entry lies between −0.063 and 1.028 of
  B0. The scheme is linear and moves content across a bin edge; nothing is
  clipped. This belongs to the sequence as fixed. What it does to K is what the
  gate measures.
- Not started. The solves wait for the PI's answer on the limit (entry above).

**C2. The floor against the cap radius, and a control without a fit**
(`stageA/pilot1c/c2_analyse.json`, 425c2c10…; `c2_quad.json`, 9b6e0569…).
- A family at low altitude: h up to 3 km, horizontal offsets up to 25 km, 260
  training members and 72 held out, grid A, raw tables, 128 cap points. There is
  no floor. Worst held-out entry at r = 200: 1.3e-5, 2.3e-5, 4.8e-5 of B0 for the
  caps of 2°, 4°, 6°. r at 0.003: 9, 6, 6. r at 0.001: 20, 15, 12.
- The control. The same members on two disjoint table sets of the same spacing
  (grid A, and the rows of grid B that are not in A) differ by up to 0.13 of B0
  per entry. The basis of one set leaves 0.09 to 0.12 of the members of the other,
  at every rank up to 200.
- A subset of the family of T2 with 32 and with 128 cap points keeps its floor
  (8.7e-3 and 9.8e-3 at r = 150). The floor of T2 is not the quadrature.
- The agent's reading, which the manager shares. The granularity is a fixed
  pattern of a table set. It is a matter of accuracy, the one of G2.10(b). It makes
  no floor while the columns stay within a few table cells. The floor of T2 comes
  with the range of the family (altitudes to 12 km, offsets along the line).
- The manager's reading, to be tested. A member is linear in the tables. The
  singular values of the low-altitude family reach rounding (4e-16) by r = 200,
  with 260 members: the family lies in a space that the tables under its
  columns span. The more tables a family sweeps, the more of each table's own
  pattern its basis must hold. If so, the rank of the full family per entry counts
  table patterns. It is not the size of the smooth dependence, which is what
  stage B needs.
- For the cap of 10° the pilots give no bound: r at 0.003 lies between about 6
  and more than 200 (the agent's estimate).

**C3. Tangent chains in both conventions: not done.** The code is written and
tested (`family.column_many(tangent=)`). The pilot cost twice its plan and the
agent stopped it after 10.8 core-min to keep the envelope. The growth of the rank
is not known. No gate of stage A needs it. It is put off to the plan of stage B.

**C4.** The vectorised family takes 1.12 core-s per member at the settings of
`G2.11_family.md`: about 0.36 core-h for its 1159 members (estimate).
`family.RectGrid` is written with its tests. On the axes of grid A it agrees with
`LocationGrid` to rounding (1e-12), not bit for bit (correction 1 of the plan
note). `LocationGrid` stays the path of everything on `sky/`.

**Checks by the manager.**
- Working tree against 4494ae2: six files changed, one new (`gates/pilot_1c.py`).
  `boundary.py` is unchanged (548acbcb…, the hash of the fixed variation).
  `assemble3d.py` and `solver3d.py` are untouched.
- The change of `run_solve3d.py`, the gate script and the driver read in full.
- `test_boundary.py`, `test_family.py`, `test_assemble3d.py`, `gates/test_g2_9.py`
  run again (`c2/manager/stageA_check/pytest_manager_1c.log`): 55 passed.
- `caps_G29/` and `sky_wide/` do not exist.

**Compute.** Phase 1c: 0.69 core-h (the agent's `time -v` files), peak 0.9 GB. The
manager's check: 0.09. Stage A stands at 2.66 of 26 core-h, all of it in "the
rest" (at most 3.5). The split is unchanged.

**Phase 1d (the order; written before its runs).** At most 0.25 core-h in all, at
most 20 cores and 30 GB. Existing tables only: no table is built, no boundary
solve with the cutoff is run, no Monte Carlo. Reported, not gated. G2.11 is not
changed by it. Before the run of an item the agent writes what it will compute in
`c2/solver/stageA/PHASE_1D_PLAN.md`.
- **D1. The cause of the floor of T2.** The family of T2 (cap of 2°, the 2.5°
  grid, raw tables) twice: with the altitudes to 12 km and without the offsets
  along the line; with the altitudes to 3 km and with them. Reported: the worst
  held-out entry against the rank, r at 0.003 and at 0.001, the singular values.
- **D2. A scaled analog of the full family.** On `sky/`, a family in which the
  largest displacement of a column, in units of the cap radius, is that of the
  family of `G2.11_family.md` (about 14.3° for 10°), with every kind of offset
  present and scaled alike, and the reach inside the tables. The agent fixes the
  cap radius (as large as the tables allow), the altitudes and the members in the
  plan note. It says where the analog is harder and where it is easier than the
  full family: the table spacing in units of the cap, the granularity left after
  the cap average, the number of tables swept. Reported: as D1, and the worst
  |dK| against the rank in the measure of T1 (as in T2), with r at 0.005 and at
  0.001 in K.
- **D3. The manager's reading, tested.** For the families of D1 and D2 and the
  low-altitude family of C2: the number of tables that carry weight in a member
  of the family, next to the rank at which the singular values reach rounding,
  if they do, and next to r at 0.003.
- What this implies for the full family, as an estimate marked as such.
- If the envelope does not hold all of it: D2, then D1, then D3.
- Hand-back: `c2/solver/WP_SOLVER_REPORT_J.md`, then the agent stops.

**2026-12-01, stage A, phase 1d: results; the manager's reading of phase 1c is not
supported; the wide tables are put on hold; the order of phase 1e, written before
its runs.** This entry holds nothing of the reference of G2.3. The agent of the
solver gets it as a copy (`c2/solver/stageA/GATES_STAGE_A_1e.md`). The agent's
report is `c2/solver/WP_SOLVER_REPORT_J.md` (sha256 7874b148…); its plan note is
`stageA/PHASE_1D_PLAN.md` (803f7f06…; nothing was appended). No table has been
built. No boundary solve with the cutoff has run. All of phase 1d is reported, not
gated.

**The limit of the order was passed.** Phase 1d used 0.277 core-h against "at most
0.25" (995 core-s in the agent's `time -v` files, summed by the manager). The
members cost more than planned, because the count of the tables and the measure
of T1 ran in the same process. The agent says so first in its report. It did not
come back before the limit was passed, as the limits of stage A ask. The use
stays inside "the rest" of the split.

**D1. The cause of the floor of T2: the range in altitude.** Cap of 2°, the 2.5°
grid, raw tables, 32 cap points. (i) is the family of T2 with the altitudes to 12
km and without the offsets along the line. (ii) has the altitudes to 3 km and
those offsets. Members: training / held out. Worst held-out entry in units of B0.
"none": no rank up to 200.

| family | members | worst entry, r = 10, 30, 100, 200 | r at 0.003 / 0.001 |
|---|---|---|---|
| (i) | 475 / 216 | 1.7e-2, 1.2e-2, 7.9e-3, 6.6e-3 | none / none |
| (ii) | 606 / 282 | 3.9e-3, 1.7e-3, 1.3e-4, 3.5e-5 | 24 / 32 |
| T2 | 630 / 303 | 2.2e-2, 1.2e-2, 8.7e-3, 5.8e-3 | none / none |

- The altitude to 12 km moves the columns by up to 3.5° (1.4 cells of the grid,
  1.75 cap radii). It makes the floor.
- The offsets along the line raise the rank at low altitude (24 at 0.003, against
  the 9 of C2). They leave no floor.

**D2. A scaled analog of the full family.** Cap of 4°, the 2.5° grid, raw tables.
Angles times 0.4, altitudes times 0.16: training altitudes 0 to 8 km, held out
2.4 and 5.6 km; offsets of 10 km in training and of 5, 10 and 20 km held out, in
the six directions. The largest move of a column is 1.43 cap radii, as in the
family of `G2.11_family.md`. 894 training members, 225 held out. Rows: the
worst held-out entry in units of B0; the worst |dK| in the measure of T1; the
singular values.

| r | 10 | 20 | 30 | 50 | 72 | 100 | 150 | 200 |
|---|---|---|---|---|---|---|---|---|
| entry | 1.2e-2 | 1.0e-2 | 9.0e-3 | 5.4e-3 | 2.8e-3 | 2.2e-3 | 2.1e-3 | 1.8e-3 |
| \|dK\| (T1) | 6.4e-3 | 6.1e-3 | 5.0e-3 | 2.2e-3 | 1.0e-3 | 9.5e-4 | 9.0e-4 | 5.5e-4 |
| s_r / s_0 | 1.8e-3 | 3.7e-4 | 1.5e-4 | 4.8e-5 | 2.4e-5 | 1.3e-5 | 4.8e-6 | 2.2e-6 |

- r at 0.003: 72. At 0.001: no rank up to 200.
- In the measure of T1: r = 31 at 0.005 in K, 74 at 0.001. That measure failed its
  calibration (phase 1b): about twice too high for a pair with the same
  attachment, 8.6 times too low for the pair in altitude. It is not a reading of
  the cells.
- Against the full family the analog is harder in one respect (a table spacing of
  0.63 cap radii, against 0.5 in x and 0.25 in y) and easier in another (about a
  third of the table cells swept). The agent cannot say which wins.

**D3. The manager's reading of phase 1c is not supported.**
- In every family the singular values reach rounding at the number of distinct
  members: 200 of 260 in C2 (60 are copies at h = 0, where c and φ do not matter),
  385 of 475, 510 of 606, 798 of 894. The families have full rank. That the
  values of C2 "reach rounding by r = 200" said nothing about the tables. The
  manager misread it.
- The rank at 0.003 does not grow with the number of tables under a member. In C2
  the tables per member go from 11 to 28 (caps of 2°, 4°, 6°) while r falls from
  9 to 6.
- A member is linear in the tables, but with weights that differ per line node
  and sector. The number of tables does not bound the span.
- What the numbers support (the agent). A floor appears when the columns move
  across table cells by about a cap radius or more. It is higher where the cells
  are coarse in units of the cap. (i): a move of 1.75 radii, a spacing of 1.25
  radii, a floor of 6.5e-3. D2: 1.43, 0.63, 1.75e-3. C2: 0.9 or less, 5e-5.

**What it means for G2.11 and for stage B (estimates, marked as such).**
- The agent's estimate for the full family: r at 0.003 of order 50 to 150; the
  registered r (0.001) above 200. The stop rule of G2.11 (r above 30) is then
  expected to fire, with any of the three plans of tables.
- Stage B at such a rank: 50 to 150 boundary solves, 180 to 530 core-h, against
  55 to 105 in the design note.
- G2.11 is not changed. It is not run yet (below).
- What is not known: the rank that the cells need. The limit of G2.11 is per
  entry, 0.001 of B0. The same members on two disjoint table sets differ by up to
  0.13 of B0 per entry (phase 1c). At the level of the cells, the grids A and B (B
  adds as many tables again, each with its own draw) moved no cell by more than
  0.392% (G2.4(a)). The residual that a basis leaves is in part this pattern. No
  measure on record reads its effect on the cells without a solve.

**The manager's decisions.**
- The wide tables are not built for now. The pilots say that G2.11 ends at its
  stop rule whatever the plan of tables. And if the scheme is revised in what a
  table must hold (draws per entry, spacing), tables built now would be built
  twice. The question to the PI on raising stage A to about 33 core-h for the plan
  R15 is withdrawn until the revision is in.
- The two solves of G2.9 are not touched by this. They wait for the PI's answer on
  the limit.
- The PI is told the cost of stage B by the registered measure, and that a
  revision on paper comes first.

**Checks by the manager.**
- Working tree against 3b2f9da: `family.py` changed (2e13e29e…; an optional
  argument `table_w`, the default path unchanged); `gates/pilot_1d.py` new
  (ed2bb0e4…). `boundary.py`, `run_solve3d.py`, `g2_9.py` and the driver have the
  hashes of the entry above.
- `test_family.py` run again (`c2/manager/stageA_check/pytest_manager_1d.log`):
  10 passed.
- The numbers of D1, D2 and D3 in the result files of `stageA/pilot1d/` agree with
  the report.
- `caps_G29/` and `sky_wide/` do not exist.

**Compute.** Phase 1d: 0.277 core-h, peak 2.3 GB. Stage A stands at 2.94 of 26
core-h, all of it in "the rest" (at most 3.5). Of the 0.56 left there, the family
of G2.11 would take about 0.36. The split is unchanged.

**Phase 1e (the order; written before its runs): a revision of the altitude
scheme, on paper.** One note, `c2/solver/stageA/ALTITUDE_REVISION.md`, four pages
at most. At most 0.15 core-h for checks on existing files, with a guard that
stops a run before the limit is passed. No run is required. No table is built,
no boundary solve with the cutoff is run, no Monte Carlo. The note is a proposal
to the manager and the PI. Nothing in it is released by being written.
- **N1. What the cells need.** Does a limit per entry bound the move of K, and
  with what factor? How far above the need of the cells is 0.001 of B0 per entry,
  for tables with one draw? A criterion at the level of the cells for the size of
  the basis: its text, the solves it takes, their number. One candidate to judge:
  the members are added in the order of their singular values, and the move of
  the cells per added solve is the gate.
- **N2. Pattern or smooth dependence.** Which part of the residual after rank r is
  the one-draw pattern of the tables, and which part is a dependence on shift and
  altitude that the basis misses? A way to tell them apart on existing tables
  (for instance the same family on two disjoint table sets), with its result if
  it fits the envelope.
- **N3. Ways to a smaller basis.** For each: what it assumes, what it costs in
  tables and solves, how it would be tested. At least: a truncation at a rank
  fixed by the cells; tables with less pattern per entry (more draws, and what a
  draw costs); a cap weight or an interpolation between tables that varies more
  smoothly with the shift; fewer parameters in the family (which of c, φ, h and
  the offsets the cells feel); a scheme without a basis.
- **N4. A recommendation.** The scheme. The tables it needs, and whether the plans
  R10 and R15 with one draw remain the right input. Proposals for the texts of
  its gates. The cost of stage B with its range, and what sets the range. The
  smallest compute that would narrow the range, and what its result would decide.
- What cannot be shown on paper is said as such.
- Hand-back: the note and a short final message, then the agent stops.

**2026-12-01, stage A, phase 1e: the revision of the altitude scheme on paper;
G2.11b written before its run; the order of phase 1f.** This entry holds nothing
of the reference of G2.3. The agent of the solver gets it as a copy
(`c2/solver/stageA/GATES_STAGE_A_1f.md`). The note is
`c2/solver/stageA/ALTITUDE_REVISION.md` (sha256 477a753a…). It is a proposal.
Nothing in it is released. No table has been built. No boundary solve with the
cutoff has run. No source was changed.

**What the note says.**
- The basis stays (scheme D of the design note). Its size should be fixed by the
  cells, not by 0.001 of B0 per entry.
- A limit per entry does bound K, loosely: the map from the boundary to the flux
  is linear and positive, 17 orders can line up, so entries within ε give
  |ΔK| ≤ 17 ε.
- Two ratios on record, largest move of a cell per largest entry: 0.20 for grid A
  against grid B at the cap of 10° (largest entry 1.92e-2, rms 1.1e-3, measured
  now without a solve; 0.392% in the cells, G2.4(a)); 0.55 for h_ref = 15 km
  against 0 (0.23; 12.6%, G2.4(b)). With them 0.001 per entry is 0.02 to 0.06% of
  a cell, and the 0.5% of G2.4 is an entry of 0.009 to 0.025.
- The two-set test (measured now). A lighter analog (cap of 3.5°, scale 0.35,
  grid A; 4 azimuths; held out: one cos Z, 76 members) built on the two disjoint
  table sets A0 and A1 of phase 1c, each with its own basis. For a held-out
  member the residuals R0 and R1 after rank r have a common part (R0 + R1)/2, a
  dependence both bases miss, and a half difference, the pattern of the tables.
  The rows give the worst entry of R0, of the common part and of the half
  difference, in units of B0, and the correlation of R0 and R1.

| r | 3 | 6 | 10 | 15 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|---|---|---|
| entry, A0 | 1.8e-2 | 1.8e-2 | 4.7e-3 | 2.1e-3 | 1.9e-3 | 1.1e-3 | 5.4e-4 | 3.1e-4 |
| common | 1.8e-2 | 1.7e-2 | 4.0e-3 | 2.8e-3 | 2.2e-3 | 8.8e-4 | 4.7e-4 | 1.6e-4 |
| half diff. | 6.1e-3 | 5.0e-3 | 2.8e-3 | 2.0e-3 | 1.3e-3 | 9.6e-4 | 5.4e-4 | 2.0e-4 |
| correlation | 0.76 | 0.68 | 0.44 | 0.17 | 0.41 | 0.04 | 0.01 | −0.02 |

- The agent's reading. Up to r of about 20 the residual is mostly common. From
  about 30 on the two residuals are uncorrelated: what is left is pattern. The
  smooth rank of this analog is 25 to 30. Its estimate at full scale: 20 to 45.
- More draws per table would not make the basis that the cells need smaller. The
  plan R10 with one draw stays its input; R15 only for the 0.3% that the coarse
  outer rows of R10 leave in the horizon cells north and south.
- Proposed gates: G2.11b (the smooth rank, on two table sets, no solve); G2.11c
  (modes 1 to r_s + 5 solved; pass if the cells at r_s and at r_s + 5 differ by
  at most 0.1%; two more blocks of 5 at most, then the PI); G2.11 run as written
  and reported, its r expected above 30.
- Its cost of stage B, an estimate: tables 13.6 to 18.4; (r_s + 6) solves of 3.48
  core-h, 90 to 177 for r_s of 20 to 45; one or two blocks more, 17 to 35;
  in all about 105 to 200 core-h (230 with both blocks). Tangent chains by
  branch: 10 to 35 more. Against 180 to 530 by the registered measure.
- What it cannot show, in the agent's words: that the modes converge in the cells
  in the order of their singular values; that the ratio 0.2 holds for the
  residual of a basis; the smooth rank at full scale; whether a smoothing of the
  tables is admissible; the tangent chains; the remainder that one-draw tables
  leave in the cells.

**The manager's remarks.**
- The two analogs do not agree. D2 (the 2.5° grid, cap of 4°, 6 azimuths, 894 and
  225 members) reached 0.003 at r = 72 and 0.001 at no rank up to 200. This one
  reaches 0.003 between r = 10 and 15 and 0.001 between r = 30 and 50. Grid, cap
  and member list differ; the agent has not separated them. The 25 to 30 rests on
  the lighter list. G2.11b below takes the full list.
- The result file has 418 training members; the note says 441.
- 0.20 and 0.55 are each the ratio of two maxima of one pair. They are a guide.
  The bound is 17 ε.
- The smooth rank is where the basis has learned what both table sets share. The
  cells may need less. With the ratio 0.55, the worst common part of the table
  above is 0.2% of a cell at r = 10 and 0.05% at r = 30 (the manager's
  arithmetic on the agent's numbers, an estimate). Which limit the truncation
  gets in the cells sets the number of solves. It is not fixed here.
- Under the proposal the first number in the cells comes after r_s + 5 solves, 90
  core-h or more. The manager asks for a cheaper first number (N5 below).
- G2.11c and the plan of stage B are proposals. They are not registered: stage B
  is not released.

**Checks by the manager.** The working tree is clean at 9bbc9f3. The numbers of
the note agree with `scratch/g/k/eab.json` and `n2_two_sets.json`. The two
scripts read in full: boundaries built, nothing solved; the correlation is
Σ R0 R1 / sqrt(Σ R0² Σ R1²) over all entries of all held-out members.

**Compute.** Phase 1e: 0.077 core-h (276 core-s in the `time -v` files), with a
guard. Stage A stands at 3.02 of 26 core-h, all of it in "the rest" (at most
3.5). If the wide tables are built under stage A, the family of G2.11 (0.36) no
longer fits in "the rest" after G2.11b: the split is then set again and the PI
told.

**2026-12-01. G2.11b, written before its run. A measurement with a stop rule; no
solve, no table.** The smooth rank of a scaled analog of the family, read at the
boundary on two disjoint table sets.
- Family. The member lists of `G2.11_family.md`, training (931) and held out
  (228), with every c, azimuth and offset direction as written there, scaled to
  `sky/` by s = 0.35: cap of 3.5°; offsets times s; altitudes times s² (0 to 6.1
  km), so that the angles of the nodes scale by s. Cap quadrature of 32 points
  and 4 sub-azimuths per sector, as in phases 1d and 1e. Members whose moved
  point lies below the ground are left out. If `sky/` cannot hold the list as
  written, the agent says so in the plan note before the run and the manager
  decides.
- Table sets, raw: A0 is grid A; A1 is the rows y = odd × 1.25° of grid B on the
  x of grid A. Each set gets its own basis from its own training members, as in
  G2.11.
- For the held-out members, R0 and R1 are the residuals after rank r on the two
  sets, in units of B0. Common part: (R0 + R1)/2. Half difference: (R0 − R1)/2.
  Correlation: Σ R0 R1 / sqrt(Σ R0² Σ R1²), the sums over all entries of all
  held-out members.
- **r_s is the smallest rank such that, at every rank from r_s to r_s + 20, the
  correlation lies within ±0.1 and the largest entry of the common part is at
  most 0.003 of B0.**
- Reported next to it, for every rank up to 200: the worst entry and the rms of
  R0, R1, the common part and the half difference; the correlation. The ranks at
  which the worst common part falls to 0.009, 0.003 and 0.001. On each set the
  measure of G2.11 (worst held-out entry; r at 0.003 and at 0.001). The singular
  values. The worst held-out member per class (cos Z, altitude, offset).
- **Stop rule.** r_s above 45 goes to the PI before any table is built. r_s of 45
  or less goes to the PI as well, with the plan of stage B.
- What it is not. It is not the rank of the full family: the analog sweeps about
  a third of the table cells, on tables that are coarser in units of the cap. It
  is not a reading of the cells. The draws of azimuth and rigidity are the same
  in every table, so a part of the pattern is common to the two sets and counts
  as dependence: at this scale r_s is high rather than low.
- One script, `gates/g2_11b.py`, one result file,
  `c2/solver/gates/G2.11b/G2.11b.md`, never overwritten. It quotes this text from
  the agent's copy.
- At most 0.3 core-h, with a guard that stops the run before the limit is
  passed.

**Phase 1f (the order; written before its runs).** At most 0.35 core-h in all, at
most 20 cores and 30 GB. No table is built, no boundary solve with the cutoff is
run, no Monte Carlo. Before the run the agent writes what it will compute in
`c2/solver/stageA/PHASE_1F_PLAN.md`.
- **G2.11b**, as written above.
- **The two analogs.** From the same run, said in a few lines: is it the member
  list or the grid that made D2 and the analog of phase 1e differ?
- **N5. A first number in the cells before the tables (on paper, half a page; not
  run).** One boundary solve with the residual of a basis as the deficit: a
  held-out member of the analog less its part in the first r modes, attached as
  in the frozen state. By linearity the cells then give the move that this
  truncation makes, where the two ratios on record only guide. The agent says
  what such a solve would show and what it would not; which members and ranks it
  would take; whether a uniform attachment is the hard or the easy case against
  the node-local one; the code it needs; its cost; a proposal for the text of
  its gate. If the idea is unsound, it says so.
- Hand-back: `c2/solver/WP_SOLVER_REPORT_K.md`, then the agent stops.

**2026-12-01, stage A, phase 1f: G2.11b gives r_s = 108; by its stop rule the
matter goes to the PI before any table is built.** This entry holds nothing of
the reference of G2.3. The agent of the solver gets it as a copy
(`c2/solver/stageA/GATES_STAGE_A_1g.md`). The agent's report is
`c2/solver/WP_SOLVER_REPORT_K.md` (sha256 dce877b0…); its plan, written before
the run, is `c2/solver/stageA/PHASE_1F_PLAN.md` (sha256 b35ab6bd…). No table has
been built. No boundary solve with the cutoff has run.

**G2.11b: r_s = 108. Above 45: to the PI before any table is built.** Result
file `c2/solver/gates/G2.11b/G2.11b.md` (sha256 389d9be8…), script
`gates/g2_11b.py` (sha256 e01139c4…), run by the agent.
- Members. Written 931 and 228; used 888 and 225 (43 and 3 would lie below the
  ground). The tables of `sky/` hold the list: |y| reaches 8.19°, the rows of A1
  end at 8.75°. The same member on the two sets differs by up to 0.139 of B0 per
  entry.
- The rule can be judged up to rank 180 (it needs r_s + 20 within the 200 ranks).
- The curves, in units of B0 (worst entry of R0, of R1, of the common part and of
  the half difference; the correlation of R0 and R1):

| r | 10 | 15 | 20 | 30 | 50 | 72 | 100 | 150 |
|---|---|---|---|---|---|---|---|---|
| entry, A0 | 6.8e-3 | 3.3e-3 | 2.8e-3 | 2.5e-3 | 2.0e-3 | 1.7e-3 | 9.1e-4 | 5.0e-4 |
| entry, A1 | 7.6e-3 | 4.1e-3 | 4.0e-3 | 2.7e-3 | 2.3e-3 | 2.1e-3 | 1.5e-3 | 4.1e-4 |
| common | 4.2e-3 | 3.0e-3 | 3.0e-3 | 2.6e-3 | 2.1e-3 | 1.8e-3 | 1.2e-3 | 3.5e-4 |
| half diff. | 4.9e-3 | 2.1e-3 | 1.6e-3 | 1.2e-3 | 6.9e-4 | 6.1e-4 | 4.9e-4 | 3.3e-4 |
| correlation | 0.41 | 0.12 | 0.29 | 0.18 | 0.13 | 0.16 | 0.12 | 0.03 |

- What sets r_s is the correlation. The common part is at most 0.003 from r = 21
  on (0.009 from r = 8, 0.001 from r = 105). The correlation lies between 0.09
  and 0.30 from r = 15 to 107; before 108 it is within ±0.1 at r = 13, 14, 42
  and 44 only. From 108 to 200 it stays within ±0.1.
- The rms of the common part and of the half difference are equal from about
  r = 30 (2.0e-5 and 1.7e-5 at r = 30).
- The measure of G2.11 on each set, worst held-out entry: on A0, r = 17 at 0.003
  and 95 at 0.001; on A1, 25 and 111.
- The worst held-out member at r = 108: cos Z 0.05, h = 4.29 km, 17.5 km up the
  line (an offset that is not trained, at the larger altitude): 8.8e-4, 1.2e-3,
  9.7e-4 on A0, A1 and in the common part. Every other class is at 3.4e-4 or
  below.
- The agent's estimate of phase 1e (25 to 30 on the light list, 20 to 45 at full
  scale) was wrong. The agent says so.

**The two analogs (reported).** Worst held-out entry on one table set:

| family | list | r = 10 | 30 | 50 | 72 | 100 | 200 |
|---|---|---|---|---|---|---|---|
| 1e, grid A, 3.5° | 418, 76 | 4.7e-3 | 1.1e-3 | 5.4e-4 | 3.9e-4 | 3.1e-4 | 2.0e-4 |
| G2.11b on A0, 3.5° | 888, 225 | 6.8e-3 | 2.5e-3 | 2.0e-3 | 1.7e-3 | 9.1e-4 | 2.1e-4 |
| D2, 2.5° grid, 4° | 894, 225 | 1.2e-2 | 9.0e-3 | 5.4e-3 | 2.8e-3 | 2.2e-3 | 1.8e-3 |

- Both mattered. The list, on the same grid and cap: the entry at r = 30 to 72 is
  2 to 4 times larger with the full list, and r at 0.001 goes from between 30 and
  50 to 95.
- D2 is 2 to 4 times higher again and reaches 0.001 at no rank. It differs in
  three things at once (the 2.5° grid, the cap of 4°, the scale 0.4). The run
  cannot separate them. No further family was built.

**What it means.**
- The cost of stage B in the revision (105 to 200 core-h) rested on r_s of 20 to
  45. The measurement does not support it. By the rule of G2.11b the basis has
  108 modes at this scale: (r_s + 6) solves of 3.48 core-h are about 400 core-h,
  and about 6 days of wall time at one solve at a time, before the tables. The
  full scale is not known and is not expected to be lower.
- The gate is not redefined (rule 2). For the PI's reading only, from the stored
  curves: r_s falls steeply with the limit on the correlation. With ±0.15 the
  same rule gives 37, with ±0.2 it gives 27, with ±0.3 it gives 21. The limit of
  ±0.1 was the agent's proposal; the manager wrote it into the gate before the
  run. Nothing on record says what a correlation of 0.1 to 0.3 between the two
  residuals means in the cells.
- The gate text names one cause that the run cannot tell from a missed
  dependence: the draws of azimuth and rigidity are the same in every table.
- So two readings stay open. Either the cells need about 20 to 40 modes and the
  rest is pattern that the cap and the cascade average out. Or they need about
  100. No measurement at the boundary has separated them in five phases (1b to
  1f). The manager's view: no further measure at the boundary will. What is
  missing is a number in the cells.

**N5, on paper (reported; not run, not registered).** One boundary solve in the
frozen state whose deficit is the residual of a held-out member after r modes,
the same for every node.
- The agent calls it sound as a calibration. The solve is linear, so its cells
  give exactly the move that this truncation makes for this member. It replaces
  the two ratios on record (0.20 and 0.55) by a measured one for the residual of
  a basis.
- A uniform attachment is the hard case for coherence. It is not a bound in
  either direction.
- It does not show: the residuals at full scale; the node-local mixing; the
  convergence of the cells over the modes.
- Proposed: the worst held-out member of G2.11b on A0, at r = 21 (worst entry
  2.8e-3) and at r = 50 (2.0e-3). Reported: the largest |ΔK|/K over the 4800
  cells and its ratio to the largest entry. Pass if at most 0.1%.
- It needs an option `--deficit-file` of `run_solve3d.py` and a small export
  (about 0.1 core-h). One solve is 3.48 core-h and 20 GB; two are 7.0 core-h.
- It is a boundary solve with a deficit. Stage A allows none but the two of
  G2.9. It needs the PI.

**The manager's decisions.**
- No table is built. The registered G2.11 is not run. Its text is unchanged.
- G2.11c and the plan of stage B of the revision are not proposed for release.
- The two solves of G2.9 are untouched. They wait for the PI's answer on the
  limit.
- To the PI: the result, and the choice between the two solves of N5 inside the
  envelope of stage A, a stop of the altitude treatment, or stage B as it
  stands.

**Checks by the manager.**
- Working tree: two new files, `gates/g2_11b.py` and `gates/test_g2_11b.py`
  (sha256 a9a37df0…); no existing source changed.
- The script read: lists, scale, grids, quadrature, residuals and correlation as
  in the gate text; the result file quotes the text.
- r_s from the stored curves (`G2.11b.npz`) with the manager's own lines: 108;
  the ranks of the common part and of the measure of G2.11: the same
  (`c2/manager/stageA_check/g2_11b_recheck.txt`).
- The tests run again: 4 passed.

**Compute.** Phase 1f: 0.212 core-h (764.5 core-s; G2.11b itself 0.201, 724.4
core-s in its `time -v` file, under its 0.3), peak 3.0 GB. The manager's checks:
below 0.001. Stage A stands at 3.23 of 26 core-h, all of it in "the rest" (at
most 3.5).

Nothing further is ordered until the PI has answered.

**2026-12-01, the PI's answer on G2.11b and on the limit of G2.9; G2.11d written
before its run; the order of phase 1g.** This entry holds nothing of the
reference of G2.3. The agent of the solver gets it as a copy
(`c2/solver/stageA/GATES_STAGE_A_1h.md`).

**The PI's answer (2026-12-01): "Do as recommended".** It answers the manager's
report on G2.11b, which put two decisions with a recommendation each.
1. The altitude treatment: the two calibration solves described on paper in
   phase 1f (N5) are released, inside the envelope of stage A.
2. The limit of G2.9 stays 0.001 as registered. Its two solves start.

Not released, as before: stage B; stage C; C3; the wide tables (on hold); the
registered G2.11 (not run); any other boundary solve with a deficit; M above 8.

**G2.9.** Text, variation, script and limit are unchanged (entry of 2026-12-01
that fixed the variation; `gates/g2_9.py` sha256 5edb9b51…, driver
`gates/run_caps_G29.sh` sha256 190da6d7…, `run_solve3d.py` sha256 931c81c2…).
The manager starts the driver on the committed tree, on cores 0 to 3, one process
at a time, with its guard at 7.5 core-h. Until the driver has ended, no existing
source file of `tools/cascade3d/` is changed by anyone.

**2026-12-01. G2.11d, written before its run. A calibration in the cells: what a
truncation of the basis moves.**
- Two boundary solves in the frozen state: the machinery and settings of
  `caps_M8/cap10_B` (cap of 10°, grid B, h_ref = 0, M = 8, the frozen energy
  scheme). The deficit of the cap is replaced by a residual of the basis of
  G2.11b: Δ_r = M − P_r M. M is a held-out member of G2.11b on the table set A0.
  P_r is the projection on the first r modes of the basis of A0. Δ_r enters with
  its sign, in the units of the deficit (its entries times B0), attached as the
  cap deficit of the frozen state is: the same at every altitude.
- Ranks: r = 21, the rank from which the common part of G2.11b is within 0.003,
  and r = 50. Member: at each rank, the held-out member whose residual on A0 has
  the largest entry at that rank.
- Read per cell, in the 4800 cells: ΔK/K, the response of the flux to Δ_r divided
  by the Φ_cut of `caps_M8/cap10_B`.
- **Pass: at r = 21 the largest |ΔK|/K over the 4800 cells is at most 0.1%.** The
  solve at r = 50 is reported against the same limit.
- Reported per rank: the member; the largest entry of Δ_r in units of B0; the
  largest |ΔK|/K and its cell; the number of cells above 0.1% and above 0.05%;
  the rms; the pattern over species, bands and rows; the ratio of the largest
  |ΔK|/K to the largest entry, next to the two ratios on record (0.20 and 0.55).
- Control, before the solves: the path that reads a deficit from a file gives the
  result of the path through the tables for the frozen deficit. The agent
  proposes the control in its plan note (a reduced problem, or one order against
  the stored result of `cap10_B`); at most 0.3 core-h. If the control fails, no
  solve starts.
- What it is not. It is one member at two ranks of a scaled analog, not the
  family at full scale. The attachment is uniform: hard for coherence, since one
  residual sits on every node, but not a bound in either direction against the
  node-local attachment of scheme D. It does not show that the cells converge
  over the modes. It does not fix the rank of the full family.
- What follows, fixed now.
  - Pass at r = 21: the manager brings the PI a plan of stage B with the basis
    fixed in the cells, starting near 21 modes.
  - Fail at r = 21 and at most 0.1% at r = 50: to the PI with both numbers. A
    plan would start near 50 modes, about 195 core-h of solves before the
    tables.
  - Above 0.1% at both ranks: the manager recommends to stop the altitude
    treatment in this form.
- One script, `gates/g2_11d.py`, one result file,
  `c2/solver/gates/G2.11d/G2.11d.md`, never overwritten; it quotes this text
  from the agent's copy. The solves go to `c2/solver/caps_G211d/` through one
  driver with a guard, started by the manager on the committed tree after the
  driver of G2.9 has ended. The frozen state and its files are not touched.
- Compute: the two solves at most 7.3 core-h (projected 2 × 3.48); the export,
  the control and the tests at most 0.5.

**The split of the envelope is set again. The total is not.** Of the 26 core-h:
G2.9 at most 7.5; G2.11d at most 7.8; all the rest at most 3.5 (3.23 used). That
leaves 7.2 for the wide tables, which stay on hold; plan R10 (13.6 to 18.4) no
longer fits in stage A and would need the PI.

**Phase 1g (the order; written before its runs).** At most 0.5 core-h, on cores 4
to 19, at most 10 GB while a solve of G2.9 runs. No boundary solve is started by
the agent. No table, no Monte Carlo.
- Before any run: `c2/solver/stageA/PHASE_1G_PLAN.md`. How Δ_r is carried from
  the vector of a member to the deficit that the solve takes (units, orders,
  chains, bins without B0); the control; the driver; the projected cost. If the
  gate text cannot be met as written, the agent stops there and hands back.
- Code in new files only while the driver of G2.9 runs: the solve with a deficit
  from a file, the export of Δ_r at the two ranks, `gates/g2_11d.py`, the driver
  `gates/run_resid_G211d.sh` (dry-run option, guard at 7.3 core-h, one process at
  a time, refuses to overwrite), tests. If an existing file must change, the
  agent says which lines and why, and waits.
- Run by the agent: the export, the control, the tests. Not the driver.
- Hand-back: `c2/solver/WP_SOLVER_REPORT_L.md`, then the agent stops.

**2026-12-01, stage A, phase 1g: G2.11d is prepared, its control passed, no solve
has started.** This entry holds nothing of the reference of G2.3. The agent of the
solver gets it as a copy (`c2/solver/stageA/GATES_STAGE_A_1i.md`). The agent's
report is `c2/solver/WP_SOLVER_REPORT_L.md` (sha256 0891e4ec…). Its plan, written
before its runs, is `c2/solver/stageA/PHASE_1G_PLAN.md` (sha256 61083e63…). The
driver of G2.9 ran during all of this phase and was not touched.

**The control of G2.11d: passed** (`c2/solver/caps_G211d/control/control.json`,
sha256 0bbab20d…; script `gates/control_G211d.py`; 19 core-s).
- The frozen deficit of `caps_M8/cap10_B` was built through its tables (81 tables,
  the options of cap10_B) and written to a file (sha256 44f1a43f…). The new runner
  reads it back bit for bit. The tangent inputs of all 17 orders formed from the
  file equal those of the table path bit for bit.
- `run_solve3d.py run` with the options of cap10_B, and the new runner with that
  file, were both run with the solver replaced by a stub that records what it is
  handed. The guard, the 17 tangent inputs, the batch and the primal option (none:
  the frozen primal) are equal bit for bit. Nothing was solved or written.
- The table path uses the 81 tables, weights and hashes recorded in cap10_B's own
  solve, and the same kernel set (`scratch/g/m/sky_list.json`).
- What the control does not show. No order was solved from the file and compared
  with the stored result of cap10_B. That would be a boundary solve (about 27
  core-min), which the order excludes. Instead the driver checks after every
  process that the primal equals the stored primal of cap10_B bit for bit.

**The two inputs** (`c2/solver/caps_G211d/inputs/`; script
`gates/export_resid_G211d.py`; 394 core-s, 2.3 GB).
- The family of G2.11b on A0 was rebuilt with the code and settings of G2.11b (888
  training and 225 held-out members). At both ranks the worst held-out residual
  equals the value stored by G2.11b to 1e-15.
- The member, by the rule of the gate, is the same at both ranks: cos Z 0.05,
  azimuth 270°, h = 4.29 km, offset "up" 17.5 km. G2.11b found the same cos Z,
  altitude and offset for its worst member at r = 108.
- Largest entry of Δ_r: 2.713e-3 of B0 at r = 21 and 2.050e-3 at r = 50.
- How Δ_r becomes the deficit of the solve. A member vector lives on the 45 line
  nodes. The residual is carried back to the forbidden shares by linearity (check:
  5e-15). It is turned into a deficit on the line nodes (entries times B0, with
  its sign, no clip) and interpolated linearly to the 227 chains of the frozen
  geometry, as the frozen deficit is, but without its clip. The 11 chains that
  never reach the injection sphere get 0: a residual is a difference of two
  deficits, and both are B0 there.
- Files: `resid_r21.npz` (sha256 86d17ad5…), `resid_r50.npz` (sha256 52742845…).

**The gate script and the driver (written; not yet run on a solve).**
- `gates/g2_11d.py` quotes the gate text from the copy `GATES_STAGE_A_1h.md`. Per
  cell, ΔK/K = (Φ_cut of the solve − Φ_0) / Φ_cut of cap10_B. PASS if the largest
  |ΔK|/K at r = 21 is at most 0.001; r = 50 is reported against the same limit;
  the three outcomes of "what follows" are those registered. It refuses a solve
  whose primal is not that of cap10_B bit for bit, whose deficit file has another
  hash, or whose cells are not those of its tangents. It never overwrites.
- `gates/run_resid_solve.py` runs the steps of `run_solve3d.py run` after the
  boundary, with the deficit read from a file. `run_solve3d.py` is not edited. The
  cells come from its unchanged `combine`.
- `gates/run_resid_G211d.sh`: two boundaries, four processes each, one process at
  a time. It stops if an input hash differs (exit 6), if less than 28 GB are free
  (3), if the time files plus the next estimate pass 7.3 core-h (5), or if a
  primal differs from cap10_B (4). It skips what exists and overwrites nothing.
  Projected 2 × 3.49 = 6.98 core-h, about 20 GB at the peak, about 3 h on 4 cores.
- Command, started by the manager after the driver of G2.9 has ended:
  `zsh tools/cascade3d/gates/run_resid_G211d.sh --cores 0-3`, under
  `/usr/bin/time -v -o c2/solver/logs/run_resid_G211d.time`. Its dry run is in
  `caps_G211d/dry_run.txt` (sha256 90eb9449…).

**New files (sha256).** No existing file was changed.
- `gates/run_resid_solve.py` 2de69e01…
- `gates/export_resid_G211d.py` 95d1f6a8…
- `gates/control_G211d.py` 479ffc30…
- `gates/g2_11d.py` db448e21…
- `gates/run_resid_G211d.sh` 6a6d7a72…
- `gates/test_g2_11d.py` 3a60c3a3… (9 tests)

**Checks by the manager** (`c2/manager/stageA_check/`).
- The six files read in full against the gate text. Nothing to change.
- `test_g2_11d.py` run again: 9 passed (`pytest_manager_1g.log`).
- The inputs, without rebuilding the family (`g2_11d_inputs_check.txt`). The
  member vector of the stored line-node deficit has its largest entry at
  2.713019e-3 (r = 21) and 2.049632e-3 (r = 50), as recorded. The stored chain
  deficit equals the manager's own interpolation of it bit for bit. The 11 chains
  are zero. 11% of the entries are negative.
- The size of what enters the solver. Largest tangent input per order: 1.5e-6 to
  4.7e-6 at r = 21 and 1.0e-6 to 2.1e-6 at r = 50. The frozen deficit gives 8.6e-2
  at order 0 and 1.8e-4 to 1.8e-3 at the orders 1 to 8. This is not a forecast of
  the cells. The tangent solve runs a fixed number of sweeps and is linear in its
  input, so a small input is not lost under a tolerance.
- The time files give 0.118 core-h for the phase, as reported.
- Working tree at `3d6bd56`: the six new files and nothing else. The process of
  G2.9 kept its cores 0–3 throughout.
- A remark on the record of G2.9. Its driver writes the commit and the state of
  the tree at the start of each level. This entry and the six new files are
  committed while level 1 runs, so level 2 will record a later commit than level
  1. Between the two commits only GATES.md and the six new files differ. No file
  that the solves of G2.9 import is among them.

**Compute.** Phase 1g: 0.118 core-h; the manager's checks 5 core-s. G2.11d has
used 0.12 of the 0.5 for its export, control and tests. "The rest" stays at 3.23
of 3.5. Stage A stands at 3.35 of 26 core-h, plus the running solves of G2.9.

**Next.** Nothing is ordered from the agent. When the driver of G2.9 has ended, the
manager records its result. He then starts the driver of G2.11d on the committed
tree, as the gate text says.

**2026-12-01. G2.9: FAILED at level 0. Level 1 is converged and becomes the setting
of the boundary term. G2.11d starts now. The order of phase 1h, written before its
runs.** This entry holds nothing of the reference of G2.3. The agent of the solver
gets it as a copy (`c2/solver/stageA/GATES_STAGE_A_1j.md`).

**G2.9: FAILED at level 0.** Result file `c2/solver/gates/G2.9/G2.9.md` (sha256
303ebc0f…), script `gates/g2_9.py` (sha256 5edb9b51…), run by the registered
driver, which the manager started.

| step | largest \|dK\| | cells above 0.001 | mean signed dK | converged |
|---|---|---|---|---|
| level 1 against 0 | 3.21e-3 | 3879 of 4800 | +1.70e-3 | no |
| level 2 against 1 | 5.96e-5 | 0 | −6.4e-6 | yes |

- The limit is 0.001, as registered and as the PI left it.
- Level 1 against 0. The largest move is in ν_μ, 2.5 to 4.0 GeV, in the row next
  to the horizon, where K = 0.792. No cell moves by more than 0.005. The largest
  relative move of Φ_cut is 0.45%, which is 0.90 of the 0.5% that the gate asks to
  be reported. K rises in 4796 cells; the 4 that fall do so by at most 5e-7. The
  mean rise per band goes from +1.3e-3 (0.1 to 0.16 GeV) through +2.4e-3 (0.6 to
  1.6 GeV) to +4.5e-4 (6.3 to 10 GeV). The ten rows are alike (+1.7e-3 each), and
  so are the four species. The sign is the one that the gate text names: the
  present scheme makes the deficit too large.
- Level 2 against 1. The largest move is 6.0e-5, in ν_e, 6.3 to 10 GeV. It is 17
  times below the limit.
- Straight ahead, before the solves, the same two steps gave 3.6e-3 and 1.5e-4.
- Φ_0 is the same bit for bit at the three levels. The primal of every solve
  equals the frozen primal bit for bit.

**What follows, as registered.**
- The gate is failed and is reported as failed (rule 2). It is not redefined.
- Level 1 (`--e-moments 1`: the slope of the yield across a bin, taken about the
  centroid of the content) becomes the setting of the boundary term. This is the
  change that follows from this gate (rule 4), and it is the only one.
- G2.1 and G2.2 are re-run as written and reported (phase 1h, below).
- The re-run of G2.3 that rule 4 asks for is not released. It stays with the PI.
- The cells of the cap of 10° in the new state exist already: they are those of
  `caps_G29/level1/` (sha256 3a8f7a08…).

**Checks by the manager** (`c2/manager/stageA_check/g2_9_recheck.txt`).
- The numbers of the table, recomputed from the three cells files: the same.
- The driver ended with status 0. `g2_9.py` ended with status 1, its code for
  FAIL. Eight processes, each with the frozen primal bit for bit.
- The record of the tree: level 1 ran on `3d6bd56`, level 2 on `95c0837`, both
  clean. Between them only GATES.md and the six new files of phase 1g differ.
- Compute: 6.44 core-h for the whole driver (the eight processes: 6.436), against
  the 7.5 of its share. Peak 19.8 GB. 2 h 26 min on 4 cores.

**G2.11d is not changed by this, and starts now.** Its text names the frozen
energy scheme. Its deficit is read from a file, so the scheme of the boundary term
does not enter its solves. Its control passed on the present tree. The change of
the setting touches existing source files, so it waits until the driver of G2.11d
has ended. The manager starts the driver on the commit of this entry.

**Compute.** G2.9: 6.44 of 7.5. Stage A stands at 9.79 of 26 core-h. Projected
with the two solves of G2.11d: 16.8. The 1.06 left in the share of G2.9 pays
phase 1h.

**Phase 1h (the order; written before its runs).** It starts when the driver of
G2.11d has ended; the manager resumes the agent then. At most 0.9 core-h, cores
4–19, at most 10 GB. No boundary solve, no table, no Monte Carlo. Before any run
the agent writes `c2/solver/stageA/PHASE_1H_PLAN.md`.
- **S1. The setting.** Level 1 becomes what the boundary term of a cap solve uses
  when nothing is said. The agent lists the places in the code. Level 0 stays
  reachable by an explicit option, so that the frozen results can be rebuilt. No
  existing result is touched. Checks without a solve: the deficit of the cap of
  10° built with nothing said equals the one built with `--e-moments 1` bit for
  bit; built with the explicit level 0 it equals
  `caps_G211d/control/frozen_deficit.npz` bit for bit. The tests that pin level 0
  are listed with what was done to each.
- **S2. G2.1, re-run as written,** in the new state: the assembly of G2.3 with the
  transmission set to 1, against the same C1 solve. Result in
  `c2/solver/gates/G2.1_level1/`. The first result stays where it is.
- **S3. G2.2, re-run as written.** Result in `c2/solver/gates/G2.2_level1/`.
  Before the run the agent says whether the scheme of the boundary term enters
  the path of G2.2 at all. The manager reads the script's own description as: it
  does not (the solver takes the binned transmission that MCEq also gets). If
  that is so, the re-run repeats the first result, the report says so in these
  words, and it is not counted as a test of level 1. The test of level 1 is then
  what G2.9 gave: level 2 against level 1, in the cells and straight ahead.
- **S4. The state.** A short note `c2/solver/stageA/STATE_LEVEL1.md`: what the new
  state is, the one setting in which it differs from the frozen state, and which
  stored results belong to which state.
- Hand-back: `c2/solver/WP_SOLVER_REPORT_M.md`, then the agent stops.

**2026-12-01. G2.11d: PASS at r = 21. Phase 1h starts. The order of phase 1i (a
plan of stage B on paper), written before its runs.** This entry holds nothing of
the reference of G2.3. The agent of the solver gets it as a copy
(`c2/solver/stageA/GATES_STAGE_A_1k.md`).

**G2.11d: PASS.** Result file `c2/solver/gates/G2.11d/G2.11d.md` (sha256
57dc00bf…), script `gates/g2_11d.py` (sha256 db448e21…), run by the registered
driver, which the manager started on the commit `b7a619d`.

| r | largest entry of Δ_r (B0) | largest \|ΔK\|/K | cells above 0.1% | rms | ratio |
|---|---|---|---|---|---|
| 21 | 2.71e-3 | 0.015% | 0 | 3.2e-5 | 0.057 |
| 50 | 2.05e-3 | 0.025% | 0 | 2.0e-5 | 0.123 |

- The limit is 0.1% at r = 21. The result is 6.5 times below it. At r = 50, which
  is reported against the same limit, it is 4.0 times below. No cell is above
  0.05% at either rank.
- The member is the same at both ranks: cos Z 0.05, azimuth 270°, h = 4.29 km,
  offset "up" by 17.5 km.
- Where. Both largest cells are in ν_e, in the row next to the horizon, azimuth
  bin 2: 4.0 to 6.3 GeV at r = 21, 2.5 to 4.0 GeV at r = 50. The four species are
  alike (1.2e-4 to 1.5e-4 at r = 21; 1.9e-4 to 2.5e-4 at r = 50).
- The response is a pattern in azimuth, not a level. The mean over the azimuth
  bins moves by at most 2.6e-5 (r = 21) and 2.4e-5 (r = 50). The mean over all
  cells is −1.2e-6 and +5.4e-7.
- The ratio of the largest |ΔK|/K to the largest entry is 0.057 and 0.123. The two
  ratios on record are 0.20 and 0.55. A residual of the basis moves the cells
  1.6 to 10 times less per entry than the two differences on record did.
- The largest cell at r = 50 is above the one at r = 21, although the largest
  entry and the rms are smaller there. Cells above 0.01%: 78 at r = 21, 17 at
  r = 50. So neither the largest entry nor the rank orders the largest cell.

**What it shows, and what it does not.**
- A truncation of the basis at 21 modes, taken at its worst held-out entry and
  put on every node, moves no cell by more than 0.015%. The limit per entry of
  the registered G2.11 (0.001 of B0) is far stricter than 0.1% in the cells:
  entries of 2.7e-3 gave 0.015%.
- What it is not stays as written in the gate text: one member at two ranks of a
  scaled analog; a uniform attachment; no statement on the convergence of the
  cells over the modes; no rank for the full family.
- One point more, from the last bullet of the table. The member was picked by
  its largest entry. Since the largest entry does not order the largest cell,
  the solved member need not be the worst of the 228 held-out members in the
  cells. The factor of 6.5 is what covers this. No number on record says how
  wide the spread over the members is. Item V of phase 1i asks for a rough one.

**What follows, as registered.** The manager brings the PI a plan of stage B with
the basis fixed in the cells, starting near 21 modes. The pass releases nothing:
stage B, stage C, C3, the wide tables, the registered G2.11 and the re-run of
G2.3 stay unreleased.

**Checks by the manager** (`c2/manager/stageA_check/g2_11d_recheck.txt`).
- The numbers of the table, recomputed from the two cells files and the frozen
  one: the same. Φ_0 of both solves equals the frozen Φ_0 bit for bit.
- The driver ended with status 0, `g2_11d.py` with status 0. Eight processes,
  each with the frozen primal bit for bit.
- The record of the tree: both solves ran on `b7a619d`, clean.
- Compute: 6.30 core-h for the whole driver (3.14 and 3.16 for the two solves),
  against its guard of 7.3. Peak 19.8 GB. 2 h 22 min on 4 cores.

**Compute.** Stage A stands at 16.09 of 26 core-h.

| share | limit | used |
|---|---|---|
| G2.9 (and phase 1h) | 7.5 | 6.44 |
| G2.11d (and item V) | 7.8 | 6.42 |
| all the rest | 3.5 | 3.23 |
| the wide tables, on hold | 7.2 | 0 |

**Phase 1h starts now.** Its order is the one of the entry before this one,
unchanged. The driver of G2.11d has ended, so existing source files may be
changed again, within that order.

**Phase 1i (the order; written before its runs).** After phase 1h, in the same
session of the agent. On paper, except item V. No boundary solve, no table, no
Monte Carlo. The plan is a proposal. Nothing in it is registered or released
by being written. The manager checks it and brings it to the PI.
- **V. The spread over the members (reported, not gated).** At most 0.3 core-h,
  cores 4–19, at most 10 GB. The rough measure of phase 1b (T1), which was about
  twice too high for two deficits with the same attachment. First on the two
  solved residuals, against the two solves. If it is off by more than a factor
  of 3 either way at either rank, the agent says so and the item stops there.
  Otherwise the same measure for the residuals of all 228 held-out members at
  r = 21 and at r = 50: the distribution, the largest, and where the solved
  member stands. Results in `c2/solver/stageA/v_spread/`.
- **The plan, `c2/solver/stageA/STAGE_B_PLAN.md`.** At most six pages.
  - P1. The scheme in one page: the family, the table set, the basis and its
    rank; how the modes enter the solves; what one solve gives; how the cells
    of a site follow. Which state it is built in (level 1 is the setting now)
    and which stored results can be used again as they are.
  - P2. The steps in their order. For each: what it costs (core-h low and high,
    memory, hours on 4 cores), the number it gives, and the stop point after it.
    The first number in the cells with the node-local attachment comes as early
    as the scheme allows. If a pilot on the existing tables (`sky/`, `sky15/`)
    can give such a number before any new table, the plan says what it would
    show and what it would cost.
  - P3. The gates, as proposals that the manager can register: the text, the
    limit in the cells, the script, what follows from a pass and from a fail.
    At the least: the convergence of the cells over the modes; held-out members
    in the cells with the attachment of the scheme; the gate that takes the
    place of G2.4(b) for the new treatment; the tangent chains by branch.
  - P4. The tables: which plan, h_max, the cost, and what of the plan can be
    shown before they are paid.
  - P5. The budget: one table, step by step, with the total, low and high, and
    what is not in it. Stage C is not planned here.
  - P6. What G2.11d does not show (its own list, and the point above), and the
    step of the plan that tests each.
- Hand-back for both phases: `c2/solver/WP_SOLVER_REPORT_M.md`. One report,
  then the agent stops.

**2026-12-01, stage A, phases 1h and 1i: level 1 is the setting in the code; G2.1
and G2.2 are re-run; item V stopped at its first step; the plan of stage B is a
proposal and goes to the PI. Nothing further is ordered.** This entry holds
nothing of the reference of G2.3. The agent of the solver gets it as a copy
(`c2/solver/stageA/GATES_STAGE_A_1l.md`). The agent's report is
`c2/solver/WP_SOLVER_REPORT_M.md` (sha256 061ef04e…). No boundary solve, no
table and no Monte Carlo ran in these phases.

**S1. The setting.** `gates/run_solve3d.py` holds `DEFAULT_E_MOMENTS = 1`. A cap
solve with nothing said builds its boundary term at level 1. `--e-moments 0` is
the frozen path, the same code as before.
- Seven existing files changed, 67 lines added and 22 removed: `run_solve3d.py`
  (the default; the level is now written into the record of every solve);
  `g2_1.py` (an option for the level, default the setting; it refuses a solve
  whose recorded level differs); the two frozen drivers `run_caps_M8.sh` and
  `run_caps15_M8.sh` (they now pass `--e-moments 0`, so that they rebuild the
  frozen results); `control_G211d.py` (level 0 said explicitly);
  `test_g2_9.py` and `test_shift_cells.py` (the two tests that pinned level 0).
- Checks without a solve (`scratch/g/n/s1_checks.json`): the deficit of the cap
  of 10° with nothing said equals the one of `--e-moments 1` bit for bit; with
  `--e-moments 0` it equals `caps_G211d/control/frozen_deficit.npz` bit for bit.
- A stored frozen solve has no key `e_moments` in its record; a frozen solve
  built from now on has `e_moments: 0`. The scripts that read the key take 0
  when it is absent.
- The scripts that build a deficit for a comparison and feed no cap solve
  (`g2_10.py`, `g2_4b_pre.py`, the pilots of G2.11, the export of G2.11d) keep
  the frozen scheme in their own code. The note of S4 lists them.

**S2. G2.1, re-run as written, in the new state: PASS.**
`c2/solver/gates/G2.1_level1/G2.1.md` (sha256 dff85716…). The assembly at level
1 with the transmission at 1: the deficit is exactly zero, and the largest
|cell / C1 − 1| is 0 (limit 0.002). The primal is the one of `caps_G29/level1`.
With the transmission at 1 the deficit is zero at every level, so this gate
cannot tell the levels apart. It shows that the assembly of the new state
leaves the flux with no cutoff untouched.

**S3. G2.2, re-run as written: PASS, the first result repeated.**
`c2/solver/gates/G2.2_level1/G2.2.md` (sha256 3a58d55d…). Worst cell −0.302%
(anti-ν_e, cos Z 1, azimuth 0, 4.47 GeV), tolerance 1%. The agent said before
the run that the scheme of the boundary term does not enter the path of G2.2:
its solver takes the binned transmission that MCEq also gets. The 21 rows of
the two result files are equal. The re-run repeats the first result, and it is
not counted as a test of level 1. The test of level 1 is what G2.9 gave: level
2 against level 1, in the cells (5.96e-5) and straight ahead (1.5e-4).

**So the two re-runs that G2.9 asks for are done and reported. Neither of them
tests the new setting.** The re-run of G2.3 is not released.

**S4.** `c2/solver/stageA/STATE_LEVEL1.md` (sha256 b972808b…): the new state,
the one setting in which it differs from the frozen state, and which stored
results belong to which state. In the new state there are: the cells of the cap
of 10° on grid B (`caps_G29/level1/`) and G2.1. Not in the new state: the cap
of 5°, grid A, and everything of G2.4.

**V. The spread over the held-out members: stopped at its first step, as
ordered.** `c2/solver/stageA/v_spread/v_spread.json`, script
`gates/v_spread.py` (new, 156 lines). The rough measure of phase 1b, on the
two solved residuals, against the two solves of G2.11d (largest |ΔK|/K):

| r | estimate | solve | ratio | correlation over the cells |
|---|---|---|---|---|
| 21 | 2.34e-3 | 1.54e-4 | 15.2 | 0.24 |
| 50 | 2.12e-3 | 2.53e-4 | 8.4 | 0.34 |

- The limit of the order was a factor of 3. No spread over the 228 members is
  reported. Whether the solved member of G2.11d is near the worst in the cells
  stays unknown.
- The measure is now on record too low by 8.6 (the pair of G2.4(b)) and too
  high by 2.2, 8.4 and 15.2. It is not used again.
- The agent's reading: the measure follows a cell's own line; the response to a
  residual is a pattern in azimuth, which the angular spread of the cascade
  averages out.

**The plan of stage B** (`c2/solver/stageA/STAGE_B_PLAN.md`, sha256 2e0c9881…).
A proposal. Nothing in it is registered or released.
- The scheme. The family of G2.11 at full scale on new wide tables (h_max 50
  km). A basis of r modes, r fixed in the cells. One boundary solve per mode,
  with one new output: the response split by altitude layer (12 layers and one
  above) and by branch. The cells of the site follow by a sum over layers and
  modes, with coefficients read from the tables without a solve.
- The cost, an estimate: 110 to 265 core-h (the sums of the plan's table; its
  summary says 260). Tables 13.6 to 18.4 (plan R10). A solve 3.14 to 3.48. A
  first block of 7 solves; then 19 more solves to r = 26 (low) or 44 more to
  r = 51 (high), with a comparison every 5 modes from r = 21 on. One or two
  residual solves. 3 to 10 modes for the tangent chains by branch. 0 to 10% on
  the solves for the layered output. The modes are built at level 1.
- The first cells with the node-local attachment come after 37 to 47 core-h
  (code, tables, family, 7 solves). No pilot on `sky/` or `sky15/` can give
  them: `sky/` ends at the radius of the cap.
- Five stop points. Four gates proposed: G2.12 (the cells at r against r + 5,
  0.1%), G2.13 (held-out members; one residual solve at full scale), G2.4(c)
  (the attachment moved by ±25 km, 0.5%, in the place of G2.4(b)), G2.14 (the
  tangent chains by branch).
- Not known, as the plan says: the rank that the cells need at full scale;
  whether the cells converge over the modes; the size of the node-local move;
  the rank that the branches add; the cost of the layered output and of the
  lattice of coefficients; whether the outer rows of R10 stay below 0.5%.

**The manager's remarks on the plan, before it goes to the PI.**
1. The plan has no stop after its step B0 (code and tests, at most 0.5 core-h).
   B0 shows on a small geometry whether the sum over the layers gives back the
   unsplit response. A stop point 0 is added: B0 is reported before any table
   is paid. To be asked of the agent if stage B is ordered: whether the solve
   of mode 0 (the cap of the site at h = 0) can come before the tables, with
   the layered output. It would check the sum over the layers at full scale
   against `caps_G29/level1` and measure the overhead on one solve (3.1 to 3.5
   core-h), two unknowns of the plan, before 13.6 to 18.4 core-h of tables.
2. The number of stop point 2 (the node-local cells at 6 modes against the
   uniform ones) shows the size of the move. It does not show that the move is
   right. The first test in the plan is G2.12, after 97 to 113 core-h if it
   passes at the first rank.
3. G2.12 compares r with r + 5. A series that converges slowly passes such a
   test. G2.13(b) covers this with one member, and item V could not say
   whether that member is near the worst.
4. A check that costs no solve is missing: the one direct solve of an altitude
   effect on record, `caps15_M8` (G2.4(b), uniform attachment at 15 km, a move
   of up to 12.63%), rebuilt from the modes and the layers after every block.
   The agreement cannot be better than the interpolation of the tables (G2.10)
   and the step from level 0 to level 1 allow, so it is reported and not
   gated. It would show early whether modes and layers give back a solve.
5. The hours. One solve runs at a time, since a solve peaks at 19.8 GB under
   the cap of 35 GB. The solves of the plan are 37 to 80 h on 4 cores.

**Checks by the manager** (`c2/manager/stageA_check/`).
- The diff of the seven files, read in full. The callers of `run_boundary`
  and of `run_solve3d.py run`: the two frozen drivers and the control now say
  level 0; the driver of G2.9 always named its level.
- The four test files, run again: 58 passed (0.04 core-h, 1.7 GB).
- The first results in `gates/G2.1/` and `gates/G2.2/` are untouched (written
  on 2026-11-24). The rows of the two G2.2 result files: equal.
- Compute from the time files: phase 1h 0.369 core-h (of 0.9; G2.2 alone
  0.318); item V 0.0003 (of 0.3). Peak 1.7 GB.

**Compute.** Stage A stands at 16.50 of 26 core-h (phase 1h 0.369, item V
0.0003, the manager's test run 0.043).

| share | limit | used |
|---|---|---|
| G2.9 and phase 1h | 7.5 | 6.81 |
| G2.11d and item V | 7.8 | 6.42 |
| all the rest | 3.5 | 3.27 |
| the wide tables, on hold | 7.2 | 0 |

**Next.** Nothing is ordered. The manager brings the PI the plan of stage B with
its budget and these remarks, and the question of when G2.3 is re-run. No
compute starts before the PI has answered. The wide tables stay on hold: no
plan for them fits what is left of stage A. Stage B, stage C, C3, the
registered G2.11 and the re-run of G2.3 stay unreleased.

**2026-12-02. The PI's answer ("Run the required jobs. It's fine to use CPU
time"): stage B is released. Its gates, written before their runs. The wide
tables start now (plan A). The order of stage B, phase 1.** This entry holds
nothing of the reference of G2.3. The agent of the solver gets it as a copy
(`c2/solver/stageA/GATES_STAGE_A_1m.md`).

**What was put to the PI.** The plan of stage B as in the entry before this one:
110 to 265 core-h, five stop points, what is not known, the manager's remarks.
The manager recommended a first part only (up to the first cells with the
node-local attachment, at most 50 core-h). The other choices named were the
whole plan with its stop points, or to stop the altitude treatment. The second
question was when G2.3 is re-run; the manager wrote that he does not run it
unless the PI says so.

**The PI's answer, in full:** "Run the required jobs. It's fine to use CPU time".

**The manager's reading.**
1. Stage B is released: the steps B0 to B7 of the plan, with the changes below.
2. Compute is not the limit. The cap of 50 core-h of the recommendation falls.
   Compute is still counted (`/usr/bin/time -v`) and reported at every stop
   point. What lies outside the plan goes to the PI before it is spent: more
   than 51 modes, the gradient source, a second draw of the tables, a cap of 5°,
   stage C.
3. The stop points stay. At each one the PI gets a report. Where a stop point
   has a criterion and the criterion is met, the work stops until the PI has
   answered. Otherwise the next step starts without waiting, and the PI can
   stop it at any time.
4. The answer does not name the re-run of G2.3. It is not run now. It is run
   once, when the altitude treatment is in, as rule 4 asks, unless the PI says
   otherwise. The PI is told this again.
5. Not released: stage C, C3, any Monte Carlo.
6. The other limits stay: at most 24 cores at any time over all jobs and
   agents, at most 35 GB, one boundary solve at a time. No existing table or
   result is touched. The blindness rules are unchanged.

**Stage A is closed** at 16.50 of its 26 core-h. From here compute is booked on
stage B.

**The stop rule of the registered G2.11 is changed, before its run.**
- As registered: "r > 30 goes to the PI before any solve."
- New (stop point 1 of the plan): if r at 0.003 is above 150, the matter goes to
  the PI before any solve.
- Unchanged: r at 0.001 and at 0.003, the singular values and the worst entry
  against the rank are reported as registered, in the registered measure.
- Reason. G2.11b gave r of the analog on two table sets as 95 to 111 at 0.001,
  so r above 30 is expected. G2.11d showed that a truncation at 21 moves no
  cell of the analog by more than 0.015%. The measure per entry does not set
  the rank that the cells need. The rank is fixed in the cells (G2.12).
- The PI was given the plan with this stop point and released it.

**The tables: plan A.** 162 new ground tables on 5° × 2.5° over the disk of
24.76° about the site (h_max = 50 km), one draw, the settings and the seed of
`sky/`, into `c2/solver/sky_wide/`. Node list `stageA/nodes_wide_A.txt`.
- Why A and not R10, which the plan names for the lower budget. Compute is not
  the limit any more. A has no coarse rows, so one unknown of the plan (whether
  the outer rows of R10 stay below 0.5%) does not arise. R10 and R15 are
  subsets of A, so what coarse rows would cost can be shown by leaving rows
  out, with no solve. The grid is uniform per axis and needs no new grid class.
- Cost, an estimate: 22.1 to 29.7 core-h (`TABLES_PLAN.md`), against 13.6 to
  18.4 for R10. With it the plan stands at about 118 to 276 core-h.
- The build: `gates/build_sky_wide.py` (committed in 06a94fa, unchanged) with
  the builder of the tables of `sky/` in its exported copy `code_d7ede51`. It
  reads neither the working tree nor git. Four lanes on the cores 0–15, guard
  `--budget 36`. Started by the manager on the commit of this entry.
- No existing table is touched: the script refuses a node of `sky/` and never
  overwrites.

**The gates of stage B.** Each has one script and one result file (rule 3); the
script refuses to overwrite. Where a detail is left to the agent, the agent
fixes it in a note before the run and the manager enters it here with a date.

**G2.12 Convergence over the modes (gated).** The cells of the site (4800) with
the node-local attachment, as partial sums over the first n vectors of the
basis, from one set of solves. Mode 0, the cap of the site at h = 0, counts as
the first vector.
- Pass at n: the partial sums at n − 5 and at n differ by at most 0.1% of K in
  every cell (|ΔK| / K ≤ 0.001), and so do those at n − 10 and at n − 5.
- First test at n = 26. Then n = 31, 36, 41, 46, 51.
- The second condition is the manager's addition to the plan's text: a series
  that converges slowly can pass one block.
- Reported at every n: the largest |ΔK| / K of every block of 5 from the first
  on and of every single mode, the cell where it lies, the pattern over rows
  and bands.
- Pass: the setting is n modes, and step B6 follows. No pass at n = 51: to the
  PI, and no further solve.
- Script `gates/g2_12.py`, one result file per n.

**G2.13 The lattice of coefficients and the held-out members (gated).**
- (a) The cells of the site assembled with the lattice of the scheme and with a
  lattice of half the step differ by at most 0.05% of K in every cell. Reported
  with it: the coefficients of the 228 held-out members read from the lattice
  against their own projections on the basis.
- (b) Three residual solves at full scale, at the n that G2.12 fixed. The
  members: the held-out member with the largest residual entry, and two drawn
  from the other 227 in their stored order with
  `numpy.random.default_rng(20261202).choice(227, 2, replace=False)`. Each
  residual (the member minus its projection on the n modes) is solved as one
  boundary with the layered output.
- Pass of (b): for each of the three, the largest |ΔK| / K is at most 0.1%, both
  with the residual attached at all layers alike (the measure of G2.11d) and
  attached as the scheme attaches the member.
- The plan has one member and names a second as an option. Three are taken
  because item V could not rank the members.
- Fail of (a) or (b): to the PI with the numbers.

**G2.4(c) Attachment (gated). It takes the place of G2.4(b) for the node-local
treatment.** G2.4(b) stands as failed for the uniform attachment.
- (c1) The attachment of every node is moved by L = 25 km: east, west, north,
  south, up and down the line, with the coefficients of the members with
  offsets, without a solve. Pass: the half-difference of opposite moves is at
  most 0.5% in every cell (the design note's test, with L its parent scale).
  Reported: every single move against the unmoved cells; the half-sums;
  L = 12.5 and 50 km, to show the order.
- (c2) The spacing of the layers halved moves no cell by more than 0.1%.
- (c3) Reported: h_max = 50 km against 40 km.
- Fail of (c1) or (c2): to the PI. The gradient source of the design note
  would be the next step. It is not in the plan and not released.

**G2.14 Tangent chains by branch (reported, with a rule for the setting).** The
cells with the tangent chains attached by branch (in, out) against the
convention of the tables, with the same modes and the k modes that the union
family adds. If a cell moves by more than 0.5%, the attachment by branch
becomes the setting (rule 4) and its modes stay. If no cell does, the
convention stays and the extra modes are not solved (stop point 5).

**Control of the layered output (a stop inside the driver of the first block).**
Mode 0 is solved first. Before mode 1 starts, the driver checks:
- (i) the sum over layers and branches of the layered response against the
  unsplit response of the same solve;
- (ii) the cells of mode 0 from its unsplit response against
  `caps_G29/level1/cells_M8.npz`.
The agent writes in its plan note, before any run, the agreement that it expects
in (i) and in (ii) and why. The driver stops if either is outside. (i) is
checked for every later solve as well and reported.

**The stop points, as the manager holds them.**
- 0 (added): step B0 is reported to the manager before any solve.
- 1: r at 0.003 above 150: to the PI before any solve.
- 2: after the first block (modes 0 to 6), the first cells with the node-local
  attachment against the uniform cells of `caps_G29/level1`. If no cell moves
  by more than 0.5%, the treatment is not needed in this form: stop, to the PI.
- 3: G2.12, as above.
- 4: G2.13 and G2.4(c), as above.
- 5: G2.14, as above.

**Reported after every block, no gate.** The cells of a uniform attachment at
15 km rebuilt from the modes and the lattice, against the direct solve on
record (`caps15_M8`, the variant of G2.4(b), a move of up to 12.63%). The
agent says before the first block what agreement it expects, given the tables
(G2.10), the grid and the step from level 0 to level 1.

**The order of stage B, phase 1** (to the agent of the solver).
- A new directory `c2/solver/stageB/` for notes and data. Before any run, the
  agent writes what it will do and compute in `stageB/PHASE_B1_PLAN.md`.
- **B0, now, while the tables build.** As step B0 of the plan: the layered and
  branched response behind a new option of the runner; the export of modes as
  deficits at level 1; the lattice of coefficients; the assembly of the
  node-local cells; the scripts of the gates; the driver of the first block
  with the control above and a dry run.
  - Without the new option every existing path gives its result bit for bit.
    A test shows it.
  - The tests of the plan: the sum over the layers equals the unsplit response
    to 1e-12 on a small geometry; one layer that holds everything gives the
    frozen path bit for bit.
  - Existing source files may be changed: no solve driver is running, and the
    table build reads only `code_d7ede51`. `gates/build_sky_wide.py`,
    `code_d7ede51/` and `sky_wide/` are not touched by the agent.
- **In the plan note, before any run:** which vectors n counts (G2.12); what
  the deficit of mode 0 is against the one of `caps_G29/level1`, with the
  agreement expected in the control; how the halving of the layer spacing of
  G2.4(c2) is had without a second set of solves; the measure of G2.13(b)
  "as the scheme attaches the member".
- **When the tables are there** (`sky_wide/build.json` with nothing failed and
  nothing left out): the registered G2.11 on the family at full scale, with its
  result file; step B3 (family, basis, lattice, the check of the lattice by
  halving its step); the inputs of the first block (modes 0 to 6 as deficits).
  If the build has not ended when B0 is done, the agent hands back B0 and
  stops; the manager resumes it.
- **No boundary solve by the agent.** The manager verifies, commits and starts
  the driver of the first block on that commit, if stop point 1 allows it.
- Limits. Cores 16–19 while the tables build; after that at most 16 of the
  cores 0–19. At most 15 GB. `time -v` on every run. No table, no Monte
  Carlo. The agent does not commit.
- Hand-back: `c2/solver/WP_SOLVER_REPORT_N.md`. One report, then the agent
  stops.

**Compute.** Stage B starts at 0. The estimate with plan A is about 118 to 276
core-h; it is reported at every stop point against what was spent.

**2026-12-02, stage B, step B0 on record. Four decisions of the manager before
the runs: the level of G2.11, the second measure of G2.13(b), the base of the
scheme (the registered state at zero altitude), 4 cores per solve. The order
continues.** This entry holds nothing of the reference of G2.3. The agent of the
solver gets it as a copy (`c2/solver/stageA/GATES_STAGE_A_1n.md`).

**What came back.** `c2/solver/WP_SOLVER_REPORT_N.md` (sha256 7639f0ab…), part
B0 only: the tables were still building, so the agent stopped as ordered. Plan
note `stageB/PHASE_B1_PLAN.md` (sha256 45b3dbbe…). No solve has run.
- **A deviation, said by the agent first.** The plan note was written after the
  first tests of B0 and one cost measurement, not before any run. None of these
  runs is a gate or a product. On record; nothing is redone.
- The note gives the tests as 0.13 core-h. The time files give 157 core-s
  (0.044 core-h). The report's total is right.

**The layered response** (`layers.py`; option `--layers` of
`gates/run_resid_solve.py`).
- The response of the ground intensity is split by the segment in which the
  neutrino is emitted: 23 layers of altitude (edges 0, 0.5, 1, 1.5, 2, 3, 4, 5,
  6, 8, 10, 12, 14, 17, 20, 23, 26, 30, 34, 38, 42, 46, 50 km and above) times
  two branches (in, out): 46 parts per tangent.
- The scheme uses 12 layers, each the sum of two stored ones (edges 0, 1, 2, 4,
  6, 10, 14, 20, 26, 34, 42, 50 km), and the layer above 50 km, attached at
  50 km. The halving of G2.4(c2) is then a second assembly of stored parts.
- Measured on the frozen geometry with drawn emissivities, no solve
  (`stageB/scratch/layered_cost.json`): the sum of the 46 parts against the
  unsplit response 6.5e-16 relative; one part that holds everything, bit for
  bit; 131 core-s per batch of 5 tangents, about 3% of a solve; 4.4 MB per
  tangent, about 75 MB per solved vector.
- Without `--layers` the runner takes its old path (read in the diff by the
  manager: the old call stays in the `else` branch). A test with a stubbed
  solver shows every old output bit for bit with and without the option.

**Code of B0.** Changed: `gates/run_resid_solve.py`. New: `layers.py`,
`family_b.py`, `assemble_local.py`, `gates/g2_11.py`, `gates/g2_12.py`,
`gates/b_common.py`, `gates/b_block_report.py`, `gates/check_block_B1.py`,
`gates/run_block_B1.sh`, `test_layers.py`, `test_family_b.py`,
`gates/test_block_B1.py`. Not yet written: the scripts of G2.13, G2.4(c),
G2.14.

**The driver of the first block** (`gates/run_block_B1.sh`, read in full by the
manager). It exports the commit named on its command line (without GATES.md and
RESULTS_C2.md) into `stageB/code_<sha7>/` and runs from there. One process at a
time under `time -v`. After every process: the primal against
`caps_G29/level1` and control (i). After vector 0: control (ii). It never
overwrites, restarts where it stopped, needs 28 GB available, and has a guard
of 30 core-h.

**What the agent fixed in its note, as the entry before this one asked.**
- n counts the vectors from 0. Vector 0 is the cap of the site at h = 0 on grid
  B with the weights of the frozen state, normalised. The first block is n = 7;
  n = 26 is the vectors 0 to 25.
- The deficit of vector 0 is the one of `caps_G29/level1`, by the same function.
- Control (i): at most 1e-12 (expected about 1e-15).
- Control (ii): bit for bit expected on 4 cores; the driver accepts 1e-10 per
  cell and says which it was.
- The rebuilt uniform cells at 15 km against `caps15_M8/V_A_rot`: the pattern
  of the move reproduced (correlation above 0.9); differences of a few percent
  at n = 7 and about 1% after G2.12; five causes that cannot be separated in
  advance. Not gated.

**Checks by the manager.**
- The four test files run again on the cores 20–23: 19 passed
  (`c2/manager/stageB_check/pytest_B0.log`, 50 core-s).
- Files written since the release lie in `solver/stageB/`, `solver/logs/`,
  `solver/pytest_tmp/` and the report; `sky_wide/` is written by the build
  only.
- The keys that the controls read exist in `caps_G29/level1`.

**Decision 1. The level at which G2.11 is read.** The registered text names no
level; when it was written there was one. r is read on the vectors at level 1,
the setting, which are the vectors that are solved. Level 0 is reported beside
it. The basis of the reading is the registered one: the POD of the training
vectors, not centred. Stop point 1 holds for the larger of the two values of r
at 0.003.

**Decision 2. The second measure of G2.13(b).** "Attached as the scheme
attaches the member" is read as the agent proposes: the response of the
residual from the layer of the member's own altitude alone, over all cells.
The first measure stays the residual at all layers alike. Both must be within
0.1%. Reported with them: the largest |ΔK| / K of every single layer.

**Decision 3. The base of the scheme: the registered state at zero altitude.**
- What the agent coded. The family is on grid A (5° × 2.5°), because the rows
  of grid B at 1.25° exist only inside ±10°, and its cap average is a
  quadrature of 128 points. Vector 0 is the registered cap of the site (grid B,
  `cap_weights(10)`). A node takes the projection of its member m(d, h) on the
  vectors. At zero altitude the scheme then gives the site cap of the family,
  not the registered one: grid A in the place of grid B (up to 0.39% in the
  cells, G2.4(a)) and another cap average.
- The rule. A setting changed after the freeze follows from the numerical gate
  that failed and from nothing else. G2.4(b) failed on the altitude. No gate
  asks for another grid or another cap average at the site.
- **The setting.** The deficit of a node at (d, h) is
  v_0 + [m(d, h) − m(0, 0)]: the registered cap of the site, plus the change of
  the family's member against the family's own member at the site at h = 0.
  Both members come from the same grid and the same quadrature, so what they
  have in common drops out of the change.
- With every layer at h = 0 the cells are those of `caps_G29/level1`. This is
  **control (iii)**: a test now, and a line of every block report (the assembly
  with all layers at h = 0 against the unsplit cells of vector 0, to 1e-12).
- The basis. Vector 0 as coded. The other vectors: the POD of the training
  changes m − m(0, 0), with their part along vector 0 removed. If the agent
  sees a numerical reason for the basis as coded, it keeps it and says why;
  the setting above holds in both.
- The family stays on grid A everywhere: a change is then a difference of like
  with like.
- Read on the cells of this setting: stop point 2, G2.12, G2.13, G2.4(c),
  G2.14.
- Reported beside it, no gate: the cells with m(d, h) itself (the scheme as
  first coded), and δ = m(0, 0) − v_0 in the registered measure.
- The manager knows the results of G2.3. None of them enters here: the choice
  follows from the rule above.

**Decision 4. Cores.** All solves of the first block run on 4 cores, the cores
0–3. A control (ii) that is bit for bit is worth more than a number for the
scaling. On 4 cores a solve uses about 2 (efficiency near 50%, the agent's
number from the record).

**Not tested by the plan, on record.** The step of the location grid for the
node-local treatment: G2.4(a) tested it for the cap of the site only, and
outside ±10° there are no tables at half the step. Added to step B6, reported,
no solve: the changes m(d, h) − m(0, 0) from a family with every second node
left out (10° × 5°), against plan A, in the cells through the solved vectors,
with the part of the difference outside their span given in the registered
measure. A wide set of tables at half the step is a new set of tables and
would go to the PI.

**Cost of step B3.** The agent now estimates about 15 core-h (family 0.4, the
lattice at two steps 3 and 11, G2.11 0.2), against 0.9 to 3.4 in the plan. On
record. The finer lattice is needed for G2.13(a) only and is built while the
solves run.

**The order, continued.**
- Now, while the tables build (cores 16–19): decision 3 in the code, with its
  test (control (iii) on the small geometry); the plan note amended, with the
  correction of its compute line.
- When the build has ended (`sky_wide/build.json`, nothing failed, nothing
  left out; at most 16 of the cores 0–19, at most 15 GB): the registered G2.11
  with its result file; the family; the basis; the deficits of the vectors 0
  to 6; the lattice at the coarser step; the dry run of the driver.
- Not before the hand-back: the finer lattice, the scripts of G2.13, G2.4(c)
  and G2.14, the grid check of step B6. They follow while the solves run.
- If stop point 1 is met, the agent stops and says so.
- Hand-back: `c2/solver/WP_SOLVER_REPORT_N2.md`, then the agent stops. No
  boundary solve by the agent; no commit.

**Compute, stage B so far.** B0, the agent: 0.106 core-h, peak 5.1 GB. The
manager's check: 0.014. The tables: running (4.4 core-h at 02:00).

**2026-12-02, stage B: the wide tables are built; the registered G2.11 is run;
stop point 1 is MET (r at 0.003: 261 at level 1, 220 at level 0, against 150).
The work stops and the matter goes to the PI. A calibration in the cells
(G2.11e) is written here as a proposal; it runs only if the PI releases it.**
This entry holds nothing of the reference of G2.3. The agent of the solver gets
it as a copy (`c2/solver/stageA/GATES_STAGE_A_1o.md`).

**The wide tables.** 162 of 162 built, none failed, none left out by the budget
(`sky_wide/build.json`). 19.94 core-h by `time -v`, against an estimate of 22.1;
1 h 49 min on 16 cores. The manager checked every table against its `.sha256`
file: 162 of 162. `sky_wide/` is not written again.

**What came back.** `c2/solver/WP_SOLVER_REPORT_N2.md` (sha256 dfeeeb1a…). The
plan note has an amendment 1 appended (sha256 now 4efc36c8…). The agent stopped
at stop point 1, as ordered. Not made: the basis, the deficits of the vectors,
the lattice, the dry run of the driver with its inputs. No solve has run in
stage B.

**G2.11 at full scale.** Result file `c2/solver/gates/G2.11/G2.11.md` (sha256
2d2d5573…), json 3a6fa3ce…, script `gates/g2_11.py` (sha256 e0d04df4…).
- 207 tables read. 909 of the 931 training members (22 lie below the ground)
  and the 228 held-out ones. The POD of the training vectors, not centred.
- **Level 1 (the read of the gate): r at 0.001 none up to 300; r at 0.003 is
  261.** Level 0: none up to 300; 220.
- Worst held-out entry, in units of B0, against the rank:

  | r | 6 | 20 | 30 | 50 | 100 | 150 | 300 |
  |---|---|---|---|---|---|---|---|
  | level 1 | 1.9e-2 | 9.4e-3 | 7.2e-3 | 5.8e-3 | 5.3e-3 | 4.0e-3 | 3.2e-3 |
  | level 0 | 1.8e-2 | 8.7e-3 | 6.7e-3 | 5.5e-3 | 5.1e-3 | 4.0e-3 | 3.0e-3 |
  | s_r/s_0 | 5.1e-3 | 8.1e-4 | 4.5e-4 | 2.1e-4 | 6.2e-5 | 3.3e-5 | 1.2e-5 |

  (s_r/s_0: the singular values at level 1.)

- **Stop point 1 is met at both levels.**
- The script was changed after the commit ecc0c88, and the gate ran on the
  changed file before it was committed. The change is the lines that evaluate
  the stop point (decision 1: the larger of the two r). The measure is
  untouched (diff read by the manager). It is committed with this entry.
- Reproduced by the manager into `c2/manager/stageB_check/G2.11_rerun/`: the two
  curves and the singular values are equal, entry for entry.

**Against the analog of stage A (G2.11b).**

| | analog (two table sets) | full scale, level 1 |
|---|---|---|
| r at 0.003 | 17 and 25 | 261 |
| r at 0.001 | 95 and 111 | none up to 300 |
| worst entry at r = 20 | 2.8e-3 and 4.0e-3 | 9.4e-3 |
| worst entry at r = 50 | 2.0e-3 and 2.3e-3 | 5.8e-3 |
| worst entry at r = 100 | 9.1e-4 and 1.5e-3 | 5.3e-3 |

At the ranks of the plan (26 to 51) the full family is about 3 times worse than
the analog said, and far more above. G2.11b said of itself that it is not the
rank of the full family.

**More statistics of the residual, by the manager (reported; no solve).**
`c2/manager/stageB_check/G2.11_rerun/extra.py`, the family, vectors and basis of
`g2_11.py`, level 1:

| r | 21 | 26 | 51 | 100 | 150 | 300 |
|---|---|---|---|---|---|---|
| rms over all held-out entries | 3.6e-4 | 3.1e-4 | 2.0e-4 | 1.3e-4 | 1.1e-4 | 7.9e-5 |
| members with an entry above 0.003 (of 228) | 225 | 222 | 94 | 30 | 18 | 6 |
| median worst entry per member | 5.5e-3 | 4.7e-3 | 2.7e-3 | 1.7e-3 | 1.5e-3 | 9.7e-4 |

- The residual is broad. It is not a few members: at r = 26 nearly every
  held-out member has an entry above 0.003.
- From r = 26 on the rms falls about as r to the power −1/2. Every further
  vector removes little.
- The rms is 6 times that of the analog near r = 20 and about 15 times near
  r = 50 (the analog's rms read from the common part and the half difference of
  G2.11b).
- The worst members are all on the lowest lines (cos Z 0.05); from r = 26 on
  they are at 35 km, at the azimuths 150° and 270°.

**What it means.**
- In the registered measure the family is not held by 150 vectors, nor by 300.
  The plan has at most 51.
- The registered measure is per entry and counts the drawn pattern of the
  tables. The cells average over many entries. G2.11d measured this once, on
  the analog: a residual with a worst entry of 2.7e-3 moved no cell by more
  than 0.015% (r = 21), one of 2.05e-3 by 0.025% (r = 50).
- Scaled with these two numbers to full scale: by the worst entry, 0.04% to
  0.09% at n = 26 and 0.03% to 0.07% at n = 51; by the rms, about 0.1% at
  n = 26 and about 0.4% at n = 51. The limit of G2.12 and G2.13 is 0.1%. These
  are scalings from one member of an analog, not measurements. The manager
  cannot say on which side of the limit the scheme falls.
- Whether the floor is the pattern of the tables or a dependence that the
  vectors miss is not known (the agent says the same).
- What is at stake. G2.12 gives its first answer after 26 solves (about 94
  core-h, 31 h on 4 cores) and its last after 51 (about 184 core-h).
- The manager knows the results of G2.3. None of them enters here.

**The work stops** (point 3 of the manager's reading of the release). Nothing of
stage B runs until the PI has answered.

**Code since ecc0c88** (committed with this entry; no solver setting of the
state is touched).
- `family_b.py`: decision 3. Vector 0 is the registered cap of the site,
  normalised; the others are the POD of the training changes m − m(0, 0) with
  their part along vector 0 removed; the never weights follow the same linear
  bookkeeping; the lattice is loaded in the setting or with the member itself.
  The agent saw no reason to keep the basis as first coded.
- `gates/b_block_report.py`, `gates/b_common.py`: control (iii) as a line of
  the block report; the cells with the member itself and δ, reported.
- `gates/g2_11.py`: decision 1 (above).
- `test_family_b.py`: a test of the basis, the never weights and control (iii)
  on a small problem. The same assembly with the member itself does not give
  the cells of vector 0; with the setting it does, to 1e-12.
- New: `gates/run_b3.sh`, the runner of step B3; it stops at stop point 1.
- The manager's re-run of the four test files on the cores 20–23: 20 passed
  (`c2/manager/stageB_check/pytest_N2.log`).

**Put to the PI.** Three choices.
1. A calibration in the cells first (G2.11e below): two solves, about 7 core-h
   and 2.5 h, after about an hour of preparation. It measures what the
   truncation at n = 26 moves, with what follows fixed in advance. **The
   manager recommends this.**
2. Lift the stop without it. The first block starts and G2.12 decides after 26
   to 51 solves.
3. Stop the altitude treatment in this form.

**G2.11e. What the truncation of the basis moves in the cells, at full scale (a
calibration with a rule; a proposal, written before its run; it runs only if
the PI releases it).**
- State: level 1, the machinery and settings of `caps_G29/level1` (cap of 10°,
  grid B, M = 8). The runner with `--layers`.
- Basis: the basis of the setting (decision 3), from the training members.
- Input: Δ_n = x − P_n x. x is a held-out member in the setting,
  v_0 + m − m(0, 0). P_n is the projection on the vectors 0 to n − 1. Δ_n
  enters with its sign, in the units of the deficit, as in G2.11d.
- n = 26, the first n at which G2.12 is tested.
- Two members, one solve each. Member A: the held-out member whose Δ_n has the
  largest entry (the first member of G2.13(b)). Member B: the one whose Δ_n has
  the largest rms; if that is member A, the second largest.
- Read in the 4800 cells: ΔK/K, the response to Δ_n divided by the Φ_cut of
  `caps_G29/level1`. Two measures, as fixed for G2.13(b): the residual at all
  layers alike; the response from the layer of the member's own altitude alone.
- Reported per solve: the member; the worst entry and the rms of Δ_n; the
  largest |ΔK|/K and its cell in both measures; the largest |ΔK|/K of every
  single layer; the cells above 0.1% and above 0.05%; the rms; the pattern over
  species, bands and rows; the ratios to the worst entry and to the rms of Δ_n.
- Controls: for every process the primal against `caps_G29/level1` and control
  (i), as in the driver of the first block.
- What follows, fixed now.
  - Both members within 0.1% in both measures: stop point 1 is lifted. The
    first block starts and the plan goes on as registered.
  - Otherwise: the same two members at n = 51, the largest n of the plan, two
    more solves. Both within 0.1% in both measures: the plan goes on, and the
    PI is told that the basis will need about 51 vectors.
  - Otherwise: the manager recommends to stop the scheme in this form, and the
    matter goes to the PI. What would lower the floor (tables with more draws)
    lies outside the plan.
- What it is not. Two members, not the family. The attachment at all layers
  alike is not a bound in either direction for the node-local one. It does not
  replace G2.12 or G2.13. If G2.12 later passes at an n that was solved here,
  the solve of member A at that n is the first solve of G2.13(b) and is not run
  twice.
- One script, `gates/g2_11e.py`, one result file,
  `c2/solver/gates/G2.11e/G2.11e.md`, never overwritten; it quotes this text
  from the agent's copy. The solves go through one driver with the guards of
  the driver of the first block, from an exported commit, started by the
  manager, one process at a time on the cores 0–3.
- Compute: two solves at most 7.5 core-h (four at most 15); the basis, the
  inputs, the script and its tests at most 0.5.

**Compute, stage B so far: 20.58 core-h, no solve.** The tables 19.94. The
agent 0.56 (B0 0.106; the family 0.41, G2.11 0.03, tests 0.02). The manager's
checks 0.075.

**2026-12-02. The PI's answer ("Do that"): G2.11e is released. What its text left
open is fixed here, before its run. The order.** This entry holds nothing of the
reference of G2.3. The agent of the solver gets it as a copy
(`c2/solver/stageA/GATES_STAGE_A_1p.md`).

**What was put to the PI.** The result of G2.11 (261 against 150), the three
choices of the entry before this one with the manager's recommendation of the
first, and the question "Shall I run the two test solves?". The PI was told the
rule: within 0.1% at 26 vectors the plan continues by itself with the first
seven solves; if not, the same at 51; if not again, the manager recommends to
stop the scheme and comes back.

**The PI's answer, in full:** "Do that".

**The manager's reading.**
1. G2.11e is released as written in the entry before this one: two solves at
   n = 26 and, by its rule, two more at n = 51. Nothing else is released.
2. Stop point 1 holds for the first block until the rule of G2.11e lifts it.
   If it does, the first block starts without a further question and the PI is
   told the numbers.
3. If the rule ends with the recommendation to stop the scheme, the work stops
   and the matter goes to the PI.
4. All other limits stand: 24 cores, 35 GB, one boundary solve at a time, the
   blindness rules, compute counted and reported.

**Fixed before the run (what the text of G2.11e left open).**
- The rms that chooses member B is taken over all entries of Δ_n in the
  registered measure. The two members are chosen at n = 26 and kept at n = 51.
- "The layer of the member's own altitude" is the layer of the scheme (the 12
  layers and the one above 50 km) that holds the member's altitude h, both
  branches together. The largest |ΔK|/K of every single layer is given for
  these 13 layers.
- The inputs at n = 51 are made together with those at n = 26, with their
  sha256. They are solved only if the rule asks for it; the driver then goes on
  by itself.
- The result file is written once: after n = 26 if both members are within
  0.1% in both measures, otherwise after n = 51, with both ranks in it. In
  between the script writes an interim file, which is not the result file.
- Solves and inputs go to `c2/solver/caps_G211e/`. Nothing there is ever
  overwritten.
- A cell counts as within 0.1% if |ΔK|/K is at most 0.001, unrounded.

**While the calibration runs.** What the first block needs and is not a solve
is prepared: the deficits of the vectors 0 to 6, the lattice at the coarser
step, the dry run of the block's driver. About 3 core-h, lost if the scheme is
stopped. No solve of the first block starts before the rule lifts the stop.
The finer lattice and the scripts of G2.13, G2.4(c) and G2.14 wait for that.

**The order.**
- The agent, on at most 16 of the cores 0–19 while no solve runs, at most
  15 GB:
  - amendment 2 of the plan note, before any run: what the script computes, how
    the members are chosen, the controls;
  - the basis of the setting (`family_b.py basis`), with the held-out residual
    against n for the setting, reported;
  - the four inputs (members A and B at n = 26 and at n = 51);
  - `gates/g2_11e.py` with its tests; a driver with the guards of
    `gates/run_block_B1.sh` (an exported commit, one process at a time on the
    cores 0–3, the primal check and control (i) after every process, nothing
    overwritten, a guard on the memory and on the core-h), and its dry run;
  - hand-back `c2/solver/WP_SOLVER_REPORT_N3.md`, then the agent stops. No
    boundary solve by the agent; no commit.
- The manager verifies, commits, and starts the driver on that commit.
- While the solves run the agent is resumed on the cores 4–19 for the
  preparations named above.

**Compute.** As in the text of G2.11e: two solves at most 7.5 core-h, four at
most 15; the preparation at most 0.5. Stage B stands at 20.58 core-h.

**2026-12-02, G2.11e is prepared: the basis of the setting, the two members, the
four inputs, the script and the driver. One correction and three readings fixed
before the run. The manager starts the driver on the commit of this entry.**
This entry holds nothing of the reference of G2.3. The agent of the solver gets
it as a copy (`c2/solver/stageA/GATES_STAGE_A_1q.md`).

**What came back.** `c2/solver/WP_SOLVER_REPORT_N3.md` (sha256 c40dedfd…); the
plan note with amendment 2, written before the basis was run, and a note to it
(sha256 now 201d305e…). No solve, no existing source file changed. New:
`gates/g2_11e.py` (a11f1311…), `gates/test_g2_11e.py` (f6819a32…),
`gates/run_g2_11e.sh` (0cb7c5ff…). Tables: `stageB/b3/basis.npz` (71a17920…),
`caps_G211e/inputs/` (four inputs and `inputs.json`, read-only).

**The basis of the setting** (decision 3; 200 vectors). Held-out residual of the
setting, x − P_n x over the 228 members, in units of B0:

| n | 7 | 26 | 36 | 51 | 100 | 200 |
|---|---|---|---|---|---|---|
| worst entry | 2.0e-2 | 6.8e-3 | 6.0e-3 | 5.5e-3 | 5.3e-3 | 3.8e-3 |
| rms, all entries | 7.8e-4 | 3.1e-4 | 2.5e-4 | 2.0e-4 | 1.35e-4 | 9.4e-5 |

The setting is at the level of the basis of G2.11. It does not lower the floor.
This closes the open point of report N2.

**The two members** (chosen at n = 26, kept at n = 51; offsets in km).

| input | member (cos Z, azimuth, altitude, offset) | worst entry | rms | ν |
|---|---|---|---|---|
| A, n = 26 | (0.05, 270°, 35 km, down 50) | 6.77e-3 | 3.31e-4 | −2.0e-4 |
| B, n = 26 | (0.05, 150°, 35 km, up 50) | 6.75e-3 | 5.42e-4 | +2.3e-4 |
| A, n = 51 | the same | 5.08e-3 | 2.71e-4 | +1.8e-5 |
| B, n = 51 | the same | 3.62e-3 | 3.15e-4 | +1.0e-4 |

ν is the weight left on the chains that never reach the injection sphere (below).

**Fixed before the run.**
1. **A slip of the manager: the scheme has 12 layers, not 13.** The entry
   before this one says "the 12 layers and the one above 50 km" and "these 13
   layers". The layers of the scheme are 11 between 0 and 50 km and the one
   above, 12 in all (`layers.COARSE_KM`). Read: every layer of the scheme; the
   list per layer has 12 entries. Both members lie in the layer from 34 to
   42 km. The result file quotes the two earlier texts with the slip; the
   correction is this entry.
2. **The 11 chains that never reach the injection sphere.** The inputs carry
   ν·b0 there, with ν = 1 − Σ c_j ν_j, the bookkeeping of the scheme's own
   vectors (`family_b.mode_deficit`). G2.11d had 0 there. The text of G2.11e
   does not say. **Kept as the agent made it.** Reason: G2.11e measures what the
   truncation of the scheme leaves out, and in the scheme a node's deficit on
   these chains is Σ c_j ν_j b0 against b0. Size: |ν| at most 2.3e-4; these
   chains hold 2% of the summed |deficit| of the inputs at n = 26. The ratios
   to G2.11d differ by this; it is small.
3. **The guard on memory**, as the agent read it: the process is polled every
   10 s and killed above 30 GB; a peak above 30 GB by `time -v` stops the
   driver; no process starts with less than 28 GB available.
4. Accepted as written in amendment 2: the second measure divides by the Φ_cut
   of `caps_G29/level1`, as the first; the rms in the ratios is the member's
   rms over all entries; at n = 51 the script evaluates n = 26 again and stops
   if it differs from the interim file.

**What the rule picked, and what it leaves out.** Both members are at 35 km and
cos Z 0.05. No member at 15 km is solved. At n = 26 the held-out members at
15 km have a worst entry of up to 6.2e-3 and an rms of up to 4.0e-4 (manager's
check): the same size. This belongs to "what it is not" of G2.11e: two members,
not the family. G2.13(b) has its own members.

**The manager's verification** (`c2/manager/stageB_check/`; no solve).
- The three new files read in full.
- Tests re-run on the cores 20–23: 25 passed (`pytest_N3.log`): those of
  G2.11e and of the first block, `test_family_b.py`, `test_layers.py`.
- The inputs recomputed without the script (`G2.11e_check/check_inputs.py`): the
  residuals by a least-squares fit on the first n vectors. The same two
  members; Δ_n equal within 1.1e-14; the coefficients within 1.1e-13; ν within
  2e-15; the deficit on the chains that reach the sphere equal bit for bit, on
  the others within 2e-16; the four sha256 as in `inputs.json`; the first 60
  vectors orthonormal to 4e-15; over all held-out members the worst entry and
  the rms at n = 26 and 51 as in the table above.
- The lines of the driver that watch the memory, rehearsed on a harmless
  process: the normal branch and the kill branch both end as written.

**Not tested: the driver with a real solve** (the export, the script on real
tangents with layers). A failure there loses no solve: finished tangents files
are kept and a restart skips them. If the script must be corrected after the
solves, both versions are named here. A weakness of the core-h guard: the time
file of a stopped process is renamed and not counted; the manager counts by
hand.

**The order.**
- The manager starts, on the commit of this entry:
  `zsh tools/cascade3d/gates/run_g2_11e.sh --commit <SHA> --cores 0-3`.
- Exit 0: within at n = 26, stop point 1 is lifted. Exit 20: within at n = 51.
  Exit 30: not within at n = 51, the recommendation to stop, to the PI. Any
  other exit is a failure of the run, not a result.
- While it runs the agent prepares, on the cores 4–19, what the first block
  needs and is not a solve (the entry before this one).

**Compute.** The agent 0.041 core-h (147 core-s by `time -v`). The manager's
checks 0.03. Stage B stands at 20.65 core-h, no solve.

**2026-12-02, G2.11e is run: not within 0.1% at n = 26 nor at n = 51. By its rule
the manager recommends to stop the scheme in this form; the matter goes to the
PI. Stop point 1 is not lifted and the first block is not started.**
This entry holds nothing of the reference of G2.3. The agent of the solver gets
it as a copy (`c2/solver/stageA/GATES_STAGE_A_1r.md`).

**The result.** `c2/solver/gates/G2.11e/G2.11e.md` (sha256 2d7a13a7…), `.json`
(3cb6eac1…); the interim file after n = 26 is `interim_n26.md` (28a72cd2…).
Largest |ΔK|/K over the 4800 cells, in brackets the cells above 0.1%:

| n | member | rms of Δ_n | all layers alike | own layer [34, 42) km |
|---|---|---|---|---|
| 26 | A | 3.31e-4 | 0.1376% (18) | 0.0164% (0) |
| 26 | B | 5.42e-4 | 0.2229% (405) | 0.0286% (0) |
| 51 | A | 2.71e-4 | 0.1252% (17) | 0.0155% (0) |
| 51 | B | 3.15e-4 | 0.0796% (0) | 0.0103% (0) |

- n = 26: both members are above 0.1% at all layers alike. Not within.
- n = 51: member A is above 0.1% at all layers alike (17 cells; the largest in
  nue, 0.63–1 GeV, row 0). The other three readings are within. Not within.
- The script ended with exit 30. By the rule of G2.11e the manager recommends
  to stop the scheme in this form, and the matter goes to the PI.
- Also in the file. The ratio of the largest |ΔK|/K to the rms of Δ_n at all
  layers alike is 4.16 and 4.11 at n = 26, 4.61 and 2.53 at n = 51; for the own
  layer 0.33 to 0.57. The layers between 14 and 34 km carry most of the
  response: member A at n = 51 gives 2.1e-4, 4.2e-4 and 4.2e-4 in the three
  single layers there and 1.6e-4 in its own.
- G2.13(b) as registered asks for 0.1% in both measures, and its first member
  is member A. As registered it would fail at both ranks solved here, and the
  plan has no rank above 51.

**The run.**
- The driver on commit 9075ac0 from the export `stageB/code_9075ac0`, cores 0–3,
  one process at a time. A_n26 12:23–13:45, B_n26 13:45–15:02, the evaluation
  at n = 26 (exit 10, the interim file), A_n51 15:02–16:16, B_n51 16:19–17:37,
  the evaluation at n = 51 at 17:37 (exit 30).
- A failure of the run at 16:16:42, not a result (exit 4). The AFS token of the
  session had expired. numpy lives in the venv on AFS, so the check after the
  last process of A_n51 could not import it (`module 'numpy' has no attribute
  'load'`). No check gave a wrong number and no solve was lost. The token was
  renewed (`aklog`) and the driver started again at 16:18 with the same command
  and commit (log `run_g2_11e_20261202_restart1.log`; the first log is kept).
  It checked the four files of A_n51 again, combined them, and went on.
- Checks, all 16 processes: the primal bit for bit against `caps_G29/level1`;
  control (i) at most 1.2e-15. In the cells the sum of the layers agrees with
  all layers within 5e-8, as the script reports it.
- Memory: polled peak 19.3 GB in the first process of a solve, at most 16.7 GB
  in the others. No guard acted. The script was not changed after the solves
  (a11f1311…).

**The manager's checks** (`c2/manager/stageB_check/G2.11e_check/`; no solve).
- `check_cells.py`: the measure at all layers alike from the combined cells
  files alone, without the script. The four largest values, their cells, the
  counts above 0.1% and 0.05% and the rms are those of the result file
  (`check_cells_4.json`).
- Said openly: the manager ran this check on A_n51 at 16:25, while B_n51 was
  running, and knew from then on how the rule would end. The solve was left to
  finish: the text asks for both members at n = 51.

**What the manager reads beside it (no solve; indications, not gates, and no
part of the rule).**
- More vectors (`resid_vs_n2.py`; it reproduces the four inputs exactly). The
  rms of Δ_n falls slowly: member A 2.7e-4 at n = 51, 2.2e-4 at 100, 1.8e-4 at
  150; the largest over the 228 held-out members 3.9e-4, 2.9e-4, 2.4e-4 and
  2.0e-4 at n = 51, 100, 150 and 200. With the largest measured ratio (4.6)
  member A comes below 0.1% near n = 100 and every held-out member only near
  n = 200 [e]. The plan ends at 51.
- How alike the left-overs of the layers are (`layers_coherence.py`). Four
  lines of sight, (c, φ) = (0.05, 270°), (0.05, 150°), (0.05, 30°) and
  (0.2, 270°); members without offset at the node altitudes of the 12 layers.
  At n = 51:
  - the rms of Δ_n grows with the altitude: on the line of member A 2.1e-4 at
    17 km, 2.7e-4 at 30 km, 4.3e-4 at 46 and at 50 km;
  - the cosine between neighbouring layers among 17, 23, 30 and 38 km is 0.53,
    0.75 and 0.76 on the line of member A, and 0.05 to 0.57 on the other three.
    They are neither the same, as "all layers alike" takes them, nor unrelated;
  - a crude combination [e] (the single-layer responses of a solved member,
    scaled by the rms of each layer, combined with these cosines): 0.03% to
    0.11% over the four lines and both solved members, the largest 0.107% on
    the line of member A. The same sizes give 0.132% with all cosines at 1 and
    0.063% with all at 0.
- The held-out members at 15 and at 35 km of one line (`resid_vs_n2.py`): mean
  cosine 0.06 at n = 51. Members of one node with different offsets: 0.55.
- The reading [e]: at 51 vectors the truncation moves the worst cells by about
  0.1%. The measure at all layers alike overstates it on most lines, and
  little on the worst one. No rank of the plan leaves a margin below the limit.
- A first version of `resid_vs_n2.py` took m alone instead of x. It is kept as
  `resid_vs_n_VOID.*` with a note and is not used.

**What is put to the PI.** The recommendation fixed in advance: stop the scheme
in this form. Nothing below is released; each lies outside the plan.
1. Stop. The solver then has no treatment of the altitude within the plan.
2. Lower the floor where it arises: tables with more draws. A first step with
   no solve: a second draw of the 207 tables the family reads ([e] about 25
   core-h, from the cost of the first draw) and the residuals again. It says
   whether the floor is the pattern of one draw. Only if it is: more draws,
   and G2.11e again.
3. More vectors: [e] 100 to 200, that is 360 to 720 core-h of solves and 5 to
   11 days at one solve at a time.
4. Measure the attachment as the scheme makes it, one residual per layer. It
   changes the registered measure of G2.13(b), which is the PI's decision. By
   the indication above it would land near the limit, not clearly below it.

**The preparations of the first block (hand-back N4), on record.**
- `c2/solver/WP_SOLVER_REPORT_N4.md` (a953976c…). No solve. Made: the deficits
  of the vectors 0 to 6 (`stageB/b3/inputs/mode_00.npz` to `mode_06.npz`,
  `modes.json` 4b1b549a…); the lattice of step 1 (9504 nodes, 61 coefficients
  each, 16 parts); the dry run of the driver of the first block on commit
  9075ac0 (exit 0).
- The manager's check (`c2/manager/stageB_check/B1_check/`): the 24 sha256; the
  vectors 1 to 6 rebuilt bit for bit and vector 0 within 9.7e-16; the lattice
  complete, every node once; its 237 nodes that are training members equal to
  the family bit for bit.
- Not tested: the driver of the first block with a real solve. The first block
  is not started. Its inputs stay.

**Compute.** G2.11e: 13.18 core-h by `time -v` (the four solves 3.47, 3.26,
3.16 and 3.28; the evaluations 36 core-s), within its 15. The agent's
preparations of the first block 3.50 (estimate 3). The manager's checks 0.02.
Stage B stands at 37.35 core-h, four solves.

**2026-12-02, evening. The PI's answer on G2.11e: the scheme is not stopped and
the manager chooses the way. The choice: more draws of the tables. A measurement
with a rule first (G2.11f); what follows it, fixed now; the order.**
This entry holds nothing of the reference of G2.3. The agent of the solver gets
it as a copy (`c2/solver/stageA/GATES_STAGE_A_1s.md`).

**What was put to the PI.** The result of G2.11e (not within 0.1% at n = 26 nor
at n = 51), the recommendation fixed in advance (stop the scheme in this form)
and four choices: (1) stop the scheme; (2) test whether the floor is the drawn
pattern of the tables, with a second draw; (3) more vectors, 100 to 200; (4)
another measure. The manager added that only the second tells something new.

**The PI's answer, in full:** "Do whatever you think is best except option 1. I
want this to succeed. I know you can do it".

**The manager's reading.**
1. The scheme is not stopped. The way forward is the manager's choice, work
   outside the plan included (more draws, more vectors, another measure).
2. The gate rules stand. G2.11e stays on record as not within its limit. No
   limit is moved after a run: the 0.1% of G2.12, of G2.13 and of the
   calibration stays. "I want this to succeed" is not read as leave to lower a
   bar.
3. Compute is counted and reported. The manager sets a ceiling for the step
   below and reports to the PI after every result.
4. All other limits stand: 24 cores, 35 GB, one boundary solve at a time, the
   blindness rules, no contact outside.
5. Not released: C3, any Monte Carlo, stage C, the re-run of G2.3 before the
   altitude treatment is in.
6. The manager knows the results of G2.3. None of them enters the choice.

**The choice: lower the floor at its source, with more draws of the tables.**
- What failed. G2.11: the worst held-out entry flattens near 3e-3 to 6e-3 from
  r = 50 on. G2.11e: member A at n = 51 moves a cell by 0.1252% with all layers
  alike (limit 0.1%); the rms of its Δ_n falls slowly, 3.31e-4 at 26 and
  2.71e-4 at 51, and by the manager's check without a solve 2.18e-4 at 100 and
  1.56e-4 at 200.
- What a table is. For every state (45 line nodes, 36 sectors, 31 rungs) one
  direction is traced: one azimuth drawn in the sector, one rigidity drawn in
  the half-interval, verdict 0 or 1. The draws come from one seed and are the
  same in all tables (`boundary.SkyTable.states`). What the scheme stands for
  is the forbidden share of the sector and interval. One draw samples it with
  one point.
- Why the floor is likely this pattern. G2.11b: with two disjoint table sets
  the residuals of the same members correlate at +0.03 to +0.18, and their
  half difference is as large as their common part. The residual belongs to
  the table set more than to the member. The design note names it (risk R1).
  The slow fall of the rms with n is what a pattern without structure gives.
  At full scale it is not measured. G2.11f measures it.
- Why not the other ways first. More vectors fit the pattern without removing
  it: about 100 for member A and about 200 for all members [e], 360 to 720
  core-h. Another measure changes a registered gate and, by the manager's
  check of the layers, lands at the limit. A draw costs about 25 core-h and no
  solve, and brings the family nearer to what it stands for.
- How. A member reads the tables by sector and is linear in them
  (`family.column_many`): the member of the mean of K draws is the mean of the
  members. A draw is the full set of the 207 tables of the family with another
  seed, in a new directory, built by the builder of the registered tables (the
  export `code_d7ede51`) with the same settings.
- What does not change. The registered tables (`sky/`, `sky_wide/`: draw 1)
  and every solver setting of the state. The base of the scheme stays the
  registered state at zero altitude, v_0 (decision 3).
- What changes if G2.11f says go (rule 4: a setting changed after a failed
  gate, with its reason). The family reads the mean of K = 4 draws instead of
  one draw: the changes m − m(0, 0), the basis, the lattice. Reason: G2.11
  (stop point 1 met) and G2.11e.

**G2.11f. The share of the draw in the residual (no solve; a measurement with a
rule; written before its run).**
- Tables: draw 2, seed 20261202, into `c2/solver/sky_draws/d2/`. First the
  tables that m(0, 0) and the held-out members read: 125 of the 207 by the
  manager's count (`c2/manager/stageB_check/draws_check/tables_read.json`),
  about 14 core-h.
- Control of the builder, before the first table: one registered table built
  again with the registered seed 20261123 into a scratch directory has the
  verdicts of the registered one, bit for bit.
- Basis: the registered one (`stageB/b3/basis.npz`, draw 1). P_n as in G2.11e.
- For every held-out member X and k = 1, 2: x_k = v_0 + m_k(X) − m_k(0, 0),
  with m_k read from the tables of draw k alone; r_k = x_k − P_n x_k; n = 26
  and 51.
- Control: r_1 of the members A and B of G2.11e has the rms of
  `gates/G2.11e/G2.11e.json` (3.311e-4 and 5.423e-4 at 26; 2.715e-4 and
  3.151e-4 at 51), to four digits.
- The measure: τ = (r_1 · r_2) / (r_1 · r_1). If r_k is a part common to the
  draws plus a part of draw k, and the parts of the two draws are unrelated,
  r_1 · r_2 estimates the square of the common part, and τ is its share in
  the registered residual. For one member; and pooled, with the sums of
  r_1 · r_2 and of r_1 · r_1 over the held-out members.
- Reported at n = 26 and 51: per member τ, the rms of r_1 and of r_2, their
  cosine, the rms of their mean and of x_2 − x_1; the pooled τ.
- The rule, read at n = 51.
  - Pooled τ at most 0.5 and τ of member A of G2.11e at most 0.64: the floor
    is mostly the draw. The rest of draw 2 and the draws 3 and 4 are built,
    and what is fixed below follows.
  - Otherwise: no further table is built. The manager weighs the other ways
    (more vectors; the gradient source about each node, stage 2 of the design
    note) and writes the choice here before any run. The PI is told.
- Why these numbers. With K draws the variance of the drawn part falls to 1/K
  [e: unrelated draws]. Member A at n = 51 needs its response times 0.8
  (0.1252% to 0.1%), a variance times 0.64. With four draws,
  τ + (1 − τ)/4 ≤ 0.64 gives τ ≤ 0.52. With any number of draws, τ ≤ 0.64.
  One member's τ is less sure than the pool's, so member A gets the wider
  bound.
- What it is not. Two draws. The basis is that of draw 1 and has taken up a
  part of the pattern of draw 1, so r_2 is expected larger than r_1; τ does
  not need them equal. It says nothing on the cells: that is G2.11g.
- One script, `gates/g2_11f.py`, one result file,
  `c2/solver/gates/G2.11f/G2.11f.md`, never overwritten; it quotes this text
  from the agent's copy.
- Compute: the 125 tables about 14 core-h; the script at most 0.3.

**What follows a go, fixed now.**
- The other 82 tables of draw 2. Draws 3 and 4: seeds 20261203 and 20261204,
  into `sky_draws/d3/` and `d4/`. K = 4 with draw 1. About 25 core-h a draw.
- The family of every draw, and their mean. The basis of the setting from the
  mean of the training members (vector 0 stays v_0). All in a new directory,
  `stageB/b4/`; `stageB/b3/` is not touched.
- Reported without a solve, for K = 2, 3 and 4 (the mean of the first K
  draws): G2.11 in its registered measure, into `gates/G2.11_K2/`, `_K3/`
  and `_K4/`; the rms of Δ_n of the held-out members against n; Δ_n of the
  members A and B of G2.11e. The registered result of G2.11 stands.
- G2.11g, the calibration in the cells on the family of four draws: the text
  of G2.11e and its fixed points, word for word, with these changes only. The
  family, the basis and the two members are those of the four draws (the
  members chosen by the rule of G2.11e in the new family). Solves and inputs
  go to `c2/solver/caps_G211g/`, the result to `c2/solver/gates/G2.11g/`. The
  limit is 0.1% in both measures, as before.
  - Both members within at n = 26: stop point 1 is lifted. The first block
    starts on the new family (new inputs, new lattice) and the plan goes on
    as registered.
  - Otherwise the same two members at n = 51. Both within: the plan goes on,
    and the PI is told that the basis needs about 51 vectors.
  - Otherwise: the matter goes to the PI with the numbers. The next lever
    (more draws, more vectors, the gradient source) is chosen with what was
    measured and written here before any run.
- Stop point 1 holds for the first block until G2.11g lifts it.
- The inputs of the first block made from one draw (`stageB/b3/inputs/`, the
  lattice at step 1) are kept and not used.
- The PI gets a report after G2.11f and after G2.11g, and can stop the work at
  any time.

**The ceiling of this step, set by the manager.** Tables: three draws, about 75
core-h. Families, bases, lattice, inputs: about 10. G2.11g: at most 15. The
agent: at most 3. About 105 core-h in all. The plan of stage B said 110 to 265
core-h without any of this. What goes beyond is told to the PI before it is
spent.

**The order.**
- The agent (resumed). No boundary solve, no table of a draw, no commit. On the
  cores 4–19 while no table builds, on the cores 20–23 while tables build; at
  most 10 GB. Two hand-backs, so that the tables can start early.
- First hand-back (`c2/solver/WP_SOLVER_REPORT_O1.md`):
  - a note of what is fixed, before any run: `stageB/PHASE_B2_PLAN.md`;
  - the builder of a draw: the draw's number gives its seed and its directory;
    nodes of `sky/` are allowed in a draw directory; `sky/` and `sky_wide/`
    are refused as output; the seed, the nodes and the code record go into
    `build.json`; lanes of 4 on the cores 0–19, every table under `time -v`,
    a guard on the core-h, nothing overwritten, a restart goes on where the
    build stopped; the control of the builder as an option; its dry run;
  - the node lists: the 125 (its own count, checked against the manager's)
    and the other 82.
- The manager verifies, commits, and starts the 125 tables of draw 2.
- Second hand-back (`c2/solver/WP_SOLVER_REPORT_O2.md`), while they build:
  - `family_b.py`: the tables of a draw, the family of a draw, the mean of
    draws, the basis and the lattice of the mean; the registered path (draw 1,
    `stageB/b3/`) bit for bit as before;
  - `gates/g2_11f.py` with its tests;
  - a runner of the family chain (families, means, bases and the G2.11 report
    for K = 2, 3, 4) on at most 4 cores.
- The manager verifies, commits, runs G2.11f, and by its rule starts the other
  tables.
- G2.11g (its script, its driver, its inputs) is prepared by the agent while
  the draws build. The manager starts it.

**Compute.** The manager's count of the tables read: 217 core-s (0.06 core-h).
Stage B stands at 37.41 core-h, four solves.

**2026-12-02, night. G2.11f run and on record: no go. By its rule no further
table is built. The manager's choice, before any run: the first block starts;
one solve for the size of a draw in the cells (G2.11h, reported); the limit of
G2.13(b) goes to the PI before that gate runs. The order.**
This entry holds nothing of the reference of G2.3. The agent of the solver gets
it as a copy (`c2/solver/stageA/GATES_STAGE_A_1t.md`).

**What was done under the entry before this one.**
- Hand-backs O1 and O2 of the agent (`WP_SOLVER_REPORT_O1.md` 49a83820…,
  `O2.md` f46ca5d3…): the builder of a draw, the family of a draw, the script
  of G2.11f, the runner of the chain. Commits `f41a2e0` and `0cfd3ca`. No solve.
- The manager's checks (`c2/manager/stageB_check/draws_check/`): the tests (5
  and 21 passed); the two node lists made independently, equal to the agent's
  (125 tables for the held-out members and m(0, 0), 82 others); the builder's
  control (a registered table rebuilt with the registered seed: bit for bit).
- A slip of the manager: its brief wrote m(0, 0) with c = 0. The code has
  c = 1, no shift, no altitude, no offset. No effect: the node lists do not
  depend on it, and the checks below use the member of the code.
- Added to the script of G2.11f before its run: a second control (the held-out
  members of draw 1 made afresh against the stored vectors, at most 1e-10). It
  changes neither the measure nor the rule.
- The 125 tables of draw 2 (seed 20261202; `c2/solver/sky_draws/d2/`,
  `build_20261202_182234.json` 544136b1…): exit 0, nothing failed, 13.71
  core-h, 60 min on 20 cores.

**G2.11f, the result (run once; `c2/solver/gates/G2.11f/G2.11f.md` dad3bcd1…,
`.json` a1ec5b79…, read-only).** Exit 10: **no go.**

| | pooled τ | τ of member A | τ of member B |
|---|---|---|---|
| n = 26 | 0.674 | 0.497 | 0.552 |
| n = 51 | **0.618** (limit 0.5) | **0.680** (limit 0.64) | 0.384 |

- Both controls exact (0.0e+00): the rms of A and of B against G2.11e; draw 1
  made afresh against the stored vectors.
- Pooled rms per entry at n = 51: the residual in draw 1 2.00e-4; the same
  members of draw 2 in the same basis 1.26e-3; the change of a member between
  the two draws 1.34e-3.
- τ over the 228 members at n = 51: median 0.67, from −0.22 to 1.21.
- Cost 0.136 core-h, 1.7 GB.
- The manager's own check (`tau_check.py`: its own stack of draw 2 from the 125
  files, its own projection): τ of every member equal to the gate's within
  3e-14; the pooled values equal.

**By the rule: no further table is built.** The 82 other tables of draw 2 and
the draws 3 and 4 are not built. The chain of the draws, the families of the
mean and G2.11g do not follow. G2.11e and G2.11f stand as they are.

**What the manager reads beside it (no solve, no table; indications, no gate;
`common_part.py` and `real_rank.py` in the same directory).**
- What τ is, exactly: τ = 1 + r_1·(x_2 − x_1) / |r_1|², with r_1 the residual
  in draw 1. It is the part of the residual that does not lie along the
  member's own change between the draws.
- The model behind the rule keeps the subspace as it is and divides the drawn
  part by the number of draws: with four draws member A at n = 51 comes to
  about 0.109% [e], not within. A basis made from the mean of the draws could
  do better than this model. By how much is not known, and by the rule it is
  not measured.
- The content of the vectors 26 to 50 of member A (88% of its square is not
  common to the draws) moves the cells with the same ratio (3.8 per rms entry)
  as the residuals do (2.5 to 4.6). The cells do not look away from the drawn
  pattern: no gain from a basis ordered by what the cells see.
- More vectors of the registered basis: the rms residual of member A is
  2.72e-4 at 51, 2.18e-4 at 100, 1.81e-4 at 150, 1.56e-4 at 200. With the
  ratio 4.6: about 0.100%, 0.083% and 0.072% at 100, 150 and 200 [e].
- One draw itself: the change of a member between two draws is 1.34e-3 rms per
  entry, about 0.95e-3 for one draw. That is 4.7 times the residual at 51
  vectors (2.00e-4). What it moves in the cells of the scheme has not been
  measured by any gate.
- `real_rank.py` (the spectrum of the part common to both draws inside the
  held-out members): run, not used. The 228 held-out members are 12 lines with
  19 attachments each; a spectrum taken inside them says nothing on the family.

**The ways, weighed.**
1. More draws. Closed by the rule. The model gives member A about 0.109% with
   four draws: not clearly within either.
2. The gradient source about each node (stage 2 of the design note). It aims
   at the error of the attachment in the later generations (G2.4(c1)), not at
   the truncation of the basis. It does not answer G2.11e. Not now.
3. More vectors than 51. Member A near 0.100% at 100 and 0.083% at 150 [e]:
   165 to 330 core-h and 3 to 6 days beyond n = 51, for a margin of a fifth at
   best. Not chosen now. The registered G2.12 ends at 51.
4. Another scheme (candidate E of the design note, exact): 1500 to 2000
   core-h. Not chosen.
5. The measure or the limit of G2.13(b): the PI's decision (below).

**The choice.** The solves of the registered basis start now, with the gates
as registered.
- Why now. The PI has excluded stopping. No further table is built, so the
  registered basis (`stageB/b3/basis.npz`, draw 1) is final and its vectors
  are nested: every way that is left uses the vectors 0, 1, 2, … in this
  order. A solved vector stays usable in any later basis. The first block is
  the first test of what the scheme is for: stop point 2, and the cells of a
  uniform attachment at 15 km rebuilt against the direct solve (a move of up
  to 12.63%). No calibration has replaced that test.
- **Stop point 1.** It went to the PI, as it asks, and the PI answered twice.
  The manager had tied the start of the first block to a calibration within
  0.1% (G2.11e, then G2.11g). G2.11e is not within; G2.11g does not run. The
  manager lifts its own hold with this entry, under the PI's word of 18:15
  ("Do whatever you think is best except option 1"). Said openly: the hold is
  lifted without the calibration having passed. No gate is changed by it.
- **Known in advance, and said.** G2.13(b) as registered tests member A at all
  layers alike and at its own layer, each within 0.1%. G2.11e measured member
  A at n = 51: 0.125% at all layers alike (17 cells above 0.1%), 0.016% at its
  own layer. So at every n of the registered G2.12 (26 to 51) G2.13(b) would
  not pass on its first measure. The manager changes neither the measure nor
  the limit. The question goes to the PI now and is to be answered before
  G2.13 runs. Until then G2.13(b) stands as registered and is not run.
- **The manager's recommendation to the PI on G2.13(b), fixed now**, before the
  first block and before G2.11h: the measure at the member's own layer keeps
  0.1%; the measure at all layers alike is reported with the limit that the
  design note proposed for the basis in the cells, 0.5%. Reasons, all open:
  the scheme never puts one member on all layers at once (cosines of 0.05 to
  0.76 between the layers of a line; the crude combination gave 0.03% to
  0.11%); the grid of locations is accepted at 0.39% against 0.5% (G2.4(a));
  0.1% in the first measure needs 100 to 150 vectors [e]. If the PI keeps the
  gate as registered, way 3 is what is left, and the list of G2.12 is to be
  extended before its run.
- G2.12 stays as registered (n = 26, then 31 to 51; within 0.1% in every cell;
  no pass at 51: to the PI, and no further solve). Stop points 2 to 5 stay.
- The manager knows the results of G2.3. None of them enters the choice or
  the recommendation.

**G2.11h The size of one draw of the tables in the cells (one solve; reported,
no gate, no rule).** Written before its run.
- Input: Δ = x_2 − x_1 of member A (held-out member 113; (0.05, 270°, 35 km,
  down 50)), with x_k = v_0 + m_k − m_k(0, 0) as in G2.11f: the member from the
  125 tables of draw 2 minus the same member from draw 1. v_0 drops out.
- Solved as one boundary with the layered output, like the inputs of G2.11e
  (17 tangents, four processes, cores 0–3), from an exported commit.
- Reported, in the measures of G2.11e: the largest |ΔK|/K over the 4800 cells
  and the number of cells above 0.1%, at all layers alike and at the member's
  own layer; the rms of Δ per entry; the ratio of the two.
- What it is: the change between two draws. One draw against the mean of many
  is about 0.7 of it [e]. Beside it stands the truncation of member A at
  n = 51 in the same measures (0.125% and 0.016%).
- What it is for: the size of the frozen draw of the tables in the cells of
  the altitude scheme, which no gate has measured (risk R1 of the design
  note). It goes to the PI. No gate hangs on it. If it is large, more draws
  for the sake of the tables themselves would be a question for the PI: the
  rule of G2.11f stands for the manager.
- Controls: the input equals the difference of the vectors of G2.11f to 1e-12;
  the primal as in G2.11e; the sum over the layers against the unsplit
  response.
- Compute: one solve, about 3.5 core-h.

**The sequence, fixed now.**
1. The first block (vectors 0 to 6): `gates/run_block_B1.sh --commit 9075ac0
   --cores 0-3`, from the export on record (`stageB/code_9075ac0/`), the code
   of the four solves of G2.11e and of the driver's dry runs (the second one
   tonight, `stageB/dryrun_block_B1_20261202_evening.log`, exit 0). Since
   9075ac0 `family_b.py` gained the functions of the draws, its registered path
   bit for bit, and new files were added; nothing else changed. About 25
   core-h, 9 to 10 hours. Its controls stop it by themselves.
2. Its report: stop point 2, control (iii), the rebuild at 15 km. To the PI.
   If stop point 2 is met (no cell moves by more than 0.5%): stop, to the PI.
3. G2.11h, one solve. To the PI.
4. The second block (vectors 7 to 25; about 66 core-h, 25 hours), then G2.12
   at n = 26. It starts without waiting for an answer, unless a control of the
   first block fails or the rebuild at 15 km does not show the pattern of the
   direct solve (the agent expected a correlation above 0.9): then it waits
   and the PI is told. The PI can stop the work at any time.

**The order to the agent of the solver (order P).** While the first block runs
on the cores 0–3 from the export:
- P1. The script of G2.11h (the input from the tables of both draws by the
  code of G2.11f; the evaluation in the measures of G2.11e; the controls), its
  tests, its driver from an exported commit, a dry run. No solve.
- P2. The second block, vectors 7 to 25: their deficits (new files beside the
  seven; nothing on record is overwritten); the driver (as the first: one
  process at a time, the checks after every process, a guard of 75 core-h,
  restart without overwriting, the report at n = 26); a dry run. G2.12 at
  n = 26 ready to run at the driver's end. No solve.
- Not now: the finer lattice, the scripts of G2.13, G2.4(c) and G2.14. They
  follow during the second block.
- Limits. At most 12 of the cores 4–19; at most 10 GB; `time -v` on every
  run; at most 3 core-h. No table, no boundary solve, no Monte Carlo, no
  commit. Only new source files: no existing one is changed while the driver
  runs. New data go to `stageB/b5/`. A short plan note first
  (`stageB/PHASE_B3_PLAN.md`).
- Hand-back: `c2/solver/WP_SOLVER_REPORT_P.md`, then the agent stops.
- The closed material and the memory directory stay closed, as before.

**The ceiling of this step, set by the manager.** The first block 30 (its
guard), G2.11h 4, the second block 75 (its guard), the agent 3, G2.12 and the
reports 1: about 113 core-h. Of the 105 announced for the draws 14.1 were
spent; the rest lapses with the rule. Beyond n = 26 nothing is spent before
the PI has been told the result at 26.

**Compute.** Since the last entry: the agent (O1, O2) 0.12 core-h; the
builder's control 0.02; the manager's checks 0.06 before the build and 0.08
after it; the 125 tables 13.71; G2.11f 0.14.
Stage B stands at 51.53 core-h, four solves.

**2026-12-03, early morning. The first block ended (seven solves, exit 0): stop
point 2 is not met, the controls hold, the rebuild at 15 km shows the pattern of
the direct solve. Order P handed back and checked. G2.11h starts now; the second
block follows it.**

**Order P, handed back 2026-12-02 20:03.** `c2/solver/WP_SOLVER_REPORT_P.md`
(sha256 f5285dda…), plan note `stageB/PHASE_B3_PLAN.md` (39345a85…). No solve,
no table, no existing source file changed. Five new files, committed by the
manager as `bc12f7d` before any of their runs: `gates/g2_11h.py`,
`gates/run_g2_11h.sh`, `gates/make_modes_b5.py`, `gates/run_block_B2.sh`,
`gates/test_stageB_P.py`. Data in `stageB/b5/`. The agent's compute: 26 core-s.
- The input of G2.11h (`stageB/b5/G2.11h/input_A.npz`, 8bd25f8b…): Δ = x_2 − x_1
  of member A. Worst entry 1.60e-2, rms per entry 1.45e-3, largest deficit
  8.4e-4. The rms is 5.3 times that of the truncation of A at n = 51.
- The control of the entry ("the input equals the difference of the vectors of
  G2.11f to 1e-12") was read by the agent as three checks, since G2.11f stored no
  vectors: the rms against the `rms_x2_x1` of member 113 in `G2.11f.json` (0.0);
  x_1 against the stored vector of draw 1 (0.0); the shares carried into the
  deficit against Δ (1.0e-15). The manager accepts this reading and adds the
  check that was missing: Δ against the manager's own vectors of both draws
  (`draws_check/draw2_vectors.npy`, built for G2.11f's check): 4.4e-16.
- The deficits of the vectors 7 to 25 (`stageB/b5/inputs/`, list 6b1d0602…): by
  the code of the registered seven, scale 1. The manager's recomputation from
  `fmodes` of the registered basis: reaching chains 0.0, never chains 0.0; the
  same formula on the registered vectors 1 to 6: 0.0 (the control of the check).
- The view `stageB/b5/view/`: symbolic links to the registered basis, the 16
  lattice parts and the 26 deficit files, with one list (c03418ec…). It lets the
  report and G2.12 read n = 26 through their option `--b3` with no code change.
  The 26 entries equal the two source lists in sha256 and scale.
- The manager's further checks (`c2/manager/stageB_check/P_check/`): the 7 new
  tests and the 16 of G2.11e and of the first block, 23 passed (3.1 core-s);
  both drivers read against the drivers that ran (reductions of
  `run_g2_11e.sh` and `run_block_B1.sh`; both refuse to start before the report
  of the first block exists). The part of Δ outside the first 26 and 51
  vectors of the registered basis has 92.8% and 91.3% of the norm of Δ.
- Not tested: the real run path of the two new drivers (dry runs only).

**The first block.** `gates/run_block_B1.sh --commit 9075ac0 --cores 0-3`,
started 2026-12-02 19:55:43, driver exit 0 at 2026-12-03 05:05:23. Vectors 0 to
6, 28 processes, every one exit 0. Log `logs/run_block_B1_20261202.log`
(d239a7e6…); `stageB/solves/vec_00` … `vec_06/`.
- The checks (`stageB/solves/checks.jsonl`, 57 lines, edaf00e0…): the primal bit
  for bit in 28 of 28; control (i), the sum over layers and branches against
  the unsplit response, 28 of 28, largest 1.6e-15; control (ii), the cells of
  vector 0 against `caps_G29/level1`, bit for bit.
- Compute: 23.29 core-h in the 28 time files (3.26 to 3.53 per vector), peak
  19.86 GB; the guard of 30 was not reached. The checks after each process and
  the report are not timed by the driver: at most 0.10 core-h [e].

**The report of the block** (`stageB/block_n07/report.md` cbe40b80…, `.json`
9df23df0…, `cells.npz` 8ec5df19…; no gate). The cells are 4 species × 10 bands
(0.1 to 10 GeV, ascending) × 10 rows of cos Z (0 to 1, ascending) × 12 azimuth
bins.
- Stop point 2. The node-local cells at n = 7 against the uniform cells of
  `caps_G29/level1`: largest move 15.498% at [0, 0, 0, 0]; 896 cells above
  0.5%. The criterion (no cell moves by more than 0.5%) is not met: the
  treatment is needed in this form, the work goes on.
- Where the cells move [manager's count]: largest move per band 15.5, 14.6,
  12.8, 10.3, 8.1, 6.6, 4.8, 2.9, 1.5, 0.61%; per row 15.5, 5.6, 2.7, 1.5, 0.87,
  0.50, 0.28, 0.15, 0.094, 0.057%; per species 15.5, 14.8, 14.9, 14.9%. Signed
  −11.7% to +15.5%, 54% of the cells up. 1570 cells above 0.1%; median 0.028%.
- Control (iii): every layer at h = 0 against the unsplit cells of vector 0:
  1.3e-15 (limit 1e-12). The scheme's uniform attachment at h = 0 against
  `caps_G29/level1`: 1.3e-15.
- Reported: the cells with m(d, h) itself against the setting: 0.430% at most;
  δ = m(0, 0) − v_0 in the registered measure: largest entry 2.04e-2, rms 1.6e-3.
- The uniform attachment at 15 km rebuilt from the seven vectors and the
  lattice, against the direct solve on record. The moves against h = 0: rebuilt
  12.53% at most; direct (`caps15_M8/V_A_rot` against `caps_M8/cap10_A`) 12.43%
  (the 12.63% of G2.4(b) is `V_A` before the rotation; recomputed 12.63%).
  Largest difference of the two moves 0.27% at [0, 4, 0, 11]; correlation
  0.9992. [Manager's count: rms of the difference 0.057%; 389 cells above 0.1%,
  1362 above 0.05%; largest per band 0.19, 0.18, 0.21, 0.25, 0.27, 0.24, 0.22,
  0.18, 0.12, 0.05%.] The agent expected a correlation above 0.9 and a
  difference of a few percent at n = 7.
- The node-local cells against the rebuilt uniform cells at 15 km [manager's
  count]: 2.95% at most, at [0, 2, 0, 0]; 496 cells above 0.5%, 1092 above 0.1%.
- The manager's check (`c2/manager/stageB_check/B1_result/check_block1.py`,
  `.json`; 0.2 core-s): every number of the report recomputed from its
  `cells.npz` and from the cells of the direct solves on record: equal.

**The manager's reading.**
- Stop point 2 is not met, no control failed, the rebuild shows the pattern. By
  the sequence fixed in the last entry the work goes on without waiting; the PI
  is told and can stop it at any time.
- What the rebuild says: two routes to the same uniform attachment (seven
  vectors with the layered response and the lattice; the direct solve of
  G2.4(b)) agree to 0.27% of the flux on a move of 12.5%. The difference holds
  the five causes the agent named (traced tables against the identity, the
  grid, level 0 against 1, the stencil of `V_A`, the truncation); it is no gate.
- What it does not say: that the node-local cells are right to 0.1%. That is
  the matter of G2.12 (the truncation), G2.13 (the lattice, the residual) and
  G2.4(c) (the layers), all as registered.

**What runs now.**
- G2.11h (one solve, reported, no gate, no rule; its text is in the last
  entry): `gates/run_g2_11h.sh --commit bc12f7d --cores 0-3`. Its export
  `stageB/code_bc12f7d/` differs from that of the first block by the functions
  of the draws in `family_b.py` (the registered path bit for bit) and by new
  files; the primal check of the driver (bit for bit against `caps_G29/level1`)
  guards the solve path. Guard 4 core-h. Result `gates/G2.11h/`, to the PI.
- Then the second block (vectors 7 to 25): `gates/run_block_B2.sh --commit
  9075ac0 --cores 0-3`, the export of the first block. About 66 to 68 core-h,
  25 hours; guard 75. At its end the report at n = 26 and G2.12 at n = 26
  through the view. The manager renews the Kerberos ticket and the AFS token
  before the start and during the run; an interrupted driver is restarted with
  the same command (finished processes are skipped).
- The order to the agent for the time of the second block (the scripts of G2.13,
  G2.4(c), G2.14) follows in the next entry, with the result of G2.11h.
- G2.13(b) stands as registered and is not run before the PI has answered.

**Compute.** Since the last entry: the agent (order P) 0.007 core-h; the
manager's checks 0.003; the first block 23.29, its untimed checks and report at
most 0.10 [e]. Of the ceiling of this step (about 113): 23.4 spent.
Stage B stands at 74.93 core-h, eleven solves.

**2026-12-03, 05:45. The order to the agent for the time of G2.11h and of the
second block (order Q): the finer lattice, the scripts of G2.13, G2.4(c) and
G2.14, and previews at n = 7 (reported, no gate). Written before the result of
G2.11h, to use the time; G2.11h started at 05:09 and runs.**

**Why now.** The seven solves of the first block are on record. The steps of B6
that need no solve can be prepared on them, and looked at with seven vectors,
while the cores 0–3 solve. A fault of the lattice step, of the layer spacing or
of the attachment test would then be known a day earlier than at n = 26.

**What a preview is.** A script of a gate run at n = 7 on the solves of the
first block.
- It is no run of the gate. The gate runs once, at the n that G2.12 fixes, and
  writes its one result file then (rule 3). A preview never writes into
  `gates/`.
- A preview writes to `stageB/preview_n07/`, carries the word "preview" in its
  title, gives the gate's limit beside its numbers and no PASS or FAIL. It
  quotes the sha256 of the script that made it.
- Seven vectors are not the converged sum (that is the matter of G2.12): a
  preview shows the order of a number, no more.
- No gate text and no limit is changed on a preview. A preview outside a gate's
  limit goes to the PI with the numbers.

**Order Q.**
- Q0. Preview of the partial sums: the node-local cells with the first k
  vectors, k = 1 … 7. For every single vector 1 … 6 the largest |ΔK| / K that it
  adds, the cell, the largest per band and per row (the measure of G2.12, which
  itself starts at n = 26).
- Q1. The finer lattice: half the step of the registered one, by the code that
  built the registered one, into a new directory `stageB/b6/` in parts. The
  registered lattice and `stageB/b3/` are not touched. About 11 core-h [e]; a
  guard of 14: if the projection after the first parts is above it, the agent
  stops and says so.
- Q2. G2.13(a): its script (the cells with the lattice of the scheme and with
  the finer one, limit 0.05% of K; with it the coefficients of the 228 held-out
  members read from the lattice against their own projections), its tests, and
  its preview at n = 7.
- Q3. G2.4(c): its script for (c1) (the six moves by L = 25 km, the
  half-differences of opposite moves, limit 0.5%; every single move, the
  half-sums, L = 12.5 and 50 km reported), (c2) (the layer spacing halved, limit
  0.1%) and (c3) (h_max = 50 against 40 km, reported), without a solve; its
  tests; its preview at n = 7.
- Q4. G2.13(b): the script (the three members at the n of G2.12 as registered:
  the largest residual entry, and two by
  `numpy.random.default_rng(20261202).choice(227, 2, replace=False)`; their
  residuals as deficits; the evaluation in both measures; the rule as
  registered), the driver from an exported commit (one process at a time, the
  checks, a guard, restart without overwriting), tests, a dry run. No solve.
  The limit of the measure at all layers alike is with the PI: the script holds
  the registered rule, and the gate does not run before the PI has answered.
- Q5. G2.14: first a note of what it needs (the members in both conventions,
  the tables it reads, k, the solves, the cost), written before any run. If it
  needs a table that does not exist, the agent says so and leaves the item
  there: by the rule of G2.11f no table is built. Then the script and its
  tests; a preview at n = 7 only if it needs no table and no solve.
- Limits. At most 16 of the cores 4–19; at most 10 GB; `time -v` on every run;
  at most 3 core-h besides the lattice. No table, no boundary solve, no Monte
  Carlo, no commit. Only new source files: no existing one is changed (the
  drivers that run are read from the working tree). Where an existing file
  would have to change, the agent writes beside it and says so.
  `stageB/solves/`, `stageB/b3/`, `stageB/b5/`, `caps_G211h/` and `gates/` are
  read only. New data go to `stageB/b6/` and `stageB/preview_n07/`. A short
  plan note first (`stageB/PHASE_B4_PLAN.md`).
- The scripts of the previews are committed by the manager after the hand-back,
  unchanged (the sha256 in each preview shows it), before any gate runs.
- Hand-back: `c2/solver/WP_SOLVER_REPORT_Q.md`, then the agent stops.
- The closed material and the memory directory stay closed, as before.

**The ceiling of this step, raised before the spending.** From about 113 to
about 127 core-h: the guard of 14 of the finer lattice. Its 11 core-h are in the
estimate of the stage-B plan (step B3, the check of the lattice by halving its
step) and were left for later in the last ceiling; G2.13(a) needs it at any n.
The agent's 3 core-h were in the ceiling already (order P took 0.007). The PI
is told with the report of the first block.

**Compute.** Since the last entry nothing has ended.
Stage B stands at 74.93 core-h, eleven solves (G2.11h running).

**2026-12-03, 06:50. G2.11h ended (exit 0) and is reported. Order Q handed back
and checked: two previews at n = 7 lie outside the limit of their gate and go to
the PI. The second block started at 06:39. Order R, written before its work.**

**G2.11h, the size of one draw of the tables in the cells (reported, no gate, no
rule).**
- Command: `gates/run_g2_11h.sh --commit bc12f7d --cores 0-3`, from the export
  `stageB/code_bc12f7d/`. Start 05:09:24, driver exit 0 at 06:32:24.
- Checks: the primal bit for bit in all four processes; the sum over the layers
  against the unsplit response 8.2e-16 at most in the four processes (control
  (i)) and 2.6e-07 in the cells; the input against the vectors of G2.11f 0.0
  (rms at 26 and at 51) and 1.0e-15 (the largest entry carried).
- Result, member A, Δ = x_2 − x_1 (worst entry 1.60e-2, rms 1.45e-3 of B0):

  | measure | largest \|ΔK\|/K | cells > 0.1% / > 0.05% | truncation at 51 |
  |---|---|---|---|
  | all layers alike | 0.183% | 50 / 739 | 0.125% (17 cells > 0.1%) |
  | own layer, [34, 42) km | 0.034% | 0 / 0 | 0.016% |

  The largest cells: nue, 1.58–2.51 GeV, row 0 (all layers); numu, 2.51–3.98
  GeV, row 0 (own layer). The largest of a single layer: 0.069% at [26, 34) km.
- Files (read-only): `gates/G2.11h/G2.11h.md` (sha256 2f4c5f3a…), `.json`
  (1c653497…), `logs/run_g2_11h_20261203.log` (1fe9708f…), the solve in
  `caps_G211h/A/`.
- Compute [m]: 3.53 core-h (12 717 core-s), peak 18.85 GB.

**Reading of G2.11h (manager).**
- The change between two draws of the tables moves the cells by more than the
  truncation of the same member at 51 vectors does: 1.5 times at all layers
  alike, 2.2 times at its own layer.
- One draw against the mean of many is about 0.7 of it [e]: 0.13% and 0.024%.
- In the measure "all layers alike" the frozen draw of the tables alone is thus
  at the 0.1% of G2.13(b). More vectors cannot bring a member below what the
  tables themselves carry. In the measure of its own layer the two draws differ
  by a third of 0.1%.
- This is an input to the question on G2.13(b), which is with the PI. G2.13(b)
  stands as registered and is not run before the PI has answered. No table is
  built (rule of G2.11f).

**The second block runs.**
- Command: `gates/run_block_B2.sh --commit 9075ac0 --cores 0-3`, started
  06:39:07 on HEAD 59dedbd, log `logs/run_block_B2_20261203.log`.
- Before the start: G2.11h had ended; the dry run on the real path (28 of 28
  files of the first block, its report present, the 19 inputs equal to their
  sha256); 55 GB available; the Kerberos ticket and the AFS token renewed (valid
  to 2026-12-04 07:38) and renewed again every six hours by a background job.
- Neither condition that would have held it back is met (entry of the early
  morning): no control of the first block failed, and the rebuild at 15 km
  shows the pattern of the direct solve.
- Expected end: 2026-12-04, about 07:30 to 08:30 [e]; then the block report and
  G2.12 at n = 26.

**Hand-back of order Q, and the manager's checks.**
- Report `WP_SOLVER_REPORT_Q.md` (sha256 68efc958…, 200 lines). Nine new source
  files, no existing file changed (`git status`: nothing modified). No solve, no
  table, nothing in `gates/`.
- The sha256 of every script equals the one in the report and the one quoted in
  its preview. The nine files are committed unchanged (commit 43626a6), before
  any gate runs.
- The tests in my run: 8 passed (15.9 core-s, cores 8–11).
- The finer lattice: 36 288 points in `stageB/b6/`, 11.79 core-h [m] (guard 14).
- The agent says that it removed `gates/__pycache__` (bytecode only). No source
  file is concerned.
- My checks, `c2/manager/stageB_check/Q_check/` (open material only):
  - Q0: the last partial sum equals the cells of the block report bit for bit.
    The six single additions recomputed with the cells at n = 7 as the
    denominator: 9.7, 2.1, 3.6, 1.0, 0.62, 0.19%, in the same cells, the counts
    above 0.1% equal to within one cell (the preview's denominator differs).
  - G2.4(c1) in coefficient space, from `basis.npz` alone (the 12 held-out
    lines, the members with true offsets, the first 7 coefficients): the
    preview's numbers at L = 12.5, 25 and 50 km recomputed, equal to 1e-14.

**The previews at n = 7 (no run of a gate; seven vectors are not the converged
sum).**

| preview | number | limit of the gate | cells above |
|---|---|---|---|
| G2.13(a), half the lattice step | 0.072% at [0, 3, 0, 3] | 0.05% | 84 |
| G2.4(c1), east–west | 0.130% | 0.5% | 0 |
| G2.4(c1), north–south | 1.732% at [0, 2, 1, 3] | 0.5% | 2361 |
| G2.4(c1), up–down the line | 1.003% (not reliable) | 0.5% | 476 |
| G2.4(c2), layer spacing halved | 0.021% | 0.1% | 0 |
| G2.4(c3), h_max 40 against 50 km | 0.086% | reported | – |

- Q0, the largest |ΔK|/K that each single vector adds: 9.3, 2.2, 3.4, 1.0, 0.61,
  0.19% (vectors 1 to 6); 53 cells above 0.1% for vector 6.
- G2.13(a): the held-out members without offset, read from the lattice against
  their projections: 2.0e-4 at the registered step, 5.1e-5 at half the step
  (rms per entry). A factor 3.9: second order in the step. The nodes that both
  lattices share are equal bit for bit.
- G2.4(c1), how the preview has the moves: the change of the coefficients from
  the training family, interpolated. The agent's check against the held-out
  members with true offsets: north and south within 3 to 8%; up and down 17% at
  the median and up to 100%; east and west 60 to 150% of a change that is eight
  times smaller. The half-sum up–down is 17.8%: an artefact of the fill near
  the ground. The half-sums east–west and north–south are 0.007% and 0.023%.
- G2.14: all 627 members checked in both conventions read only nodes that hold
  a table. No preview of it (the lattices of both conventions are not built).

**Reading of the previews (manager).**
- North–south is physical [e]. 25 km is 0.22° of latitude, and the cutoff
  changes with latitude. In coefficient space, with true offsets, the
  half-difference is carried by vectors 0 and 1 (0.11 and 0.22 at 25 km). It
  grows linearly with L (0.047, 0.095, 0.190 at 12.5, 25, 50 km), and its
  half-sum is 1.6% of it at 25 km.
- It will not fall below the limit with more vectors [e]: the change sits in
  vectors 0 and 1, and the vectors beyond 6 add less than 0.2% of K each.
  G2.4(c1) is expected to fail at the n of G2.12.
- Up–down is not measured by the preview. With true offsets the change of the
  coefficients up–down is 0.83 of the north–south one and as linear (half-sum
  6% of it at 25 km). About 1% in the cells is expected there as well [e].
- The design note foresaw the case: about 0.8% expected, a possible fail in the
  horizon row. The preview shows twice that, and broadly (2361 cells).
- What (c1) measures: by how much the cells would move if every attachment were
  off by one parent scale in one direction. It bounds the error of the later
  generations; it is not that error. The first order of that error is what the
  gradient source of the design note (its stage 2) computes. The half-sums
  (0.02%) show the size of what stays after it.
- G2.13(a): at n = 7 the registered step is too coarse by a factor 1.4, and the
  error is second order in the step.

**Decisions (manager), written before any further run.**
1. No gate text and no limit is changed (the rule on previews). G2.13(a) and
   G2.4(c) run as registered, once, at the n that G2.12 fixes.
2. The previews outside a limit go to the PI now, with these numbers.
3. The agent's readings.
   - G2.4(c1), "the coefficients of the members with offsets": for the gate
     they are those of members with offsets built at the nodes of the lattice
     (L = 25 km, six directions, the 12 altitudes of the coarse layers), not
     interpolated from the training family. That lattice is built now (R1).
     The interpolated reading stays as a reported cross-check. L = 12.5 and
     50 km stay reported in coefficient space on the held-out lines.
   - G2.13(a), the held-out members: accepted. With the lattice of R1 the
     members with offsets of 25 km are also read at their own place (reported).
   - G2.13(b): a solve of G2.11e is reused when the inputs agree to 1e-12
     relative: accepted (the reason given is the rounding across thread
     counts). The three members come from `g2_13b.py inputs` at the gate's
     time, not from the test run.
   - G2.14: accepted ("in" is the stored branch 0, "out" branch 1; k as read).
4. The lattice step is a setting of the scheme. Under R3 the agent examines,
   without a solve, an interpolation of higher order on the registered lattice,
   and the finer lattice as the scheme's. A change of the setting is entered
   here with its reason before G2.13(a) runs. The gate's text and limit stay:
   it compares the scheme's lattice with one of half its step, whatever the
   scheme's lattice then is.
5. Stage 2 (the gradient source) is prepared now, by its design note only (R2).
   - Why now: the text of G2.4(c) names it as the next step on a fail of (c1);
     the fail is expected; the second block runs for 25 h.
   - Whose choice: the PI's word of 2026-12-02 evening left the way forward to
     the manager, work outside the plan included (entry of that evening).
   - The solves of the second block stay needed: stage 2 adds solves per
     vector and replaces none [e, to be confirmed by the note].
   - Not released by this entry: any solver code of stage 2, any solve of
     stage 2. The note comes back first. The number and the cost of the solves
     go to the PI before they are spent.
   - Named to the PI as the PI's own option: to take a fail of (c1) as a known
     limit of stage 1 and go on without stage 2. The manager does not choose
     it: a gate that fails is not set aside by the manager (rule 2).
6. G2.14 is prepared up to its first reading (R4), so that the extra modes, if
   its rule asks for them, can be solved after the second block without a gap.
7. While the driver of the second block runs: the nine files of order Q are not
   in the export `stageB/code_9075ac0/`, and the driver does not read them.
   They may be changed under order R, each change listed with the sha256 before
   and after. No other existing file of `tools/cascade3d/` is changed.

**Order R (to the solver agent; no boundary solve).**
- R0. A plan note `stageB/PHASE_B5_PLAN.md` before any run: the cores, the
  costs, and a rule for a move that puts the attachment below the ground (the
  manager fixes it before the gate runs).
- R1. The lattice of members with offsets: L = 25 km; east, west, north, south,
  up and down the line; the 12 altitudes of the coarse layers; the registered
  step in (s, φ); the registered basis. Into a new directory `stageB/b7/`, in
  parts. About 7 core-h [e]; guard 9. Then the preview of G2.4(c) at n = 7 with
  it, as new files beside the first preview (which stays), with the
  interpolated reading beside it.
- R2. The design note of stage 2, `stageB/STAGE2_DESIGN.md`:
  - the equations in the variables of the scheme: what the gradient source
    adds to the node-local cells, and where the gradients of the coefficients
    come from;
  - an estimate, from the solver's own kernels and path lengths, of the size of
    the first-order term in the cells, before anything is built [e];
  - the cheapest sound measurement of that term (for instance on the vectors
    that carry the change), and its cost;
  - the code: what is new, what changes in the solver, the memory and the
    core-h of one solve, how the azimuth orders couple and what that does to
    the four processes;
  - the tests (the toy with a boundary linear in the place against the direct
    solution at many places; the second order in L; the coupling of the
    orders);
  - the gates it proposes, as texts: (c1) with the gradient source, the
    convergence of the first-order term over the vectors, and what would show
    stage 2 wrong (risk R2 of the design note);
  - the number of solves and the core-h in its variants (all vectors of the
    scheme, the leading ones only), and the wall time at one solve at a time;
  - what else was weighed, and what the agent does not know.

  No solver code of stage 2 before the manager has read the note.
- R3. G2.13(a), without a solve, at n = 7: the registered lattice read at the
  nodes of the finer one, with the scheme's interpolation and with one of
  higher order, against the finer lattice's values; the cells with the higher
  order on both lattices (a preview); the cost of a lattice of a quarter of
  the registered step. A proposal for the setting, with its reason.
- R4. G2.14: the family and the lattices in both conventions at the 12
  altitudes of the coarse layers, into new directories (about 3.1 core-h [e];
  guard 4); k; the preview of the first reading at n = 7 (the same modes).
- Limits: no boundary solve; no table built; cores 8–19, at most 12 at a time
  (the block holds 0–3); memory 10 GB in all; besides R1 and R4, 2 core-h;
  everything timed; nothing written in `gates/`; nothing overwritten; no
  commit; the closed material and the memory directory stay closed, as in
  every order.
- Hand-back: `WP_SOLVER_REPORT_R.md`, with the numbers for the PI first.

**Compute.**
- G2.11h: 3.53 core-h [m].
- Order Q: the finer lattice 11.79 core-h, everything else 0.99 core-h [m, the
  agent's time files].
- The manager's checks of Q: 0.005 core-h [m].
- The ceiling of this step goes from about 127 to about 142 core-h: R1's guard
  9, R4's guard 4, the rest of order R 2. Spent of it so far: about 39.7 (the
  first block 23.39 with its checks, G2.11h 3.53, order Q 12.78). The second
  block (guard 75) runs.
- Beyond n = 26 nothing is spent before the PI has been told the result at 26.

Stage B stands at 91.25 core-h, twelve solves (the second block running).

**2026-12-03, 08:05. Order R handed back and checked. The cubic reading of the
lattice becomes the scheme's setting. The preview of G2.4(c1) with true offsets
lies outside the limit and goes to the PI. A defect at the vertical node of the
lattice with offsets (manager's check). The design note of stage 2 goes back
with a question. Order S, written before its work.**

**Hand-back of order R, and the manager's checks.**
- Report `WP_SOLVER_REPORT_R.md` (sha256 61a0ec6d…, 165 lines, with two
  addenda). No boundary solve, no table, nothing in `gates/`, no commit.
- Sources: two files of order Q changed (`gates/g2_4c.py` a2e816ea… → ac32d36b…,
  `gates/g2_13a.py` 4674551d… → 7bf99259…), five new files
  (`lattice_offset.py`, `lattice_interp.py`, `gates/preview_r3.py`,
  `gates/preview_r2_proxy.py`, `gates/test_stageB_R.py`). `git status` showed
  these seven and nothing else. Every sha256 equals the one in the report and
  the one quoted in its preview.
- Tests in the manager's run: 12 passed (`test_stageB_R.py`, `test_stageB_Q.py`;
  15.7 core-s). Files in `manager/stageB_check/R_check/`.
- The seven files are committed unchanged (commit 8c06264), before any gate
  runs.
- Data, all new: the lattice of members with offsets `stageB/b7/` (19 008
  points: L = 25 km, six directions, the 12 altitudes of the coarse layers);
  the families "in" and "out" and the reading of k in `stageB/b8_g214/`; the
  estimates of the design note in `stageB/stage2/`; four previews in
  `stageB/preview_n07/`.
- Not done by the agent, and said so: the two lattices of G2.14 (R4 stopped at
  its guard: 5.0 core-h projected against 4) and with them the preview of the
  first reading.

**The previews of order R (n = 7, first block; no run of a gate; the limit of the
gate beside the numbers).**
- R3, the step of the lattice (`R3_lattice_step_n07_preview.md`, script
  `preview_r3.py` 942bc947…). Limit of G2.13(a): 0.05% of K in every cell.

  | cells compared | largest \|ΔK\|/K | cells > 0.05% |
  |---|---|---|
  | step 1 against step 2, both read bilinear (the scheme so far) | 0.072% | 84 |
  | step 1 against step 2, both read with a cubic | 0.0047% | 0 |
  | step 2: bilinear against cubic | 0.025% | 0 |
  | step 1: bilinear against cubic | 0.095% | 128 |

  The cubic is Catmull–Rom in (s, φ), periodic in φ, one-sided at the ends in
  s. The coefficients of step 1 read at the 8928 nodes that only step 2 has:
  rms 1.29e-4 (bilinear), 9.5e-5 (cubic). A lattice of a quarter of the step
  would cost about 52 core-h [e].
- G2.4(c1) with the lattice of members with offsets
  (`G2.4c_R1_n07_preview.md`, script `g2_4c.py` ac32d36b…, rule "slope" below
  the ground). Limit: half-difference of opposite moves 0.5% in every cell.

  | moves | half-difference | cells > 0.5% | interpolated reading (order Q) |
  |---|---|---|---|
  | east–west | 0.197% at [0,4,0,0] | 0 | 0.130% |
  | north–south | 1.738% at [0,2,1,3] | 2363 | 1.732% |
  | up–down the line | 1.110% at [0,0,0,0] | 392 | 1.003% |

  Single moves: east 0.214%, west 0.183%, north 1.752%, south 1.723%; up 15.5%,
  down 14.1% at [0,3,6,2]. Half-sums: east–west 0.017%, north–south 0.021%,
  up–down 14.8% at [0,3,6,2]. The numbers of the moves up and down are touched
  by the defect below. Held-out lines, coefficients, rms of the half-difference
  at L = 12.5 / 25 / 50 km: east–west 1.39e-2 / 2.91e-2 / 5.16e-2, north–south
  4.75e-2 / 9.49e-2 / 1.90e-1, up–down 3.92e-2 / 7.88e-2 / 1.56e-1.
  (c2) 0.021% (limit 0.1%); (c3) 0.086% (reported).
- The proxy of the first-order term (`R2_proxy_n07_preview.md`, script
  `preview_r2_proxy.py` 9e45edd6…): 0.050% of K per km of an assumed mean offset
  along the horizontal projection of each line, nearly the same in every row.
  An estimate, horizontal part only, no measurement.
- G2.14, the number k (`b8_g214/union_k.json`): in the measure of G2.11 the
  convention of the tables reaches 0.003 at r = 261; the union family (tables,
  in, out) does not reach it up to r = 300. In the accepted reading k has no
  value. Worst entry at 7 / 26 / 51 / 61 vectors: tables 0.019 / 0.0071 /
  0.0058 / 0.0057; union 0.080 / 0.039 / 0.037 / 0.014.

**A defect at the vertical node of the lattice with offsets (manager's check).**
- What: for a move up or down the line, `family.offset_point` takes the azimuth
  of the line at the moved point from its horizontal components. On the vertical
  line (c = 1, the node s = 0) these are zero; the azimuth comes out as 0 and
  the frame is turned by −φ. The members up and down at s = 0 are built in that
  turned frame: 552 of the 19 008 points (23 azimuths, 12 altitudes, two
  directions; φ = 0 is right).
- Shown by (`R_check/look_vertical.log`, `look_updown.py`): the rotation
  returned at c = 1 is −15°, −30°, −90° at φ = 15°, 30°, 90° (0.02° at
  c = 0.9); at s = 0 the first five coefficients do not depend on φ for the
  unmoved member and the moves east and north (spread 0), and spread by 0.7 to
  1.8 for the moves up and down; the norm of the up–down half-sum (first 7
  coefficients, rms over φ and h) is 10.5 at s = 0 against 0.011 to 0.016 at
  the ten other s.
- Where it enters the cells: a line with c above that of s = 0.1 is read
  between the nodes s = 0 and s = 0.1. That c is 0.06 at 0.5 km, 0.19 at 5 km,
  0.29 at 12 km and 0.53 at 50 km: row 0 in the lowest layer only, row 1 in the
  four lowest, the rows from 2 on in six layers or more.
- Not touched: the moves east, west, north and south (their frame comes from
  the geodesic); the registered family, whose members up and down at c = 1 all
  have φ = 0 (10 training members, no held-out one; `look_members.log`), so the
  registered basis, G2.11 and its family, the inputs of the solves and the
  previews of order Q stand.
- For the preview above: north–south and east–west stand. Up–down stands in the
  rows 0 and 1 (1.11% and 1.01%; the half-sums there are 0.012% and 0.010%, as
  small as those of the other moves).
  Up–down in the rows 2 to 9, the single moves up and down and the up–down
  half-sum are not read. After the correction the preview is made again under
  a new name; this one stays as written.

**Reading (manager).**
- The step of the lattice: the error seen in the preview of order Q is one of
  the reading, not of the lattice. With a cubic the registered lattice agrees
  with the finer one fifteen times better, ten times inside the limit at n = 7.
- G2.4(c1): with true offsets the reading of order Q is confirmed. North–south
  1.74% and up–down 1.1% against 0.5%, linear in L, half-sums of 0.02% where
  they can be read. East–west is inside. (c1) is expected to fail at the n of
  G2.12, as the bound it is: it moves every attachment by one parent scale.
- The size of the first-order term itself is not known. The proxy gives 0.05%
  per km of mean horizontal offset; the note expects 1 to 7 km and a partial
  cancellation; neither holds the vertical part (see the review below).
- G2.14: the families in both conventions span directions that the family of
  the tables' convention does not hold at the same rank (worst entry 0.080
  against 0.019 at 7 vectors). A first reading "with the same modes" can
  therefore come out small because the modes do not see the change. It is read
  with that beside it.

**The design note of stage 2 (`stageB/STAGE2_DESIGN.md`, sha256 9de6d794…, 338
lines), and the manager's review of it.**
- The note: the first-order term is Σ_j ∇u_j(Y) · H_j, with ∇u_j from the
  lattice of R1 by central differences and H_j the column solve with no boundary
  deficit and the volume source −Ω_⊥ F_j (F_j the full field of vector j's
  solve). It says: "Only the horizontal part of a move enters ∇_X. The vertical
  part is the column's own coordinate and is exact." Size expected 0.03 to 0.3%
  at the horizon [e]. Pilot: vectors 0 and 1 at the azimuth orders 0 to 2, about
  7 core-h; vectors 0–1 at all orders 20–40; vectors 0–6 70–140; all 26
  260–520 core-h [e]. Proposed gates G2.15(a) to (d) and (c1) with the source.
- The review (open material only; a derivation, not a result):
  1. The member of the scheme is attached at the node Y(h_l) on the line of
     sight: every chain passes through Y (`DESIGN_NOTE_ALTITUDE.md`). The
     column solved with it carries m(Y) at every altitude. The true field
     carries at a point P the member of P. To first order
     m(P) = m(Y) + (P − Y) · ∇m with all three components, and along each line
     the deficit is constant: Ω · ∇m(Ω) = 0. A column above Y does not hold the
     member of the points above Y; the sentence quoted does not hold for this
     member.
  2. Carried through (flat geometry, constant gradient): the collided field at
     the node gets H = Σ_j [∇_⊥u_j · A_j + ∂_z u_j B_j], where A_j (two
     components) and B_j solve the column with no boundary and the sources
     −Ω_⊥ F_j^c and −Ω_z F_j^c, and F_j^c is the field of vector j without the
     uncollided primary. H is then minus the gradient times the mean path from
     the first collision to the node, which is the quantity wanted.
  3. The note's H differs from that by −(z_top − h_l) Σ_j ∂_z u_j LOS_l[E_j].
     It is the first order about a member attached at the top of the column,
     with a lever of the whole column instead of the cascade's own path.
  4. A limit that decides: a kernel that keeps every direction. Stage 1 is then
     exact at the node and the first-order term must vanish there. The note's
     source does not vanish: the uncollided primary feeds it over the whole
     column.
  5. If this holds: one more source per vector (about 17 states more per
     vector at all orders [e]); the pilot as designed would measure a large
     term that is not the one wanted; the estimate of the size needs the
     vertical part, which the slant of the earlier generation raises near the
     horizon.
- The manager does not settle it. The agent verifies or refutes it in a second
  note (a new file; the first stays). No code and no solve of stage 2 meanwhile.

**Decisions (manager), written before any further run.**
1. The setting of the scheme for reading the lattice of coefficients: the
   Catmull–Rom cubic in (s, φ) on the registered lattice (step 1), in place of
   the bilinear reading. Reason: the table of R3 above; no lattice is rebuilt
   and no solve is touched. Entered here before G2.13(a) runs (decision 4 of
   the last entry). The text and the limit of G2.13(a) stay: the scheme's
   lattice against one of half its step, both in the scheme's reading.
2. G2.12 and this setting, fixed before the second block ends and before any
   number at n = 26 exists:
   - the driver of the block runs `gates/g2_12.py` from the export, with the
     bilinear reading, and writes `gates/G2.12/G2.12_n26.md`;
   - the same measure, from the same solves, is evaluated in the scheme's
     reading by a new script `gates/g2_12_setting.py`, committed before the
     block ends, which writes `gates/G2.12/G2.12_n26_setting.md`;
   - the verdict of G2.12 for the scheme is the one in the scheme's reading;
     both are reported; if the two differ in pass or fail, nothing follows
     from either before the PI has seen both.
   The text and the limit of G2.12 are unchanged. Rule 3 is kept in this way:
   one script and one result file for each reading, and which of the two is
   the gate's is fixed here in advance.
3. G2.4(c1), a move that would put the attachment below the ground: the rule
   "slope" as the agent proposed it. The member is built at the largest L′
   that stays above the ground, and the half-difference is
   (u_up − u_down′) · L / (L + L′). Fixed here, before the gate runs.
4. The defect at the vertical node is corrected under order S, in new files;
   `stageB/b7/` is not touched. `family.py` is in the export and is not changed
   while the block runs: the correction is made where the lattice is built
   (at c = 1 a move up or down keeps the frame). `family.offset_point` itself
   is corrected after the block, with a test.
5. The previews outside a limit go to the PI now with these numbers (the rule
   on previews). No gate text and no limit is changed. The question on
   G2.13(b) is still with the PI; it stands as registered and is not run.
6. G2.14: the first reading is prepared (the two lattices; R4's guard is
   raised, see Compute). k stays unread: the gate needs it only if the first
   reading moves a cell by more than 0.5%. If it does, the reading of k goes to
   the PI with the numbers before a mode is solved. Reported with the first
   reading: the share of the change between the conventions that the first 7,
   26 and 61 registered vectors hold.
7. Stage 2: the note goes back with the review above (S2). Not released: any
   solver code of stage 2, any solve of stage 2. The cost of the pilot goes to
   the PI before it is spent; anything beyond the pilot goes to the PI with the
   pilot's number.
8. While the driver of the second block runs: besides the nine files of order
   Q, the five new files of order R are not in the export and the driver does
   not read them. These fourteen may be changed under order S, each change
   listed with the sha256 before and after. No other existing file of
   `tools/cascade3d/` is changed.

**Order S (to the solver agent; no boundary solve).**
- S0. A plan note `stageB/PHASE_B6_PLAN.md` before any run: the cores and the
  costs.
- S1. The vertical node. In `lattice_offset.py`: at c = 1 a move up or down
  the line gives the member of the same vertical at h ± L in the unturned
  frame. The points concerned are built again into a new directory
  `stageB/b7v/`; the loader takes them in place of those of `b7/`, and says so.
  Tests: at s = 0 no coefficient depends on φ, to rounding; the member moved
  up equals the unmoved member built at h + L; the up–down half-sum at s = 0
  comes down to the size at the other nodes, or the agent says why not. Then
  the preview of G2.4(c) at n = 7 again, as `G2.4c_R1v_n07_preview.*`, with the
  line that says how (c1) is had brought up to date. Guard 0.5 core-h.
- S2. The design of stage 2, second note, `stageB/STAGE2_DESIGN_v2.md`:
  - the review above verified or refuted, by the equations in the solver's own
    geometry (curved, with the frames as the code has them) and by the limit
    of point 4;
  - the corrected first-order term, if it is to be corrected: its sources, how
    the uncollided primary is kept out of them in this solver (the forward
    parts of the kernels included), and which form is the more robust against
    the truncation of the basis (three sources of the collided field, or the
    note's two with the term of point 3 added);
  - where ∂_z u_j comes from (the lattices at hand, the moves up and down, or
    a further lattice with its cost);
  - the tests: the limit of point 4 to rounding; a toy whose reference is a
    true three-dimensional one, each primary reading the deficit of its own
    line (not a column solve), which stage 1 with the corrected term matches
    and which stage 1 with the first note's term does not; the other tests of
    the first note;
  - an estimate of the size with the vertical part, and a proxy without a
    solve for it, as for the horizontal part;
  - the states, the memory, the core-h per vector, the pilot and the variants,
    revised; which changes in `solver3d.py` cannot be avoided (they wait for
    the end of the block), everything else as new files;
  - the texts of the gates, revised.

  No solver code of stage 2 before the manager has read it.
- S3. G2.14: the lattices of both conventions at the 12 altitudes of the coarse
  layers, in the registered step and basis, into `stageB/b8_g214/` (new
  files); the preview of the first reading at n = 7 (the same modes), with the
  share named in decision 6. About 3.7 core-h for the lattices [e]; guard 4.5.
- S4. The scheme's reading in the scripts:
  - `gates/g2_12_setting.py` (new): the measure of G2.12 from the solves with
    the cubic reading; its test shows that with the bilinear reading it gives
    the cells of `g2_12.py`. To be handed back first, well before the block
    ends.
  - the scripts of G2.13(a), G2.4(c) and G2.14 read the lattices in the
    scheme's reading, the bilinear one reported beside it.
- Limits: no boundary solve; no table built; cores 8–19, at most 12 at a time
  (the block holds 0–3); memory 10 GB in all; besides S1 and S3, 1 core-h;
  everything timed; nothing written in `gates/`; nothing overwritten; no
  commit; of the existing sources only the fourteen files of decision 8 may
  change; the closed material and the memory directory stay closed, as in
  every order.
- Hand-back: `WP_SOLVER_REPORT_S.md`, with the numbers for the PI first. S4's
  first script and the note of S2 may come back before the rest.

**Compute.**
- Order R [m, the agent's time files]: 8.01 core-h. R1 6.31 (guard 9); R4 so
  far 1.43 (the families 1.31, k 0.12; guard 4); the preview of (c1) 0.20; R3,
  the proxy, the tests and the estimates of the note 0.07.
- The manager's checks of R: 0.005 core-h [m].
- Guards of order S: 6 core-h (S1 0.5, S3 4.5, the rest 1). The preparation of
  G2.14 thereby goes from a guard of 4 to about 5.9 in all.
- The ceiling of this step stays at about 142 core-h: order R used 8.0 of the
  15 set aside for it, and order S fits in the rest. Spent of the ceiling so
  far: about 47.7 (the first block 23.39, G2.11h 3.53, order Q 12.78, order R
  8.01). The second block (guard 75) runs: vector 7 ended at 08:00 (3.51
  core-h, its checks in order), vector 8 of 7 to 25 is being solved.
- Beyond n = 26 nothing is spent before the PI has been told the result at 26.

Stage B stands at 99.26 core-h, twelve solves (the second block running).

**2026-12-03, 08:50. Order S handed back and checked. The preview of G2.14 lies
far outside the limit of its rule and goes to the PI, with the reading of k.
Only the branch "in" has weight in the cells (manager's check). The preview of
G2.4(c1) with the vertical node corrected stays outside its limit. The second
note of stage 2 read; G2.15(a1), the toy of stage 2, registered as a code gate.
Order T, written before its work.**

**Hand-back of order S, and the manager's checks.**
- First part (08:10): `gates/g2_12_setting.py` and its test, report
  `WP_SOLVER_REPORT_S_S4.md` (sha256 67d4e2b4…). The manager's run of the test:
  2 passed. The manager's look at n = 7
  (`manager/stageB_check/S_check/look_readings_n07.*`): the script's cells in
  the two readings differ by 0.0948% at [0, 1, 0, 0], 128 cells above 0.05%,
  equal to the preview R3 of order R to the last digit. Committed unchanged
  before the second block ends (commit cd7d89e), as decision 2 of the entry
  before this one asks.
- Second part (08:22, addendum 08:38): report `WP_SOLVER_REPORT_S.md` (134
  lines, sha256 18e28ad4…; with the addendum 152 lines, sha256 74e33ea8…). No
  boundary solve, no table, nothing in the results directory, no commit.
- Sources: five of the fourteen files of decision 8 changed, one new file.

  | file | sha256 before | after |
  |---|---|---|
  | `lattice_offset.py` | 5a91b1bb… | 0645644f… |
  | `gates/test_stageB_R.py` | cb4b1d5b… | 811dd47e… |
  | `gates/g2_4c.py` | ac32d36b… | de250ab5… |
  | `gates/g2_13a.py` | 7bf99259… | aec181f4… |
  | `gates/g2_14.py` | 2bf59c82… | 90ad44fa… |
  | `gates/preview_s2_proxy.py` | new | 0e78310a… |

  `git status` showed these six and nothing else. `lattice_interp.py`
  (b976be6a…) and `assemble_coef.py` (89a56c18…), which the committed script of
  G2.12 reads through, are unchanged (the manager told the agent at 08:10 that
  they stay as they are: a change of the reading is a change of the setting and
  comes as a proposal with numbers). `family.py` and `solver3d.py` unchanged.
  Every preview quotes the sha256 of its script as committed.
- Tests in the manager's run: 14 passed (`test_stageB_R.py` with the two new
  tests of the vertical node, `test_stageB_Q.py`; 16.7 core-s).
- The six files are committed unchanged (commit eea7f64), before any gate runs.
- Data, all new: `stageB/b7v/` (the 576 points up and down at s = 0, rebuilt);
  in `stageB/b8_g214/` the lattices of the two conventions at the 12 altitudes
  of the coarse layers (five files each); `stageB/STAGE2_DESIGN_v2.md` (316
  lines, sha256 b07b0b6c…); three previews in `stageB/preview_n07/`.

**S1, the vertical node.**
- The correction is made where the lattice is built (`lattice_offset.py`): at
  s = 0 the moves up and down are the unmoved registered member at h ± 25 km.
  `stageB/b7/` is not touched; the 576 points are in `stageB/b7v/` and `load`
  takes them from there. `family.offset_point` itself is corrected after the
  block, with a test (decision 4 of the entry before this one).
- Tests: at s = 0 no coefficient depends on φ (1e-12); the member moved up is
  the registered member at h + 25 km (1e-12); the norm of the half-sum up–down
  at s = 0 is 0.054, against 10.5 before and 0.011 to 0.016 at the other s.
- No other product has the degeneracy (the agent's search: none of the 1159
  members of G2.11b, none of the registered family).

**The previews of order S (n = 7, first block; no run of a gate; the limit of
the gate beside the numbers).**
- G2.4(c) with the vertical node corrected (`G2.4c_R1v_n07_preview.md`, script
  `g2_4c.py` de250ab5…; the scheme's reading, the rule "slope" below the
  ground). Limit of (c1): 0.5% in every cell.

  | (c1), half-difference of opposite moves by 25 km | largest | cells > 0.5% |
  |---|---|---|
  | east–west | 0.196% at [0, 4, 0, 0] | 0 |
  | north–south | 1.739% at [0, 2, 1, 3] | 2363 |
  | up–down | 1.118% at [0, 0, 0, 0] | 253 |

  Single moves up and down: 1.12% and 1.11% (15.5% and 14.1% before the
  correction). Half-sums: 0.020%, 0.021%, 0.057% (up–down 14.8% before). The
  bilinear reading gives the same to 0.01% (up–down 222 cells). (c2), the
  spacing of the layers halved: 0.021% (limit 0.1%). (c3), reported: 0.087%.
  Outside the limit of (c1) in two of the three pairs, as in the preview of
  order R. The defect of the vertical node is gone and changes nothing in this.
- The proxy of stage 2 without a solve (`S2_proxy_n07_preview.md`, script
  `preview_s2_proxy.py` 0e78310a…). The move of the cells per km of offset of
  the point where the deficit is read:

  | offset of 1 km | largest \|ΔK\|/K | cells > 0.1% |
  |---|---|---|
  | vertical (fixed position and frame) | 0.117% at [0, 4, 1, 4] | 10 |
  | horizontal, along the azimuth of the line | 0.050% at [0, 0, 1, 0] | 0 |

  By row (cos Z from 0 to 1) the vertical one falls from 0.10–0.12% to 0.012%.
  2304 reads of the vertical derivative were clipped at s = 1. The km
  themselves are not known: with the note's assumed offsets (vertical 0.2 to
  2 km, horizontal 0.5 to 4 km) the term is of order 0.05% to 0.4% [e].
- G2.14, the first reading (`G2.14_n07_preview.md`, script `g2_14.py`
  90ad44fa…; the lattices of both conventions at the 12 coarse altitudes; the
  same 7 modes). Limit of the rule: 0.5%. By branch against the tables'
  convention, largest |ΔK|/K: 2.776% at [0, 4, 0, 11]; 929 cells above 0.5%
  (the bilinear reading: 2.783%).

  The share of the change between the conventions (all 1137 members, the
  registered measure) that the first registered vectors hold:

  | | first 7 | first 26 | first 61 |
  |---|---|---|---|
  | in | 0.288 | 0.354 | 0.377 |
  | out | 0.306 | 0.359 | 0.383 |
  | both | 0.297 | 0.357 | 0.380 |

  Every member reads only nodes with a table (`G2.14_tables.json`: 627 members
  checked). The reading with the k modes needs their solves (not made).

**The manager's check of the first reading of G2.14 (n = 7; open material;
`manager/stageB_check/S_check/look_g214_n07.*` and `look_branch1.*`).**
- Null: with the coefficients of the tables' convention on both branches the
  cells are those of the scheme, exactly (largest difference 0).
- The preview is reproduced to the last digit (2.776%, [0, 4, 0, 11], 929
  cells).
- The whole move comes from branch 0 ("in"). With "out" on branch 1 alone no
  cell moves at all. The reason: branch 1 of the stored response by layer is
  zero in every entry of the 28 tangent files of the first block. The lines
  that the cells read arrive at the ground with μ0 from 0 to 1; a particle on
  them descends all the way, so they have no segment after a tangent point.
  For the cells of a detector at the ground "by branch" therefore means the
  convention "in" on every segment. The lattice and the family "out" carry no
  weight in the cells: about half of the 2.14 core-h of S3 and of the 1.31
  core-h of the families of R4 was not needed for the cells (the gate's text
  names both branches and the manager ordered both).
- Where the move is: by row (cos Z from 0 to 1) 2.78, 2.32, 1.75, 1.18, 0.97,
  0.94, 0.88, 0.79, 0.67, 0.51%: every row is above the 0.5% of the rule. By
  energy band 0.82, 1.08, 1.82, 2.45, 2.78, 2.63, 2.04, 1.18, 0.56, 0.24%. By
  species 2.78, 2.39, 2.58, 2.64%. 2794 of the 4800 cells move by more than
  0.1%. The sign is mixed: row 0 holds −2.78% to +1.58%; the mean over a row
  is small (−0.03% in row 0, +0.17% at the vertical).
- In the coefficients: the rms change between the conventions of the first 7
  coefficients grows with the altitude of the layer (0.008 at 0.5 km, 0.15 at
  12 km, 0.52 at 50 km) and hardly depends on s. For the vectors 4, 5 and 6
  the change is as large as the coefficient itself (0.42, 0.53, 0.20 against
  0.38, 0.26, 0.11 in the tables' convention). This is as the geometry says:
  in the tables' convention a tangent line through a point at altitude h is
  read at the point's own ground position, while its tangent point lies up to
  7.2° of arc away at h = 50 km (about 800 km on the ground), 3.5° at 12 km.

**What follows for G2.14 (the manager's reading; no gate text and no limit is
changed).**
- A preview is no run of the gate. This one lies outside the limit of the rule
  by a factor of more than 5, in every row, with 7 modes that hold less than a
  third of the change. The manager plans on the attachment by branch becoming
  the setting when the gate runs (rule 4); the gate itself runs once, at the n
  that G2.12 fixes, with the modes that k names.
- Decision 6 of the entry before this one applies: the first reading moves a
  cell by more than 0.5%, so the reading of k goes to the PI with these numbers
  before a mode is solved. k has no value in the accepted reading
  (`union_k.json`: the union does not reach the 3e-3 of the tables within 61
  vectors).
- The manager's recommendation to the PI, fixed here before any extra mode
  exists: k is read by convergence in the cells, with the measure and the limit
  of G2.12. The extra modes are the leading directions of the part of the
  family "in" that lies outside the registered vectors used, in an order fixed
  before the first of them is solved. They are solved in blocks of 5. The
  reading ends when two successive blocks each move no cell by more than 0.1%
  of K. The 0.5% of G2.14 is then read on those cells. A block of 5 costs about
  17.5 core-h and 6.7 h with one solve at a time. The number of blocks is not
  known: the plan's k = 3 to 10 was an estimate made before the share above was
  known. The sizing of T1 comes first.
- The reading is registered, in a later entry, before the first extra mode is
  solved. No extra mode is solved before the second block has ended and the PI
  has been told the result at 26. The PI can say otherwise at any time.
- The result of G2.12 at 26 will be a statement on the registered vectors in
  the tables' convention. If the attachment by branch becomes the setting, the
  sum has to be shown to converge again in that setting, with the extra modes.
  The 26 solves stay in use: the registered vectors are part of the basis in
  either convention.
- The previews of G2.4(c) and of the proxy above are in the tables' convention.
  With the attachment by branch as the setting the lattices behind them (step 1
  at the 36 altitudes, step 2, the offsets) are built again in the convention
  "in"; the list and the cost are asked in T1.

**The second note of stage 2 (`STAGE2_DESIGN_v2.md`), the manager's review.**
- The note checks the manager's review of the first note by the equations and
  finds it right: the first note's term was the first order about a member
  attached at the top of the column, and it does not vanish when every particle
  stays on its line. The corrected term, form (B): the sum over j of
  ∇⊥u_j · A_j + ∂z u_j B_j, with L A_j = −Ω⊥ F_j^c, L B_j = −Ω_z F_j^c and zero
  boundary data, F_j^c the collided part of the response to the vector j. The
  manager derived (B) again in flat geometry and finds it right. Taking the
  uncollided part out is exact and removes a part that would otherwise cancel
  only up to the truncation in angle.
- What the manager adds:
  1. Curved geometry. The note bounds the terms from the turning of the frames
     at 1e-2 of the term for paths of 50 km. The flat toy cannot test this. The
     only test of it is (c1) with the term, in the solver. The gates of stage 2
     will say so.
  2. The forward-only test in the solver, with the uncollided part taken out,
     tests the split and nothing else. It stays as a test of the code; it is no
     test of the term.
  3. The 2304 clipped reads of ∂z u at s = 1 are in the rows near the horizon,
     where the term is largest. One-sided differences (towards the higher
     altitude, where s′ < s) take their place; no clipped read enters a gated
     number uncounted.
  4. The pilot's vectors and orders are chosen by their share in the proxy, not
     by their index (the single moves of the vectors at n = 7 do not fall in
     the order of the index: 9.3, 2.2, 3.4, 1.0, 0.6, 0.2%).
  5. Memory: batches of 8 states (about 28 GB [e]) do not fit beside a solve of
     a block (19.9 GB) under the 35 GB. A solve of stage 2 takes the one solve
     slot.
  6. The texts of the gates are the manager's to register, each before its run.
     The rule proposed for the pilot ("below 0.1%: stage 2 stops there") cannot
     set G2.4(c1) aside: whether a failed (c1) is taken as a known limit is the
     PI's call (rule 2).
  7. The identity behind the term, Ω·∇m(Ω) = 0, holds for members read along
     true lines through the point. In the tables' convention the tangent nodes
     are not read so. The attachment by branch is thus also a condition for
     stage 2 at the tangent nodes, and the gradients of stage 2 are then taken
     in the convention "in". G2.14 comes before any solve of stage 2.
- Cost of stage 2 as the note gives it [e]: 85 tangent states per vector, about
  18 core-h (15 to 30); the pilot (vectors 0 and 1, orders 0 to 2) about 11
  core-h; vectors 0 and 1 at all orders 36 (30 to 60); vectors 0 to 6: 125 (105
  to 210); all 26: 470 (390 to 780). A lattice of offsets at 12.5 km: about 4.6
  core-h. Two changes in `solver3d.py` cannot be avoided (a tangent with a
  volume source formed from other tangents of the batch; the split of the
  angular source into its forward part and the rest); they wait for the end of
  the block.

**Decisions of the manager.**
1. G2.14: as written above. The reading of k goes to the PI now. The sizing
   without a solve comes first (T1).
2. The order of the work after the block: G2.12 at 26 in both readings, to the
   PI; then the convention (the extra modes, G2.14); the solves of stage 2 only
   after that. The attachment by branch is the larger effect (2.8% at n = 7
   against 0.05 to 0.4% [e] for the term of stage 2), and stage 2 rests on it.
3. Stage 2: the toy is released, in new files only, behind the code gate
   G2.15(a1) below. Not released: any change of `solver3d.py`, any solve of
   stage 2, the lattice at 12.5 km. The cost of the pilot goes to the PI before
   it is spent. The other gates of stage 2 are registered before the first
   solve of stage 2, with points 1, 2 and 6 of the review.
4. The previews outside a limit go to the PI now with these numbers: G2.14 (the
   0.5% of the rule) and G2.4(c1) (north–south and up–down). No gate text and
   no limit is changed. The question on G2.13(b) is still with the PI; it
   stands as registered and is not run.

**G2.15(a1) The toy of stage 2 (code gate).** Registered here, before the toy
exists. A flat toy, the directions in the (x, z) plane, the kernels of
`kernelset.toy_cascade` with an angular law. Each primary reads the deficit of
its own line, D(x_t, Ω), at the top. The reference is the field at the node
from a direct solve on an (x, z) grid along the characteristics, with no
column. e1 is the reference minus stage 1 (the member attached at the node).
The toy is set so that |e1| is at least 1% of the field where the limits below
are read (else the test could not fail).
- (i) Kernels that keep every direction, the same D as in (ii): the source of
  (B) and its term are at most 1e-12 of the field of stage 1; the two parts of
  form (A) cancel to 1e-10 of either; the term of the first note alone is not
  zero (more than 1e-3 of the field).
- (ii) D linear in x_t, kernels with an angular law: |reference − (stage 1 +
  (B))| is at most 2% of |e1| on the finest grid, and not larger there than on
  the grid of twice the step; (A) and (B) agree within the same 2% of |e1|;
  with the first note's term in place of (B) the difference is more than 20% of
  |e1|.
- (iii) D quadratic in x_t: the residual of stage 1 + (B) at the scales L, 2L
  and 4L of D falls by a factor between 3.5 and 4.5 at each doubling.
- (iv) The coupling of the azimuth orders in the solver's representation:
  multiplying by Ω⊥ maps the order m to m ± 1, multiplying by Ω_z keeps m, to
  1e-14 on an analytic field.
- Pass: all four. One script (`gates/g2_15a.py`) evaluates them and writes one
  result file; the manager runs it after the files are committed. If the agent
  finds, before the script is run, that a limit cannot be read as written for a
  reason of the toy, the agent says so with the reason and the manager enters
  the change before the run. After the run rule 2 holds.
- What the gate does not show: the term in the solver's curved geometry (point
  1 of the review) and the size of the term in the cells.

**Order T (to the solver agent; written before its work).**
- T1, first, without a solve (guard 0.5 core-h): the sizing of the attachment
  by branch.
  - a. The manager's finding that only "in" has weight in the cells (the files
    `manager/stageB_check/S_check/look_g214_n07.{py,log}` and
    `look_branch1.{py,log}`, which the agent may read): confirm or refute from
    the code. What the entry of a tangent node of a member stands for at a
    point Y, and what the reading "in" on every segment leaves out (the
    particles that pass Y ascending, their tangent point behind them): a number
    for their weight from the solver's own quantities, by altitude and tangent
    height.
  - b. The family "in" alone: the part outside the first n registered vectors
    (n = 7 and 26): its spectrum; the share held and the worst entry with
    k = 0, 5, 10, 15, 20, 30, 40, 60, 80 extra modes; where the change sits
    (tangent height, altitude, azimuth order, energy).
  - c. An order of the extra modes by their expected weight in the cells, and
    what can be said without a solve of the size in the cells of what lies
    outside the span [e].
  - d. The partial sums of the registered vectors at n = 7 in the reading "in"
    (as the preview Q0 of order Q), beside those in the tables' convention.
  - e. The manager's reading of k above: a comment, and a better one if there
    is.
  - f. What is built again if the attachment by branch becomes the setting
    (lattices, inputs of gates, the offsets), with cost [e]; what changes for
    stage 2 (point 7 of the review).
  - g. The inputs of the first 10 extra modes in the proposed order, in a new
    directory `stageB/b9_in/`, with their sha256, and a driver for a block of
    them as a new file, tried dry only (as for the second block). No solve.

  T1 is handed back before T2 starts (`WP_SOLVER_REPORT_T1.md`).
- T2 (guard 1 core-h): the toy of stage 2 for G2.15(a1), in new files only
  (`stage2_toy.py`, `gates/g2_15a.py`, `gates/test_stage2_toy.py`). The agent
  does not run the gate's script into the results directory; a dry run into
  `stageB/stage2/toy/` is allowed. With it a short addendum to the note
  (`stageB/STAGE2_DESIGN_v2_ADD.md`, new) on points 1 to 7 of the review: the
  one-sided differences; the share of the proxy by vector and by azimuth order,
  for the choice of the pilot's content; what tests the curved geometry.
- Limits: no boundary solve; no table built; cores 8–19, at most 12 at a time
  (the block holds 0–3); memory 10 GB in all; everything timed; nothing written
  in the results directory `c2/solver/gates/`; nothing overwritten; no commit;
  no existing source file of `tools/cascade3d/` is changed (new files only:
  the leave of decision 8 for the fourteen files ends here); the closed
  material and the memory directory stay closed, as in every order.

**Compute.**
- Order S [m, the agent's time files]: 2.80 core-h (10 084 core-s). S3, the
  lattices of the two conventions: 2.14 (guard 4.5). S1, the rebuild: 0.17
  (guard 0.5). The rest 0.50 against its guard of 1: the preview of G2.4(c)
  0.29, the preview of G2.14 0.07, the proxy 0.06, the tests 0.08.
- The manager's checks of S: 0.17 core-h [m] (the first part 0.090; the tests
  and the looks at G2.14 0.079).
- Guards of order T: 1.5 core-h (T1 0.5, T2 1).
- The ceiling of this step stays at about 142 core-h. Spent of it so far: about
  50.5 (the first block 23.39, G2.11h 3.53, order Q 12.78, order R 8.01, order
  S 2.80). The second block (guard 75) runs: vector 7 is done, vector 8 of 7 to
  25 is being solved (4.54 core-h used at 08:27). The extra modes of G2.14 are
  not in this ceiling: a block of 5 is about 17.5 core-h. The ceiling for them
  is set, and told to the PI, with the sizing of T1 and before the first of
  them is solved.
- Beyond n = 26 nothing is spent before the PI has been told the result at 26.

Stage B stands at 102.23 core-h, twelve solves (the second block running).

**2026-12-03, 09:15. The first part of order T (T1) handed back and checked: the
sizing of the attachment by branch, without a solve. The reading of k for G2.14
is registered, with the order of its modes and its ceiling, before any extra
mode is solved. The second block is kept running. Order U, written before its
work.**

**Hand-back of T1, and the manager's checks.**
- Report `WP_SOLVER_REPORT_T1.md` (182 lines, sha256 d4197060…), handed back at
  08:57. No boundary solve, no table, nothing in the results directory, no
  commit. No existing source file changed (`git status`: new files only; the
  sha256 of `lattice_interp.py`, `assemble_coef.py`, `family.py` and
  `solver3d.py` as before).
- New sources, committed unchanged before any gate runs (commit 744808d):

  | file | lines | sha256 |
  |---|---|---|
  | `gates/t1_branch_sizing.py` | 241 | d1628317… |
  | `gates/preview_t1d.py` | 89 | fb1b5e2d… |
  | `gates/run_block_extra_in.sh` | 164 | 99b1ad39… |
- New data, read-only. In `stageB/b9_in/`: the inputs of ten extra modes
  `extra_01.npz` … `extra_10.npz` (their sha256 in `extra_sha256.txt`,
  e66d8b77…), `modes.json` (8de59323…), `t1_sizing.json` (1a339579…), the dry
  run of the driver. In `stageB/preview_n07/`: the preview
  `T1d_partial_sums_in_n07_preview` (md e574f197…).
- The manager's check (`manager/stageB_check/T1_check/look_t1.{py,log,time}`;
  open material only). The shares held and the worst entries of T1(b), computed
  again by another route (the Gram matrix of the members in place of the
  agent's decomposition), agree with `t1_sizing.json` to 1e-13, for n = 7 and
  n = 26 and every k. The ten vectors of the input files have unit length, are
  orthogonal to each other (2e-15) and to the first 26 registered vectors
  (9e-14), and are the manager's own weighted modes (|dot| = 1 to 1e-14). The
  deficits of the ten files, computed again from their forbidden shares, equal
  the stored ones exactly, and have the shape that the solve reads. The compute
  of T1 from its time files: 419 core-s, as reported.

**What T1 finds (no gate; no solve).**
- (a) The manager's finding is confirmed from the code: the cells read ground
  chains only, a ground chain descends all the way, so every segment that has
  weight in the cells is on the branch "in". What "in" on every segment leaves
  out: the particles that pass a point ascending, their tangent point behind
  them. Their survival without a collision along the line behind (90 g/cm2):
  below 1e-8 for tangent heights up to 25 km, 1e-4 at 30 km, about 1e-2 at
  35 km, 0.1 at 40 km, 0.35 at 45 km. The emission per km at 40 to 50 km is 3%
  to 0.6% of that at the ground. The agent's estimate [e]: well below 1% of
  the change between the conventions. Not in the cells; a limit of the reading,
  kept on the list of what stage 1 leaves out.
- (b) The family "in" outside the first n registered vectors, on the 228
  held-out members, modes from the 909 training members (rms per entry; the
  share held is a share of the squared norm):

  | extra modes | 0 | 5 | 10 | 20 | 30 | 40 | 60 |
  |---|---|---|---|---|---|---|---|
  | n = 26: share held | 0 | 0.971 | 0.983 | 0.987 | 0.994 | 0.995 | 0.996 |
  | n = 26: rms left (1e-3) | 5.43 | 0.93 | 0.70 | 0.62 | 0.41 | 0.37 | 0.33 |
  | n = 26: worst entry | 0.175 | 0.041 | 0.039 | 0.036 | 0.013 | 0.015 | 0.014 |
  | n = 7: share held | 0 | 0.961 | 0.977 | 0.985 | 0.988 | 0.995 | 0.996 |
  | n = 7: rms left (1e-3) | 5.69 | 1.12 | 0.87 | 0.71 | 0.62 | 0.41 | 0.34 |

  The spectrum at n = 26: 1, 0.29, 0.24, 0.12, 0.11, 0.08, then 0.018 at 20,
  0.010 at 40. The worst entry stays near 0.04 up to about 20 modes and then
  falls to 0.014, the floor of the tables' drawn pattern (G2.11). Where the
  change sits (n = 26): 91% on tangent nodes (tangent heights 0 to 10 km 56%);
  azimuth order 1 46%, order 2 23%, order 3 11%; primary energies of about 4 to
  13 GeV; members of high altitude (35% from 50 km, 27% from 40 km, 2% from
  5 km).
- (c) The proposed order: the same decomposition with each member weighted by
  the emission share of its altitude (`stageA/emis/emis_profile.npz`; per km
  0.056 at the ground, 0.041 at 10 km, 0.022 at 20 km, 0.007 at 30 km, 0.002 at
  40 km, 0.0003 at 50 km). Weighted spectrum: 1, 0.30, 0.21, 0.14, 0.11, 0.077,
  0.063, 0.060, 0.056, 0.054. The size in the cells of what lies outside the
  span, without a solve [e]: 0.03 to 0.3% of K after 10 modes, 0.02 to 0.2%
  after 30 (with the ratios of G2.11e and G2.11h, which were not measured for
  this change).
- (d) The preview at n = 7 (no run of a gate): the single registered vectors 1
  to 6 add 9.2, 3.3, 3.3, 1.4, 1.6, 0.44% in the reading "in" (tables: 9.3,
  2.2, 3.4, 1.0, 0.62, 0.19%). The sum over the registered vectors converges
  more slowly in "in"; "in" against the tables grows from 0.82% with one vector
  to 2.78% with seven.
- (e) On the manager's reading of k: sound; fix the order before the first
  solve; register a ceiling of about 6 blocks; ask also that the expected size
  of the tail be below 0.1% of K, since two blocks that the cells barely see
  could end the reading early.
- (f) Built again if "in" becomes the setting [e, 2.08 core-s per point]: the
  lattice of step 1 at the 36 altitudes 5.5 core-h; the finer lattice of
  G2.13(a) 7 at the 12 coarse altitudes (21 at all); the lattice with offsets
  of G2.4(c1) 11, with its vertical node. About 24 to 38 core-h. The family
  and the lattice "out" are not needed.
- (g) The driver `gates/run_block_extra_in.sh` solves into `stageB/solves_in/`
  and refuses to start before the second block has ended (dry run: exit 0 on
  the checks, "the extra modes wait").

**The manager's reading of T1 (open material; the looks are in `look_t1.log`).**
- The share held is a share of the squared norm. After 10 modes 13% of the
  norm of the change is still outside, after 30 modes 8%, at the floor 6%.
- In the proposed order (n = 26, held-out members; rms left per entry in 1e-3,
  worst entry):

  | extra modes | 5 | 10 | 15 | 20 | 25 | 30 | 60 |
  |---|---|---|---|---|---|---|---|
  | rms left | 0.95 | 0.71 | 0.55 | 0.48 | 0.45 | 0.43 | 0.32 |
  | worst entry | 0.076 | 0.057 | 0.057 | 0.020 | 0.019 | 0.016 | 0.013 |
- The order does not hang on the weight. With the square of the stored
  response per km of vector 0, by layer, in place of the emission share (it
  peaks at 15 to 20 km and is small at the ground), 4 of the first 5
  directions and 9 of the first 10 are the same (principal cosines 1.00, 1.00,
  1.00, 0.95, 0.06 and 1.00 … 0.90, 0.07).
  The change is small where the two weights differ most (low altitudes).
- The size in the cells is not known before the solves. The part of the change
  that the first 7 registered vectors hold (about 3.5e-3 rms per entry) moves a
  cell by 2.8% in the preview; with that ratio what is left after 10 modes
  could be up to 0.6% and after 30 up to 0.35% [e, upper side: it supposes the
  parts add in one cell]. The manager expects 3 to 6 blocks.
- The tail (the agent's point): a limit on an estimate of the tail cannot be a
  rule here. Any estimate from the norm that is left meets the floor of the
  tables' drawn pattern (6% of the norm) and would not come below 0.1% at any
  number of modes. The rule stays the one told to the PI. The estimate is
  reported with every block (below), and goes to the PI with the result.
- With hindsight on the second block. Registered vectors 7 to 25 take little
  of the family "in": the rms outside falls from 5.69e-3 (n = 7) to 5.43e-3
  (n = 26). At an equal rms left (0.48e-3) the basis is 7 + 30 from n = 7 and
  26 + 20 from n = 26: 9 solves more, about 32 core-h and 12 h. Stopping the
  block now (n = 9) would save 17 solves and cost about 9 more extra modes:
  about 28 core-h and 11 h less in all [e, in the measure of the vectors, not
  in the cells].
- A defect in the driver of T1(g), on the safe side: its guard adds the time
  of all extra modes 1 to 10 against the 18 core-h of one block, so a second
  block would stop at once (exit 5); it takes modes 1 to 10 only. The file is
  committed as handed back; the corrected driver is a new file (order U).

**The reading of k for G2.14 (registered here, before any extra mode is
solved; the PI was told its rule on 2026-12-03 at 09:00 and can say otherwise
at any time).**
- What is measured. C(k): the 4800 cells of the site with the node-local
  attachment in the convention "in" (every segment reads the lattice "in"; the
  tangent point ahead), in the scheme's reading of the lattice (step 1, cubic),
  on the coarse layers, summed over the first 26 registered vectors and the
  first k extra modes. The coefficient of an extra mode at a node is the
  projection of the node's member "in" on the mode's vector.
- The extra modes and their order. Mode j is the j-th direction of the
  decomposition of T1(c): the 909 training members "in", their part outside
  the first 26 registered vectors, weighted by the emission share of the
  member's altitude. Modes 1 to 10 are the input files of `stageB/b9_in/`
  (sha256 of `extra_01.npz` … `extra_10.npz`: 3d09bd1a…, ac3a0bd7…, 1e14a19c…,
  5e096632…, ae24cb15…, dadfb39a…, 67d76741…, 8b72e29d…, 15fab5f6…, a8ef6aea…).
  Modes 11 to 30 are the next directions of the same decomposition; their
  input files are made under order U, and their sha256 are entered in this
  file before the first extra mode is solved. The order is not changed after
  that.
- Blocks. Block b is the extra modes 5b − 4 to 5b. Its move is the largest
  |C(5b) / C(5b − 5) − 1| over the cells, the |ΔK| / K of the script of G2.12.
- The rule. The reading ends at the first b ≥ 2 at which block b − 1 and block
  b each move no cell by more than 0.1% of K. Then k = 5b: every solved mode
  stays in the basis.
- The ceiling. 6 blocks (30 modes; about 105 core-h [e], guard 18 per block).
  If the reading has not ended at b = 6: no further mode is solved, and it goes
  to the PI with the numbers.
- Reported with every block, without a rule: the move of every single mode
  and its cell; the count of cells above 0.1%; the pattern over rows and bands;
  "in" against the tables with the same modes (the measure of G2.14, its 0.5%
  beside it); and an estimate of the tail [e]: the largest move per unit of rms
  coefficient among the solved modes, times the rms over the lattice of what
  the members hold outside the solved basis. The estimate goes to the PI with
  the result of the reading.
- One script evaluates it (`gates/g2_14k.py`, new, order U) and writes one
  result file per block in `gates/G2.14/` (rule 3). The script is committed
  before the first extra mode is solved; the manager runs it.
- What follows. G2.14 itself runs once, as registered, with the 26 registered
  vectors and the k modes, in both conventions. If "in" becomes the setting
  (rule 4), this reading is at the same time the measure of G2.12 for that
  setting: the sequence is the 26 registered vectors followed by the extra
  modes, the measure and the limit are those of G2.12.
- No extra mode is solved before the second block has ended and the PI has
  been told the result of G2.12 at 26 (both readings of the lattice).
- The manager's recommendation for after the result at 26, fixed before that
  result exists: whatever G2.12 says at 26 in the tables' convention, the next
  solves are the extra modes and not the registered vectors 26 to 30. The
  registered vectors beyond 26 serve the tables' convention, and the preview of
  G2.14 puts that convention 2.8% away from the attachment by branch; what the
  scheme needs is the convergence in "in". If G2.12 is not within its limit at
  26, that is reported as such (rule 2), and the PI decides whether the
  registered sequence is continued as well.

**Decisions of the manager.**
- 1. T1 is taken as a sizing. Nothing in it is a gate result.
- 2. The reading of k is registered as above.
- 3. The second block is not stopped. G2.12 is registered with its first test
  at 26 in the tables' convention; no gate text is changed on a preview; the
  PI has been told that the extra modes come after the result at 26; the 26
  solves stay in the basis in either convention. What the block costs beyond
  a basis made for "in" from the start is said above (about 28 core-h and
  11 h [e]) and is told to the PI, who can stop the block.
- 4. One boundary solve at a time stays the limit. Order U asks for the sizing
  of two at a time inside the limits of cores and memory (smaller tangent
  batches). If the manager changes the limit, the change is entered here with
  its reason before it is used, and told to the PI.
- 5. Not released by this entry: any extra mode; the lattices "in" for
  G2.13(a) and G2.4(c) (about 24 to 38 core-h [e]; released when the reading
  of k is under way); any solver code and any solve of stage 2; anything named
  as not released in the entry before this one.
- 6. T2 (the toy of stage 2, G2.15(a1)) is under way since 09:00, as ordered.

**Order U (to the solver agent; written before its work; it starts after T2 is
handed back).** No boundary solve.
- U1 (guard 0.3 core-h). The inputs of the extra modes 11 to 30, from the same
  decomposition as T1(c), by a new script. The script first makes the vectors
  of modes 1 to 10 again and stops if one differs from the stored `vector` of
  its input file by more than 1e-12 (sign included). New files
  `stageB/b9_in/extra_11.npz` … `extra_30.npz`, `modes_11_30.json`,
  `extra_sha256_11_30.txt`, read-only. Nothing that exists is overwritten.
- U2. The corrected driver as a new file `gates/run_block_extra_in2.sh`: modes
  1 to 30; the guard counts the modes named on its command line only (3.6
  core-h for each); as before it refuses to start before the second block has
  ended. It must be safe if a second instance is ever started on other modes
  and other cores (no mode solved twice, no file written by two instances).
  Whether two instances are ever run is not decided here. Dry run only.
- U3 (guard 4.5 core-h). The lattices for the reading, in a new directory
  `stageB/b10_in/`: at the nodes of the registered lattice (step 1) and the 12
  coarse altitudes, in the convention "in" and in the tables' convention, the
  coefficients of the node's member on the first 26 registered vectors and on
  the 30 extra vectors, and the squared norm of what the member holds outside
  the 26 and the first k extra vectors for k = 0, 5, …, 30. Check: the
  coefficients on the registered vectors equal those of
  `b8_g214/lattice_in_coarseh` and of the registered lattice to 1e-12.
- U4. The script of the reading, `gates/g2_14k.py`, and its test
  `gates/test_g2_14k.py`, new files, as the text above says: `--blocks b`
  reads the solves of `stageB/solves/` (vectors 0 to 25) and of
  `stageB/solves_in/` (modes 1 to 5b), writes `gates/G2.14/G2.14_k_bNN.md` and
  `.json`, refuses to overwrite, quotes the text of the reading, the numbers,
  "the reading ends: yes or no", the command, the sha256 of the inputs. A mode
  `--preview-n07` for the test only, which writes to `stageB/preview_n07/`:
  with 7 registered vectors and no extra mode it gives the cells "in" of the
  preview of G2.14 of order S (2.776% at [0, 4, 0, 11] against the tables).
  The agent does not run the script into the results directory.
- U5. Two solves at a time inside the limits (24 cores and 35 GB in all, the
  agent's and the manager's jobs included): from the time files of the solves
  so far, the memory and the time of a solve by size of the tangent batch;
  what a batch of 2 or 3 costs in core-h and in wall time; whether the result
  depends on the batch size (from the code), and the cheapest check that would
  show it. No solve is run for this.
- Hand-back: `WP_SOLVER_REPORT_U.md`.
- Limits: no boundary solve; no table built; cores 8–19, at most 12 at a time;
  memory 10 GB in all; everything timed; nothing written in the results
  directory `c2/solver/gates/`; nothing overwritten; no commit; no existing
  source file of `tools/cascade3d/` is changed (new files only); the closed
  material and the memory directory stay closed, as in every order.

**Compute.**
- T1 [m, the agent's time files]: 0.12 core-h (419 core-s) against its guard of
  0.5. The manager's check of T1: 0.01 core-h (42 core-s) [m].
- Guards: T2 1 core-h (under way); order U 5.5 core-h.
- The ceiling of the step of the entry of 2026-12-02 stays at about 142
  core-h. Spent of it so far: about 50.6 (the first block 23.39, G2.11h 3.53,
  order Q 12.78, order R 8.01, order S 2.80, T1 0.12). The second block (guard
  75) runs: vector 8 of 7 to 25 is in its last part (6.12 core-h used at
  09:03).
- The ceiling for the extra modes, set here and told to the PI: 6 blocks,
  about 105 core-h [e] (guards 108) and about 40 h with one solve at a time;
  with order U about 114 core-h. Not in it: the lattices "in" for G2.13(a) and
  G2.4(c), about 24 to 38 core-h [e].
- If all of it is used, stage B ends near 320 core-h [e], above the 118 to 276
  of the plan's estimate. The PI is told.
- Beyond n = 26 nothing is spent before the PI has been told the result at 26.

Stage B stands at 102.36 core-h, twelve solves (the second block running).

**2026-12-03, 11:00. The second part of order T (T2) handed back and checked: the
toy of stage 2. One item of G2.15(a1) is changed before its run, as its text
provides, with the reason. The gate is not yet run. The agent starts order U.**

**Hand-back of T2, and the manager's checks.**
- Report `WP_SOLVER_REPORT_T2.md` (99 lines, sha256 380a8978192a3189…). New files
  only:

  | file | lines | sha256 |
  |---|---|---|
  | `tools/cascade3d/stage2_toy.py` | 221 | 99f5927bef82c667… |
  | `gates/g2_15a.py` | 213 | 9ce4732abcc0489b… |
  | `gates/test_stage2_toy.py` | 90 | d75d72409424fc67… |
  | `gates/preview_t2_proxy_split.py` | 133 | dedebb70bd9884ef… |

  and the addendum to the second note, `stageB/STAGE2_DESIGN_v2_ADD.md` (56 lines,
  sha256 bff073354c070ec9…). The four source files are committed unchanged as
  handed back (commit `7f240c8`), before any gate runs.
- No existing file changed: `git status` shows the four new files and nothing
  else; `lattice_interp.py`, `assemble_coef.py`, `family.py`, `solver3d.py`,
  `boundary.py` and `kernelset.py` have their hashes of before. Nothing written in
  the results directory `gates/`; no solve; no table.
- The manager's run of the tests: 6 passed (`stageB_check/T2_check/pytest_T2.*`).
- The manager's check of the toy's numbers, and of how far they hang on the
  choices of the toy: `stageB_check/T2_check/look_t2.{py,log}`. It calls the toy's
  functions with other steps, nodes and sets of directions.
- Compute of T2 [m, time files]: 2122 core-s = 0.59 core-h (guard 1), of which
  2079 core-s for the split of the proxy.

**The toy, as built by the agent.** Flat; 72 directions in the (x, z) plane; an
exponential atmosphere (scale height 7 km) up to 70 km. Two species as
`kernelset.toy_cascade` with its defaults (interaction length 90 g/cm², decay
length of the secondary 4 km, g = 0.25, κ = 2). The primary enters at the top with
the intensity b(x_t) of its own line. The secondary is made at each interaction
with the angular law g δ + (1 − g) vM(κ), and decays. The field is the intensity
of the secondary at the node, per direction. The reference integrates along the
ray back from the node, each primary reading its own line (no column). Stage 1 is
the column with the member of the node. Form (B), form (A) and the first note's
term are built as in the second note. All on one z grid (trapezoid with the
attenuation of the step).

**What the dry run shows (no run of the gate; `stageB/stage2/toy/dryrun2/`;
reproduced by the manager's check).** Nodes at 20 and 30 km; D linear,
b = 1 + 0.005 x_t / km; steps 0.025 km (the finest) and 0.05 km.

| part | 20 km | 30 km | limit |
|---|---|---|---|
| (i) source of (B), its term, of the field | 5e-18, 7e-18 | 1e-17, 3e-18 | 1e-12 |
| (i) the parts of (A) cancel to | 2.3e-6 | 9.6e-6 | 1e-10: **not met** |
| (i) the first note's term, of the field | 0.31 | 0.57 | > 1e-3 |
| (ii) \|ref − (stage 1 + (B))\| / \|e1\|, finest | 0.52% | 0.53% | ≤ 2% |
| (ii) the same at twice the step | 2.08% | 2.14% | not smaller |
| (ii) (A) against (B), of \|e1\| | 0.02% | 0.08% | ≤ 2% |
| (ii) the first note's term leaves, of \|e1\| | ≥ 1088% | ≥ 829% | > 20% |
| (iii) ratios at 100 → 200 → 400 km | 4.03, 4.05 | 4.00, 4.00 | 3.5–4.5 |
| (iv) azimuth orders (no node) | ≤ 4e-16 | | 1e-14 |

**The change of (i), entered here before the run.** The gate's text: "If the
agent finds, before the script is run, that a limit cannot be read as written for
a reason of the toy, the agent says so with the reason and the manager enters the
change before the run."
- As registered: "the two parts of form (A) cancel to 1e-10 of either".
- The reason of the toy. The cancellation is an identity of the continuous
  operator: along a line, the response to a source s·M is the lever times the
  response to M. The toy's march (trapezoid in the step) holds it to second order
  in the step, not exactly. The 1e-10 was the manager's, set before the toy
  existed, on the assumption that the discrete parts cancel exactly. They do not,
  and need not: 1e-10 would take a step of about 1e-4 km.
- Measured by the agent, and again by the manager (the sum of the two parts over
  the larger part, by step in km):

  | node | 0.2 | 0.1 | 0.05 | 0.025 | ratios |
  |---|---|---|---|---|---|
  | 20 km | 1.44e-4 | 3.61e-5 | 9.02e-6 | 2.25e-6 | 4.00, 4.00, 4.00 |
  | 30 km | 6.08e-4 | 1.54e-4 | 3.85e-5 | 9.62e-6 | 3.96, 3.99, 4.00 |

  At 10 and 40 km (the manager's check): 4.00, 4.00, 4.00 and 3.70, 3.92, 3.98.
- **As changed: "the sum of the two parts of form (A), over the larger part,
  falls by a factor between 3.5 and 4.5 at each halving of the step, from 0.2 km
  to 0.1, 0.05 and 0.025 km, at both nodes."** The other items of (i), and (ii),
  (iii), (iv) and "Pass: all four" stay as registered.
- What the changed item shows: the parts cancel to the order of the grid. A
  remainder that does not fall with the step would break the bracket at the last
  halving if it were above about a sixth of the value at the finest step (4e-7
  and 2e-6). The item does not show 1e-10.
- Said openly: the numbers above were known to the agent and to the manager when
  the change was entered. The bracket is the one of (iii), not fitted. The run of
  the gate will reproduce the dry run: it is the record of the code's state, not
  a blind test of this item. The items that tell the right term from the wrong
  one are unchanged: form (B) and its source vanish to 1e-17 where they must, the
  first note's term does not (0.31 and 0.57 of the field), and (A) agrees with
  (B) within 0.02% and 0.08% of |e1| in (ii).

**The readings of the toy (choices of the agent, entered before the run; the
gate's text leaves them open).**
- The limits are read on the directions where the field is above 1e-3 of its
  largest value and |e1| is at least 1% of the field in that direction: 36 and 37
  of the 72 directions in (ii). In (iii) the set is the one that holds at the
  largest scale, used at all three scales.
- The quadratic of (iii): b = 1 + (x_t / L) + (x_t / L)², L = 100, 200, 400 km.
- How far the numbers hang on these choices (the manager's check):
  - (ii) with the bar on |e1| at 0.5% or at 2% in place of 1% (44 and 41, or 14
    and 29 directions): the same 0.52% and 0.53%.
  - (ii) by the step: 8.5%, 2.08%, 0.52% (20 km) and 8.8%, 2.14%, 0.53% (30 km) at
    0.1, 0.05, 0.025 km, a factor 4.0 to 4.1 at each halving. What is left is the
    error of the grid, not a missing term. Said openly: the finest step is the
    agent's choice, and at twice that step the number is just above the 2%.
  - (iii) over all 72 directions, with no set: ratios 4.000 and 4.000 at both
    nodes. The largest residual sits in a direction outside the agent's set; the
    result does not hang on the set.
  - Nodes at 10 and 40 km: the same picture ((ii) 0.56% and 0.54% at the finest
    step; (iii) 4.00 and 4.00 over all directions).
  - The clause "|e1| is at least 1% of the field where the limits are read" holds
    direction by direction (|e1| up to 3.3% and 6.5% of the field there). Over
    all directions the largest |e1| is 0.59% and 0.95% of the largest field: the
    effect that stage 2 corrects is small in this toy where the field is large.
    The test can fail all the same: the first note's term leaves more than 8
    times |e1|.

**The script and the run.**
- The agent changes `gates/g2_15a.py` for the item of (i) as changed above. With
  it: the script quotes the registered text and this change; it reports the
  ratios of (iii) over all directions beside the ones of its set (no limit). The
  test file follows. Nothing else of T2 is changed.
- The changed script is committed by the manager, who then runs it once:
  `taskset -c 8 $PY tools/cascade3d/gates/g2_15a.py`. The result goes to
  `gates/G2.15a/`. After the run rule 2 holds.

**From the addendum to the second note (no gate; previews at n = 7, in the
tables' convention).**
- The response of the cells per km of assumed offset [e; the proxy of order S,
  now with one-sided differences and no clipped read]: vertical 0.120% per km,
  horizontal 0.050% per km.
- The vertical part sits in the registered vectors 3 and 2 (0.084%, 0.039%) and
  in the azimuth order 1 (0.092%). The horizontal part sits in vectors 0 and 1
  (0.035%, 0.027%) and in the order 0 (0.049%).
- The pilot of the note (vectors 0 and 1, orders 0 to 2; about 11 core-h [e])
  would miss most of the vertical part. The agent proposes vectors 0 to 3 at
  orders 0 to 2: 108 tangent states, about 23 core-h [e], in the convention "in"
  once that is the setting.
- The flat toy cannot test the curved geometry (point 1 of the review). The only
  test of it is (c1) with the term in the solver. A toy on the sphere would take
  about a day of code [e]; it is not built.
- Batches of 8 states (about 28 GB [e]) do not fit beside a solve: a solve of
  stage 2 takes the one solve slot.

**Decisions of the manager.**
1. The item of (i) is changed as above, before the run, with its reason. Nothing
   else of G2.15(a1) is changed.
2. The gate runs once the changed script is committed. Its result is entered in
   this file and told to the PI.
3. The pilot. The agent's content (vectors 0 to 3, orders 0 to 2; about 23 core-h
   [e]) is the proposal that goes to the PI, and it is told to the PI with this
   entry. Not released: any solver code of stage 2, any solve of stage 2. The
   pilot comes after the reading of k and is sized again in the convention "in".
4. A toy on the sphere is not ordered here. The manager weighs it once G2.15(a1)
   has run: it would test the turning of the frames before any solver code, at
   the cost of agent time and of no solve.
5. Order U starts now (the entry before this one). Its limits stand.

**Compute.** T2 [m, time files]: 0.59 core-h against its guard of 1. The manager's
checks: 22 core-s = 0.01 core-h. The second block: 10.2 core-h used at 10:39
(three of its nineteen solves done, the fourth running), guard 75. The ceilings
of the entry before stand.

Stage B stands at 102.96 core-h, twelve solves (the second block running).

**2026-12-03, 11:10. G2.15(a1) run once on the committed script: PASS, with the
item of (i) as changed before the run. What it shows and what it does not. A toy
on the sphere is ordered, its note first (order V, after order U).**

**The script.**
- The agent changed `gates/g2_15a.py` (sha256 596d9f45ddccb440…, was 9ce4732a…)
  and `gates/test_stage2_toy.py` (6ca8942355d30029…, was d75d7240…) as the entry
  before this one says, and reported the hashes at about 11:02.
- The manager read the change line by line. In the script: the item of (i) as
  changed (the three halvings, 3.5 to 4.5, at both nodes) in place of the 1e-10;
  the quote of the change from the copy `_2a` beside the registered text from
  the copy `_1y`; the four values and the three ratios of the item at each node;
  the ratios of (iii) over all 72 directions, with no limit; the docstring. In
  the test file: the three halvings, the gate's own item at 30 km, the quote.
  No limit of (ii), (iii), (iv) and no other limit of (i) is touched.
  `stage2_toy.py` (99f5927b…) and the preview helper (dedebb70…) are unchanged.
- The manager's run of the tests: 6 passed (6 core-s). The two files are
  committed before the run (commit `e4383af`, pushed).

**The run.** Once, by the manager, at HEAD `e4383af`, 11:03:54:
`taskset -c 8 $PY tools/cascade3d/gates/g2_15a.py`, exit 0, 16 core-s. Result
`gates/G2.15a/G2.15a.md` (sha256 7a13622ec26809a1…) and `G2.15a.json`
(c482746c4ec177ca…), read-only. **G2.15(a1): PASS.**

| item | limit | node 20 km | node 30 km |
|---|---|---|---|
| (i) source of (B) over the field | ≤ 1e-12 | 5.3e-18 | 1.1e-17 |
| (i) term of (B) over the field | ≤ 1e-12 | 6.6e-18 | 2.6e-18 |
| (i) parts of (A), ratio per halving | 3.5–4.5 | 4.00, 4.00, 4.00 | 3.96, 3.99, 4.00 |
| (i) the first note's term over the field | > 1e-3 | 0.31 | 0.57 |
| (ii) reference − (stage 1 + (B)), of \|e1\| | ≤ 2% | 0.52% | 0.53% |
| (ii) the same at twice the step | not smaller | 2.08% | 2.14% |
| (ii) (A) against (B), of \|e1\| | ≤ 2% | 0.02% | 0.08% |
| (ii) with the first note's term, of \|e1\| | > 20% | 1088% | 829% |
| (iii) ratio at each doubling of L | 3.5–4.5 | 4.03, 4.05 | 4.00, 4.00 |
| (iii) over all 72 directions (no limit) | | 4.00, 4.00 | 4.00, 4.00 |

(iv): the errors are at most 4.1e-16 (limit 1e-14). The sum of the parts of (A)
over the larger part, at the steps 0.2, 0.1, 0.05 and 0.025 km: 1.44e-4, 3.61e-5,
9.01e-6, 2.25e-6 at 20 km; 6.08e-4, 1.53e-4, 3.85e-5, 9.62e-6 at 30 km. The run
gives the numbers of the dry run and of the manager's own check.

**What the result is worth.**
- For the item of (i) as changed, the run is a record of the code's state and no
  blind test: its numbers were known when the change was entered (the entry
  before this one says so).
- The other limits were registered before the toy existed. Two readings in them
  were the agent's: the set of directions and the finest step. The manager's
  check of the entry before shows that neither carries the result: (iii) over
  all directions gives 4.00, and the 0.5% of (ii) falls by 4 at each halving of
  the step. At twice the step (ii) stands at 2.1%, above the 2%: what is left at
  0.025 km is the error of the grid, not a remainder of the term.
- It shows: in flat geometry, form (B) gives the first order of what stage 1
  misses, to the order of the grid; forms (A) and (B) agree; the first note's
  term is wrong by many times the effect; the residual for a quadratic D falls
  as the second order; the coupling of the azimuth orders is exact.
- It does not show: the term in the solver's curved geometry; the size of the
  term in the cells; anything about a solver code of stage 2, which does not
  exist.

**The toy on the sphere, weighed (decision 4 of the entry before).**
- Stage 2 is likely to be needed: the preview of G2.4(c1) at n = 7 stands at
  1.74% (north–south) and 1.12% (up–down) against 0.5%.
- The term is largest in the rows near the horizon (elevation 3° to 12° in the
  second note). There the paths to the top are 50 to 700 km. Over 700 km the
  local vertical turns by 700 / 6371 = 0.11 rad, about 6° [e, the manager's]:
  as much as the elevation itself. The second note bounds the terms from the
  turning at 1e-2 of the term for paths of 50 km; that bound does not cover
  these rows. The flat toy says nothing there.
- Without a toy on the sphere, the first test of the turning is G2.4(c1) with
  the term in the solver: after 4 to 6 days of code [e] and a pilot of about 23
  core-h [e]. A toy costs about a day of the agent's work [e], under 1 core-h
  and no solve. The agent is free after order U until the reading of k has
  ended.
- So it is ordered, in two parts, the note first. The 1e-10 of (i) was a limit
  the manager set without the equations of the grid. This time the texts of
  the tests come from a note that is written before any code of the toy runs,
  with limits given as orders of convergence or as inequalities that follow
  from the equations. The manager registers the gate from them, before the code.

**Order V (to the solver agent; written before its work; it starts after the
hand-back of order U).** No solve.
- V1, the note `stageB/STAGE2_SPHERE_NOTE.md` (at most 150 lines). No code of a
  toy on the sphere is written or run for it; existing files may be read.
  - (a) The term (B) as it would be built in the solver's column on the sphere:
    the equations, with the terms from the turning of the frames. Which
    gradients of the member enter (at a fixed position and frame), how each is
    read from the lattices in the convention "in", and the identity that takes
    the place of Ω·∇m = 0. To what order stage 1 + (B) is right on the sphere,
    and for which D, if any, it is exact.
  - (b) Size [e]: the part of the term that the flat form would miss, by row,
    for paths of 50 to 700 km. Whether the bound 1e-2 of the second note holds
    in the rows near the horizon, and if not what takes its place.
  - (c) The smallest toy that has the turning. A proposal: the directions in the
    plane of a great circle, the Earth's radius, the atmosphere and the kernels
    of the flat toy; each primary reads the deficit of its own line where the
    line meets the top; the reference along the characteristics back from the
    node, with no column; stage 1 as the solver's column treats the curvature,
    the member attached at the node. The agent may propose another.
  - (d) The tests, as texts the manager can register. For each: what it shows,
    how it can fail, its limit. No limit that needs an exact cancellation on a
    grid. Among them at least: the limit of a large radius gives the flat toy
    back; one test where the flat form of the term (no turning) fails by a
    stated margin and the form of (a) passes; the forward-only limit; the nodes
    and directions include elevations of 3° to 12°, or the note says why not.
  - (e) What this toy cannot show.
  - Hand-back: the note, and a short message to the manager. Then the agent
    waits.
- V2, only after the manager has registered G2.15(a2) in this file and given its
  copy: the toy and its gate script in new files (`stage2_toy_sphere.py`,
  `gates/g2_15a2.py`, `gates/test_stage2_toy_sphere.py`); a dry run into a new
  directory `stageB/stage2/toy_sphere/`; guard 1 core-h. If a limit cannot be
  read as registered for a reason of the toy, the agent says so with the reason
  before the run, and the manager enters the change before the run. The agent
  does not run the script into the results directory.
- Limits: as order U (no boundary solve; no table built; cores 8–19, at most 12
  at a time; memory 10 GB in all; everything timed; nothing written in the
  results directory `c2/solver/gates/`; nothing overwritten; no commit; new
  files only; the closed material and the memory directory stay closed).

**Decisions of the manager.**
1. G2.15(a1) stands as passed, with the change of (i) and its reason on record.
   After the run rule 2 holds.
2. The pass releases nothing by itself. Not released: any solver code of stage
   2, any solve of stage 2, the pilot (about 23 core-h [e], told to the PI).
   The other gates of stage 2 are registered before the first solve of stage 2.
3. Order V as above. G2.15(a2) is registered from the note of V1 before any
   code of the toy on the sphere is written. If the note shows that the turning
   changes the term in the rows near the horizon by more than the term's own
   size, that goes to the PI with the numbers before V2.
4. Order U goes on. Its limits stand.

**Compute.** The agent's change and dry run: about 40 core-s [the agent's
figure]. The manager's tests and the run of the gate: 22 core-s. Together 0.02
core-h. The second block: 11.2 core-h used at 11:03 (vector 10 running), guard
75. The ceilings of the entry of 09:15 stand.

Stage B stands at 102.98 core-h, twelve solves (the second block running).

**2026-12-03, 11:35. Order U handed back and checked (no solve): the inputs of
the extra modes 11 to 30 with their sha256, the script of the reading of k
committed, the lattices of the reading, the sizing of two solves at a time. The
note of order V1 is in; five points go back to the agent before G2.15(a2) is
registered.**

**What came back (order U).**
- Report `WP_SOLVER_REPORT_U.md` (175 lines, sha256 b6bc473735482c17…), handed
  back at about 11:22. Five new source files; no existing file is changed (`git
  status`; the sha256 of `lattice_interp.py`, `assemble_coef.py`, `family.py`,
  `solver3d.py`, `boundary.py`, `kernelset.py` and `gates/g2_15a.py` as before).
  The five files are committed unchanged as `185aaf8` and pushed, before any
  extra mode is solved and before the reading runs.

  | file | lines | sha256 |
  |---|---|---|
  | `gates/u1_extra_modes.py` | 135 | 07f18fb1d5dc3126… |
  | `gates/run_block_extra_in2.sh` | 207 | bfc7648df742b3b7… |
  | `gates/u3_lattice_k.py` | 163 | 162dde7fa3613325… |
  | `gates/g2_14k.py` | 261 | 5bb17086f0533f2b… |
  | `gates/test_g2_14k.py` | 63 | 74d2c64693354a69… |

- New data, all in new places: `stageB/b9_in/extra_11.npz` … `extra_30.npz`
  with `modes_11_30.json` (c693f4df89b98db6…) and `extra_sha256_11_30.txt`
  (321779e8fc7ea232…), read-only; `stageB/b10_in/` (ten lattice parts,
  `check.json` 58924d8f0357cfb1…); `stageB/u5/`. Nothing in the results
  directory, nothing overwritten, no solve.

**The manager's checks** (`c2/manager/stageB_check/U_check/`; all five files
read in full).
- U1, the inputs. Each of the 30 input files has the hash of its list and of
  its json and is read-only; the files of modes 1 to 10, `modes.json`
  (8de59323…) and `extra_sha256.txt` (e66d8b7b…) are as they were. By the
  manager's own script: the 26 registered and the 30 extra vectors are
  orthonormal in the registered measure to 2.6e-13; every deficit has the shape
  (227, 36, 52, 2), is finite, scale 1; the weighted singular values fall at
  every step (relative to the first: 0.30, 0.21, 0.14, 0.10 for modes 2 to 5;
  0.054 at 10, 0.040 at 11, 0.024 at 20, 0.016 at 30). The agent's script made
  modes 1 to 10 again, equal to the stored vectors bit for bit, before it wrote
  11 to 30 (carriage within 2.4e-14 against 1e-9).
- U2, the driver. It solves a mode exactly as the block's driver solves a
  vector: four processes (5, 4, 4, 4 tangents), `--batch 5`, `--layers`, the
  two checks after each process, from an export of the code. New: modes 1 to
  30; the guard counts the named modes only (3.6 core-h each); one lock per
  mode; it needs 28 GB free before a process; it refuses to start before the
  76 tangent files of the second block exist. Dry runs on the real inputs:
  "the extra modes wait", exit 0. It has not run a solve (none is allowed), so
  its first real start is its first test. A lock left by a killed instance is
  removed by hand after a look.
- U3, the lattices of the reading. By the manager's own loader: 3168 nodes
  (11 × 24 × 12) in each convention, all filled; the coefficients on the
  registered vectors equal those of the earlier lattices to 2.8e-14 ("in") and
  2.5e-14 (tables) against 1e-12; what a block of five modes takes out of the
  outside norm equals the sum of its squared coefficients to 1e-12.
- U4, the script of the reading. It does what the registered text says: C(k)
  in the scheme's reading (cubic, step 1, coarse layers, node-local "in"),
  26 registered vectors and k extra modes; the move of block b; the rule (the
  first b ≥ 2 at which blocks b − 1 and b each move no cell by more than 1e-3);
  the ceiling of 6; the single-mode moves, the tail estimate and "in" against
  the tables (0.5% beside) without a rule; the hashes; it refuses to overwrite.
  The manager's run of its tests: 4 passed (188 core-s). One of them runs the
  script at 7 registered vectors and no extra mode and finds the preview of
  G2.14 of order S again through the new lattices: 2.776% at [0, 4, 0, 11],
  929 cells above 0.5%.
- U5, the sizing (the agent's; no solve): memory about 4.6 GB plus 2.94 GB for
  each tangent of a batch (19 GB at 5, 16.3 at 4, 13.4 at 3 [e]). Two solves at
  a batch of 3: about 27 GB on 8 cores, the core-h of a solve about the same,
  each solve 1.3 to 1.6 times longer on the clock [e], the pair 1.25 to 1.5
  times faster than one at a time [e]. By the code the result does not depend
  on the batch beyond rounding; the cheapest check is one existing process run
  again as two batches of 2 (about 0.4 core-h). Not run.

**What the lattices of the reading show (norms in the registered measure, not
cells; no rule).** The rms over the nodes of what a member holds outside the 26
registered vectors and the first k extra modes:

| k | 0 | 5 | 10 | 15 | 20 | 25 | 30 |
|---|---|---|---|---|---|---|---|
| "in", rms | 1.109 | 0.266 | 0.172 | 0.158 | 0.122 | 0.110 | 0.100 |
| "in", largest node | 2.38 | 1.02 | 0.65 | 0.60 | 0.48 | 0.44 | 0.38 |
| tables, rms | 0.0698 | 0.0696 | 0.0693 | 0.0683 | 0.0671 | 0.0661 | 0.0646 |

- The first five modes take most of it; from k = 10 on it falls slowly. After
  30 modes "in" still holds more outside (0.10) than the tables' convention
  holds outside the 26 vectors alone (0.07).
- The norms do not say whether the reading ends within its ceiling of 6
  blocks. What a unit of norm moves in the cells is what the reading measures.
  If it has not ended at b = 6 it goes to the PI with the numbers, as
  registered.

**The sha256 of the inputs of the extra modes** (`stageB/b9_in/extra_KK.npz`),
entered here before the first extra mode is solved, as the reading requires.
Modes 1 to 10 are those of the entry of 09:15, in full; modes 11 to 30 are new.
The order of the 30 modes is not changed after this entry.

| mode | sha256 |
|---|---|
| 1 | 3d09bd1a9bc7f72ea780264ff5e5da288eba807fea463a2ad280b6ed674440f3 |
| 2 | ac3a0bd7f0eb40bc71ac3604f28c87f445c1213663d5f18ac21adbae53baf8be |
| 3 | 1e14a19c792dc9eed75971fbb4272a4cd7851f3d4b60a5b02e9c97ac7855544f |
| 4 | 5e096632489842180f8fbec46f4b651671a786ddea85b0a43fe2271a831b8b56 |
| 5 | ae24cb15a572993b0aab6969d6e6fd6df538b2dab44d224dfa52e5468718892a |
| 6 | dadfb39a25a3a6603c6d53c8b4e642785a20a3e757eb3f16585702efa22c4821 |
| 7 | 67d76741334f272a540e56f33d1b26b5ca03c4511d5f4c7c76049eb0520e53ff |
| 8 | 8b72e29d24a0af183ddc143e70991783ab064435d6099ec9a66a1686b5f3d229 |
| 9 | 15fab5f6582e3d6f0d9079c6b6694ca715788797d29d7ddb5b373cfbf1f1019c |
| 10 | a8ef6aea437517dfe2e16123f5374d2775747a13cade909ee1032c45692c14e8 |
| 11 | 480d93e8fbee4560415b58b4205b24bed153f65dc1c09b3b64051d524aafc2af |
| 12 | eb42ecfa4fa5cdf988bac345d493e4fd75b0f150bb635d55ef9a40517b115ba8 |
| 13 | 32fef52e6edb6e3e0271a84ee170fa259717b2d0b19c9a21ea8fc4ba3826bc4a |
| 14 | 82e302cf7b7518ab531bc22ef457ef24b0620e66524b26e424918e78f186ac14 |
| 15 | 27c719ab55a4819757515dcd13005101ff2a0f141a75ec434260e5ac212a7387 |
| 16 | e092ba3109ede8e6fab0be30f812b4438e769641f0c74620c0d92f385fff250c |
| 17 | e8da6f5dd6954fff72ebb2335b1fc38617dc0fccc9ef09539d52213d74ea8a20 |
| 18 | 8160bc7a8b120ae326f0cad634ecd2d8e13df306f14caf8067b4f86902de3690 |
| 19 | e298c5e90f76cbfdd30300adb99507fb5b6183e551c58f4a330b02f9d41d3371 |
| 20 | b7d7f675bdda9a0731b5e862cb422819538408b0201240b679e82aea4b6e4206 |
| 21 | 78cf7120bd6eac901ed177b5dd78ea8a80a4ebfd6212e108a8bfe59c40d5f0e7 |
| 22 | 861ec8afc7e711b7c3d072f2041dda6e85e1c3ad1260ff2ab3bb02db11802686 |
| 23 | a555c55aa1e1a596e3a1ebd304d203e3aac89e37aec903cf723708927c4d69ea |
| 24 | 27d9ef7ca67aa62395792cdbf589a75bcfccff5ef6076984fefd11f32adcf477 |
| 25 | 81150d30d046addc3d823906c9f16107f90578b47303cce08289031d40ff2fc5 |
| 26 | 9e9d61927e1ba428b81b0c852db58338996efe32b7f50519244083d6573c81f0 |
| 27 | 2d6dad270f27f5da324aae2ab2242b4fc97c0be0f1a6d7c18708cba38a2c96f6 |
| 28 | 55d4076ebf7c07d4d1f9fb0f240f9ec04de2599d71b99cf49fa5157fac989584 |
| 29 | fd504488b40f197d65686c88d3bc8a95943a377c7a72dee66c405528c264db6e |
| 30 | 80afe836c5f431d83e956251e7f05cdc137c302b467bcea273fa782e6cde9104 |

**The note of order V1.** `stageB/STAGE2_SPHERE_NOTE.md` (148 lines, sha256
766a2d9c92650d76…), handed back at about 11:28, read-only now. No code of a
toy on the sphere, no compute. What it says (the agent's; estimates tagged [e]
there):
- On the sphere the identity holds at a fixed direction in space, not in the
  local frame. Form (B) keeps its sources and gains two turning terms: (i) the
  direction is rotated by the arc from the node to each point of the column;
  (ii) the gradient at a fixed direction in space is the gradient in the local
  frame plus terms in the member's own change with direction, of size 1/R.
- Size. The lever is the collided particles' own path (2 to 50 km below 30 km,
  236 km at 40 km), not the 50 to 700 km to the top. The flat form misses, as a
  share of the term: by (i) 0.007 to 0.08 in row 0, 0.004 to 0.04 in row 1,
  below 0.02 from row 2 on; by (ii) 0.08 to 0.3 [e, "the weakest number"]. So
  the bound of 1e-2 of the second note holds from row 2 on and not in rows 0
  and 1, where the flat form would miss up to about 0.1% of K [e].
- For decision 3 of the entry before this one: by these estimates the turning
  changes the term by less than the term's own size. Nothing stops before V2
  for that reason; the PI is told the numbers in the next report.
- The form on the sphere needs two more lattices in the convention "in": the
  offset lattice (about 11 core-h [e]) and the registered lattice at the 36
  altitudes (about 5.5 core-h [e]). Not released.
- Six tests are proposed for G2.15(a2): the large radius; forward-only; a
  linear deficit; the turning at a long decay length; a quadratic deficit; the
  rotation of the frame in the solver's representation.

**Before G2.15(a2) is registered: five points back to the agent (11:33).** For
G2.15(a1) one limit was changed after the dry run, with the numbers known. For
(a2) every limit is to be readable as registered. The agent answers in a new
file `stageB/STAGE2_SPHERE_NOTE_ADD.md` (no code of the toy, no run).
1. What a node is and which directions are read in each test.
2. The test of the large radius cannot be read as written at low elevation, by
   the manager's estimate: at a fixed altitude and elevation e the slant path
   differs from the flat one at first order by (Hs/R)/tan² e, that is 0.37 at
   3° and 0.09 at 6°, and the second order is as large as the first at 3° [e].
   At very large radius the difference to the flat toy meets the difference of
   the two toys' grids. Asked: the radii, the doublings that carry the bracket
   by a criterion fixed now, and the flat toy met by an inequality between
   measured quantities.
3. In the test of the turning the parameter is 0.2 or more, so the full form's
   own remainder (second order) is not small: the 2% of the linear test may
   not hold there. Asked: the full form's limit in that test.
4. The flat form lacks two things, (i) and (ii). In the toy (ii) is set by the
   geometry and is large at low elevation (about 0.6 at 3°, 0.14 at 12° [e, the
   manager's]), so "the flat form against the full form" can pass on (ii) alone
   whether or not the rotation is right. Asked: four variants (flat; (i) only;
   (ii) only; full) and one inequality that isolates each part.
5. The test of the rotation asks 1e-14: why the identity is exact in the
   representation and for which orders. The quadratic test: a limit or a
   report, and where its reading ends.

G2.15(a2) is not registered by this entry. No code of the toy on the sphere is
written before it is.

**Decisions of the manager.**
1. Order U is taken. The five files stand as committed (`185aaf8`). The script
   of the reading is `gates/g2_14k.py` at sha256 5bb17086f0533f2b…; the manager
   runs it, block by block.
2. The inputs of the 30 extra modes and their order are fixed by the table
   above.
3. One boundary solve at a time stays. Reasons: the driver runs a solve at a
   batch of 5, and two such solves need about 39 GB against the 35; two at a
   time need a new layout at a batch of 3 and its check first, and leave 8 GB
   for everything else; the gain is on the clock only (a block of five modes
   in about 4.5 to 5.5 h instead of 6.7 h [e]); and the free cores have a
   use during the reading that needs little memory, the lattices "in" for
   G2.13(a) and G2.4(c). The layout at a batch of 3 is not ordered now. If the
   reading goes beyond its second block the manager weighs it again; a change
   is entered here with its reason before it is used, and told to the PI.
4. The extra modes are solved with the code of the two blocks: the driver is
   started with `--commit 9075ac0` and takes the export `stageB/code_9075ac0/`
   as it is (`run_resid_solve.py`, `check_block_B1.py`, `solver3d.py`,
   `boundary.py`, `kernelset.py` are unchanged since that commit). The first
   block: `zsh tools/cascade3d/gates/run_block_extra_in2.sh --commit 9075ac0
   --cores 0-3 1 2 3 4 5`.
5. Not released by this entry: any extra mode (not before the second block
   has ended and the PI has been told the result of G2.12 at 26 in both
   readings of the lattice); the lattices "in" for G2.13(a), G2.4(c) and for
   stage 2; V2 of order V and the measurement the note proposes as its first
   step; any solver code and any solve of stage 2; anything named as not
   released in the entries before this one.

**Compute.** Order U [m, the agent's time files]: 2.01 core-h (7250 core-s: U1
100 against its guard of 0.3 core-h, the lattices of U3 7085 = 1.97 core-h
against 4.5, the tests 65), against the order's guard of 5.5. The manager's
checks: 0.05 core-h (191 core-s). The note of V1: none. The second block: 12.0
core-h used at 11:23 (vector 10, its third process), guard 75. The ceilings of
the entry of 09:15 stand.

Stage B stands at 105.04 core-h, twelve solves (the second block running).

**2026-12-03, 12:05. The addendum to the note of V1 is in; G2.15(a2) registered
before any code of the toy on the sphere exists; the second part of order V
released.**

**The addendum.** `stageB/STAGE2_SPHERE_NOTE_ADD.md`: 70 lines, sha256
dbf397f4b2b47f6a34aa5ce72db03ff2f3ce559754d15de0571bfeaaa4aa4760, written 11:35,
read-only. No code, no run, no compute. The note itself is unchanged
(766a2d9c…). What it answers to the five points of 11:33:
1. A node: altitude 20 and 30 km at arc 0 (40 km in the test of the turning
   only). The field on 360 directions in the plane (step 1°, offset ½°). Λ: the
   depressions 2.5° to 12.5°. Every test read on the cut of (a1).
2. The large radius: R_E × 1, 2, …, 64 on one grid; differences between
   successive radii; the bracket 1.7 to 2.3 read where q = (Hs/R)/tan² e is at
   most 0.05; the flat toy met by an inequality between measured quantities.
3. The turning at a long decay length: 2% is not expected at 150 km. Proposed:
   decay lengths of 150, 75 and 37.5 km and three limits on how the measures
   fall with the decay length.
4. Four variants: F0, the flat form; F1, with the rotation (i) only; F2, with
   the conversion (ii) only; F, with both. The manager's estimate of (ii) in
   the toy (0.6 at 3°) is corrected: the primaries at 3° are absorbed, the low
   directions are fed by primaries 30° to 60° from the vertical, and for those
   (ii) is 0.01 to 0.03 of the term [e]. The forward-only test isolates each
   part.
5. The test of the rotation: exact in the toy's representation of the
   directions and, in the solver's, for the rotation of the azimuth at orders
   up to M; the mixing of μ is not tested. The quadratic test: a report, with a
   rule for where it is read.

It also sizes the grids (the toy and its gate at about 0.5 core-h [e]) and
describes the measurement proposed as the first step: the size of (ii) in the
real members, from files that exist.

**The manager's reading of it** ([e] the manager's estimates; nothing was run).
- Point 4, the correction, is taken. One remark: at the 30 km node a primary
  at 3° crosses only about 2 interaction lengths [e], so for the lowest
  directions there (ii) may reach 0.1 to 0.4 of the term [e]. No limit stands
  on (ii) in the tests with the angular law (as the agent proposes); F1 is
  reported beside F and will show it.
- The order of the two parts. (ii) is of first order: without it the term is
  wrong by a share of itself that does not fall with the lever. (i) is of
  second order in the lever (δ² ∇m / R), the order of what the form neglects
  by the note's own account ("O(δ² ∇²m) and O(δ² ∇m / R)"). At low elevation
  it is the largest of these by a factor of about 1/e: 4 to 15 times the rest
  by the manager's estimate, 2.5 to 10 by the agent's. So with the angular law
  no order of convergence in the decay length separates F from F2. Both leave
  a remainder of the same order, with different coefficients.
- The test of the turning as proposed is therefore not registered:
  - "falls by at least 3 per halving": by the reading above the remainder of F
    over |e1| is of first order in the lever, and about 2 is expected, not 4.
    The manager cannot say which holds without the run. "At most 2% at 37.5
    km" follows from the agent's 0.04 to 0.25 at 150 km only if the fall is
    quadratic.
  - "|F2 − F| falls by 1.7 to 2.3" does not say over what it is taken.
  - "|F2 − F| ≥ 2 |ref − F|" lies near the low end of the agent's own estimate,
    and a rotation wrong by a factor of 2 meets it.

  Registered instead: the quantities, reported for the four variants at the
  three decay lengths; and limits that both readings give. At 150 km the form
  with the rotation is not further from the reference than the form without,
  and the two differ by enough for that to be read.
- The exact test of both parts is the forward-only one. There stage 1 is
  exact on the sphere and the true term is zero. The term of F vanishes, to
  the order of the grid, only if (i) and (ii) are both right in sign and size;
  F1 and F2 each leave a term that does not fall with the grid. Three things
  are added to its text:
  - the reading set and the norm: the cut of (a1) asks |e1| ≥ 1% of the field,
    and e1 is zero here; and the field for the linear D passes through zero in
    some direction (D does). The term is taken over the field of stage 1 for
    the constant deficit 1, which is positive in every direction, and read
    where that field exceeds 1e-3 of its largest value;
  - the quantity: the source lives on the whole column; the limit is put on
    the term at the node;
  - the directions: the largest value over a set that changes with the grid
    follows the edge of the set; the grids are nested and the test is read on
    the directions of the coarsest. The first halving starts from a step of 4°
    and carries no factor.
- The large radius. The bracket is put on the largest difference over the read
  directions, not on each direction: where the first-order coefficient passes
  through zero the ratio of one direction says nothing. The ratio by direction
  is reported. q ≤ 0.03 in place of 0.05: with X = X_flat + a/R + b/R² the
  ratio is 2 (1 + 1.5 ε) / (1 + 0.75 ε), ε the second order over the first at
  the smaller radius. At q = 0.05 and the agent's 3q² that is 2.20 against
  2.3. At q = 0.03 the bracket holds up to about 8q². In the flat limit the
  grid change of the toy on the sphere is added to the allowance: two codes
  with different grids are compared.
- The linear test, the quadratic report and the test of the rotation of the
  frame are taken as proposed.

**G2.15(a2) The toy of stage 2 on the sphere (code gate).** Registered here,
before the toy exists.

*The toy.* The plane of a great circle: positions (r, θ), directions in the
plane. Radius R_E = 6371 km unless a test names another. The atmosphere and
the kernels of the flat toy as run for (a1) (`stage2_toy.py`: Hs 7 km, top at
70 km; `kernelset.toy_cascade`: interaction length 90 g/cm², g 0.25, κ 2, decay
length 4 km unless a test names another). Each primary reads the deficit D of
its own line at the arc a (km) where the line meets the top circle; linear
case D = 1 + 0.005 a. A node: altitude 20 km and 30 km, at arc 0.
- The reference: the field at the node from a solve along the straight lines,
  with no column.
- Stage 1: the column as the solver treats the curvature (chains by impact
  parameter, fields in (r, μ)); each chain reads the member of the node at the
  direction the chain has at the node's radius. e1 = reference − stage 1.
- The term: H of eq. (2) of the note, at the node. Four variants from one code
  with two switches: F0 (no rotation, the gradient at a fixed local frame);
  F1 (the rotation (i) only); F2 (the conversion (ii), eq. (3), only); F
  (both).
- The parameters named in this text are not changed to meet a limit.

*What is read.*
- e: the angle between a direction and the local horizontal at the node.
- The cut: the directions where the field of stage 1 exceeds 1e-3 of its
  largest value over the directions, and |e1| is at least 1% of the field in
  the same direction. It is taken once per test, on the test's finest grid
  (in test 1 at the largest radius), and is the same set at every step, radius
  or scale of that test.
- Λ: the directions of motion that descend at 2.5°, 3.5°, …, 12.5° below the
  horizontal, on both sides: 22 directions.
- "Over |e1|": the ratio by direction, and its largest value over the read
  directions (as in (a1)).

*Test 1, the large radius* (linear D, the angular law, 4 km). Radii R = R_E ×
1, 2, 4, …, 64; all else fixed; one grid. X by direction at the node: e1, and
the term of F. Δ(R) = X(R) − X(2R). S(R): the directions of the cut with
q = (Hs/R)/tan² e ≤ 0.03.
- (a) For R = R_E × 1, 2, 4, 8, 16, for both X and at both nodes, where S(R) is
  not empty: the largest |Δ(R)| over S(R) is between 1.7 and 2.3 times the
  largest |Δ(2R)| over S(R).
- (b) The flat limit, on S(32 R_E), for both X and at both nodes, X_flat from
  the flat toy of (a1) (unchanged; the same D, node and step): the largest
  |X(64 R_E) − X_flat| is at most twice the largest |X(32 R_E) − X(64 R_E)|, plus
  twice the sum of the largest changes of X_flat and of X(64 R_E) when the step
  is halved.
- Reported: the ratio of (a) by direction, its smallest and largest value over
  the directions where |Δ(2R)| is at least a tenth of its largest.

*Test 2, forward-only* (kernels that keep every direction; linear D).
W: the field of stage 1 at the node for the constant deficit D = 1 in the same
toy (positive in every direction). T(V): the largest over the read directions
of |the term of the variant V at the node| over W in the same direction. The
step in z and the step of the directions are halved together three times (the
agent's: from 0.2 km and 4° to 0.025 km and ½°). The direction grids are
nested: each grid's directions are among those of the next finer one. Read:
the directions of the coarsest grid at which W, on the finest grid, exceeds
1e-3 of its largest value; the same directions at every step. At each node:
- (a) decay length 4 km: T(F) does not grow at the first halving and falls by a
  factor of at least 3 at each of the two that follow. A step at which T(F) is
  below 1e-10 counts as met.
- (b) decay length 4 km, the finest step: T(F1) ≥ 10 T(F).
- (c) decay length 150 km, the finest step: T(F2) ≥ 10 T(F).
- Reported: T of the four variants at every step and both decay lengths; the
  norm of the source of each; |e1| over W at every step (in this case the
  error of the toy's grids).

*Test 3, linear D* (the angular law, 4 km). At each node: the largest over
the cut of |reference − (stage 1 + the term of F)| over |e1| is at most 2% on
the finest grid, and not larger there than on the grid of twice the step.
- Reported: the same measure for F0, F1 and F2; the number of directions in
  the cut, and how many of Λ are among them.

*Test 4, the turning* (linear D, the angular law, decay lengths 150, 75 and
37.5 km; nodes 20 and 30 km, and 40 km reported). Read on Λ ∩ cut. N(V): the
largest over Λ ∩ cut of |reference − (stage 1 + the term of V)| over |e1|. At
150 km, at each of the nodes 20 and 30 km:
- (a) at least 11 of the 22 directions of Λ are in the cut;
- (b) the largest |term of F2 − term of F| over |e1| is at least 5% (else (c)
  could not fail);
- (c) N(F) ≤ N(F2).
- Reported, no limit: N of the four variants at the three decay lengths and
  the three nodes; the largest |F2 − F| and |F1 − F| over |e1| there; the
  ratios of N(F) and of |F2 − F| over |e1| between successive decay lengths.

*Test 5, quadratic D* (the D of (a1), `QA` and `QL` of `gates/g2_15a.py`, with
the arc in place of x_t; the angular law, 4 km). No limit. Reported: the
largest over the cut of |reference − (stage 1 + the term of F)| at the scales
L, 2L and 4L, and its ratio at each doubling. A ratio is not read where the
value at 4L is below 3 times its change when the step is halved.

*Test 6, the rotation of the frame* (algebra). An analytic field cos mψ +
sin m′ψ turned by an angle: in the toy's representation of the directions in
the plane; and, for the rotation of the azimuth, in the solver's
representation (`boundary.fourier_sectors`) at orders m, m′ ≤ M = 8. Limit:
equal to the analytic turned field to 1e-14 of its largest value. The mixing
of μ under a rotation about a horizontal axis is not tested.

*Pass:* every limit of tests 1, 2, 3, 4 and 6. Test 5 and what is named
"reported" carry no limit. One script (`gates/g2_15a2.py`) evaluates them and
writes one result file (`gates/G2.15a2/G2.15a2.md`, with its `.json`). The
manager runs it once, after the files are committed.
- The steps of the grids are the agent's (addendum). A finer step may be used;
  the result says so.
- If the agent finds, before the script is run, that a limit cannot be read as
  written for a reason of the toy's construction, the agent says so with the
  reason, and the manager enters the change before the run. A change asked
  with the numbers of a dry run known is entered with those numbers quoted.
- After the run rule 2 holds.

*What the gate does not show.*
- The turning of the azimuth out of the plane of the great circle.
- The solver's discretisation; real kernels, energies and species; the size
  of the term in the cells; the bending of muons.
- That the rotation (i) is right is shown exactly only in the forward-only
  case (test 2). With the angular law, test 4 shows that it does not make the
  worst direction worse, and reports the rest.
- The size of (ii) in the real members (the measurement below).

**Order V, second part (to the solver agent; written before its work).**
- V2a, the toy and its gate script, in new files only (`stage2_toy_sphere.py`,
  `gates/g2_15a2.py`, `gates/test_stage2_toy_sphere.py`). A dry run into the
  new directory `stageB/stage2/toy_sphere/`. Guard 1 core-h. The agent does
  not run the script into the results directory (`gates/G2.15a2/`).
- V2b, the measurement of the addendum: (∂_μ m)/(R |∇_⊥ m|) in the real
  members, in both conventions, from `stageB/b3/family_part*.npz` and
  `stageB/b8_g214/family_in_part00of01.npz` (read only). A new script in a new
  file; it writes `stageB/v2_ratio/ratio.json`. Guard 0.2 core-h. By training
  line, and summed up by altitude and by the cos Z of the ground line (0 to
  0.1, 0.1 to 0.2, above 0.2): the median and the value that 90% of the lines
  stay below. It is a measurement and carries no rule: nothing follows from it
  by itself.
- The hand-back: `WP_SOLVER_REPORT_V2.md`, at most 150 lines: the sha256 of
  the new files; the numbers of the dry run beside each limit; any limit that
  cannot be read as registered, with the reason; the measurement; the time
  files.
- Limits as for order U: no boundary solve; no table built; cores 8 to 19, at
  most 12 at a time; memory 10 GB in all; everything timed with
  `/usr/bin/time -v`; nothing written in `c2/solver/gates/`; nothing
  overwritten; no existing file changed; no commit; closed material and the
  memory directory stay closed; this file only through the copies.

**Decisions of the manager.**
1. G2.15(a2) is registered as above. The six tests are those of the note and
   the addendum, with the changes and the reasons given in this entry.
2. The second part of order V is released: the toy behind its gate, and the
   measurement.
3. A pass of G2.15(a2) releases nothing by itself. Not released: any solver
   code and any solve of stage 2; the lattices "in" for G2.13(a), G2.4(c) and
   for stage 2; the pilot; any extra mode (not before the second block has
   ended and the PI has been told the result of G2.12 at 26 in both readings
   of the lattice); anything named as not released in the entries before this
   one. The other gates of stage 2 are registered before its first solve.

**Compute.** The addendum: none. The manager: reading only, nothing counted.
The second block: 13.7 core-h used at 12:00 (vector 11 starting), guard 75.
The ceilings of the entry of 09:15 stand.

Stage B stands at 105.04 core-h, twelve solves (the second block running).

**2026-12-03, 13:05. Order V2 handed back and checked; its four new files
committed unchanged; the dry run of G2.15(a2) does not meet three of its limits;
four readings confirmed before the run; the text is not changed; the gate is run
once as registered.**

**The hand-back.** `WP_SOLVER_REPORT_V2.md`: 143 lines, sha256
0c04b2642cff03a7beb94ae0aa741243009763e45bc2d68ee877c413d2332ef6, read-only. Four
new source files, committed unchanged (commit `c094638`); no existing file
changed:
- `stage2_toy_sphere.py`, 338 lines,
  bdddca218472757abe913d0ca95352349077daeef54d3b7c5a7b4962cfa7d572;
- `gates/g2_15a2.py`, 504 lines,
  43c0d5a6fe314c0c32cd2796bb2a33b1a51ec53838cf2ca439aeb3976be199b3;
- `gates/test_stage2_toy_sphere.py`, 145 lines,
  1317712c50e3a894cf0c2ea608e81b0bac2a5e4b66e010ce1e9985d7a303931b;
- `gates/v2_ratio.py`, 163 lines,
  8c95f289df212cab0dc2c8f076ea3a2494fce9d0227a9f262e7caf01b20036c5.

Data, in new directories, never overwritten:
- the dry run `stageB/stage2/toy_sphere/dry1/` (`G2.15a2.md` fdb3b5eeea88296c…,
  `G2.15a2.json` 8774ece56ee480b7…), with the time files of the dry run and of 13
  explorations;
- the measurement `stageB/v2_ratio/ratio.json`
  (cc16ba8d17b5c3d49e32f642fcd57078d5819cc77637294266fce5ccd2b0cd7b).

**The manager's checks** (`c2/manager/stageB_check/V2_check/`).
- `git status`: the four files new, nothing else changed. The hashes as above.
- The agent's 8 tests pass on cores 4 to 7 (0.9 core-s). One of them compares the
  gradients of the toy with finite differences (point A below).
- The gate text quoted in the dry run's result is the registered text, character
  for character (7025 characters).
- The gate script read against the registered text, item by item: every limit is
  evaluated as written, with the four readings below. The script refuses to
  overwrite. Its variants F2d and Fd are reported only and enter no limit.
- The time files summed: as the agent reports.

**The dry run** (the agent's; 12 processes on cores 8 to 19; 3265 core-s; exit 1,
the script's own verdict FAIL). It is no run of the gate. Grids: tests 1, 3 and 5
at dz 0.05 and 0.025 km, 360 directions; test 4 at dz 0.05 km; test 2 at 90, 180,
360 and 720 directions with dz 0.2 to 0.025 km, offset ¼°, nested. Beside each
limit, node 20 km | node 30 km:
- 1(a), e1, at R_E × 1, 2, 4, 8, 16: 1.994, 1.996, 1.997, 1.999, 1.999 | 1.809,
  1.826, 1.861, 1.828, 1.995. Limit 1.7 to 2.3: met.
- 1(a), the term of F: 1.797, 1.884, 1.937, 1.966, 1.983 | 1.564, 1.667, 1.760,
  1.839, 1.897. **Not met at 30 km at R_E and at 2 R_E.**
- 1(b), e1: 1.31e-6 against 1.33e-5 | 7.7e-7 against 7.7e-6; the term of F:
  2.50e-6 against 2.63e-5 | 1.59e-6 against 1.47e-5. Met.
- 2(a), T(F) at 4 km: 9.07e-4, 2.28e-4, 5.70e-5, 1.43e-5 (ratios 3.98, 4.00,
  4.00) | 9.69e-4, 2.62e-4, 6.70e-5, 1.68e-5 (3.70, 3.92, 3.98). Met.
- 2(b), 4 km, T(F1) against 10 T(F): 9.5e-3 against 1.4e-4 | 1.57e-2 against
  1.7e-4. Met.
- 2(c), 150 km, T(F2) against 10 T(F): 1.56 against 2.2e-2 | 1.09 against 2.3e-2.
  Met.
- 3, at dz 0.025 / 0.05: 3.16% / 3.15% | 10.68% / 10.69%. Limit 2%, and not
  larger on the finer grid. **Not met at both nodes.**
- 4(a): 22 of 22 | 22 of 22. Met.
- 4(b): 4.55% | 6.98%; limit at least 5%. **Not met at 20 km.**
- 4(c), N(F) against N(F2): 3.27% against 7.82% | 4.94% against 11.91%. Met.
- 6: 1.5e-15 in the toy's representation, 2.1e-15 in the solver's azimuth; limit
  1e-14. Met, in the reading below.
- Reported. Test 3 for F0, F1, F2: 9.0%, 9.2%, 3.1% | 27.5%, 27.9%, 10.8%; the
  cut 180 directions (20 of Λ) | 184 (12 of Λ); |e1| up to 3.3% | 6.6% of the
  field. Test 1 by direction, for the term of F: −0.48 to 3.05 at R_E, 1.64 to
  2.20 at 16 R_E | 0.40 to 1.58 at R_E, 1.39 to 2.14 at 16 R_E. Test 5: 2.37e-4,
  6.81e-5, 2.14e-5 (ratios 3.48, 3.18) | 1.06e-3, 2.87e-4, 8.25e-5 (3.70, 3.47);
  read. Test 4, N(F) at 150, 75, 37.5 km: 3.27, 2.73, 2.47% | 4.94, 6.91, 9.89%;
  at 40 km 16.3, 12.6, 8.6%.

**Four readings of the agent, confirmed before the run** (the registered text:
"the manager enters the change before the run"). None of them moves a limit.
1. Test 4: the cut is taken at each node at 150 km, where the limits stand, and
   held at 75 and 37.5 km. (In the dry run the cut of each decay length holds
   the same 22 directions of Λ.)
2. Test 1(b): the flat toy is run at 360 directions, the step of the sphere toy
   ("the same D, node and step"), not at the 72 of the run of (a1). Its code is
   unchanged (99f5927b…).
3. Test 3: "twice the step" is dz 0.05 against 0.025 km; the directions stay at
   1° on both.
4. Test 6: the samples on the grid and the analytic turned field are evaluated
   with the grid angles reduced in integers (m ψ_i modulo 2π). Evaluated
   directly in double, the analytic field itself is off by about m times the
   rounding of π, and the worst case reads 1.13e-14 (the agent's number; the
   manager's own direct evaluation gives 1.08e-14, `V2_check/test6_direct.py`):
   above the limit. With the reduction: 1.5e-15. This reading decides whether
   test 6 is met, and it is entered with these numbers known. The reason is the
   rounding of the reference, not the rotation under test. The manager's limit
   of 1e-14 stood at the edge of double precision, as the 1e-10 of (a1) did. It
   is not changed.

**What the agent found on the form (its point A).** It is entered here. It is
not taken as a change.
- The toy's stage 1, as registered, reads each chain at the node's radius. At a
  point q on a line of direction ψ it uses the member of the node at the
  direction ψ + θ_b(q); θ_b is the angle at the centre between q and the point
  where the chain meets the node's radius. So stage 1 already carries the part
  ∂_ψ m · ∇θ_b of the change of the member along the arc.
- What is left to the term is the gradient, at a fixed 3D direction, of (the
  true boundary − the reading of stage 1):
  g_d = ∇m|_3D − ∂_ψ m ∇θ_b = g_loc + ∂_ψ m (x̂/r − ∇θ_b),
  with ∇θ_b = (1, −Ω_x/Ω_z)/r_Y.
- Eq. (3) of the note adds ∂_ψ m x̂/r to g_loc. That is ∇m|_3D: the part of the
  chains is counted twice.
- The agent's test compares g_d with finite differences of (the true boundary −
  the reading of stage 1), to 2e-3; it passes in the manager's run too. The
  manager derived the same g_d by hand: Ω·∇θ_b = 0, so Ω·g_d = 0 as for the
  gradient of the note; and x̂/r − ∇θ_b = (0, Ω_x/Ω_z)/r, a vertical part that
  grows as the tangent of the zenith angle.
- In the forward-only case the two forms give the same term: test 2 cannot tell
  them apart.
- With g_d (the variants F2d and Fd of the script, reported only): test 3 gives
  0.47% at dz 0.025 and 1.64% at 0.05 at 20 km; 5.9% and 4.9% at 30 km. Test 4,
  N(Fd) at 150 km: 1.85% | 2.88%, and 4.74% at 40 km. The agent reads the 5.9%
  as the second order of the expansion, at a node where the interaction length
  of the primaries is about 54 km. That is not shown yet.

**The manager's reading of point A.**
- It is no "reason of the toy's construction" in the sense of the registered
  text. The toy is built as registered. What does not fit is the form that the
  gate tests: the term of eq. (3) beside a stage 1 that reads each chain at the
  node's radius. The note states both, and they do not agree. To find that is
  what the gate is for, before any code of stage 2 exists in the solver.
- So the text is not changed and no variant is put in the place of F. The gate
  is run once as registered. Its result is entered as it comes out (rule 2).
- The other two limits that the dry run does not meet (1(a) for the term of F at
  30 km; 4(b) at 20 km) are no matter of the toy's construction either, as the
  agent says. They stand.
- A corrected form needs a new gate, registered before its run. Its numbers in
  this dry run are known from now on. Where a limit of that new gate would
  differ from the limit of this one, that goes to the PI with these numbers. The
  manager does not set it.

**The measurement of V2b** (no rule; `stageB/v2_ratio/ratio.json`; 22 core-s).
|∂_μ m| / ((R + h) |∇_⊥ m|) on the 133 training points whose four offset members
at 25 km are above the ground. ∇_⊥ m from the members east − west and north −
south. ∂_μ m from the member without offset, differenced across the 30 ground
line nodes in the local μ at the altitude. Both norms over the components of the
ground line nodes; registered vectors of level 1.
- All points: median 1.62; 90% below 1.92; smallest 1.28, largest 2.79.
- By altitude 0, 5, 10, 20, 30, 40, 50 km (19 points each): median 1.62, 1.63,
  1.64, 1.63, 1.63, 1.65, 1.67; 90% below 1.62, 1.64, 1.76, 1.87, 1.93, 2.03,
  2.14.
- By the cos Z of the ground line, 0 to 0.1, 0.1 to 0.2, above 0.2 (42, 42, 49
  points): median 1.62, 1.62, 1.63; 90% below 2.18, 1.83, 1.69.
- The two conventions give the same numbers: the members are equal bit for bit
  on the ground line nodes and differ on the tangent nodes only, where this
  recipe does not define ∂_μ.
- The agent adds: by node, the median of the ratio is about 0.6.

What it shows: of order 1, not the 0.08 to 0.3 [e] of the note. By this measure
the part that turns with the frame is as large in the real members as the
gradient at a fixed local frame. What it does not show: the size of either in
the cells. The manager notes that the median barely moves with the altitude, and
that at the ground all 19 points give 1.62: a few components may carry both
norms. The agent is asked what carries them. Nothing follows from the
measurement by itself.

**Compute.**
- V2a: 3708 core-s = 1.03 core-h against its guard of 1 core-h: the dry run
  3265, the 13 explorations 441, two runs of the tests 2. The guard was passed
  by 3% and the agent did not stop at it; it says so. A guard is a stop: the
  agent is told so in the next order.
- V2b: 38.7 core-s = 0.011 core-h against its guard of 0.2.
- The manager: the tests 0.9 core-s, the direct evaluation of test 6 about 1.
- The run of the gate is counted in the entry of its result (about 0.9 core-h
  [e], on cores 4 to 7).
- The second block: 16.2 core-h used at 13:00 (vector 11, its fourth process
  starting), guard 75. The ceilings of the entry of 09:15 stand.

**Decisions of the manager.**
1. The four files are in as handed back (commit `c094638`).
2. The four readings above are confirmed. No limit is changed.
3. The text of G2.15(a2) is not changed for point A. The gate is run once by
   the manager on the committed script, into `gates/G2.15a2/`:
   `OMP_NUM_THREADS=1 taskset -c 4-7 python3.12 tools/cascade3d/gates/g2_15a2.py
   --procs 4`. The dry run says what to expect; the result is entered as it
   comes out.
4. Nothing is released by this entry. Not released, as before: any solver code
   and any solve of stage 2; the lattices "in"; the pilot; any extra mode;
   anything named as not released in the entries before this one.

Stage B stands at 106.08 core-h, twelve solves (the second block running).

**2026-12-03, 13:23. G2.15(a2) run once on the committed script: FAIL, as its
dry run said; what it shows and what it does not; order W written before its work
(a note on the form of the term and on what is left at the 30 km node; no gate
registered by this entry; no solve).**

**The run.** `OMP_NUM_THREADS=1 taskset -c 4-7 python3.12
tools/cascade3d/gates/g2_15a2.py --procs 4`, started 13:09 on HEAD `2d24e4c`
(script 43c0d5a6…, toy bdddca21…, flat toy 99f5927b…), ended 13:23, exit 1.
- The result: `c2/solver/gates/G2.15a2/G2.15a2.md`
  (sha256 28940d4a6f918436d96e78c6b8dcfdfd2aa8c6a3146bd80286240f1bf4ee92ce)
  and `G2.15a2.json`
  (c9e2188f07928077215abf802e1f21e07e9a0a65baa36e4e3de7e62c73cb0382), read-only.
- The note of the start, the log and the time file:
  `c2/manager/stageB_check/V2_check/g2_15a2_run.*`.
- 3205 core-s = 0.89 core-h; 13 min 37 s of wall time on 4 cores; peak memory 0.52 GB.
- Every number of the result equals the dry run's. The two `.json` files differ
  in the command and in the counted core-s only (the manager's comparison, key
  by key).

**Result: FAIL.** The pass items:
- test 1: met at 20 km. Not met at 30 km: the term of F at R_E and at 2 R_E,
  1.564 and 1.667 against 1.7 to 2.3 (met there from 4 R_E on, and for e1 at
  every radius).
- test 2 (forward only): met at both nodes.
- test 3: not met at either node. 3.16% of |e1| is left at 20 km and 10.68% at
  30 km, against 2%.
- test 4: 4(a) and 4(c) met at both nodes. 4(b) not met at 20 km: 4.55% against
  at least 5% (6.98% at 30 km).
- test 6: met (1.5e-15 and 2.1e-15 against 1e-14), in the reading entered before
  the run.

The gate stands as failed (rule 2). It is not run again. Its text is not changed.

**What it shows.**
- The toy is sound where it can be checked exactly: the large radius for e1 at
  both nodes and the flat limit (1(a) for e1, 1(b)); the forward-only case,
  where the term of F vanishes as the square of the step (test 2); the algebra
  of the rotation (test 6); the agent's tests against finite differences.
- The term as the note wrote it does not close e1 to 2% at either node.
- Reported, without a limit: with the gradient g_d of the agent's point A (the
  entry of 13:05) 0.47% is left at 20 km and 5.9% at 30 km.
- Reported: in this toy the conversion carries most of the term (test 3, F0
  against F2: 9.0% against 3.1% at 20 km, 27.5% against 10.8% at 30 km). The
  rotation alone does not help (F1: 9.2%, 27.9%); it counts at long decay
  lengths (test 4 at 150 km: N falls from 7.8% to 3.3% at 20 km).

**What it does not show.**
- That g_d is the right form. Fd was no registered variant and no limit stood on
  it. It needs its own gate, registered before its run.
- What the 5.9% at 30 km is: the second order of the expansion, as the agent
  reads it, or a part that is still missing.
- Anything on the solver. The toy's stage 1 is the registered description of
  the solver's. That the solver's code reads each chain so is to be shown with
  file and line.
- The turning of the azimuth out of the plane; real kernels, energies and
  species; the size of the term in the cells: as before.

**Where this leaves stage 2.**
- It has no tested form on the sphere. The flat form passed (a1); by the
  measurement of V2b the part that the sphere adds is of order 1 beside it in
  the real members, so the flat form alone is not what goes into the solver.
- The gate did what a code gate is for: the form of the note was found wrong
  in a toy of one core-hour, before any code of stage 2 in the solver and before
  any solve of stage 2.
- Nothing of stage 1 is touched: the second block, G2.12, the reading of k and
  the extra modes go on as registered.

**Order W (to the solver agent; written before its work).** A note and a small
measurement with the toy as committed. No gate is run. No solve.
- W1, the note `stageB/STAGE2_FORM_NOTE.md`, at most 150 lines.
  `STAGE2_SPHERE_NOTE.md` and its addendum stay as written.
  1. The form. The derivation of g_d from what stage 1 does. Which statements
     of the note fall (eq. (3); what else) and which stand (eq. (1), eq. (2),
     the rotation (i)).
  2. The solver. With file and line: how stage 1 of the solver reads the member
     along a chain, in both conventions ("in" and the tables'). Is it the
     reading of the toy? Then the same out of the plane of the great circle,
     which the toy does not have: what θ_b and g_d are there.
  3. What is left at 30 km. The expected order is written down first, with its
     reason; then the measurement of W2.
  4. Test 1(a) for the term at 30 km (1.564, 1.667) and test 4(b) at 20 km
     (4.55%): what each says.
  5. V2b: which components carry the two norms; why all 19 points at the ground
     give 1.62; what the ratio is for the part that g_d keeps, (x̂/r − ∇θ_b),
     and not for the part that it drops.
  6. What the solver needs for g_d: ∂_ψ m from the member itself, the lattices,
     the cost [e].
  7. A proposal for a gate (a3) of the corrected form: tests and limits. Every
     number of the run of (a2) and of this order that a limit leans on is
     marked as known. Where a limit differs from that of (a2), the note says so
     with the reason. Those go to the PI; neither the agent nor the manager sets
     them.
- W2, the measurement, with a new script in a new file and the toy as committed
  (no new variant, no change of the four files), into the new directory
  `stageB/stage2/toy_sphere/w/`. For Fd and for F, at both nodes, at dz 0.025:
  what is left over |e1| by direction, against e and q; how the largest value
  changes (i) with the radius at R_E × 1, 2, 4, (ii) with the decay length at
  4, 8, 16 km, (iii) with the interaction length at 90 and 45 g/cm². It is a
  measurement and carries no rule. Guard 0.5 core-h.
- A guard is a stop. When the counted use reaches it, the agent stops and hands
  back what there is. (V2a passed its guard by 3% without a stop.)
- Not released: any code of a new toy or of a new variant before (a3) is
  registered; any solver code; any solve.
- The hand-back: `WP_SOLVER_REPORT_W.md`, at most 100 lines, with the sha256 of
  the new files and the time files.
- Limits as for order V: no boundary solve; no table built; cores 8 to 19, at
  most 12 at a time; memory 10 GB in all; everything timed with
  `/usr/bin/time -v`; nothing written in `c2/solver/gates/`; nothing
  overwritten; no existing file changed; no commit; closed material and the
  memory directory stay closed; this file only through the copies.

**Decisions of the manager.**
1. G2.15(a2) is failed and is reported as failed.
2. Order W is released: the note and the measurement.
3. A gate (a3) is registered only after the note. Where its limits would differ
   from those of (a2), the PI decides, with the numbers; the manager gives a
   recommendation and does not set them.
4. The sizing of the pilot and of the lattices for stage 2 waits for the form.
5. Not released, as before: any solver code and any solve of stage 2; the
   lattices "in"; the pilot; any extra mode (not before the second block has
   ended and the PI has been told the result of G2.12 at 26 in both readings of
   the lattice); anything named as not released in the entries before this one.

**Compute.** The run of the gate: 0.89 core-h. Order W: guard 0.5 core-h. The
second block: 17.05 core-h used at 13:20 (vector 12 starting), guard 75. The
ceilings of the entry of 09:15 stand.

Stage B stands at 106.97 core-h, twelve solves (the second block running).

**2026-12-03, 13:45. Order W handed back and checked: the form of the term is (A), a
horizontal gradient only; what is left at the 30 km node is not the second order; the
manager's reading on the directions that a detector at the ground reads; one reading
of the next gate goes to the PI; order X written before its work (a short addendum;
no code, no run).**

**The hand-back** (13:39; `WP_SOLVER_REPORT_W.md`, 83 lines, sha256
70f349a2aacbd86b…; read-only from now on). No gate run, no solve, no table, no
commit by the agent, no existing file changed.
- `stageB/STAGE2_FORM_NOTE.md`, 141 lines, sha256 99fe420c436fa982… (read-only).
- `stageB/stage2/toy_sphere/w/`: `EXPECTATION_W2.md` (be75f5fc597abc91…), the two
  base files and the ten variations by direction, with logs and time files
  (read-only).
- `stageB/v2_ratio/w/w1_v2b.json` (6ed4178801c463a6…) with its time files
  (read-only).
- Two new scripts, committed unchanged (commit `34e7f63`): `gates/w2_resid.py`
  (f36ac84c5c5b0cc5…) and `gates/w1_v2b.py` (6858c6cdbd613746…).
- Compute: 921.8 core-s = 0.256 core-h against the guard of 0.5 (the manager's sum
  of the time files). The runs were sized first. The guard was kept.

**The manager's checks.**
- `git status`: the two new scripts and nothing else. The four files of order V2
  have the hashes of the entry of 13:05.
- `w2_resid.py` read in full: the toy as committed, the variants it already
  reports, the cut taken in the base run and held; no new variant.
- The two base rows give the numbers of the gate's run (0.47%, 3.16%, 5.92%,
  10.68%).
- The expectation: the file system gives 13:26:34 for `EXPECTATION_W2.md`; the
  first run of W2 started at about 13:27 (it ended 13:29:35 after 2 min 22 s). So it
  was written before the runs. The hour written in it and in the note (13:35) is not
  the clock's; the file system's is taken.

**What the note says.**
- *The form.* Stage 1 reads each chain in the node's member, at the direction the
  chain has where it crosses the node's radius. What it leaves is the change of the
  member between that crossing point and the node. To first order that is

      g_d = P^T grad_perp m,   P = I − Ω r̂^T / (Ω·r̂)        (A)

  Only the horizontal gradient at a fixed local frame enters: what the members E,
  W, N, S at 25 km measure. No derivative in the zenith, in the azimuth or in the
  radius. In the plane (A) is the g_d of the hand-back of order V2.
- *What falls in the sphere note:* eq. (3); the need of the lattice at neighbouring
  altitudes and of the member's own derivatives; the size estimate of its section
  (b); "right to first order" for the chains near the horizontal at the node's
  radius, where (A) is singular. *What stands:* eq. (1); eq. (2) with the response
  to g_d; the rotation (i).
- *The solver.* One value per chain, held along it (`boundary.chain_weights`,
  `boundary.deficit_chains`, `solver3d.py` lines 608–609 and 650). The line nodes of
  a member are built in `family.column_many`. It is the toy's reading for the ground
  chains and, in the convention "in", for the tangent chains. In the tables'
  convention a tangent chain whose tangent point is below the node is read at the
  line tangent above the node's ground point: an error of zeroth order on those
  chains. The agent did not trace the attachment step.
- *What is left at 30 km.* The agent wrote first what each cause would show.
  Measured: the 5.92% sits in one pair of directions, ±90.5° (ascending by 0.5° at
  the node). There it falls to 0.01% at twice the radius and to 0.47% at half the
  interaction length. A second order in 1/R would halve. So it is not the second
  order. It is the chains near the horizontal at the node's radius, which the
  expansion cannot hold (weight about e^-5 at 30 km, e^-20 at 20 km [e]). Every
  other direction of the cut is at 1.08% or below. A floor of about 0.4% does not
  move with the radius: the grid. The second order shows at the decay length of
  16 km (2.48% at 20 km).
- *Order V2b.* The norm of the zenith derivative is carried by the nodes at the
  zenith and by pairs of nodes that nearly coincide: an artefact of the difference.
  All 19 points at the ground agree because the members used are the same there bit
  for bit. The form (A) holds no such derivative: V2b sizes nothing in it.
- *What the solver needs [e]:* the offset lattice "in" at 25 km, about 11 core-h;
  two components in place of three; no lattice at neighbouring altitudes. There is
  no form yet for the chains near the horizontal.
- *The agent's proposal for a gate (a3):* the limits of (a2) kept for the tests
  forward only, turning, algebra, and large radius at 20 km. For the closure and for
  the large radius at 30 km: either the reading of (a2), known to fail, or a reading
  without the directions fed by chains within 3° of the horizontal. Two new tests:
  the part near the horizontal falls by 5 or more at twice the radius and at half
  the interaction length; (A) against differences out of the plane.

**The manager's reading of the files by direction** (`stageB_check/W_check/`,
`w2_read.py` and `w2_read_field.py`; open material; no rule).
- The cut of the gate is mostly directions that go up at the node: 145 of 180 at
  20 km, 166 of 184 at 30 km.
- A detector at the ground reads, at a node of altitude h, the direction of its line
  of sight and no other. That line descends at the node by at least the dip of the
  horizon, arccos(R / (R + h)): 4.53° at 20 km, 5.55° at 30 km. (This is the
  manager's reading of the assembly. The agent is asked to confirm it with file and
  line.)
- On those directions (25 at 20 km, 9 at 30 km), the largest value:

  | node, decay length | stage 1 alone | with (A), of the field | with (A), of e1 |
  |---|---|---|---|
  | 20 km, 4 km | 2.44% | 0.004% | 0.15% |
  | 30 km, 4 km | 2.89% | 0.011% | 1.01% |
  | 20 km, 8 km | 4.84% | 0.005% | 0.32% |
  | 30 km, 8 km | 5.56% | 0.046% | 2.45% |
  | 20 km, 16 km | 9.41% | 0.053% | 2.48% |
  | 30 km, 16 km | 10.31% | 0.12% | 4.15% |

  ("stage 1 alone" and "of the field": over the field of stage 1. "of e1": over
  |e1|, the measure of the gate.)
- The 5.92% is at a direction that goes up. The 1.08% are directions that go up at
  77° to 84° from the horizontal. Neither is read from the ground.
- With the form of the sphere note (F) the same directions give 2.04% and 10.62% of
  |e1| at 4 km.
- All these numbers are known from now on.

**What goes to the PI.** The gate (a3) of the form (A) is registered before any
code of it exists. One reading of it differs from (a2), and the manager does not
set it (entry of 13:05):
- *As (a2):* tests 1 and 3 read on every direction of the cut. Known: not met at
  30 km (5.92%) unless a form for the chains near the horizontal is added first.
  That form does not exist, and its cost is not known.
- *On the directions that a detector at the ground reads:* the limits of (a2)
  unchanged on those directions (2% in test 3; 1.7 to 2.3 in test 1); the other
  directions of the cut reported. Known: 0.15% and 1.01%. With two additions whose
  numbers are not known and which can fail: the agent's test of the part near the
  horizontal as a pass item, and test 3 at a node of 40 km on the directions read,
  with the same 2% (there that part weighs about e^-1 and not e^-5 [e]).
- The manager's recommendation is the second, stated as such: the product is the
  flux at the ground, and the first asks for a form that the product does not read.
  It is the PI's to say.
- Told to the PI with it: at decay lengths of 8 and 16 km the directions read stand
  at 2.45% and 4.15% of |e1| at 30 km (0.05% and 0.12% of the field). The 2% of
  (a2) stood at 4 km only, and (a3) keeps that structure. What that part is worth is
  judged in the cells, where the 0.5% of G2.4(c) stays.

**Order X (the agent; an addendum, no code, no run).** A file
`stageB/STAGE2_FORM_NOTE_ADD.md`, at most 60 lines:
1. With file and line: which directions of the field at a layer of altitude h enter
   the cells of a detector at the ground. Is it the line of sight alone? Does any
   other direction at that layer enter (a later generation, the muon)?
2. The text of a reading "the directions that a detector at the ground reads" for
   tests 1 and 3, in the toy's variables, with no number to choose. (The 3° of the
   proposal was chosen with the numbers known; it is not taken.)
3. Test 3 at a node of 40 km and 4 km decay on those directions: can the toy as
   committed do it (cut, grid, cost [e])? The expected value is written down; it is
   not run.
4. The chains near the horizontal and the chains that ascend at the node: is there
   a form (the crossing point taken exactly, the gradient linear)? What would the
   solver need, at what cost [e]? What do these chains do to stage 1 at the nodes
   of 40 and 50 km, on the directions read [e]? At most 20 lines.
5. The tables' convention on the tangent chains below the node: what it means for
   G2.12 and for G2.14, in three lines.

Reading the files of W2 is free; there is no new run. Hand-back
`WP_SOLVER_REPORT_X.md`, at most 40 lines. Limits as for order W.

**Decisions.**
1. Order W is in. Its two scripts are committed unchanged; its note and its data are
   read-only.
2. The form (A) is the form that the next gate tests. Nothing of it is coded before
   that gate is registered.
3. The gate (a3) is not registered by this entry. Its reading of tests 1 and 3
   waits for the PI. Its other tests are drafted from the note and from the
   addendum.
4. The agent's finding on the tables' convention is entered. It changes nothing in
   the running block and in no gate's text. It bears on G2.14, which tests the
   convention; nothing follows from it before that gate.
5. Not released, as before: any code of a new toy or variant; any solver code and
   any solve of stage 2; the lattices "in"; the pilot; any extra mode.

**Compute.** Order W: 0.256 core-h. The manager's readings: about 3 core-s. The
second block: 18.01 core-h used at 13:44 (vector 12), guard 75. The ceilings of the
entry of 09:15 stand.

Stage B stands at 107.23 core-h, twelve solves (the second block running).

**2026-12-04, 07:25. The second block of solves has ended (vectors 7 to 25): G2.12
at n = 26 gives no pass, in both readings of the lattice; its text names the next
test at n = 31; order X handed back and checked; what goes to the PI; the first
block of extra modes starts once the PI has been told.**

**The block.** Driver `gates/run_block_B2.sh --commit 9075ac0 --cores 0-3`, started
2026-12-03 06:39:07 on HEAD 59dedbd, ended 2026-12-04 07:18:18 with exit 21 (its
code for "G2.12 gives no pass at 26").
- 19 vectors, 76 processes, every one exit 0. 152 checks in `checks_B2.jsonl`, all
  ok: the primal bit for bit in all 76; control (i) at 1.4e-15 at most.
- Compute: 225 952 core-s = 62.76 core-h against the guard of 75. Wall 24 h 39 min.
  Largest memory 19.9 GB.
- No restart. The token was renewed by the loop.
- Read-only from now on: `stageB/solves/vec_07` to `vec_25`, `checks_B2.jsonl`,
  `stageB/block_n26/`, the files in `gates/G2.12/`, the log and its note. Hashes in
  `stageB_check/B2_result/sha256_B2.txt`.

**G2.12 at n = 26** (limit 0.1% of K in every cell, for the block n − 5 → n and for
the block n − 10 → n − 5):

| reading of the lattice | 21 → 26 | 16 → 21 | result at 26 |
|---|---|---|---|
| bilinear (the driver, `G2.12_n26.md`) | 0.0816% | 0.115% | no pass |
| the scheme's, cubic (`G2.12_n26_setting.md`) | 0.0844% | 0.122% | no pass |

- Both in nue, band 4, rows 0 and 1. The two readings agree in the verdict; the
  one for the scheme is the cubic (decision 2 of the entry of 2026-12-03 08:05).
- The blocks of 5 in the cubic reading: 0.567%, 0.333%, 0.098%, 0.073% (5 → 10 to
  20 → 25). Single vectors 21 to 25: 0.059%, 0.028%, 0.026%, 0.020%, 0.051%.
- The manager's runs: `gates/g2_12_setting.py` (b6113e66e2759dce…) at HEAD eb862bd,
  `lattice_interp.py` b976be6a7f9307b4… and `assemble_coef.py` 89a56c188f8af2e5…
  unchanged; 70.7 core-s and 62.4 core-s. The run with `--reading bilinear` gives
  the driver's `.json` in every entry but the command and the script's hash.
- By the gate's text this is no pass at 26, and the next test is at n = 31. It is
  reported as it is (rule 2). No limit is changed.

**The report of the block** (`stageB/block_n26/report.md`; no gate).
- The cells with the node-local attachment against the uniform attachment at h = 0:
  largest 15.58%; 903 cells above 0.5%. Stop point 2 is not met: the next block may
  start.
- Control (iii): 2.2e-15.
- The uniform 15 km rebuilt from the scheme: largest move 12.63% against 12.43%
  from the caps; largest difference of the moves 0.39%; correlation 0.999.

**Order X handed back** (2026-12-03 13:49; `WP_SOLVER_REPORT_X.md`, 40 lines, sha256
d2b730616072417b…; `stageB/STAGE2_FORM_NOTE_ADD.md`, 59 lines, 3c30a8ae26fea3b8…;
both read-only). No code, no run, 0 core-s. `git status` clean at eb862bd.
1. *What a cell reads.* At a layer, the direction of the line of sight and no other
   (`solver.py:734`, `assemble.py:24–54` and `67–82`). That holds for the muon too.
   *What feeds it:* every direction at the layer, through the collision source. In
   the toy that is one generation, already inside the value read. In the solver a
   direction that goes up also feeds the value read through later generations made
   at large angle (low energies). The toy does not have those. So the manager's
   reading of 13:45 was right for what is read and incomplete for what feeds it.
2. *The directions read, in the toy's variables:* o_z < 0 and r_Y |sin ψ| < R (the
   line meets the ground downstream of the node). No number to choose.
3. *A node at 40 km:* the toy as committed can do test 3 there (about 0.06 core-h
   [e]). With (A) alone the agent expects about 2% (0.7% to 5%) [e]: it may not
   meet 2%. Not run.
4. *The chains near the horizontal and the ascending ones.* A form exists on paper:
   δ = (Y_b − Y)·grad_perp m, with Y_b the exact crossing of the convention "in".
   Exact in the geometry, linear in the gradient, no 1/(Ω·r̂). The column cannot
   carry it. The solver would add, per node and direction read, a line integral of
   the first generation for the difference from (A): below 1 core-h [e]. Later
   generations stay at (A). At 40 and 50 km these chains weigh e^-1.2 and e^-0.3
   [e]: stage 1's error on the directions read should rise to several % of the
   field with the toy's kernel, less with the real ones [e].
5. *The tables' convention:* G2.12 carries its error of zeroth order on the tangent
   chains below the node, not separated; G2.14 tests "in" against it.
- From the registered result of (a2), for the record: test 1(a) with X = e1 was met
  at both nodes; at 30 km it was the term F that was not.

**What goes to the PI.**
1. *G2.12 at 26:* told with this entry. The registered sequence would go on with
   vectors 26 to 30 (about 17.5 core-h [e], about 7 h). The entry of 2026-12-03
   09:15 recommended in advance that the next solves be the extra modes, whatever
   G2.12 said at 26, and left it to the PI whether the registered sequence goes on
   as well. Recommendation now: not before two blocks of extra modes are read.
   Without the PI's word vectors 26 to 30 are not solved.
2. *The reading of the closure in the gate (a3)* (entry of 13:45), with what order
   X adds. The two readings, for the term as the solver would carry it ((A) in the
   column, and the line integral of point 4 on the directions read):
   - *every direction of the cut, as (a2):* the solver would then need the form of
     point 4 in every direction, for which there is no design and no cost;
   - *the directions read:* the limits of (a2) there, at 20, 30 and 40 km; the
     form of point 4 itself tested on every direction of the cut at the same 2%;
     the test of the part near the horizontal as a pass item; the other directions
     with (A) alone reported. Not bounded by the toy then: what (A) alone leaves
     in the directions that reach the ground through later generations only. It
     is named in the gate's text and judged in the cells (G2.4(c), 0.5%).
   - The manager recommends the second. The numbers at 40 km and of the form of
     point 4 are not known. It is the PI's to say.
3. *G2.13(b):* as before.

**What follows.**
- The first block of extra modes (1 to 5, convention "in") starts once the PI has
  been told the result at 26: `gates/run_block_extra_in2.sh --commit 9075ac0
  --cores 0-3 1 2 3 4 5` (bfc7648df742b3b7…), one process at a time, guard 18
  core-h, about 7 h [e]. Its dry run of this morning: inputs ok, 76 of 76 files of
  the second block. Then `gates/g2_14k.py --blocks 1` by the manager. The PI is
  told after every block and can stop it at any time.
- `family.offset_point` is corrected with a test when no driver runs, or in a new
  file (no source file is changed while a driver runs).
- Not released, as before: the lattices "in" (released when the reading of k is
  under way); any code of a new toy or variant before (a3) is registered; any
  solver code and any solve of stage 2; the pilot; vectors 26 and beyond.

**Compute.** The second block: 62.76 core-h (guard 75). The driver's report and
gate script were not timed: about 0.04 core-h [e]. The manager's two readings: 0.04
core-h. Order X: none. The ceilings of the entry of 2026-12-03 09:15 stand (extra
modes: 6 blocks, 18 core-h each).

Stage B stands at 170.07 core-h, thirty-one solves (no solve running).

**2026-12-04, 13:55. The first block of extra modes has ended (modes 1 to 5,
convention "in"); the reading of k for G2.14 at block 1: it does not end (it cannot
before block 2); the second block (modes 6 to 10) starts with this entry; the
lattices "in" for the gates are released from here.**

**The block.** Driver `gates/run_block_extra_in2.sh --commit 9075ac0 --cores 0-3
1 2 3 4 5`, started 2026-12-04 07:25:36 on HEAD c1121ed, ended 13:50:19 with exit 0.
- 5 modes, 20 processes, every one exit 0. 40 checks in
  `solves_in/checks_2081149.jsonl` (8b4c8796020a576f…), all ok: the primal bit for
  bit in all 20; control (i) at 1.2e-15 at most.
- Compute: 58 900 core-s = 16.36 core-h against the guard of 18. Wall 6 h 25 min.
  Largest memory 19.8 GB. No restart.
- Read-only from now on: `stageB/solves_in/extra_01` to `extra_05`, the checks
  file, the log (10efd617f5461aa6…) and its note. Hashes in
  `stageB_check/E1_result/sha256_E1_solves.txt`.
- The hour of the start. The entry of 2026-12-03 09:15 says that no extra mode is
  solved before the PI has been told the result of G2.12 at 26. The driver started
  at 07:25:36; the message with that result went to the PI at about 07:30, in the
  same turn, and named the start; the first process ended at 07:49:30. The message
  should have gone first. It is entered as it happened.

**The reading of k, block 1** (`gates/G2.14/G2.14_k_b01.md` 859d6951b0592f81…,
`.json` 69bc2899971d23fe…, read-only; `gates/g2_14k.py` 5bb17086f0533f2b… at HEAD
c1121ed, run once by the manager on cores 4 to 7; 159.8 core-s, 4.0 GB).

| block | modes | largest move of a cell | cell | cells above 0.1% |
|---|---|---|---|---|
| 1 | 1 to 5 | 1.54% of K | [0, 4, 1, 11] | 2993 of 4800 |

- The single modes: 1.38%, 0.27%, 0.37%, 0.115%, 0.046% (modes 1 to 5), at rms
  coefficients 0.954, 0.364, 0.268, 0.183, 0.112. Mode 5 moves no cell by more than
  0.1%.
- By the registered rule the reading does not end here: it ends at the first block
  b ≥ 2 at which blocks b − 1 and b are each within 0.1%. Block 1 is not within
  0.1%, so the earliest end is block 3 (k = 15). The ceiling stays 6 blocks.
- Reported without a rule, as registered:
  - "in" against the tables' convention with the same modes (the measure of
    G2.14): 1.60% at [0, 6, 0, 4]; 188 cells above 0.5%. This is not the run of
    G2.14: that gate is run once, at the k that the reading fixes. Its 0.5% stands
    beside the number.
  - the pattern of block 1: largest per band 0.75%, 0.93%, 1.2%, 1.4%, 1.5%, 1.5%,
    1.5%, 1.1%, 0.68%, 0.35%; per row from 1.5% (row 0) to 0.48% (row 9).
  - the estimate of the tail [e]: 1.45% per unit of rms coefficient times 0.266
    rms outside the solved basis = 0.39%. It takes the worst mode's move per unit
    for everything not yet solved; it is no bound.
- The manager's expectation for block 2, written before it runs [e]: the rms
  outside the basis goes from 0.266 to 0.172 with modes 6 to 10 (order U), so
  these modes hold about 0.2 together; at 0.4% to 1.4% per unit the block moves
  the cells by about 0.1% to 0.3%. It may not be within 0.1%. Then the earliest end
  is block 4.

**What goes to the PI.**
1. The result of block 1, with this entry.
2. With the PI since this morning, unchanged: whether the registered vectors 26
   to 30 are solved as well (the manager: not before two blocks of extra modes are
   read); the reading of the closure in the gate (a3); G2.13(b).
3. For item 2, first part: if G2.14 makes "in" the setting, the reading of k is at
   the same time the measure of G2.12 for that setting (entry of 2026-12-03 09:15),
   and the registered vectors beyond 26 serve nothing. The 1.60% above points that
   way; it decides nothing before the gate is run.

**What follows.**
- The second block of extra modes (6 to 10) starts with this entry, as registered:
  `gates/run_block_extra_in2.sh --commit 9075ac0 --cores 0-3 6 7 8 9 10`, guard 18
  core-h, about 6.5 h. No stop criterion is met; the PI can stop it at any time.
  Then `gates/g2_14k.py --blocks 2` by the manager, and the PI is told.
- One boundary solve at a time stays. It is weighed again if the reading goes
  beyond its second block (entry of 2026-12-03 11:35).
- The lattices "in" for G2.13(a) and G2.4(c) are released from here (decision 5
  of the entry of 2026-12-03 09:15: "released when the reading of k is under
  way"): about 24 to 38 core-h [e], on the free cores, outside the ceiling of the
  extra modes, told to the PI on 2026-12-03. The order to the agent is written in
  the next entry, before its work, so that one order carries it with what is open
  then.
- Not released, as before: any code of a new toy or variant before (a3) is
  registered; any solver code and any solve of stage 2; the lattice "in" at 25 km
  for stage 2; the pilot; vectors 26 and beyond.

**Compute.** The first block of extra modes: 16.36 core-h (guard 18). The reading
of block 1: 0.04 core-h. Used of the ceiling of the extra modes (6 blocks, guards
108): 16.36.

Stage B stands at 186.48 core-h, thirty-six solves (block 2 of extra modes running).

**2026-12-04, 14:35. The PI's word on the three open questions, and the manager's
reading of it; G2.13(b) set as recommended, before its run; the gate G2.15(a3)
registered before any code of it exists; order Y written before its work (the toy
behind (a3), and the lattices "in" for the gates).**

**The PI's word.** After the report of 14:00 the PI wrote: "Follow your
recommendations". It answers the three questions of the entries of 07:25 and 13:55.
The manager's reading, each point in the words in which it was put to the PI:
1. *Vectors 26 to 30 of the registered sequence:* "not before two blocks of extra
   modes are read". They are not solved now. After the reading of k at block 2 the
   manager weighs it again and tells the PI. This word releases none of them:
   vectors 26 and beyond are still not solved without the PI's word on them.
2. *G2.13(b):* "0.1% at the member's own layer, 0.5% at all layers alike". Set
   below.
3. *The gate (a3):* the reading "the directions read", with its added tests, as in
   the entry of 07:25 (point 2 of "What goes to the PI"). Registered below.
- No limit of a gate that has run is changed. G2.15(a2) stands as failed. G2.12 at
  26 stands as no pass; its next test is at n = 31.

**G2.13(b) as it stands from now on.** The line "Pass of (b)" of the registered
text (entry of 2026-12-02) is replaced, before any run of G2.13, by:
- Pass of (b): for each of the three, the largest |ΔK| / K is at most 0.1% with the
  residual attached as the scheme attaches the member (at its own layer), and at
  most 0.5% with the residual attached at all layers alike (the measure of G2.11d).
- Known when this is changed (G2.11e, member A at n = 51, the tables' convention):
  0.125% at all layers alike (17 cells above 0.1%), 0.016% at its own layer. The
  reasons are those of the entry of 2026-12-02 (the scheme never puts one member on
  all layers at once; 0.5% is the design note's limit for the basis in the cells).
- All else of G2.13 is unchanged: (a) at 0.05%; the three members and their draw;
  a fail of (a) or (b) goes to the PI with the numbers. Which n and which members
  are taken if "in" becomes the setting is entered before G2.13 runs, not here.

**G2.15(a3) The corrected form of the term of stage 2 on the sphere (code gate).**
Registered here, before any code of it exists.

*Known when this is written* (entries of 2026-12-03 13:05, 13:23, 13:45 and of
2026-12-04 07:25; all with the variant Fd, which is (A) in the plane computed with
a difference in ψ):
- test 3 of (a2) over the whole cut: 0.47% at 20 km, 5.92% at 30 km; on the
  directions read from the ground 0.15% and 1.01%;
- the 5.92% falls to 0.48% at twice the radius and to 0.51% at half the
  interaction length (factors 12.3 and 11.6);
- test 1(a) of (a2): met by e1 at both nodes, not met by the term F at 30 km;
- test 4 at 150 km: N(Fd) 1.85% and 2.88% against N(F2d) 7.73% and 12.0%;
- a floor of about 0.4% that does not move with the radius (the grid);
- at 40 km nothing is run; the agent expects about 2% (0.7% to 5%) there with (A)
  alone on the directions read [e].
- Not known: any number of the form (B); any number of tests 1 and 3 at 40 km;
  (A) computed directly.

*The toy.* That of (a2) as committed (`stage2_toy_sphere.py`, imported, not
changed): the plane of a great circle, R_E = 6371 km unless a test names another,
Hs 7 km, top at 70 km, `kernelset.toy_cascade` (interaction length 90 g/cm², g
0.25, κ 2, decay length 4 km unless a test names another), each primary reading
the deficit D of its own line at the arc a where the line meets the top circle,
linear case D = 1 + 0.005 a. The reference, stage 1, e1, e, the cut, Λ and "over
|e1|" are those of (a2). Nodes at 20, 30 and 40 km, at arc 0. The parameters named
in this text are not changed to meet a limit.

*The forms under test.*
- **(A), in the column.** g_d = P^T grad_perp m, P = I − Ω r̂^T / (Ω·r̂), with
  grad_perp m the gradient of the node's member along the node's sphere at a fixed
  transported frame. The term is H of eq. (2) with the response to g_d and the
  rotation (i). It is computed directly from grad_perp m, with no difference in ψ.
  Control (A0): the same without the rotation (i).
- **(B), the crossing taken exactly** (order X, point 4). For a primary's line
  through the point q with direction Ω: δ(q, Ω) = (Y_b − Y)·grad_perp m, taken at
  the direction the line has at Y_b. Y_b is the line's crossing of the node's
  radius in the convention "in": its descending crossing; its tangent point if it
  does not reach that radius; for a line that ascends at the node, its other
  crossing. The term: the line integral, along the chain through the node in the
  direction read, of what the primaries produce when each carries δ in place of its
  deficit. In the toy it is taken for every primary chain.
- **The carried term** (what the solver would carry): (B) on the directions read
  from the ground, (A) on the others.
- Reported beside them, never read by a limit: F and Fd of (a2).

*The directions read from the ground* (order X, point 2; no number to choose). At a
node Y at radius r_Y on a sphere of radius R, G(R) is the set of directions c whose
straight line through Y meets the ground downstream of Y: Ω_c·r̂_Y < 0 and
r_Y |sin ψ_c| < R. G(R) is contained in G(2R). At R_E these directions descend at
the node by at least 4.53°, 5.55° and 6.41° (20, 30 and 40 km).

*Test 1, the large radius* (linear D, the angular law, 4 km; nodes 20 and 30 km).
As test 1 of (a2), with these changes. The two quantities by direction are e1 and
the carried term. (a) is read on S(R) ∩ G(R), with G at the smallest of the radii
that enter the ratio; the bracket stays 1.7 to 2.3. (b) is read on S(32 R_E) ∩
G(32 R_E), as written in (a2), with the flat toy's term as the flat limit.
- If at a node the set of (a) is empty at more than two of the five radii, the
  test cannot be read there: the agent says so before the run.
- Reported, no limit: the same at 40 km; the same on S(R) without G; the term (A)
  on both sets; the number of directions in each set.

*Test 2, forward-only* (kernels that keep every direction; linear D). W, T(V), the
steps and the directions tested are those of test 2 of (a2). At each of the nodes
20 and 30 km:
- (a) decay length 4 km: T(A) does not grow at the first halving and falls by a
  factor of at least 3 at each of the two that follow. A step at which T(A) is
  below 1e-10 counts as met.
- (b) decay length 4 km, every step: on the directions tested that descend at the
  node, T(B) is at most 1e-8 (there the line's crossing is the node itself).
- (c) decay length 150 km, the finest step: T(A0) ≥ 10 T(A).
- Test 2(b) of (a2) (F1 against F) has no counterpart: the conversion (ii) is not
  in the form, and in this case F and Fd coincide (known).
- Reported: T of (A), (A0), (B), F and Fd at every step and both decay lengths; the
  largest |term (A) − term Fd| over W at every step (two computations of one
  form); on the directions tested that ascend at the node, |e1 − term (B)| over W;
  the same at 40 km.

*Test 3, linear D, the closure* (the angular law, 4 km; nodes 20, 30 and 40 km).
M(V; set): the largest over the set of |reference − (stage 1 + the term V)| over
|e1|. At each of the three nodes:
- (a) the carried term on the directions read: M(B; cut ∩ G(R_E)) is at most 2% on
  the finest grid, and not larger there than on the grid of twice the step;
- (b) the form (B) on every direction: M(B; cut) is at most 2% on the finest grid,
  and not larger there than on the grid of twice the step.
- For the second condition of (a) and of (b), a value at or below 0.2% on both
  grids counts as met. Reason, set with no number of (B) known: for a linear D the
  form (B) is exact in the plane [d], so what is left is the grids and may sit at
  their floor.
- If cut ∩ G(R_E) is empty at a node, the test cannot be read there: the agent says
  so before the run.
- Reported, no limit: M(A; ·) on cut ∩ G, on the cut without G (what the carried
  term leaves in the directions not read) and on the whole cut; the same for (A0),
  F and Fd; the direction of each largest value; the number of directions in the
  cut, in cut ∩ G, and how many of Λ; the measures of (A) and (B) on the three
  sets at decay lengths of 8 and 16 km.

*Test 4, the turning* (linear D, the angular law, decay lengths 150, 75 and
37.5 km; nodes 20 and 30 km, and 40 km reported). As test 4 of (a2), with (A) in
place of F and (A0) in place of F2. N(V): the largest over Λ ∩ cut of |reference −
(stage 1 + the term V)| over |e1|. At 150 km, at each of the nodes 20 and 30 km:
- (a) at least 11 of the 22 directions of Λ are in the cut;
- (b) the largest |term (A0) − term (A)| over |e1| is at least 5%;
- (c) N(A) ≤ N(A0).
- Known: the numbers of Fd and F2d above; they imply (b) and (c) for Fd. With F,
  (b) was not met at 20 km in (a2) (4.55%).
- Reported, no limit: N of (A), (A0), (B), F and Fd at the three decay lengths and
  the three nodes, on Λ ∩ cut and on Λ ∩ cut ∩ G.

*Test 5, quadratic D.* As test 5 of (a2), no limit. Reported for (A) and for (B),
on the cut and on cut ∩ G, at the three nodes. This is where what the form (B)
neglects shows (the second order in the member).

*Test 6, the rotation of the frame* (algebra). As test 6 of (a2); limit 1e-14.

*Test 7, the part near the horizontal* (linear D, the angular law, 4 km; node
30 km; the finest grid; the cut of the base configuration, held). r = M(A; cut) in
three configurations: the base (R_E, interaction length 90 g/cm²); twice the
radius; half the interaction length (45 g/cm²).
- Pass: r of the base is at least 5 times r at twice the radius, and at least 5
  times r at half the interaction length.
- What it tests: that what (A) leaves is the part of the chains near the
  horizontal at the node's radius (it falls faster than any power of the radius),
  and not a missing first order (which would halve at twice the radius).
- Known with Fd: 12.3 and 11.6. With (A) computed directly: not known.
- Reported: the direction of the largest value in each configuration; the same at
  20 and 40 km; M(B; cut) in the three configurations.

*Test 8, (A) out of the plane* (algebra: a sphere, no transport, no kernel). A
member that is linear along the node's sphere at a fixed transported frame, its
two gradient components depending on the direction. 1000 pairs (Ω, ξ) drawn with
`numpy.random.default_rng(20261204)`, with |Ω·r̂| ≥ 0.1 and |ξ| = ε r_Y. δ(ξ): the
member at the exact crossing Y_b of the line through Y + ξ with direction Ω, at
the line's direction there, minus the member at Y at that direction transported to
Y along the great circle. E(ε): the largest |δ(ξ) − ξ·g_d| / (|ξ| |grad_perp m|)
over the pairs.
- Pass: E(ε) / E(ε/2) is between 1.9 and 2.1 for ε = 1e-5 and for ε = 5e-6 (the
  form is right to first order: what is left is of second order); and for Ω and ξ
  in the toy's plane, g_d of this check equals the vector that the term (A) of the
  toy uses, to 1e-12 of its norm.
- The numbers of this test are the manager's, set without a run.

*Pass:* every limit of tests 1, 2, 3, 4, 6, 7 and 8. Test 5 and what is named
"reported" carry no limit. One script (`gates/g2_15a3.py`) evaluates them and
writes one result file (`gates/G2.15a3/G2.15a3.md`, with its `.json`). The manager
runs it once, after the files are committed.
- The steps of the grids are those of the script of (a2). A finer step may be
  used: the steps of every test are written in the agent's plan, with the clock's
  hour, before the first run of the new code, and are not changed after it.
- If the agent finds, before the script is run, that a limit cannot be read as
  written for a reason of the toy's construction, the agent says so with the
  reason, and the manager enters the change before the run. A change asked with
  the numbers of a dry run known is entered with those numbers quoted.
- After the run rule 2 holds. A pass releases nothing by itself.

*What the gate does not show.*
- What (A) alone leaves in the directions not read, where they reach the ground
  through later generations made at large angle (low energies). The toy has one
  generation. It is judged in the cells (G2.4(c), 0.5%).
- For a linear D the form (B) is exact in the plane [d]: tests 3(a) and 3(b) then
  measure the code and the grids. What the form neglects shows in test 5 (no limit)
  and, in the end, in the cells.
- The form (B) in the solver: its design, its cost, and the band of chains for
  which the solver would take the line integral (a setting, to be shown by a gate
  of the solver). In the toy it is taken for every primary chain.
- The 2% is read at the decay length of 4 km, as in (a2). Known with Fd on the
  directions read at 30 km: 2.45% at 8 km and 4.15% at 16 km (0.05% and 0.12% of
  the field).
- As in (a2): the turning of the azimuth out of the plane beyond test 8; the
  solver's discretisation; real kernels, energies and species; the size of the
  term in the cells; the bending of muons.

**Order Y (to the solver agent; written before its work).**
- *Y1, the toy behind (a3),* in new files only: `tools/cascade3d/stage2_toy_form.py`
  (it imports the committed toy), `gates/g2_15a3.py`,
  `gates/test_stage2_toy_form.py`.
  - First a plan, `stageB/stage2/toy_form/PLAN_Y1.md`, with the hour from `date`,
    before any run of the new code: the steps of every test; the cost of one full
    run [e]; the values expected in tests 1(a) at 30 km, 3(a), 3(b) and 7; any
    limit that cannot be read as written, with the reason.
  - Then the code and its tests, and one dry run into the new directory
    `stageB/stage2/toy_form/dry1/`. The agent does not run the script into
    `gates/G2.15a3/`.
  - Guard: 4 core-h for all of Y1, on cores 4 to 7, memory 2 GB. A guard is a
    stop: when it is reached the work stops and comes back.
- *Y2, the lattices "in" for G2.13(a) and G2.4(c)* (released by the entry of
  13:55; the three items of point f of the hand-back of order T1), into the new
  directory `stageB/b11_in/`:
  - the lattice of step 1 at the 24 altitudes that `b10_in` does not hold (6336
    points, about 3.7 core-h [e]);
  - the lattice of half the step at the 12 coarse altitudes (12 096 points, about
    7 core-h [e]);
  - the lattice with offsets of G2.4(c1), L = 25 km, with the vertical node as
    corrected under order S (19 008 points, about 11 core-h [e]).
  - Every point carries its coefficients on the 26 registered vectors and on all
    30 extra modes, in the fixed order, as `b10_in/lattice_k_in_*` does, so that
    any k can be read later.
  - Check: where the new files hold a node of `b10_in`, the coefficients agree;
    the largest difference is reported.
  - Guard: 26 core-h for all of Y2 (a stop). Cores 8 to 19, at most 12 at a time;
    memory 10 GB in all (the solves on cores 0 to 3 take up to 19.8 GB, and their
    driver stops below 28 GB available). In parts that can be restarted.
  - Not ordered: the lattice of half the step at the other 24 altitudes (about 14
    core-h [e]); the offsets at 12.5 and 50 km. If a gate's script cannot be read
    without one of them, the agent says so and does not build it.
  - In at most ten lines: what the scripts of G2.13(a), G2.4(c) and G2.14 need in
    order to run in the convention "in" at a given k. No existing file is changed.
- *Hand-back:* `WP_SOLVER_REPORT_Y.md`, at most 120 lines: the sha256 of the new
  files; the numbers of the dry run beside each limit; any limit that cannot be
  read as registered; the lattices' files, checks and time files.
- *Limits,* as for order V: no boundary solve; no table built; no existing file
  changed (a driver is running); everything timed with `/usr/bin/time -v`; nothing
  written in `c2/solver/gates/`; nothing overwritten; no commit; closed material
  and the memory directory stay closed; this file only through the copies.

**Decisions.**
1. The PI's word is entered with the reading above.
2. G2.13(b) is changed as stated, before its run, on the PI's word.
3. G2.15(a3) is registered as above. A pass releases nothing by itself.
4. Order Y is released: the toy behind its gate, and the three lattices.
5. Not released, as before: any solver code and any solve of stage 2 (the design
   of (B) in the solver comes first, as a note); what stage 2 needs beyond the
   three lattices; the pilot; vectors 26 and beyond; two solves at a time.

**Compute.** Guards of order Y: 4 core-h (Y1) and 26 core-h (Y2); the lattices
are outside the ceiling of the extra modes, as told to the PI. The second block of
extra modes: 0.93 core-h used at 14:22 (mode 6, its second process), guard 18.
The ceilings of the entry of 2026-12-03 09:15 stand.

Stage B stands at 186.48 core-h, thirty-six solves (block 2 of extra modes running).

**2026-12-04, 17:40. The second block of extra modes stopped on its own memory check
after mode 6 (exit 3); mode 6 is complete with its checks; the cause lies outside this
project; the restart of modes 7 to 10 and what it waits for.**

**The stop.** Driver `gates/run_block_extra_in2.sh --commit 9075ac0 --cores 0-3 6 7 8
9 10`, started 13:58:25 on HEAD 43569fc, stopped 17:37:00 with exit 3 (its code for
"less than 28 GB available before a process"): 23 GB were available when the first
process of mode 7 was to start. No process of mode 7 started. The driver released
its locks.

**Mode 6.** Four processes, each exit 0. 8 checks in `checks_2511255.jsonl`, all ok:
the primal bit for bit in all four; control (i) at 6.9e-16 at most.
- Compute: 15 941.5 core-s = 4.4282 core-h (modes 1 to 5: 3.27 each). Largest memory
  19.81 GB.
- By process: 3354 core-s in 23 min 47 s; 2822 in 17 min 48 s; 4660 in 2 h 23 min;
  5106 in 33 min 53 s.
- Read-only from now on: `stageB/solves_in/extra_06/`, the checks file, the log and
  its note. Hashes in `stageB_check/E2_result/sha256_E2_part1.txt`.

**The cause** (the manager's reading of the node:
`E2_result/node_state_20261204_1742.txt` and the time files of mode 6).
- The node has 24 physical cores (48 threads) and 62 GB. From 14:49 jobs of other
  projects of the same account ran on it, not pinned to cores: three processes of 8
  to 9 GB with about 200 threads each (two from 14:49, one from 15:52), and a
  smaller one. The manager does not touch them (standing rule).
- At 17:40 the load average of the last quarter of an hour was 62, against 48
  threads, and 5 GB were in swap. The third process of mode 6 had 2766 major page
  faults and got 54% of one core over its 2 h 23 min (the others 234% to 264%): the
  node swapped. The fourth cost 1.8 times its usual core-seconds: threads shared.
- This project was within its limits throughout: the solve up to 19.8 GB on cores 0
  to 3, the lattices of order Y up to 8.5 GB on cores 8 to 19. That is 28.3 GB of
  the 35 and 16 threads of the 24. With the other projects it was more than the
  node holds.
- The driver's check did what it is for: no solve was started into a full node.
  Nothing is lost. The checks of mode 6 hold: a slow process is not a wrong one.

**What follows.**
- Modes 7 to 10 are solved with the same driver, commit and cores (`--commit 9075ac0
  --cores 0-3 7 8 9 10`), into a new log
  (`logs/run_block_extra_in_b2_20261204_restart1.log`). The block stays block 2
  (modes 6 to 10). The reading of k is unchanged.
- The start waits for two things: the lattices of order Y have ended (while the
  node is this full, the lattices and a solve of this project do not run
  together), and 28 GB are available (the driver's own check). The PI is told
  before the start.
- The guard is the driver's: 3.6 core-h per named mode, 14.4 for the four. With
  mode 6 the block can then reach 18.83 core-h against the 18 named for a block.
  The ceiling of 108 core-h for the six blocks stands.
- On a node loaded as today a mode costs 4.4 to 5.5 core-h [e]: the guard may stop
  the restart before mode 10. A guard is a stop. It is then reported with the
  numbers. Nothing is raised here in advance.
- Two solves at a time: not possible on this node today (memory). It is not
  weighed further until that changes.
- At 17:42 one of the other jobs had ended and 32 GB were available.

**To the PI.** Told with this entry: the stop, its cause, the restart. The other
jobs are the PI's too: the PI can say which goes first. Without a word the restart
goes as written above.

**Compute.** Mode 6: 4.43 core-h, entered with the block when it ends. Order Y: the
lattices stood at 17.5 core-h at 17:41 against their guard of 26 (the first two
complete; 27 of 36 parts of the third).

Stage B stands at 186.48 core-h, thirty-six solves (block 2 stopped after mode 6).

**2026-12-04, 18:30. Order Y handed back and checked: the three lattices "in" for
the gates are built; the toy behind G2.15(a3) meets ten of its eleven pass items in
its dry run; the one not met (test 1(a) at the 30 km node) is not changed by the
manager and goes to the PI before the run; one reading of test 8 entered before the
run; the form (A) alone is not enough at the high nodes; order Z written before its
work (scripts and previews "in", a design note; no solve). The gate has not been
run.**

**The hand-back** (18:05; `WP_SOLVER_REPORT_Y.md`, 114 lines, sha256
73b21c7c22141574…; read-only from now on). No gate run, no solve, no table, no
commit by the agent, no existing file changed.
- Four new files, committed unchanged with this entry:
  `tools/cascade3d/stage2_toy_form.py` (205 lines, 988211723c81982b…),
  `gates/g2_15a3.py` (577 lines, 6d04845c06237b1a…),
  `gates/test_stage2_toy_form.py` (115 lines, b4b7daa29fdb67b1…),
  `gates/y2_lattice_in.py` (198 lines, 58e475a5ac26d390…).
- `stageB/stage2/toy_form/`: `PLAN_Y1.md` (c44901bf71d924af…), the dry run
  `dry1/G2.15a3.md` (6562913951659c1e…) with its `.json` (d30c039fe4643aa4…), logs
  and time files. Read-only.
- `stageB/b11_in/`: 72 lattice files, `check.json`, launch and time files.
  Read-only.
- Compute (the manager's sums of the time files): Y1 8418 core-s = 2.338 core-h
  against the guard of 4; Y2 66 552 core-s = 18.487 core-h against the guard of 26
  (the node was loaded; the agent's own estimate was 13.5).

**The manager's checks.**
- `git status` at e63cf5d: the four new files and nothing else. The files of (a2)
  and of orders U to W have the hashes of their entries.
- Hours (file system). The gate was registered by commit `4d8e629` at 14:37:30.
  `PLAN_Y1.md` is of 14:43:34. The first run of the toy's new code is of 14:44:14
  (`smoke1.time`). Before the plan: a count of sets from the files of order W (1 s,
  named in the plan). The lattices' workers started 14:41:07 (Y2, not behind the
  gate).
- `g2_15a3.py` read in full against the registered text, item by item: the sets,
  the brackets, the clauses and the pass items are those of the text; the verdict
  is "every item"; it writes its two files once and refuses to overwrite. The dry
  run's `.json` quotes the script's hash 6d04845c…: it is the committed file.
- The tests, run by the manager: 21 passed (the 7 new ones and the 14 of the two
  committed toys), 8.7 core-s.
- The lattices, by the manager's own script (`stageB_check/Y_check/y2_check.py`):
  - Step 1 at the 24 altitudes that `b10_in` does not hold: 12 files, 6336 points.
    Half the step at the 12 coarse altitudes: 24 files, 12 096 points. Offsets at
    25 km: 36 files, 19 008 points. No point twice. Everything finite.
  - The 3168 nodes that the half-step lattice shares with `b10_in` agree to 0.0 in
    every coefficient.
  - Offsets: the distance is 25 km at 18 696 points and shorter at 312, all of
    them moves down (the ground); the shortest is 0.49 km; none is zero. The 576
    points at the vertical carry the moves up and down.
  - out_norm2[k] = out_norm2[0] − the sum of the squares of the first k extra
    coefficients, to 1e-12: the extra modes are orthonormal and orthogonal to the
    26 registered vectors.
  - What the members hold outside the basis (norm squared, largest over the
    lattice): 5.36 / 5.74 / 6.06 with no extra mode and 0.116 / 0.142 / 0.555 with
    all 30 (step 1 / half the step / offsets).
  - One flag of the agent's `check.json` ("step 1 and the offsets hold no node of
    `b10_in`") is written as true by the script and not computed. The manager's
    script computes it: the nearest altitude of `b10_in` is 0.25 km away, and no
    offset point is its own node.
- Hashes: `stageB_check/Y_check/sha256_Y.txt` (104 lines).

**The dry run of the toy** (`toy_form/dry1/`, 14:47 to 16:20, exit 1; no run of the
gate; its numbers are known from now on). Ten of the eleven pass items are met. Not
met: test 1(a) at the 30 km node.
- *Test 1(a)* (the ratio at R = 1, 2, 4, 8, 16 R_E; bracket 1.7 to 2.3; on the
  directions read). The rows of e1 and of the carried term are the same to ten
  digits.

  | node | directions in the set | ratio | |
  |---|---|---|---|
  | 20 km | 13, 19, 25, 27, 29 | 1.938, 1.984, 1.995, 1.998, 1.999 | met |
  | 30 km | 6, 9, 12, 13, 14 | 1.379, 1.826, 1.861, 1.828, 1.995 | not at R_E |
  | 40 km (reported) | 1, 4, 7, 8, 9 | 2.709, 3.540, 0.957, 1.198, 1.943 | |

  Without the restriction to the directions read (reported): e1 at 30 km gives
  1.809, 1.826, 1.861, 1.828, 1.995 on 149 to 173 directions.
- *Test 1(b):* met at 20 and 30 km (at 30 km 6.3e-7 against 7.3e-6 for e1 and
  6.7e-6 against 1.1e-5 for the carried term).
- *Test 2:* met. T(A) at most 1.1e-17 at 4 km (through the clause 1e-10); T(B) at
  most 9.6e-14; at 150 km T(A0) 3.3 to 5.6 against T(A) at most 1.5e-14.
- *Test 3:* met. M(B) at most 3.3e-14 on both sets, both grids, the three nodes.
- *Test 4:* met. 22 of 22 of Λ in the cut; |A0 − A| / |e1| 9.6% and 14.8%; N(A)
  1.90% and 3.05% against N(A0) 7.65% and 11.79%. Reported at 40 km on the
  directions read: N(A) 5.35% above N(A0) 2.23%.
- *Test 5* (no limit; D quadratic): (B) 1.2e-4, 1.7e-4, 4.4e-3 at 20, 30, 40 km,
  falling by 4.00 per doubling of the length; (A) 1.1e-4, 8.5e-4, 1.8e-2, by 3.5
  to 4.2.
- *Test 6:* 1.5e-15 and 2.1e-15 (limit 1e-14).
- *Test 7:* met. 5.92% at the base, 0.47% at twice the radius, 0.50% at half the
  interaction length (factors 12.6 and 11.8 against 5).
- *Test 8:* met in the reading entered below. 2.0011 and 2.0018 (1.9 to 2.1); the
  check in the plane at 0.0.

**What (A) alone leaves** (reported by the dry run, no limit; of |e1|, the largest
over the set; fine grid).

  | node, set | decay 4 km | 8 km | 16 km |
  |---|---|---|---|
  | 20 km, the directions read | 0.15% | 0.66% | 5.36% |
  | 30 km, the directions read | 0.89% | 4.63% | 10.93% |
  | 40 km, the directions read | 31.3% | 21.3% | 12.5% |
  | 20 km, the whole cut | 0.47% | 0.66% | 5.36% |
  | 30 km, the whole cut | 5.92% | 4.63% | 10.93% |
  | 40 km, the whole cut | 83.6% | 72.0% | 57.0% |

- (B) is at 0.000% in every one of these.
- At 40 km the agent expected about 2% (0.7% to 5%) for (A) on the directions
  read. Measured: 31%, at a direction that descends by 13.5°.
- At 8 and 16 km the entry of 2026-12-03 13:45 and the text of (a3) quote 2.45%
  and 4.15% at 30 km: the manager's reading of the files of order W, with the cut
  of the base run held. The dry run takes the cut at each decay length and finds
  4.63% and 10.93% (4.88% and 11.44% with the variant Fd). The sets differ. Which
  holds for the directions read is asked in order Z. Until then the larger numbers
  are the ones quoted.

**The agent's points on the limits** (hand-back).
1. Test 1(a) at 30 km is not met, and "This is not a fault of the toy's
   construction". For a linear D the form (B) is e1 itself. So on the directions
   read the carried term is e1, and the test reads how e1 scales with the radius
   on six directions that descend by 11.5° to 14.5°. The agent's reading: e1 holds
   there a part from the chains near the tangent, whose weight goes as e^−τ and
   not as a power of 1 / R. The manager has not checked that reading. Checked: the
   two rows are the same, so the item says nothing on the form.
2. Tests 2(a), 2(b), 3(a), 3(b) and test 1 for the carried term are met by
   construction for a linear D: (B) is exact in the plane. The gate's text says so
   (they "measure the code and the grids").
3. Test 8: below.
4. The agent's monitor of the guard did not count the pool's workers: its last
   line reads 6 core-s. The dry run was in practice not guarded. The time files
   give 2.34 core-h against 4: the guard was not reached. Order Z says how the
   monitor counts.
- Two expectations of the plan were wrong: 1.8 to 2.0 for test 1(a) at 30 km, and
  the 2% at 40 km.

**Test 8: one reading entered before the run** (the gate's provision: "the agent
says so with the reason, and the manager enters the change before the run").
- The text of the test: "the member at the exact crossing Y_b of the line through
  Y + ξ". The text of (B) defines Y_b in the convention "in": for a line that
  ascends at the node, its other crossing. The pairs of test 8 hold both signs of
  Ω·r̂.
- The reading: in test 8, Y_b is the crossing nearest Y + ξ, for both signs.
  Reason: (A) is the projection along Ω onto the tangent plane at Y. It is the
  first order of the change to the near crossing and of nothing else. With the far
  crossing the pairs that ascend would be at order one, by construction.
- The agent wrote it in `PLAN_Y1.md` (point 4, 14:43:34) before the first run of
  the new code (14:44:14). The dry run's numbers in this reading: 2.0011 and
  2.0018. The limits of the test are not changed.

**Test 1(a) at 30 km: not changed by the manager; to the PI before the run.**
- The gate's provision does not apply: the agent states that the reason is not one
  of the toy's construction. A change now would be a change of a limit with the
  numbers known. The entry of 2026-12-03 13:05 holds: "that goes to the PI with
  these numbers. The manager does not set it."
- What the item reads. The restriction to the directions read was written by the
  manager without a run. On it the item tests the scaling of e1 at the smallest
  radius, on six directions, and not the form. Test 1(b), the flat limit, is met
  at 30 km.
- The two ways:
  1. *Run as registered.* By the dry run the gate then fails on that one item and
     stands as failed (rule 2). The PI says, with the numbers, whether the item is
     taken as a known property of the test (as G1.1 was taken as a known limit),
     so that the design of (B) goes on.
  2. *The PI changes the item before the run*, the dry run's numbers quoted (for
     instance read from 2 R_E on: 1.826, 1.861, 1.828, 1.995). A limit set with
     the numbers known shows less.
- The manager's recommendation: the first. The record stays plain: ten items met,
  one not, the reason stated.
- The gate is not run before the PI has answered. Nothing waits on the run (about
  2.3 core-h, 1.5 h); order Z does not need it.

**What the dry run says on stage 2** (the manager's reading; no gate).
- The code of the forms is right where it can be checked: (B) is e1 to 1e-14 for a
  linear D; (A) is the first order out of the plane (test 8); the rotation counts
  (test 4).
- (A) alone, in the column, is not enough at the high nodes and at long decay
  lengths, on the directions that a detector reads. The toy's kernel is not the
  solver's: the sizes are orders, no more.
- (B) closes it in the toy. For a linear D that is by construction. For a
  quadratic D what is left is of second order (test 5).
- So stage 2 needs (B) on the directions read in the solver, or a showing in the
  cells that (A) alone is within the 0.5% of G2.4(c). Neither has a design or a
  cost yet: that is order Z1. This adds risk to stage 2, and the PI is told so.

**What the gates' scripts need in "in"** (the agent's lines).
- G2.13(a) and G2.4(c): a loader for the layout of `b10_in` and `b11_in`, and the
  solves of the extra modes; new files (order Z2). Step 1 is `b10_in` with the
  step 1 of `b11_in` (36 altitudes); half the step and the offsets are in
  `b11_in`.
- G2.14 "with the k modes": the lattice "out" holds no coefficient on the extra
  modes, and none was ordered. What the reading of 2026-12-03 09:15 needs is asked
  in order Z3.

**Order Z (to the solver agent; written before its work).**
- *Z2 first: the scripts "in", and previews at k = 5.*
  - New files only: a loader for the layouts of `b10_in` and `b11_in`, and the
    scripts of G2.13(a) and of G2.4(c) in the convention "in" at a given k (the 26
    registered vectors and the first k extra modes), with tests. The scheme's
    reading of the lattice (cubic), the bilinear beside it. They take k and an
    output directory, refuse to overwrite, and write the exact command.
  - Previews at k = 5 into the new directory `stageB/preview_in_k05/`, under the
    rule of the entry of 2026-12-03 05:45: the word "preview" in every file name
    and first line; nothing in `gates/`; no run of a gate. No gate text and no
    limit is changed on a preview. A preview outside a gate's limit goes to the PI
    with the numbers.
  - For each: the largest value and its cell, the count of cells above the limit,
    the pattern over rows and bands; for (c1) both pairs of directions and the
    vertical.
  - The commands are given so that the manager runs the same scripts at k = 10
    when block 2 has ended.
  - Which script is a gate's is entered before that gate runs, not here.
  - Guard: 2 core-h; memory 6 GB in all; one run at a time.
- *Z1 then: a note on (B) in the solver,* `stageB/STAGE2_B_DESIGN.md`, at most 150
  lines. No code of the solver.
  1. What the solver would carry: where the line integral of the exact crossing
     enters (file and line), for which species and energies, what "first
     generation" is with the real kernels, what stays (A) in the column.
  2. The band of chains on which (B) is carried: a setting. Which gate of the
     solver would show it.
  3. A sizing in the cells [e]: from the preview of (c1) in "in" (what stage 1
     leaves, by cell), the emission share by altitude
     (`stageA/emis/emis_profile.npz`) and the toy's numbers by node and decay
     length. Would (A) alone be within the 0.5% of G2.4(c) in every cell? Where
     not? The weakest link of the estimate is named.
  4. The cost [e]: core-h per solve and in all, memory, any lattice beyond the
     three of `b11_in`.
  5. What it leaves: the later generations in the directions not read; the muon;
     the curvature of D.
  6. The pilot sized again in "in": which solves, which orders, the cost [e], what
     it would show.
  7. The weakest point of the design, in the agent's own words.
  - The two sets of numbers at 8 and 16 km (2.45% and 4.15% from order W, 4.63%
    and 10.93% from the dry run): which sets they are, and which holds for the
    directions read. From the files; no run.
  - A small measurement without a rule is allowed on the committed toy (a new
    script, into the new directory `stageB/stage2/toy_form/z1/`): (A) and e1 on
    the directions read at nodes between 30 and 50 km, if point 3 needs them. The
    expectation is written first, its hour taken from the file system. Guard:
    1 core-h.
- *Z3: G2.14 "with the 26 registered vectors and the k modes, in both
  conventions"* (entry of 2026-12-03 09:15). What the registered script computes;
  what that reading lacks; whether `b10_in/lattice_k_table_*` serves; the cost [e]
  of what is missing. Ten lines. Nothing is built.
- *The monitor of a guard* counts every descendant of the run (the pool's
  workers). The hand-back shows its last line beside the sum of the time files. A
  guard is a stop.
- *Hand-back:* `WP_SOLVER_REPORT_Z.md`, at most 120 lines.
- *Limits,* as for order Y: no boundary solve; no table built; no existing file
  changed (a driver is running); `gates/g2_15a3.py` is not run by the agent;
  everything timed with `/usr/bin/time -v`; nothing written in `c2/solver/gates/`;
  nothing overwritten; no commit; closed material and the memory directory stay
  closed; this file only through the copies. Cores 4 to 7 and 8 to 19, at most 12
  at a time.
- `family.offset_point` stays as it is (a driver is running).

**Decisions.**
1. Order Y is in. Its four files are committed unchanged; its data and its report
   are read-only.
2. Test 8 is read with the near crossing. Entered before the run. Its limits
   stand.
3. Test 1(a) at 30 km is not changed by the manager. It goes to the PI with the
   two ways and the recommendation. G2.15(a3) is not run before the PI has
   answered.
4. No limit of any gate is set by the manager on the dry run's numbers.
5. Order Z is released: scripts and previews "in", a note, a small measurement. No
   solve.
6. Not released, as before: any solver code and any solve of stage 2; what stage 2
   needs beyond the three lattices; the pilot; vectors 26 and beyond; two solves
   at a time.

**Compute.** Order Y: 2.338 core-h (Y1, guard 4) and 18.487 core-h (Y2, guard 26),
20.82 core-h in all, outside the ceiling of the extra modes, as told to the PI. The
manager's checks: about 10 core-s. Guards of order Z: 2 and 1 core-h. The restart
of block 2: mode 7 running since 18:03:56 (guard 14.4 core-h for modes 7 to 10);
the 4.43 core-h of mode 6 are entered with the block. The ceilings of the entry of
2026-12-03 09:15 stand.

Stage B stands at 207.30 core-h, thirty-six solves (the restart of block 2 running).

**2026-12-04, 20:10. Order Z handed back and checked: the scripts "in" of G2.13(a)
and G2.4(c) with their previews at k = 5; the preview of G2.4(c1) is outside its
limit north–south and up–down, as it was in the tables' convention, and goes to the
PI with the numbers; the design note of stage 2 with its cost; a small measurement
of the toy at 45 and 50 km; what G2.14 needs. No gate run, no solve; nothing of
stage 2 is released.**

**The hand-back** (19:55; `WP_SOLVER_REPORT_Z.md`, 117 lines, sha256
bb0db2bbe83c72dd…; read-only from now on). No gate run, no solve, no table, no
lattice, no commit by the agent, no existing file changed, nothing written in
`gates/`.
- Five new files in `tools/cascade3d/gates/`, committed unchanged with this entry:
  `lattice_in.py` (117 lines, 03812b98336c0775…),
  `g2_13a_in.py` (162 lines, 77382a883e07ef9f…),
  `g2_4c_in.py` (198 lines, 88513d4161a8d01d…),
  `test_gates_in.py` (74 lines, c0f02d3f636370d4…),
  `z1_high_nodes.py` (88 lines, 73713ecfe89ac9df…).
- `stageB/preview_in_k05/`: the two previews (`G2.13a_in_k05_preview.md`
  1e6a777e1af71e7f…, `G2.4c_in_k05_preview.md` 71eb5a20968c1037…) with their
  `.json`, logs and time files, and the monitor `guard_run.zsh`
  (d4b67132b2145cc0…). Read-only.
- `stageB/STAGE2_B_DESIGN.md` (89 lines, b3a5a7b36d7f026d…). Read-only.
- `stageB/stage2/toy_form_z1/`: the expectation (338c1f80473637d0…, file system
  18:45:46) and the measurement (`z1_high_nodes.json`, 569b4f5d95a43ac9…,
  19:50:32). Read-only. The order named `toy_form/z1/`; `toy_form/` is read-only,
  so the agent took a new directory beside it. Accepted.
- Compute (the manager's sums of the time files): Z2 3996.6 core-s = 1.110 core-h
  against the guard of 2; Z1 1062.3 core-s = 0.295 core-h against the guard of 1.
  The monitor now counts every descendant: its last lines read 341 s and 3649 s
  beside the 344.0 and 3651.3 core-s of the time files. Largest memory 5.22 GB
  (limit 6; the monitor reads every 10 s and saw 4.0 GB).

**The manager's checks.**
- `git status` at 3b4b3ae: the five new files and nothing else. `lattice_interp.py`,
  `assemble_coef.py`, `family.py`, `solver3d.py`, `gates/g2_14k.py`,
  `gates/g2_15a3.py` and `stage2_toy_form.py` have the hashes of their entries. No
  `gates/G2.15a3/` exists: the gate has not been run.
- The five scripts read in full.
  - The loader: step 1 is `b10_in` (the 12 coarse altitudes) with the step 1 of
    `b11_in` (24 altitudes); it refuses a point twice and a gap. The columns are
    the 26 registered vectors and the first k extra modes.
  - The cells come through the committed `lattice_interp.py` and
    `assemble_coef.py`, with the inputs of `gates/g2_14k.py`: the unmoved cells at
    k = 5 are the C(5) of the reading of k.
  - (c1): the half-difference of opposite moves, as in the text. Below the ground
    (312 points, all of them moves down) the rule "slope" of the entry of
    2026-12-03 08:05: the linear continuation to the full 25 km (checked by hand).
  - The limits in the scripts are those of the texts: 0.05% (G2.13(a)), 0.5%
    (c1), 0.1% (c2). Both refuse to overwrite; with `--preview` they refuse
    `gates/`.
- The tests, run by the manager: 5 passed (1.1 core-s). They test the loader (the
  shapes, the values of `b10_in` bit for bit, the refusals). No test reaches the
  cells.
- The `.json` of the previews: k = 5, n = 31, the solves `vec_00` to `vec_25` and
  `extra_01` to `extra_05`; the numbers are those of the `.md`.
- Two remarks on the scripts.
  1. Without `--preview` they write the numbers and no PASS or FAIL. By rule 3
     they are not yet the script of a gate. The verdict line is ordered before
     the gates run.
  2. The altitudes of the offset lattice are matched to step 1 by the nearest
     altitude, with no assertion. They are the 12 coarse ones, so nothing is wrong
     today. An assertion is ordered with the verdict line.
- Hashes: `stageB_check/Z_check/sha256_Z.txt` (26 lines).

**The previews "in" at k = 5** (n = 31: the 26 registered vectors and the extra
modes 1 to 5; no run of a gate; the scheme's reading of the lattice; the largest
|ΔK| / K over the 4800 cells).

  | item | limit | "in", n = 31 | cells above | tables, n = 7 |
  |---|---|---|---|---|
  | G2.13(a), half the step | 0.05% | 0.0089% at [0, 3, 0, 5] | 0 | 0.0047% |
  | G2.4(c1) east–west | 0.5% | 0.146% at [0, 2, 0, 1] | 0 | 0.196% |
  | G2.4(c1) north–south | 0.5% | 1.719% at [0, 2, 1, 3] | 2347 | 1.739% (2363) |
  | G2.4(c1) up–down | 0.5% | 1.096% at [0, 0, 0, 0] | 195 | 1.118% (253) |
  | the vertical node alone, up–down | reported | 0.551% at [0, 2, 7, 0] | 10 | |
  | G2.4(c2), layers halved | 0.1% | 0.024% at [2, 0, 0, 0] | 0 | 0.021% |
  | G2.4(c3), 40 against 50 km | reported | 0.053% at [0, 0, 0, 0] | | 0.087% |

  The last column: the previews of the entries of 2026-12-03 08:05 and 08:50, in
  the tables' convention, on the first block.
- North–south: every row is outside (1.11% to 1.72%). By band: 1.59, 1.68, 1.72,
  1.66, 1.52, 1.29, 0.98, 0.65, 0.38, 0.17%. The four species alike (1.62% to
  1.72%).
- Up–down: largest at band 0, row 0. By band: 1.10, 0.97, 0.77, 0.54, 0.36, 0.25,
  0.19, 0.11, 0.05, 0.01%.
- Single moves: north 1.729%, south 1.709%, up 1.096%, down 1.095%, east 0.158%,
  west 0.150%. Half-sums: 0.016%, 0.019%, 0.080%. The moves are linear at 25 km.
  On the held-out members the half-differences double with L (12.5, 25, 50 km; rms
  per entry: north–south 0.023, 0.045, 0.091; up–down 0.028, 0.056, 0.107).
- The same from the family "in", without the offset lattice: 0.126%, 1.715% (2347
  cells), 1.096% (669 cells).
- The bilinear reading beside it: G2.13(a) 0.081% in 84 cells; (c1) 0.143%,
  1.717%, 1.087%; (c2) 0.023%.
- The held-out members (reported with G2.13(a); rms of the difference per entry).
  Without offset: 1.5e-4 read on step 1, 3.4e-4 on half the step (which holds the
  12 coarse altitudes only). With an offset, read at the node without offset:
  3.9e-3. Read on the offset lattice at their own place: at most 3.4e-4 (72
  members).

**The manager's reading of the previews** (no gate).
- The step of the lattice (G2.13(a)) and the spacing of the layers (c2) are inside
  their limits in "in", by factors 5.6 and 4.2, in the scheme's reading. The
  bilinear reading would be outside G2.13(a), as in the tables' convention; it is
  not the scheme's (entry of 2026-12-03 08:05).
- (c1) is outside its limit north–south (by 3.4, in 2347 of the 4800 cells) and
  up–down (by 2.2, in 195 cells). The cells and the sizes are those of the tables'
  convention at n = 7. Neither the convention "in" nor 24 more vectors change it:
  it is what the attachment at the node leaves, at first order in the move. The
  entry of 2026-12-03 11:10 expected it ("Stage 2 is likely to be needed").
- By the rule on previews (entry of 2026-12-03 05:45) this goes to the PI with
  these numbers. No text and no limit is changed. The gate is not run on a
  preview. Run as it stands, (c1) would fail, and its text sends that to the PI
  with the gradient source as the next step: that is stage 2.
- The vertical node alone is a reported item. At 0.55% in 10 cells (band 2, row 7)
  the move up and down of that one node passes 0.5% by itself.

**The design note of stage 2** (`STAGE2_B_DESIGN.md`; the agent's statements; [e]
marks an estimate; no code).
1. *(A), the column part.* Per vector and per component of the gradient (east,
   north): a tangent solve f_g whose value at the top is the gradient of the
   coefficient turned into the column (Pᵀ∇u_j), and a solve H with the source
   −Ω·f_g on the chain scan. "A source input in the tangent solve does not exist
   today: it would be the new code." In the cells, beside the sum of stage 1: the
   sum over layers, vectors and components of ∂u_j at the node times H. The
   gradients come from the offset lattice "in".
2. *(B), on the directions read.* A line integral along the cell's line of sight
   of what the uncollided primaries make at their first interaction, each with the
   member at its exact crossing. Only (B) − (A) is added, on a band of chains
   (near the horizontal at the node, and ascending there). The width of the band
   is a setting. A gate of the solver would show it (the band doubled moves no
   cell by more than 0.1% of K), registered before the code.
3. *A sizing in the cells [e].* From the preview of (c1): at most 0.069% of K per
   km. With the toy's lever (6.6 km at the 20 km node, 13 km at 30 km) stage 1 is
   wrong by 0.35% to 1.0% of K in a cell. Of that, (A) alone leaves on the
   directions read 0.15%, 0.89%, 31%, 81%, 118% at 20, 30, 40, 45, 50 km (decay
   4 km). The emission share of the most exposed cell (ν_μ, horizontal, band 7) is
   0.07 below 20 km, 0.44 at 20 to 30, 0.35 at 30 to 40, 0.11 at 40 to 50, 0.04
   above. So (A) alone would leave 0.05% to 0.16% of K against 0.5%: "probably
   within the limit in every cell, by a factor of 3–10, not shown". With a lever
   of 25 km: 0.27%. The weakest link named: the toy has one generation and a wide
   angular law; then the lever.
4. *Cost [e].* (A): two solves f_g and one solve H per vector, each about one
   solve of stage 1: about 10.5 core-h per vector, about 330 core-h for 31
   vectors. Memory as the solves of stage 1. (B): below 1 core-h. No lattice
   beyond `b11_in`. A cut at fewer vectors would be a setting with its own gate.
5. *What it leaves.* The later generations in the directions not read (the toy has
   one generation and cannot size them; judged in the cells). The muon (a long
   decay: 5% to 12% of the error of stage 1 at 20 to 40 km). The curvature of D
   (second order).
6. *The pilot in "in".* Vector 0 at all orders: f_g (east, north) and H, about
   10.5 core-h, and the line integrals of (B), below 0.1: about 11 core-h [e]. A
   second vector adds 10.5. It would show the size of (A) in the cells against
   what stage 1 leaves, and the step from (A) to (A) + (B) against 0.5%.
7. *The weakest point, in the agent's words:* double counting. Stage 1 attaches
   again at every layer along the line of sight, so part of the toy's error is
   already removed in the solver. "H must then be the response restricted to each
   layer, with the lever measured from that layer's node. Otherwise (A) and (B)
   count what the attachment carries a second time. The toy cannot test that: it
   has one node." A gate of the solver must compare the cells with H against the
   cells with the attachment moved (G2.4(c1)), for one vector.

**The manager's reading of the note** (no gate).
- The arithmetic of point 3 is right: 0.44 × 0.5% + 0.35 × 10% + 0.11 × 70% +
  0.04 × 118% = 0.16. It is a product of three numbers taken from the toy or
  estimated (the lever, what (A) leaves by altitude, the share): an order of
  magnitude and no showing. The showing is in the cells: the pilot.
- One point is not clear from the note. The sum in the cells has an H for each
  component, and the cost counts one solve H per vector. If H needs a solve per
  component, the cost is 14 core-h per vector and about 430 for 31. Asked in the
  next order.
- The toy and the estimate point two ways. On the directions read at the high
  nodes the toy says that (A) alone is not enough (the entry of 18:30, and the
  measurement below). The estimate says that the cells may not see it, because
  little of the emission comes from there. Whether (B) is needed in the solver is
  therefore decided in the cells, on the pilot's numbers. (B) − (A) costs little
  once (A) exists.
- The cost is new. Stage 2 for all 31 vectors is about 330 core-h [e] (430 if H is
  per component): more than all of stage B so far, and 5 to 6.5 days with one
  solve at a time (up to 8.5 if H is per component). The entry of 2026-12-03
  11:00 named a pilot of about 23 core-h for four vectors at three orders; the
  note's pilot is one vector at all orders for about 11.
- The content of the pilot is fixed when it is released. The addendum entered on
  2026-12-03 11:00 (tables' convention, n = 7) put the vertical part of the
  response in the registered vectors 3 and 2 and the horizontal part in vectors 0
  and 1. If that holds in "in", vector 0 alone shows the horizontal part only; two
  vectors (0 and 3) are about 21 core-h [e].
- The double counting (point 7) is the largest risk of the design. It needs its
  gate in the solver, registered before the code exists, as the toys had theirs.

**The small measurement of Z1** (the committed toy, unchanged; nodes at 45 and
50 km; no rule; the expectation is of 18:45:46, the run of 19:45:50 to 19:50:32).

  | node, decay | directions | (A) leaves, of e1 | (B) | e1 / field | left / field |
  |---|---|---|---|---|---|
  | 45 km, 4 km | 14 | 80.6% | 2e-14 | 3.4% | 1.8% |
  | 45 km, 16 km | 24 | 52.7% | 2e-14 | 7.1% | 1.4% |
  | 50 km, 4 km | 44 | 117.8% | 2e-14 | 5.2% | 3.7% |
  | 50 km, 16 km | 40 | 108.3% | 2e-14 | 8.2% | 3.2% |

  (Directions: those read, in the cut of each configuration. The largest over the
  set in every column.)
- Expected by the agent: 40% to 90% at 4 km and 15% to 40% at 16 km. Measured
  above that at 50 km, and at 45 km for 16 km.
- At 50 km (A) alone is worse than no term on these directions. The variants (A0)
  and Fd give the same within 2.1 points (80.9% and 81.1%; 117.9% and 118.5%): up
  there the column gradient corrects next to nothing. (B) is exact, by
  construction for a linear D.

**The two sets of numbers at 8 and 16 km** (the 30 km node; asked in order Z; from
the files, no run).
- 2.45% and 4.15%: the variant Fd over |e1| on the directions read in the cut of
  the base run (decay 4 km), held at 8 and 16 km (the manager's reading of the
  files of order W).
- 4.63% and 10.93%: (A) over |e1| on the directions read in each configuration's
  own cut (Fd there: 4.88% and 11.44%).
- Both are on directions read. They differ by the cut alone: at a longer decay
  length e1 grows, the cut takes more directions, and those have the larger
  ratios. Neither carries a limit.
- Relative to the field: 0.05% and 0.12% on the held cut. For the larger set the
  files do not hold it.
- The larger numbers stay the ones quoted: they are in the convention of the gate.

**G2.14 with the k modes** (Z3; the reading of the entry of 2026-12-03 09:15).
- The registered script takes the cells with branch 0 read on the lattice "in" and
  branch 1 on the lattice "out", against the tables' convention, with the
  registered vectors.
- The agent: for 26 + k it lacks a lattice "out" with coefficients on the extra
  modes (about 1.1 core-h [e]) and a script for the layout of `b10_in`. `b10_in`
  serves the tables' side and branch 0.
- The manager's check (`stageB_check/Z_check/look_branch1_all.*`): branch 1 of the
  stored response by layer is zero in every entry of the 132 tangent files of the
  33 solves that exist (vectors 0 to 25, extra modes 1 to 7). The entry of
  2026-12-03 08:50 found it on the first block and gave the reason: the lines that
  the cells read descend all the way.
- So the lattice "out" has no weight in the cells, and it is not built. The script
  of G2.14 at 26 + k asserts that branch 1 is zero in every file it reads; if it
  is not, the script stops. The measure and the rule of G2.14 are unchanged.

**What goes to the PI.**
1. The preview of (c1) in "in": 1.72% north–south and 1.10% up–down against 0.5%,
   as before the change of convention. Stage 1 alone does not meet (c1).
2. Stage 2 by the note: new code in the solver; about 10.5 core-h per vector [e],
   about 330 for all 31; a pilot of about 11 to 21. The estimate that (A) alone
   would do in the cells is not shown.
3. Still with the PI: test 1(a) at 30 km of G2.15(a3) (entry of 18:30). The gate
   is not run before the answer.
4. The manager's recommendation, for the PI's word:
   - the pilot and nothing beyond it: the source input in the tangent solve behind
     a code gate registered before the code exists, with the gate on the double
     counting; vector 0 at all orders, and vector 3 if the sizing of 2026-12-03
     11:00 holds in "in"; about 11 to 21 core-h [e] (14 to 28 if H is per
     component) and the tests of the code;
   - its solves after G2.15(a3) has been run and after the reading of k (one solve
     at a time; entry of 2026-12-03 11:00);
   - the full set of solves is sized on the pilot's numbers (how many vectors need
     the term, whether (B) is needed) and goes to the PI then.
5. The PI's own option stays as named in the entries of 2026-12-03 06:50 and
   08:50: to take a fail of (c1) as a known limit of stage 1 and go on without
   stage 2. The manager does not choose it (rule 2).

**Decisions.**
1. Order Z is in. Its five files are committed unchanged; its data, its note and
   its report are read-only. The directory `toy_form_z1/` is accepted.
2. The preview of G2.4(c1) in "in" is outside its limit and goes to the PI with
   the numbers. No text and no limit is changed.
3. The two scripts are not yet the scripts of their gates. The verdict line, the
   assertion on the altitudes and a script of G2.14 at 26 + k are ordered before
   those gates run, with the next larger order (one resume of the agent). Which
   script is a gate's is entered before that gate runs.
4. No lattice "out" with the extra modes is built.
5. The manager runs the two preview scripts at k = 10 when block 2 has ended: into
   the new directory `stageB/preview_in_k10/`, one at a time, timed.
6. The note is a design and a sizing. Nothing in it is the result of a gate. No
   limit is set on its numbers.
7. Not released by this entry: any solver code of stage 2; any solve of stage 2;
   the pilot. The cost of stage 2 is told to the PI with this entry, before any of
   it is spent. G2.15(a3) stays unrun until the PI has answered on test 1(a).
8. Not released, as before: vectors 26 and beyond; two solves at a time; any
   table.

**Compute.** Order Z: 1.110 core-h (Z2, guard 2) and 0.295 core-h (Z1, guard 1),
1.41 core-h in all. The manager's checks: about 9 core-s. The restart of block 2:
mode 7 ended at 19:45 with 14 956.5 core-s = 4.155 core-h (largest memory
19.80 GB); mode 8 is running since 19:45:29. Both are entered with the block, as
the 4.43 core-h of mode 6. If everything named so far were used, with stage 2 for
all 31 vectors, stage B would end near 650 core-h [e] against the plan's 118 to
276. The ceilings of the entry of 2026-12-03 09:15 stand, and nothing of stage 2
is spent without the PI.

Stage B stands at 208.71 core-h, thirty-six solves (the restart of block 2 running).

**2026-12-04, 23:45. The restart of block 2 stopped on its cost guard before the
second process of mode 10 (exit 5); modes 7 to 9 entered with their checks and
compute; mode 10 is completed with the guard set anew from today's measured cost,
entered here before it is used; no limit of a gate changed, the ceiling of the
extra modes unchanged.**

**The stop.**
- 23:37:15: the driver stopped before process b2 of mode 10: "extra_10 b2: 13.6438
  core-h used + 0.84 would pass 14.4: stop" (exit 5). The entry of 17:40 named this
  as possible.
- Complete: modes 7, 8 and 9 (four tangent files each). Of mode 10: process b1 (5
  of its 17 tangents).
- The driver's checks (`checks_2811384.jsonl`, 26 lines): all met. The primal is
  bit for bit that of `caps_G29/level1` in all 13 processes; the layers sum to the
  whole within 1.1e-15.
- The locks are released. `extra_07/` to `extra_09/`, the checks file, the log and
  the note of the restart are read-only. Hashes:
  `stageB_check/E2_result/sha256_E2_part2.txt` (47 lines).

**Compute of the restart** (the time files).

  | mode | core-s | core-h | largest memory |
  |---|---|---|---|
  | 7 | 14 956.5 | 4.155 | 19.80 GB |
  | 8 | 14 915.9 | 4.143 | 19.78 GB |
  | 9 | 14 935.3 | 4.149 | 19.77 GB |
  | 10, b1 alone | 4 310.1 | 1.197 | 19.78 GB |

  In all 49 117.8 core-s = 13.644 core-h against the guard of 14.4. With mode 6
  (4.428) block 2 stands at 18.07 core-h against the 18 named, and 12 of the 17
  tangents of mode 10 are open.

**The cause.** No fault of the solve. A process costs more core-seconds today than
on the idle node of block 1: b1 1.20 core-h against 0.93 (31 min of wall against
24), b2 to b4 0.98 each against 0.78 (23 min against 18). A mode is 4.15 core-h
against 3.27. Since about 14:50 a job of another project of the same account takes
9 to 12 cores of the node; the manager does not touch it. The guard of 3.6 per
mode is 1.1 times the cost on the idle node.

**Decision: mode 10 is completed, with a guard entered here before it is used.**
1. The three open processes of mode 10 (b2, b3, b4) run with the same code (the
   export of 9075ac0), on the same cores, one at a time, with the same checks.
   Expected: 3 × 0.98 = 2.94 core-h [e], about 70 min.
2. The guard: 4.6 core-h for mode 10, b1 included. That is 1.1 times today's
   measured cost of a mode, the margin that the 3.6 had on the idle node. A guard
   is a stop: if it stops again, nothing further runs without a new entry.
3. The driver. The committed `run_block_extra_in2.sh` (bfc7648df742b3b7…,
   unchanged) holds the 3.6 as a constant and counts the time files of the named
   mode, b1 included. With mode 10 named alone it would stop again before b4 (3.16
   + 0.84 against 3.6). The manager uses a copy that reads the guard per mode from
   the environment and differs in nothing else:
   `stageB_check/E2_result/run_block_extra_in2_guard.zsh` (519169e67fca8032…),
   with the difference in `run_block_extra_in2_guard.diff` (two lines: the guard,
   and the line that prints it). The copy holds no code of the solver and none of
   a gate. Its dry run for mode 10: `dryrun_mode10_completion.log` (the input has
   its hash; nothing started). In the run a finished file is skipped and checked
   again, so b1 is kept. A driver with the guard as an option goes into the next
   order to the agent.
4. Block 2 then stands at about 21.0 core-h [e] (about 21.5 if mode 10 comes to
   its guard), against the 18 named and the 18.83 of the entry of 17:40.
5. The ceiling of 108 core-h for the extra modes stands. Used with mode 10
   complete: about 37.4. At today's cost a block is about 20.7 core-h, and the 108
   hold five blocks and a part of the sixth (16.36 + 21.0 + 4 × 20.7 = 120).
   Nothing is raised here. If the reading reaches block 6 on a node loaded like
   this, that goes to the PI with the numbers before the block starts.
6. Why the manager goes on without waiting. The stop is one of cost, by 15%, from
   the load of the node. The solve is sound by all its checks. The PI's word of
   2026-12-02 (evening; point 3 of its reading) leaves the ceiling of a step to
   the manager, with a report after every result. The reading of k at block 2 and
   the previews at k = 10 wait on these 12 tangents. The PI is told with this
   entry and can stop the run at any time.

**Not changed.** The reading of k, its blocks and its limit. The limit of every
gate. One solve at a time. Block 3 does not start before block 2 has been read
and the PI has been told.

**After mode 10.** The files of the block read-only and hashed; the reading of k
at block 2 once, on the committed script; the two previews "in" at k = 10 (entry
of 20:10, decision 5); the entry; the PI told; then block 3.

Stage B stands at 208.71 core-h, thirty-six solves (mode 10 of block 2 being completed).

**2026-12-05, 01:00. The second block of extra modes has ended (modes 6 to 10,
convention "in"); the reading of k for G2.14 at block 2: block 2 is within 0.1%,
and the reading does not end (block 1 was not); the third block (modes 11 to 15)
starts with this entry, its guard entered here; the registered vectors 26 to 30
and two solves at a time weighed again; the previews "in" at k = 10 running.**

**The block.** Three runs of the driver on the export of 9075ac0, cores 0 to 3:
- 2026-12-04 13:58:25, modes 6 to 10: stopped at 17:37:00 on its memory check
  after mode 6 (exit 3; entry of 17:40).
- 18:03:56, modes 7 to 10: stopped at 23:37:15 on its cost guard after process b1
  of mode 10 (exit 5; entry of 23:45).
- 23:46:46, mode 10, with the copy of the driver and the guard of the entry of
  23:45: b1 found, checked again and kept; b2, b3, b4 run; exit 0 at 00:55:56.
  Mode 10: 14 885.5 core-s = 4.135 core-h against its guard of 4.6.
- 5 modes, 20 processes, every one exit 0. 42 checks (`checks_2511255.jsonl`,
  `checks_2811384.jsonl`, `checks_3163155.jsonl`), all ok: the primal bit for bit
  in all 20; control (i) at 1.1e-15 at most.
- Compute: 75 634.8 core-s = 21.01 core-h, against the 18 named when the reading
  was registered. Largest memory 19.81 GB. The cause of the excess is the load of
  the node (entry of 23:45).
- Read-only from now on: `stageB/solves_in/extra_06` to `extra_10`, the three
  checks files, the three logs and their notes. Hashes in
  `stageB_check/E2_result/sha256_E2_part1.txt`, `_part2.txt` and `_part3.txt`.

**The reading of k, block 2** (`gates/G2.14/G2.14_k_b02.md` f3c3a4546f40f15f…,
`.json` c66e9e3ce31648e6…, read-only; `gates/g2_14k.py` 5bb17086f0533f2b… at HEAD
e7b45b9, run once by the manager on cores 4 to 7; 224.5 core-s, 4.5 GB).

| block | modes | largest move of a cell | cell | cells above 0.1% |
|---|---|---|---|---|
| 1 | 1 to 5 | 1.54% of K | [0, 4, 1, 11] | 2993 of 4800 |
| 2 | 6 to 10 | 0.080% of K | [0, 4, 1, 0] | 0 |

- The single modes 6 to 10: 0.071%, 0.032%, 0.066%, 0.060%, 0.076%, at rms
  coefficients 0.094, 0.125, 0.104, 0.035, 0.067. None moves a cell by more than
  0.1%.
- By the registered rule the reading does not end here: block 2 is within 0.1%,
  block 1 is not. It ends at block 3, with k = 15, if block 3 is within 0.1%. The
  ceiling stays 6 blocks.
- The manager's expectation of 13:55 for this block was 0.1% to 0.3%. It came
  out below that.
- Reported without a rule, as registered:
  - "in" against the tables' convention with the same modes (the measure of
    G2.14): 1.65% at [0, 6, 0, 5]; 199 cells above 0.5% (at block 1: 1.60%, 188
    cells). This is not the run of G2.14: that gate is run once, at the k that
    the reading fixes. Its 0.5% stands beside the number.
  - the pattern of block 2: largest per band 0.041%, 0.057%, 0.067%, 0.077%,
    0.080%, 0.068%, 0.074%, 0.072%, 0.053%, 0.028%; per row from 0.080% (row 1)
    to 0.003% (row 9).
  - the estimate of the tail [e]: 1.70% per unit of rms coefficient (mode 9)
    times 0.172 rms outside the solved basis = 0.29% (at block 1: 0.39%). It
    takes the worst mode's move per unit for everything not yet solved; it is no
    bound.
- The manager's expectation for block 3, written before it runs [e]: the rms
  outside the basis goes from 0.172 to 0.158 with modes 11 to 15 (order U), so
  these modes hold about 0.07 together. Modes 6 to 10 held 0.20 and moved the
  cells by 0.080%, that is 0.4% per unit; the worst single mode stands at 1.7%
  per unit. That gives 0.03% to 0.12% for block 3: probably within 0.1%, not
  sure.

**The registered vectors 26 to 30, weighed again** (the PI's word of 2026-12-04:
not before two blocks of extra modes are read; none released).
- With 10 extra modes "in" stays 1.65% away from the tables' convention, in 199
  cells above the 0.5% of G2.14. By these numbers G2.14, at its run, makes "in"
  the setting. That decides nothing before the gate is run.
- In "in" the sequence is the 26 registered vectors followed by the extra modes
  (entry of 2026-12-03 09:15). The vectors 26 to 30 serve the test of G2.12 at 31
  in the tables' convention and nothing in "in".
- They would cost about 21 core-h and 8.5 h of the one solve at a time, which
  the extra modes need.
- The manager: they are not solved. It is weighed again only if G2.14, at its
  run, leaves the tables' convention as the setting. This goes to the PI; none
  of them is solved without the PI's word.

**Two solves at a time, weighed again** (entry of 2026-12-03 11:35).
- With the batches of the driver two solves need 37 to 40 GB against the 35 of
  the project. With batches of 3 they would need about 27 GB (sizing of order U,
  [e]) and a driver that does not exist, with a check that the result does not
  depend on the batch (not run).
- The gain is 1.25 to 1.5 on the clock [e]: about 2 to 3 h for a block.
- One solve at a time stays for block 3. If the reading goes beyond block 3, a
  driver with batches of 3 is ordered with the next order to the agent.

**What follows.**
- The third block (modes 11 to 15) starts with this entry, after the message to
  the PI has gone: the copy of the driver of the entry of 23:45
  (`run_block_extra_in2_guard.zsh`, 519169e67fca8032…) with `--commit 9075ac0
  --cores 0-3 11 12 13 14 15`. Its dry run: `E2_result/dryrun_block3.log` (the
  five inputs have their hashes; nothing started).
- The guard of block 3, entered before its start: 4.6 core-h per mode, 23 for the
  block (1.1 times today's measured cost of a mode). On an idle node the block
  costs about 16.4 and the guard is not reached. A guard is a stop. About 8.5 h
  on the node as it is.
- No stop criterion is met; the PI can stop the block at any time. Then
  `gates/g2_14k.py --blocks 3` by the manager, once, and the PI is told.
- The previews "in" at k = 10 (entry of 2026-12-04 20:10, decision 5) started at
  01:01 in the new directory `stageB/preview_in_k10/`, one at a time on one
  core. Their numbers are entered when they have ended.
- Not released, as before: any solver code and any solve of stage 2; the pilot;
  vectors 26 and beyond; any table. The gate (a3) stays unrun until the PI has
  answered on its test 1(a).

**Compute.** The second block of extra modes: 21.01 core-h. The reading of block
2: 0.06 core-h. Used of the ceiling of the extra modes (6 blocks, 108 core-h):
37.37. With block 3 at today's cost: about 58.

Stage B stands at 229.78 core-h, forty-one solves (block 3 of extra modes running).

**2026-12-05, 02:20. The previews "in" at k = 10 (n = 36) have ended: the numbers
of k = 5 again, with five more modes; (c1) stays outside its limit and is with the
PI; no gate run, no solve started by this entry.**

**The runs.** The committed scripts `gates/g2_13a_in.py` (77382a883e07ef9f…) and
`gates/g2_4c_in.py` (88513d4161a8d01d…) with `--k 10 --preview`, by the manager,
one at a time on one core, into the new directory `stageB/preview_in_k10/`
(read-only; `G2.13a_in_k10_preview.md` da9066309caa094e…,
`G2.4c_in_k10_preview.md` af1daabfc60c3878…; hashes in
`stageB_check/E2_result/sha256_preview_k10.txt`). Both exit 0. A preview is no
run of a gate and gives no verdict.

| item (cubic reading) | k = 5 | k = 10 | limit |
|---|---|---|---|
| G2.13(a), half the step | 0.0089% | 0.0088% at [0, 3, 0, 5] | 0.05% |
| (c1) east–west | 0.146% | 0.154% at [0, 2, 0, 1] | 0.5% |
| (c1) north–south | 1.719%, 2347 cells | 1.720% at [0, 2, 1, 3], 2349 cells | 0.5% |
| (c1) up–down | 1.096%, 195 cells | 1.096% at [0, 0, 0, 0], 189 cells | 0.5% |
| vertical node alone | 0.551%, 10 cells | 0.547% at [0, 2, 6, 0], 10 cells | 0.5% |
| (c2) layer spacing halved | 0.024% | 0.027% at [0, 5, 0, 4] | 0.1% |
| (c3) 40 km against 50 km | 0.053% | 0.052% at [0, 0, 0, 0] | reported |

- In the bilinear reading G2.13(a) stands at 0.081% in 85 cells above 0.05% (at
  k = 5: 0.081%, 84 cells). The scheme's reading is the cubic one (entry of
  2026-12-03 08:05).
- The half-sums of (c1): 0.016%, 0.018%, 0.041%. The moves stay linear.
- The held-out members on the offset lattice at their own place: rms difference
  at most 5.4e-4 (at k = 5: 3.4e-4). Reported; no limit.

**The manager's reading.** Five more modes move none of these numbers by more
than 0.01 of a percentage point. What (c1) shows does not come from the number
of modes; it is a property of the attachment. (c1) is outside its limit north–
south and up–down, as at k = 5, and that is with the PI since the entry of
2026-12-04 20:10 (rule on previews). No text and no limit is changed. G2.13(a)
and (c2) are inside their limits by factors of 5.7 and 3.8; that is no pass:
the gates run once, at the k that the reading fixes, on the scripts entered for
them.

**Compute.** The two previews: 4 847.6 core-s = 1.35 core-h (0.13 and 1.22);
largest memory 6.0 GB. The node is loaded; at k = 5 they took 1.11.

Stage B stands at 231.13 core-h, forty-one solves (block 3 of extra modes running).

**2026-12-05, 08:00. The third block of extra modes has ended (modes 11 to 15,
convention "in"); the reading of k for G2.14 ends at block 3 by its rule: k = 15;
no further extra mode is solved; what the gates at 26 + 15 need, and order AA for
their scripts (no solve, no gate run); n and the members of G2.13(b) for "in"
entered before anything of it is computed.**

**The block.** The copy of the driver (entry of 2026-12-04 23:45) on the export of
9075ac0, cores 0 to 3, modes 11 to 15, guard 4.6 core-h per mode.
- Started 01:04:03 on HEAD 601f7c5; exit 0 at 07:55:47. 5 modes, 20 processes,
  every one exit 0.
- 40 checks (`checks_3242316.jsonl`, 2b2bef075f711f84…), all ok: the primal bit
  for bit in all 20; control (i) at 1.3e-15 at most.
- Compute: 62 705.6 core-s = 17.42 core-h, against the guard of 23 (18 named when
  the reading was registered). By mode: 4.27, 3.32, 3.28, 3.28, 3.27. From about
  03:00 the node was free of the load of the other projects (available memory 45
  to 55 GB) and a mode cost what it costs on an idle node. Wall 6 h 52 min.
  Largest memory 19.85 GB.
- Read-only from now on: `stageB/solves_in/extra_11` to `extra_15`, the checks
  file, the log and its note (`logs/run_block_extra_in_b3_20261205.*`). Hashes in
  `stageB_check/E3_result/sha256_E3_solves.txt`.

**The reading of k, block 3** (`gates/G2.14/G2.14_k_b03.md` 32e602a847537cb5…,
`.json` 46af67a0842c07bd…, read-only; `gates/g2_14k.py` 5bb17086f0533f2b… at HEAD
ca18a2e, run once by the manager on cores 4 to 7; 205.9 core-s, 5.1 GB).

| block | modes | largest move of a cell | cell | cells above 0.1% |
|---|---|---|---|---|
| 1 | 1 to 5 | 1.54% of K | [0, 4, 1, 11] | 2993 of 4800 |
| 2 | 6 to 10 | 0.080% of K | [0, 4, 1, 0] | 0 |
| 3 | 11 to 15 | 0.054% of K | [0, 3, 0, 3] | 0 |

- The single modes 11 to 15: 0.015%, 0.013%, 0.021%, 0.022%, 0.022%, at rms
  coefficients 0.028, 0.028, 0.029, 0.031, 0.038.
- **By the registered rule the reading ends at block 3: blocks 2 and 3 each move
  no cell by more than 0.1% of K. k = 15. Every solved mode stays in the basis.**
  No further extra mode is solved; blocks 4 to 6 are not run.
- The manager's expectation of 01:00 for this block was 0.03% to 0.12%.
- Reported without a rule, as registered:
  - "in" against the tables' convention with the same modes (the measure of
    G2.14): 1.66% at [0, 6, 0, 5]; 195 cells above 0.5% (at block 2: 1.65%, 199
    cells). This is not the run of G2.14.
  - the pattern of block 3: largest per band 0.028%, 0.037%, 0.047%, 0.054%,
    0.048%, 0.044%, 0.035%, 0.028%, 0.023%, 0.014%; per row 0.054% (row 0),
    0.035%, 0.028%, 0.016%, then 0.011% to 0.012%.
  - the estimate of the tail [e]: 1.70% per unit of rms coefficient (mode 9)
    times 0.158 rms outside the solved basis = 0.27% (at block 2: 0.29%). It is
    no bound.

**The manager's reading of the tail** (no rule; it changes nothing registered).
- The rule has ended the reading. It does not bound what the modes beyond 15
  hold: the blocks moved the cells by 1.54%, 0.080% and 0.054%, and the last
  step is a factor of 1.5 only.
- If later blocks fell by that factor and added up in one cell, the modes
  beyond 15 would move it by about 0.11% [e]. The modes of block 3 moved 0.45%
  to 0.73% per unit of rms coefficient; with the 0.158 outside the basis taken
  as one mode that is 0.07% to 0.12% [e]. With the worst mode of all (mode 9)
  it is the 0.27% above.
- So what stays outside the basis is of the order of the 0.1% of G2.12, and it
  is not shown to be below it. The registered test of it is G2.13(b): three
  residual solves of held-out members, 0.1% with the residual attached as the
  scheme attaches the member. The estimate goes to the PI with this result, as
  registered.

**As the measure of G2.12 for "in"** (entry of 2026-12-03 09:15). The partial
sums at n = 41 against 36 differ by 0.054% at most, those at 36 against 31 by
0.080%: both within 0.1%. If G2.14, at its run, makes "in" the setting, this is
the measure of G2.12 for that setting, at n = 41. No verdict is entered before
G2.14 has run. The verdict is then written by a script of its own (rule 3;
order AA).

**The extra modes are closed at 15.** Used: 16.36 + 21.01 + 17.42 = 54.79 core-h
of the ceiling of 108. The registered vectors 26 to 30: as weighed at 01:00, not
solved; none released.

**Branch 1 in all solves** (the manager's check,
`stageB_check/E3_result/look_branch1_41.*`): branch 1 of the stored response by
layer is zero in every entry of the 164 tangent files of the 41 solves (vectors
0 to 25, extra modes 1 to 15). The script of G2.14 at 26 + 15 asserts it again in
every file it reads (entry of 2026-12-04 20:10).

**What follows** (the order of the entries of 2026-12-03 08:50 and 09:15).
1. G2.14 runs once, with the 26 registered vectors and the 15 extra modes, on a
   script that order AA writes. Its measure and its rule are unchanged.
2. If G2.14 makes "in" the setting (rule 4), the gates of the setting run once
   each at n = 41, in this order: G2.12 for "in"; G2.13(a); G2.4(c); G2.13(b).
   Which script is a gate's is entered before that gate runs.
3. G2.4(c): the previews at k = 5 and k = 10 put (c1) outside its limit. The gate
   is run all the same, once, and reported as it comes out (rule 2). Its text
   sends a fail of (c1) to the PI; the question of stage 2 is with the PI since
   2026-12-04 20:10.
4. If G2.14 leaves the tables' convention as the setting: nothing of point 2
   runs, and it goes to the PI with the numbers.

**n and the members of G2.13(b) for "in"** (the entry of 2026-12-04 14:35 left
them open, to be entered before G2.13 runs). Entered now, before anything of it
is computed:
- n = 41: the 26 registered vectors followed by the 15 extra modes.
- The members: the 228 held-out members in the convention "in", in their stored
  order (the family "in" of `stageB/b8_g214/`, the split of the scheme). The
  residual of a member is the member "in" minus its projection on the 41
  vectors, with the projection that gives the scheme its coefficients.
- The first member: the one whose residual has the largest entry in absolute
  value. The two others: from the other 227 in their stored order with
  `numpy.random.default_rng(20261202).choice(227, 2, replace=False)`, as
  registered.
- Each residual is solved as one boundary with the layered output. The pass line
  is that of the PI's word of 2026-12-04: 0.1% with the residual attached as the
  scheme attaches the member, 0.5% attached at all layers alike.
- Where the files do not determine the stored order, the projection or the
  measure of "largest entry", the agent says so before an input is built, and the
  manager enters the reading first.
- Cost: three solves, about 10 core-h [e] and about 4 h on an idle node, one at a
  time, with a guard entered before the start. They have been part of G2.13
  since its registration.

**Order AA** (to the agent that wrote the scripts; one resume; no solve, no run
of a gate, no table, no lattice; nothing of stage 2; guard 3 core-h).
- AA1. The script of G2.14 at 26 + k: the cells attached by branch against the
  tables' convention, with the 26 registered vectors and the k extra modes; the
  assertion on branch 1 in every file read; the registered text quoted; the
  outcome by the registered rule; one result file in `gates/G2.14/`. Its test:
  the measure of the reading at k = 10 and k = 15 is found again.
- AA2. The script of G2.12 for "in" at n = 26 + k: the partial sums at n − 10,
  n − 5 and n in the scheme's reading, the bilinear one beside it; the text of
  G2.12 quoted; PASS or FAIL. Its test: the block moves of the reading are found
  again.
- AA3. The gate form of the two scripts of order Z: the verdict by item when it
  is no preview; the assertion that the altitudes of the offset lattice are those
  of the step 1 it is matched to. Its test: the numbers of the previews at
  k = 10 are found again.
- AA4. For G2.13(b) by the rule above: the three residual inputs at n = 41
  (built; which members come out is reported); a driver for the three solves
  with the guard as an option and the checks of the block driver (dry run
  only); the script that evaluates (b) with its pass line (not run).
- A changed line of a committed file is named in the hand-back with its reason.
  The manager checks, commits, enters which script is which gate's, and runs
  the gates.

**Not released, as before.** Any solver code and any solve of stage 2; the pilot;
vectors 26 and beyond; any table. The gate (a3) stays unrun until the PI has
answered on its test 1(a).

**What goes to the PI.** The reading has ended: k = 15, 41 vectors in all. The
tail by the estimates: 0.1% to 0.3% of K [e], not bounded, tested by G2.13(b).
The extra modes cost 54.79 of the 108 core-h named. Next: the scripts, G2.14 and
the gates of the setting, three residual solves. The two answers still awaited
(test 1(a) of the gate (a3); stage 2).

**Compute.** The third block of extra modes: 17.42 core-h. The reading of block
3: 0.06 core-h. The check of branch 1: 5 core-s.

Stage B stands at 248.61 core-h, forty-six solves (no solve running).

**2026-12-05, 09:15. Order AA has come back, is checked and entered: its files are
committed as they came back; which script is each gate's, with its arguments,
entered before any of them runs; two tests of the order narrowed before it was
sent; for G2.13(b) in the convention "in": what the files determined, the one
reading left to the manager (the denominator), the three members as they came out
and the guard of the three solves; what a fail in the sequence holds; no gate run
and no solve started by this entry.**

**Order AA** (`WP_SOLVER_REPORT_AA.md`, 119 lines, d1de349fb0e727ec…, read-only;
back at about 09:05). No solve, no run of a gate, no table, no lattice; nothing
written in `gates/`; nothing of stage 2.
- New files in `tools/cascade3d/gates/`:
  - `g2_14_in.py` (94946db26aff399e…): G2.14 at 26 + k;
  - `g2_12_in.py` (5a0df4575ec62238…): G2.12 for "in" at n = 26 + k;
  - `g2_13b_in.py` (8135fecd0c1cd77e…): the inputs and the evaluation of
    G2.13(b) for "in";
  - `run_g2_13b_in.sh` (0f5c2df01d1a18ad…): the driver of its three solves;
  - `test_aa.py` (b4076a07ee675e0b…, 8 tests) and `aa_compare.py`
    (1907f133e32f43ae…, the comparison of result files that the tests use).
- Two files of order Z changed, as the order asked, to give them the gate form:
  `g2_13a_in.py` (77382a883e07ef9f… to 71d8d78131928138…) and `g2_4c_in.py`
  (88513d4161a8d01d… to 99f87d8e5515b4c5…). The changed lines:
  - `--outdir` is optional; without it the result goes to `gates/G2.13a_in/`
    and `gates/G2.4c_in/`; `--preview` still needs `--outdir` and still
    refuses `gates/`;
  - without `--preview` the result carries PASS or FAIL by the gate's limits,
    and the exit is 1 on a fail;
  - `g2_4c_in.py` stops if the altitudes of the offset lattice are not those
    it reads on the lattice of step 1, within 1e-6 km. Today they are equal
    (difference 0.0). The loader gives the six directions one altitude array,
    so the check holds for all six.
  - Nothing else: every number of the manager's previews at k = 10 is found
    again with the changed files (158 and 1437 values, difference 0.0).
- All eight are committed as they came back (e1666ea).
- Compute: 4007.7 core-s = 1.11 core-h against the guard of 3; largest memory
  about 6 GB.

**Two tests narrowed in the order as it was sent.** The entry of 08:00 named as
tests "the measure of the reading at k = 10 and k = 15 is found again" (AA1) and
"the block moves of the reading are found again" (AA2).
- A run at k = 15 or at n = 41 is the run of the gate itself. That run is the
  manager's, once, after the scripts are entered.
- So the order as sent took the tests at k = 5 and k = 10 (AA1) and at n = 36
  (AA2), as previews into `stageB/aa/`. Nothing at k = 15 or at n = 41 has been
  computed with these scripts.
- Their results:
  - G2.14 at 26 + 5 and at 26 + 10: 1.6013% and 1.6511%, equal to "in against
    the tables" of the reading at blocks 1 and 2 in all 32 values (difference
    0.0); branch 1 zero in the 124 and 144 files read;
  - G2.12 for "in" at n = 36: 1.5423% (26 to 31) and 0.0803% (31 to 36), equal
    to blocks 1 and 2 of the reading.
- The preview at n = 36 is outside the limit of G2.12, as it must be: its first
  step is the 1.54% of block 1, on record since 2026-12-04 13:55. n = 36 is not
  the n of the gate. The G2.14 numbers are those the reading reported without a
  rule; the PI has them.

**The manager's check** (`stageB_check/AA_check/`; 22.6 core-s).
- The eight hashes are the report's. `git status` held these files and nothing
  else.
- The six new files and the changed lines read in full.
- The tests run again by the manager: 13 passed (`test_aa.py` 8,
  `test_gates_in.py` 5).
- The test numbers above found again from the files (`spot_check.log`).
- The three members of G2.13(b) computed again by a script of the manager that
  does not use the agent's (`members_check.py`): the same three members; their
  residuals and coefficients equal to those of the input files (difference
  0.0); the coefficients of the 228 equal to those of the loader of order Z
  (3.6e-14).
- Read-only and hashed (`sha256_AA.txt`): the report, `stageB/aa/`,
  `caps_G213b_in/n41/inputs/`.

**Which script is each gate's.** Entered before any of them runs. Each is run
once, by the manager, from the repository at the commit of this entry, on core 4,
with `OMP_NUM_THREADS=1`, under `/usr/bin/time -v`. The result files are made
read-only and hashed. The scripts are in `tools/cascade3d/gates/`, the results in
`gates/` of the solver's directory.

| gate | script | arguments | result |
|---|---|---|---|
| G2.14 at 26 + 15 | `g2_14_in.py` 94946db2… | `--k 15` | `G2.14/G2.14_in_k15` |
| G2.12 for "in" | `g2_12_in.py` 5a0df457… | `--n 41` | `G2.12/G2.12_in_n41` |
| G2.13(a) | `g2_13a_in.py` 71d8d781… | `--k 15` | `G2.13a_in/G2.13a_in_k15` |
| G2.4(c) | `g2_4c_in.py` 99f87d8e… | `--k 15 --below slope` | `G2.4c_in/G2.4c_in_k15` |
| G2.13(b) | `g2_13b_in.py` 8135fecd… | `evaluate` | `G2.13b_in/G2.13b_in_n41` |

- G2.14: the script stops with exit 3 and writes nothing if branch 1 is not
  zero in any of the 164 tangent files (entry of 2026-12-04 20:10). The outcome
  is read by the rule of G2.14 on the scheme's reading of the lattice (the
  cubic one, entry of 2026-12-03 08:05); the bilinear one stands beside it.
- G2.12 for "in": the verdict is on the scheme's reading; the bilinear beside.
- G2.4(c): below the ground the rule is "slope" (entry of 2026-12-03 08:05).
  The verdict is by the three pairs of (c1) and by (c2). The vertical node
  alone and (c3) are reported items (entry of 2026-12-04 20:10).
- G2.13(b): the three solves by `run_g2_13b_in.sh` (0f5c2df0…), then the
  evaluation, once.
- Every script quotes its gate's text from the copies, refuses to write a
  result file twice, and writes its command and its own hash into the result.

**G2.13(b) for "in": what the files determined** (AA4; the entry of 08:00 asked
for it before an input is built). The agent found the three points determined by
the files and built the inputs. The manager confirms them: they are those of the
committed scripts of G2.11e and of G2.13(b) in the tables' convention.
- The stored order: the index 0 to 227 of the held-out members in the family
  "in" (`stageB/b8_g214/`). It is the file's order and that of
  `family_b.used_lists()`.
- The projection: the 41 vectors are orthonormal to 8.9e-14; c = V x with
  x = v_0 + m − m(0, 0), the setting; the residual is x − Vᵀ c.
- "Largest entry": the largest absolute entry of the residual in the registered
  vector measure (level 1, entries over B0).
- The carriage to a deficit: as G2.11e (`g2_11e.carry` with the forms of the 41
  vectors, `family_b.mode_deficit`); error 1.3e-15 at most.
- "As the scheme attaches the member": the coarse layer that holds the member's
  altitude (`g2_11e.layer_of_h`), for a member with an offset too.

**The one reading left to the manager: the denominator.** Entered before the
solves. K in |ΔK| / K is that of the state of level 1 (`caps_G29/level1`), as in
G2.11e, in G2.11h and in the script of G2.13(b) of the tables' convention. The
measure of G2.11d, which the gate's text names, has the same form: the response of
the solve over the K of the state without the residual.
- The cells "in" at n = 41 differ from it by 1.7% of K at most, so a value would
  change by 1.7% of itself at most.
- A value within 2% of its limit (0.098% to 0.102% at the own layer; 0.49% to
  0.51% at all layers alike) is reported to the PI as at the limit. The verdict
  is the script's in every case.

**The three members, as they came out** (no solve; `caps_G213b_in/n41/inputs/`,
`inputs.json` d9038db49550b08f…).

| label | index | member (c, φ, h, offset, L) | layer | largest entry | rms |
|---|---|---|---|---|---|
| M | 150 | (0.2, 30°, 35 km, up, 50 km) | 9 | 5.71e-2 | 1.19e-3 |
| R1 | 28 | (0.05, 30°, 35 km, N, 25 km) | 9 | 1.69e-2 | 7.57e-4 |
| R2 | 85 | (0.05, 270°, 15 km, N, 25 km) | 6 | 9.02e-3 | 5.36e-4 |

- Inputs: `M.npz` d29804de61d53526…, `R1.npz` d3eba8b03f96e830…, `R2.npz`
  ef9673f411e63e85… (read-only).
- Over the 228: rms of the residual 5.49e-4 per entry; largest entries: median
  1.16e-2, largest 5.71e-2. M also has the largest rms. The next two largest
  entries are 5.40e-2 and 4.49e-2: the same altitude, offset and L at 270° and
  at 150°.
- 216 of the 228 held-out members carry an offset; the rule takes the members as
  they are stored. All three carry one.

**What a fail in the sequence holds.** Entered before the runs. The order is that
of 08:00: G2.14; then, if "in" becomes the setting, G2.12 for "in", G2.13(a),
G2.4(c), G2.13(b).
- G2.14 leaves the tables' convention: nothing further runs; to the PI.
- G2.12 for "in" fails at n = 41: no n is fixed; nothing further runs; to the PI.
- G2.13(a) fails, or (c2) of G2.4(c) fails: no preview announces either. The
  sequence stops until the PI has answered.
- (c1) of G2.4(c) fails: the previews at k = 5 and k = 10 announce it, and its
  question (stage 2, or the PI's own option) has been with the PI since
  2026-12-04 20:10. It is reported as it comes out (rule 2). It does not hold
  G2.13(b): that gate tests the basis of 41 vectors, which both answers keep.
- The three solves start only after G2.4(c) has come out.

**The three solves of G2.13(b).** Entered before the start; the PI is told before
the start.
- Command: `zsh tools/cascade3d/gates/run_g2_13b_in.sh --guard 14 --cores 0-3`
  with `--commit 9075ac054fcd2551067a504192766fc9d96d85d7`; log
  `logs/run_g2_13b_in_20261205.log` with a note of the start.
- The code is the export of 9075ac0 (`stageB/code_9075ac0/`), the one that
  solved the 41 vectors. The solver's files in the repository are the same by
  hash. No new export is made.
- One process at a time on cores 0 to 3; 12 processes; the driver's checks after
  each (the primal against level 1, control (i)).
- **Guard: 14 core-h for the three.** The driver's estimate is 10.83 (3.61 a
  solve); the modes of block 3 cost 3.27 to 3.32 each on the idle node. The
  driver stops before a process that would pass the guard (exit 5) and below
  28 GB available (exit 3). A stop is a stop: it is entered and told, and
  nothing is restarted with a larger guard before that.
- About 4 h on an idle node; largest memory about 20 GB.

**Not released, as before.** Any solver code and any solve of stage 2; the pilot;
vectors 26 and beyond; any table; a lattice "out" with the extra modes. The gate
(a3) stays unrun until the PI has answered on its test 1(a). The PI's two answers
(test 1(a); stage 2) are still awaited.

**Compute.** Order AA 1.11 core-h (guard 3); the manager's check 0.01 core-h.
Ahead [e]: G2.14 0.14; G2.12 for "in" 0.06; G2.13(a) 0.1; G2.4(c) 0.8; the three
solves 10.8 (guard 14).

Stage B stands at 249.73 core-h, forty-six solves (no solve running).

**2026-12-05, 09:40. G2.14 has run, once, with the 26 registered vectors and the 15
extra modes: a cell moves by more than 0.5%, so the attachment by branch (the
convention "in") is the setting (rule 4) and its modes stay; the change is listed
with its reason; G2.12 for "in" has run, once: PASS at n = 41, which fixes n;
G2.13(a) has run, once: PASS; G2.4(c) is running; no solve started.**

Each gate was run once, by the manager, with the script and the arguments entered
at 09:15, from the repository at the commit of that entry (f9eba3f), on core 4.
Notes, logs and time files: `manager/stageB_check/gates_in/`. No error output.

**G2.14** (`gates/G2.14/G2.14_in_k15.md` 8394b08dd94e4d63…, `.json`
4f39d64c48143cee…; 09:17:55 to 09:25:47; exit 0).
- Outcome, as the script wrote it: "a cell moves by more than 0.5%: the
  attachment by branch becomes the setting (rule 4) and its modes stay".
- By branch against the tables' convention, with the same 41 vectors: 1.663% of
  K at [0, 6, 0, 5], against the 0.5% of the rule. 195 cells are above 0.5%, 940
  above 0.1%. In the bilinear reading 1.656% and 195 cells.
- By row (cos Z from 0 to 1): 1.66, 0.80, 0.34, 0.17, 0.10, 0.065, 0.043, 0.028,
  0.017, 0.008%. The cells above 0.5% are in rows 0 and 1.
- By band: 0.23, 0.38, 0.66, 1.02, 1.37, 1.64, 1.66, 1.35, 0.83, 0.41%. By
  species: 1.66, 1.40, 1.54, 1.58%.
- Branch 1 is zero in all 164 tangent files read (193 397 984 entries), so no
  lattice "out" enters. The script checked it before it wrote.
- The number is the one the reading of k reported without a rule at block 3,
  to the last digit (`gates_in/compare_reading.log`).

**The change of setting (rule 4), listed with its reason.**
- What changes: the tangent chains are attached by branch. For the cells of a
  detector at the ground that is the convention "in" on every segment: a segment
  reads the lattice "in" (the tangent point ahead). Before, a segment read the
  lattice of the tables' convention (the point's own ground position).
- Its reason: G2.14, by its registered rule, and nothing else. No other setting
  changes with it: the layers, the scheme's reading of the lattice (step 1,
  cubic), the level of the boundary term and the kernels are as they were.
- What the setting holds: the 26 registered vectors and the 15 extra modes, 41
  in all ("its modes stay"); the lattices "in" of `stageB/b10_in/` and
  `stageB/b11_in/`.
- What stays on record as it is: G2.12 at n = 26 in the tables' convention, as
  a statement on that convention. The script of G2.13(b) of that convention is
  not run. The registered vectors 26 and beyond are not solved (entry of
  2026-12-05 01:00: weighed again only if G2.14 left the tables' convention).
- The full re-run that rule 4 asks for after a changed setting is not released.
  It stays with the PI, as before (not before the altitude treatment is in).

**G2.12 for "in": PASS at n = 41** (`gates/G2.12/G2.12_in_n41.md`
c3d7070b8103e9e6…, `.json` fa6e18d263475412…; 09:26:31 to 09:29:46; exit 0).

| step | largest change of a cell | cell | cells above 0.1% | limit |
|---|---|---|---|---|
| 36 to 41 (n − 5 to n) | 0.0535% | [0, 3, 0, 3] | 0 | 0.1% |
| 31 to 36 (n − 10 to n − 5) | 0.0803% | [0, 4, 1, 0] | 0 | 0.1% |
| 26 to 31, reported | 1.542% | [0, 4, 1, 11] | 2993 | |

- In the bilinear reading 0.0528% and 0.0801%. The verdict is on the scheme's
  reading.
- The two steps are those of the reading of k at blocks 3 and 2. This is the
  verdict that the entry of 08:00 left to a script of its own.
- **n = 41 is the n that G2.12 fixes for G2.13(b).**
- Single vectors beyond 26, largest change of a cell: 1.4% for the first; 0.27,
  0.37, 0.11, 0.046% for the next four; 0.032 to 0.076% for modes 6 to 10;
  0.013 to 0.022% for modes 11 to 15.
- The manager's reading, unchanged from 08:00: the second step stands at 80% of
  the limit, and the tail beyond 41 is of the order of the limit and is not
  shown to be below it. G2.13(b) is the registered test of it.

**G2.13(a): PASS** (`gates/G2.13a_in/G2.13a_in_k15.md` 88c23b9422d35f16…,
`.json` 946a7a78511a4f19…; 09:29:46 to 09:35:24; exit 0).
- The cells with the lattice of half the step against the scheme's, 41 vectors:
  0.0081% of K at [0, 3, 0, 5], against 0.05%. No cell above. By band at most
  0.0081% (bands 3 and 4); by row at most 0.0081% (row 0); the species alike.
- The previews gave 0.0089% at k = 5 and 0.0088% at k = 10.
- In the bilinear reading 0.079%, 86 cells above 0.05%. It stands beside; the
  scheme's reading is the cubic one (entry of 2026-12-03 08:05).
- Reported with it, the coefficients of the 228 held-out members read from the
  lattice against their own projections (largest rms difference of a member):
  - the 12 without an offset: 1.6e-4 on step 1, 5.9e-4 on half the step;
  - the 216 with an offset, read at the point without offset: 4.0e-3 on step
    1, 3.9e-3 on half the step;
  - the 72 with an offset of 25 km, read on the offset lattice at their own
    place: 6.1e-4 at most, median 3.0e-4.
- The lattice of half the step reads the members without an offset less well
  than step 1 (5.9e-4 against 1.6e-4; 3.4e-4 against 1.5e-4 at k = 5). Its worst
  member is (0.05, 30°, 15 km), that of step 1 (0.2, 270°, 35 km). Not looked
  into further: the item has no rule, and the cells are within the limit.

**G2.4(c)** started at 09:35:24 (`--k 15 --below slope`, core 4; about 50 min).
Its result is entered as it comes out.

**What follows, as entered at 09:15.**
- (c1) of G2.4(c) outside its limit: reported; it does not hold G2.13(b).
- (c2) outside its limit: the sequence stops until the PI has answered.
- Otherwise the PI is told, and the three solves of G2.13(b) start at n = 41
  with the guard of 14 core-h.

**The manager's check.** The three results and their run files are read-only and
hashed (`gates_in/sha256_G2.14_in_k15.txt`, `sha256_G2.12_in_n41.txt`,
`sha256_G2.13a_in_k15.txt`). The chain that started G2.12, G2.13(a) and G2.4(c)
is `gates_in/run_chain.zsh` (a408dd5cb0e5fd07…): one at a time; a fail of either
of the first two stops it.

**Compute.** G2.14 470.6 core-s (0.13 core-h; 7 min 52 s; 6.2 GiB); G2.12 for "in"
194.2 core-s (0.05; 3 min 15 s; 4.9 GiB); G2.13(a) 337.7 core-s (0.09; 5 min
39 s; 4.9 GiB). Together 0.28 core-h.

Stage B stands at 250.01 core-h, forty-six solves (G2.4(c) running; no solve).

**2026-12-05, 10:25. G2.4(c) has run, once, in the setting "in" with the 41
vectors: FAIL, on (c1) north-south and up-down, as its previews announced; (c1)
east-west and (c2) are within; it is entered as it came out and is with the PI;
it does not hold G2.13(b), whose three solves start after this entry, the PI
told first.**

The gate was run once, by the manager, with the script and the arguments entered
at 09:15 (`g2_4c_in.py --k 15 --below slope`), from the repository at the commit
of that entry (f9eba3f), on core 4. Note, log and time file:
`manager/stageB_check/gates_in/`. No error output.

**G2.4(c): FAIL** (`gates/G2.4c_in/G2.4c_in_k15.md` 45f7a0ef5de5a6f0…, `.json`
e247c60e7c4fe79f…; 09:35:24 to 10:22:24; exit 1).

| item | largest \|ΔK\| / K | cell | cells above | limit | |
|---|---|---|---|---|---|
| (c1) east-west | 0.153% | [0, 2, 0, 1] | 0 | 0.5% | within |
| (c1) north-south | 1.722% | [0, 2, 1, 3] | 2349 | 0.5% | NOT within |
| (c1) up-down | 1.097% | [0, 0, 0, 0] | 188 | 0.5% | NOT within |
| (c2) spacing halved | 0.025% | [0, 5, 0, 5] | 0 | 0.1% | within |

- (c1) is the half-difference of opposite moves of every node by 25 km, with the
  rule "slope" below the ground. The verdict is by the three pairs of (c1) and
  by (c2), as entered at 09:15.
- North-south is above the limit in 2349 of the 4800 cells. By row (cos Z from 0
  to 1): 1.70, 1.72, 1.65, 1.60, 1.54, 1.47, 1.39, 1.31, 1.22, 1.11%. By band:
  1.59, 1.68, 1.72, 1.66, 1.53, 1.30, 0.99, 0.66, 0.38, 0.17%.
- Up-down is largest at band 0, row 0. By band: 1.10, 0.97, 0.77, 0.54, 0.35,
  0.25, 0.18, 0.11, 0.049, 0.014%. By row: 1.10, 0.99, 0.86, 0.63, 0.34, 0.26,
  0.32, 0.34, 0.29, 0.17%.
- In the bilinear reading: 0.149%; 1.720% (2349 cells); 1.088% (170 cells);
  (c2) 0.025%. Interpolated from the family: 0.126%; 1.718% (2348 cells); 1.014%
  (613 cells).

**Reported items (no rule).**
- The vertical node alone (up-down at s = 0, a part of the up-down pair): 0.546%
  at [0, 2, 6, 0]; 9 cells above 0.5%, in rows 6 and 7.
- (c3), h_max 40 km against 50 km: 0.0515% at [0, 0, 0, 0].
- Single moves against the unmoved cells: east 0.159%, west 0.147%, north
  1.732%, south 1.711%, up 1.097%, down 1.096%.
- Half-sums: 0.016% (east-west), 0.018% (north-south), 0.033% (up-down). The
  moves are close to linear.
- Held-out members, rms of the half-differences of the coefficients at 12.5, 25
  and 50 km: north-south 0.020, 0.039, 0.079; up-down 0.025, 0.051, 0.096;
  east-west 0.006, 0.012, 0.022. Linear in L.

**Against the previews.** The extra modes do not move it: the fail is not one of
the basis.

| item | k = 5 | k = 10 | the gate, k = 15 |
|---|---|---|---|
| (c1) east-west | 0.146% | 0.154% | 0.153% |
| (c1) north-south | 1.719% | 1.720% | 1.722% |
| (c1) up-down | 1.096% | 1.096% | 1.097% |
| the vertical node alone | 0.551% | 0.547% | 0.546% |
| (c2) | 0.0236% | 0.0266% | 0.0252% |
| (c3) | 0.0526% | 0.0515% | 0.0515% |

**What the fail holds (rule 2).**
- The gate is reported as failed. No text and no limit is changed. It is not
  run again.
- Its text: "Fail of (c1) or (c2): to the PI. The gradient source of the design
  note would be the next step. It is not in the plan and not released." The
  question has been with the PI since 2026-12-04 20:10: the second stage (the
  manager recommends its pilot only, about 11 to 21 core-h [e]), or the PI's
  own option, to take the fail of (c1) as a known limit of stage 1. The manager
  does not choose the second (entry of 2026-12-03 06:50).
- The manager's reading of the number: a cell follows the place of the
  attachment by at most 0.069% of K per km (north-south, 1.72% over 25 km).
  Stage 1 attaches each layer at one node and does not carry that slope.
  East-west is about ten times smaller.
- (c2) is within its limit, so the sequence goes on (entry of 09:15). The fail
  of (c1) does not hold G2.13(b): that gate tests the basis of 41 vectors,
  which both answers keep.

**The three solves of G2.13(b), n = 41.** They start after this entry is
committed and the PI has been told, as entered at 09:15 and with nothing
changed: `run_g2_13b_in.sh --commit 9075ac0… --guard 14 --cores 0-3`; the log
`logs/run_g2_13b_in_20261205.log` with a note of the start; the code of the
export `stageB/code_9075ac0/`; one process at a time; about 10.8 core-h [e] and
about 4 h; a stop is a stop.
- A dry run of the driver with these arguments, after 09:40: the plan of twelve
  processes as entered, the three inputs with the hashes of `inputs.json`,
  nothing started.
- The node at 10:23: 55 GB available, load 0.35.
- After the driver's exit 0, `g2_13b_in.py evaluate` is run once (core 4).

**Not released, as before.** Any solver code and any solve of the second stage;
its pilot; the registered vectors 26 and beyond; any table; a lattice "out" with
the extra modes; the full re-run that rule 4 asks for after the changed setting.
G2.15(a3) stays unrun until the PI has answered on its test 1(a) at 30 km.

**The manager's check.** The result and its run files are read-only and hashed
(`gates_in/sha256_G2.4c_in_k15.txt`). The numbers of the table above are those
of the result's `.json`; the previews' are those of their own files.

**Compute.** G2.4(c) 2812.9 core-s (0.78 core-h; 47 min 00 s; 6.4 GiB). The
comparison of G2.14 with the reading of k (`gates_in/compare_reading`): 0.03
core-s.

Stage B stands at 250.79 core-h, forty-six solves (no solve running).

**2026-12-05, 14:30. The three solves of G2.13(b) have ended and the gate has run,
once, in the setting "in" at n = 41: PASS, for each of the three members at its
own layer and at all layers alike; it is entered as it came out, with what it
shows and what it does not; every gate at 26 + 15 has now been run once; nothing
further is released.**

**The three solves.** As entered at 09:15 and at 10:25, with nothing changed:
`run_g2_13b_in.sh --commit 9075ac0… --guard 14 --cores 0-3`, started 10:25:40 on
HEAD cdb9e8b after the PI was told, with the code of the export
`stageB/code_9075ac0/`.
- Driver exit 0 at 14:17:24. Twelve processes (M, R1, R2; four each), one at a
  time, every one exit 0, none restarted. No lock left.
- 24 checks (`caps_G213b_in/n41/checks_3811822.jsonl`), all ok: the primal bit
  for bit in all 12; the layers sum to the whole within 1.2e-15 in all 12.
- Compute: 35 453.8 core-s = 9.85 core-h, against the guard of 14 and the
  estimate of 10.8. By member: 3.283 (M), 3.280 (R1), 3.284 (R2). Wall 3 h 52
  min. Largest memory 19.84 GB (the first process of each member; 17.1 GB the
  others). 55 GB available at the start and at the end.
- Read-only from now on: the three directories, the checks file, the log and
  its note (`logs/run_g2_13b_in_20261205.*`). Hashes in
  `stageB_check/gates_in/sha256_G2.13b_in_solves.txt`. The solves are not run
  again.

**G2.13(b): PASS** (`gates/G2.13b_in/G2.13b_in_n41.md` e60630e38959ad19…, `.json`
86b3a0691847074c…; `g2_13b_in.py evaluate`, script 8135fecd0c1cd77e…, run once
by the manager on core 4 from HEAD cdb9e8b, at which the gates' scripts are
those of the entry of 09:15; 14:18:07 to 14:18:25; exit 0; no error output).

| member | measure | largest \|ΔK\| / K | cell (species, band, row, az) | limit | |
|---|---|---|---|---|---|
| M | its own layer (9) | 0.0398% | nue, 4, 0, 4 | 0.1% | within |
| M | all layers alike | 0.1636% | nue, 4, 1, 3 | 0.5% | within |
| R1 | its own layer (9) | 0.0466% | antinumu, 5, 0, 1 | 0.1% | within |
| R1 | all layers alike | 0.2671% | nue, 5, 0, 1 | 0.5% | within |
| R2 | its own layer (6) | 0.0242% | nue, 2, 4, 2 | 0.1% | within |
| R2 | all layers alike | 0.0995% | nue, 3, 1, 3 | 0.5% | within |

- The members, as entered at 09:15 (c, φ, h km, offset, L km): M, the largest
  residual entry of the 228, (0.2, 30, 35, up, 50), worst entry 5.7e-02, rms
  1.19e-03; R1, (0.05, 30, 35, N, 25), 1.7e-02, 7.6e-04; R2, (0.05, 270, 15, N,
  25), 9.0e-03, 5.4e-04.
- The pass line is that of the PI's word of 2026-12-04 (entry of 14:35): 0.1%
  with the residual attached as the scheme attaches the member, 0.5% attached
  at all layers alike. K is that of the state of level 1 (entry of 09:15).
- No value is within 2% of its limit. The largest own-layer value is 47% of its
  limit, the largest all-layers value 53% of its limit.
- The verdict is the script's.

**Reported items (no rule).**
- With the pass line as first registered (0.1% in both measures) the gate would
  not have passed: at all layers alike, 92 cells (M) and 204 cells (R1) are
  above 0.1%; R2 has none. The line was replaced before any run of G2.13, with
  its reason (the scheme never puts one member on all layers at once; G2.11e's
  0.125% was known then).
- The rms over the cells: 0.004%, 0.005%, 0.007% at the own layer; 0.031%,
  0.040%, 0.027% at all layers alike.
- The largest \|ΔK\| / K of every single layer, in % of K (layers 0 to 11; the
  edges are 0, 1, 2, 4, 6, 10, 14, 20, 26, 34, 42, 50 km and above):

| | 0 to 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|
| M | ≤ 0.002 | 0.007 | 0.012 | 0.035 | 0.051 | 0.042 | 0.040 | 0.032 | 0.009 |
| R1 | ≤ 0.005 | 0.019 | 0.034 | 0.064 | 0.074 | 0.106 | 0.047 | 0.015 | 0.007 |
| R2 | ≤ 0.002 | 0.004 | 0.010 | 0.024 | 0.034 | 0.032 | 0.014 | 0.005 | 0.003 |

- The parts of the single layers add up to the all-layers value within 6e-08.
- **For R1 the largest single layer is not its own: 0.106% at layer 8 (26 to 34
  km), above 0.1%.** The pass line is on the member's own layer (9, where it is
  0.047%) and on all layers alike, so the verdict stands. It is reported because
  the layers that answer most to a residual are 7 and 8 for all three members.

**What the gate shows, and what it does not.**
- It shows: what the 41 vectors leave of a held-out member moves no cell by more
  than 0.047% of K where the scheme attaches that member, and by no more than
  0.27% if it were attached at all twelve layers at once. Three members: the
  worst of the 228 by its largest residual entry, and two by the registered draw.
- It does not test the own-layer attachment at layers 7 and 8. The manager's
  look after the run (`gates_in/layers_of_members.*`, no rule): the 228 held-out
  members sit at two altitudes, 15 km and 35 km (114 each), so the own layer of
  every one is 6 or 9. Layers 7 and 8 enter this gate through the all-layers
  measure only (0.27% against 0.5%). What tests the number of vectors at every
  layer of the scheme, in the cells of the site, is G2.12 (n - 5 against n:
  0.054%; n - 10 against n - 5: 0.080%; limit 0.1%). That is a test of
  convergence in n, not one against held-out members.
- Three members of 228. A crude scaling by the manager, an estimate [e] and no
  more: the largest rms residual among the members of a layer, times the
  largest answer per unit rms among the three solved at that layer, gives
  0.073% (layer 9) and 0.052% (layer 6). M has the largest rms of the 228 as
  well as the largest entry.
- It says nothing on the place of the attachment: the fail of G2.4(c) on (c1)
  stands as entered at 10:25.

**Where the gates at 26 + 15 stand** (the setting "in", 41 vectors; each run
once).

| gate | outcome | largest value | limit |
|---|---|---|---|
| G2.14 | "in" is the setting (rule 4) | 1.66% | 0.5% |
| G2.12 | PASS | 0.054%; 0.080% | 0.1% |
| G2.13(a) | PASS | 0.008% | 0.05% |
| G2.13(b) | PASS | 0.047% own layer; 0.27% all layers | 0.1%; 0.5% |
| G2.4(c) | FAIL on (c1) | 1.72% north-south; 1.10% up-down | 0.5% |
| G2.4(c), (c2) | within | 0.025% | 0.1% |

- The basis of 41 vectors and the lattice have passed their registered tests.
  The one gate of the setting that failed is G2.4(c) on (c1): stage 1 does not
  carry the slope of a cell with the place of the attachment.
- G2.15(a3) has not been run.

**With the PI; nothing of it is released by this entry.**
- Test 1(a) at the 30 km node of G2.15(a3) (since 2026-12-04 18:30): the gate
  run as registered, known from its dry run to fail on that one item (the
  manager's recommendation), or that item changed before the run.
- The fail of (c1) (since 2026-12-04 20:10, registered at 10:25 today): the
  second stage, of which the manager recommends the pilot only (about 11 to 21
  core-h [e]), or the PI's own option, the fail taken as a known limit of
  stage 1. The manager does not choose the second.
- The full re-run that rule 4 asks for after the changed setting.
- Not released, as before: any solver code and any solve of the second stage;
  its pilot; the registered vectors 26 and beyond; any table; a lattice "out"
  with the extra modes. No solve and no gate is running; the work waits for the
  PI's word.

**The manager's check.** The result and its run files are read-only and hashed
(`gates_in/sha256_G2.13b_in_n41.txt`, with the files of the look). The numbers of
the tables are those of the result's `.json`; the checks and the compute are
those of the checks file and of the time files of the twelve processes.

**Compute.** The three solves 9.85 core-h. The evaluation 16.7 core-s (17 s; 0.5
GB). The look 7.0 core-s.

Stage B stands at 260.65 core-h, forty-nine solves (no solve running).

**2026-12-07, 14:35. The PI's word of today on the open questions, and the
manager's reading of it, entered before anything is run on it: G2.15(a3) is run
once as registered; the pilot of the second stage is released and nothing beyond
it; no solve started by this entry.**

**The PI's word.** On 2026-12-05 14:30 the manager reported G2.13(b) and put
three items to the PI, each with its recommendation. The PI's answer, today
about 14:30, in full: "Keep going".

**The manager's reading.** The word names no item. It is read as: go on, along
the recommendations that were on the table. It is not read as leave to lower a
bar, to change a registered text, or to take the PI's own option on (c1). The PI
is told this reading with this entry and can undo any part of it.
1. *G2.15(a3).* The gate is run once as registered, with test 1(a) at the 30 km
   node unchanged. Its dry run did not meet that one item (entry of 2026-12-04
   18:30), so a FAIL on it is expected. It is reported as it comes out (rule 2).
   The gate's script is `gates/g2_15a3.py` (6d04845c06237b1a…), with the reading
   of test 8 entered on 2026-12-04 18:30. Run by the manager from the repository
   at the commit of this entry: `g2_15a3.py --outdir gates/G2.15a3 --procs 4`,
   cores 4 to 7, timed. The dry run cost 2.34 core-h and 1 h 33 min. The result
   is made read-only and hashed. It is not run again.
2. *The second stage: the pilot and nothing beyond it* (the recommendation of
   2026-12-04 20:10, point 4, unchanged).
   - The source input in the tangent solve is new solver code. Its code gates,
     the gate on the double counting among them, are registered in an entry
     before the code exists. The order to the agent follows that entry.
   - The solves of the pilot: vector 0 at all orders; a second vector only on a
     sizing entered first. One solve at a time. They start after G2.15(a3) has
     come out, whatever its verdict on test 1(a) (that item does not test the
     form, entry of 2026-12-04 18:30), and after the PI has been told.
   - Ceiling of the pilot: 28 core-h for its solves (the upper estimate, if H
     needs a solve per component) and 6 core-h for the code's tests and the
     agent's runs. A guard is a stop. What would go beyond comes to the PI first.
   - The full set of solves of the second stage is not released. It is sized on
     the pilot's numbers and goes to the PI with its cost.
3. *The full re-run that rule 4 asks for after the changed setting* was not
   asked of the PI and is not released.
4. The PI's own option, the fail of (c1) taken as a known limit of stage 1, is
   not taken by this word. The fail of G2.4(c) stands as entered.

**Not released, as before.** The registered vectors 26 and beyond; any table; a
lattice "out" with the extra modes; two solves at a time; the solves of the
second stage beyond the pilot.

**The node, 14:35.** 55 GB available, load 1.2. No solve and no gate running.
The ticket is one of today (renewable until 2026-12-12); a token was taken from
it for this session.

Stage B stands at 260.65 core-h, forty-nine solves (no solve running).

**2026-12-07, 14:40. G2.15(a3) is running, once; G2.16, the code gate of the
source input of the pilot, is registered here before any of its code exists;
what the pilot reports is named, without a rule; order AB is sent after
G2.15(a3) has come out.**

**G2.15(a3).** Started 14:35:32 by the manager on cores 4 to 7 from the commit of
the entry of 14:35 (f4050bd), script 6d04845c06237b1a…, as entered there. Note,
log and time file in `c2/manager/stageB_check/gate_a3/`. No existing file of
`tools/cascade3d/` is changed while it runs.

**Why the items below are identities.** Test 1(a) of G2.15(a3) at 30 km was
registered on an expectation (a bracket on a rate), and the dry run did not
meet it for a reason that is not the code's. The pass items of G2.16 are
therefore identities and closed cases, which measure the code. What the term
is worth in the cells has no known answer open to the agents. It is reported
without a rule and goes to the PI.

**G2.16 The source input of the tangent solve (code gate).** Registered here,
before the code exists. The design is the note of order Z
(`stageB/STAGE2_B_DESIGN.md`, sections 1 and 7): the column part (A).

*What is built.*
- A source in the tangent solve: a term given per chain, segment, species and
  energy bin, added on the chain scan beside what the scan carries today.
- f_g: per vector j and component c (east, north), the tangent solve whose
  top value per chain is the component c of P^T grad u_j.
- H: the response to the source −Ω·f_g^c on the collided species only, kept per
  layer of the scheme as the tangents are kept today.
- The reading in the cells: Σ over layers, vectors and components of
  ∂_c u_j (node of the layer) × H_{j,c,l}(cell), beside the product of stage 1,
  in a new file. `assemble_coef.py` and `lattice_interp.py` are not changed.
- The term is off unless asked for. No setting of the scheme is changed.

*Pass: every item below.*
1. *Off.* With no source asked for, the code as changed gives the stored
   arrays of `stageB/solves/vec_00/tangents_b1.npz` bit for bit (one process,
   five tangents), and the primal bit for bit. Every existing test of
   `tools/cascade3d/` passes, unchanged.
2. *A source of zeros.* Asked for with a source that is zero everywhere: the
   response is zero exactly, and the tangents of item 1 are met within 1e-14
   of their largest entry.
3. *Linear.* The response to 2 S is twice that to S, and the response to
   S1 + S2 the sum of the two, within 1e-12 of the largest entry. S1 and S2
   are named in the test and are not zero on any species the term uses.
4. *Layers.* The responses kept per layer add up to the response of the whole
   column within 1e-12 of the largest entry (the check the solves have today).
5. *A closed case.* With a kernel set that only absorbs (no production, no
   decay) and a source given per segment, the response at the ground on every
   chain is the sum that the test file writes out itself, from the depths of
   the chain's segments and not from the solver's scan functions: within 1e-10.
6. *What the source of H is.* Built from a given f_g, it is −Ω·f_g^c on the
   collided species and zero on the uncollided primary nucleons: exact, on a
   pattern of f_g that the test names.
7. *The lever is taken from the node of each layer* (the double counting, the
   note's section 7). The test that shows it in the code is named by the
   agent in the plan of order AB and entered here before the gate runs.
   Without that entry the gate is not run.
8. *The new solve reproduces itself.* f_g of vector 0, order 0, component
   east, run twice: bit for bit.

*Reported, no rule.* The cost and the peak memory of each kind of solve;
whether H needs one solve per component.

*The rules of the gate.*
- One script, `gates/g2_16.py`, one result file in `gates/G2.16/`, run once by
  the manager after the code is committed unchanged from the hand-back.
- A reading that an item leaves open is entered before the run, never after.
  If item 1 cannot hold because the committed code does not give the stored
  arrays bit for bit from one run to the next, that is shown first with the
  committed code alone and comes to the manager before the code is changed.
- No limit of this gate is set on the pilot's numbers.

**What the pilot reports (a measurement, no rule).** For vector 0, at all
orders, convention "in", with the lattices that exist:
- the term (A) in the cells, in % of K: the largest, by band, by row, by
  species; by layer; each component alone;
- beside it, cell by cell, the half-differences of G2.4(c1) for 25 km (the
  registered result), with what vector 0 alone gives of them;
- H over the tangent of stage 1, layer by layer (a length in km), beside the
  horizontal reach of the layer along the line of sight;
- the layer spacing halved, with the term in: what moves, beside (c2).
None of these has a limit. What they show goes to the PI with the cost of the
full set. Whether the term enters the scheme is not decided by the pilot.

**The double counting cannot be shown by an identity in the cells.** With the
lever taken from the node, a move of the node changes stage 1 and the term by
opposite amounts at first order, whatever the code holds: the sum says
nothing. So it is held at the code (item 7) and looked at in the pilot's
lengths, and it is named to the PI as the weakest point, as the note has it.

**Order AB** (one resume of the solver agent; sent after G2.15(a3) has come
out, so that no existing file changes under it).
- A plan first, one page, with the test of item 7 and with the answer on H per
  component; it stops there if item 7 has no test.
- The code of G2.16 and its tests; `g2_16.py`; the driver of the pilot's
  solves (guard, memory check, restartable, one process at a time, cores 0 to
  3); the script of the pilot's report. Nothing of the gate is run by the
  agent except its dry runs in a new directory.
- `family.offset_point` corrected, with a test.
- Limits: cores 8 to 19; at most 6 core-h, a guard that counts every
  descendant; no solve of the pilot; no table; no lattice; no commit; the
  closed material and the memory directory stay closed; this file only
  through the copies.

**Not released, as before.** The solves of the pilot before G2.15(a3) has come
out, G2.16 has passed and the PI has been told; the full set of the second
stage; the registered vectors 26 and beyond; any table; a lattice "out" with
the extra modes; two solves at a time; the full re-run that rule 4 asks for.

Stage B stands at 260.65 core-h, forty-nine solves (no solve running).

**2026-12-07, 15:05. G2.15(a3) has run, once, as registered: FAIL, on the one
item that its dry run did not meet (test 1(a) at the 30 km node); the other
ten pass items are met; it is entered as it came out; order AB is sent.**

**The run.** By the manager, 14:35:32 to 15:07:46, cores 4 to 7, from HEAD
f4050bd, script 6d04845c06237b1a…, exit 1 (the script's exit on a fail), no
error output. Result `gates/G2.15a3/G2.15a3.md` (0f08c9052a131413…) and `.json`
(386ff347cf463a26…), read-only; run files in `c2/manager/stageB_check/gate_a3/`,
read-only, hashed in `sha256_G2.15a3.txt` there. Not run again.

**The result: FAIL.** Pass items: 3_20 ok, 1_20 ok, 2_20 ok, 3_30 ok, 1_30 NOT
met, 2_30 ok, 3_40 ok, 4 ok, 6 ok, 7_30 ok, 8 ok.
- Not met: test 1(a) at the 30 km node, at R = 1 R_E: the ratio is 1.379
  against the bracket 1.7 to 2.3, on 6 directions (by direction 1.379 to
  1.498), for e1 and for the carried term alike. At 2, 4, 8 and 16 R_E the
  ratios are 1.826, 1.861, 1.828 and 1.995, within the bracket.
- The result file is the dry run's line for line, but for the core-s and the
  command. Every number of the entry of 2026-12-04 18:30 stands.

**What the fail holds (rule 2).** The gate is reported as failed. No text and
no limit is changed, and it is not run again. What the entry of 2026-12-04
18:30 says of the item stands as the manager's reading, not as a result: the
two rows are the same, so the item reads how e1 scales with the radius on six
low directions and says nothing on the form. The agent's account of why is not
checked. The ten items that test the form and the grids are met.
The fail does not hold the pilot (entry of 14:35): the pilot's code is held by
G2.16, whose items are identities.

**Order AB** is sent with this entry, as named at 14:40. No existing file of
`tools/cascade3d/` was changed while the gate ran.

**Compute.** G2.15(a3): 6829.7 + 732.9 = 7562.5 core-s = 2.10 core-h (32 min
of wall time, 0.20 GB).

Stage B stands at 262.75 core-h, forty-nine solves (no solve running).

**2026-12-07, 15:20. Order AB stopped at its plan, by its own stop rule: the
agent finds no test of item 7 of G2.16 that is more than a restatement of the
code; no code was written; the item is not dropped; the cost of the term per
vector is larger than the note's; order AC, a note without code, is sent.**

**A correction.** The entry on G2.15(a3) is headed 15:05. The gate ended at
15:07:46 and the entry was written at 15:08. The commit (839246c) has the time.

**The hand-back.** `WP_SOLVER_REPORT_AB.md` (56 lines, 66f201e3296e9bd1…) and
`stageB/PILOT_PLAN.md` (54 lines, 87b9302f64364ef6…), read-only. Checked: the
working tree is clean, `stageB/pilot/` does not exist, nothing was run.

**What the plan says** (the agent's statements; the manager has read
`layers.py` lines 1 to 20 against the first and not checked the others).
1. *Item 7.* The scheme splits a tangent by the layer of the segment that
   emits on the cell's own line of sight. H kept the same way has its lever
   from the point that emits, not from the node. What it leaves against the
   node is the offset within a layer along the line of sight, at most half a
   layer, which the registered reading does not carry. Four tests weighed;
   each restates the code or is one the entry of 14:40 already set aside.
2. *The cost.* H needs one solve per component. The vertical part of P^T grad u
   needs two more. About 5 solves, 17.5 core-h per vector [e], against the
   note's 10.5; about 95 core-h if the vertical part is taken at the node of
   every layer. Batches of 4 tangents or fewer to stay below 20 GB.
3. *Item 1* is not shown either way: the stored tangents were never run again;
   one case differed at 1e-12 with another number of threads.
4. *Readings the design leaves open:* the lever within a layer; the vertical
   part and the radius where it is taken; the orders m ± 1 that the source of
   H couples; what "collided" is in a field that does not separate the
   uncollided primaries; the angle of the rotation in a column that has no
   horizontal place; the kernel set of item 5.

**The manager's reading.**
- The stop is right. Point 1 makes the double counting smaller than the note
  feared: it is the lever within a layer, not the lever between layers. That
  is a statement of the agent, not a result.
- Item 7 is not dropped and not replaced by a restatement. The PI was told
  that the double counting is held by a test.
- Points 2 and 4 show that the design of the note of order Z is not complete
  for the solver. Five readings decide what the term is. No identity of
  G2.16 as registered would tell a wrong one of them from a right one.
- What would: a known answer for the whole term. With a kernel set of one
  generation, the field at a point for a deficit that varies over the top is
  a double integral along straight lines, which a test can write without the
  solver. The solver with stage 1 and the term is then read against it, as
  the toy is read in G2.15, but in the solver's own geometry and orders. Such
  a test would hold item 7 and the five readings at once. Whether it can be
  built, what in it is exact and in which limit, and its cost, the manager
  cannot say: order AC asks.
- G2.16 is not run and no code is written before its text is settled. A
  changed text is entered before any code exists, with its reason; it is not
  made lighter.

**The cost, to the PI before any of it is spent.** The pilot's ceiling (28
core-h of solves) holds vector 0 at 17.5 core-h [e] and no second vector. The
full set at 41 vectors would be about 720 core-h [e] at 17.5, against the 330
to 430 told on 2026-12-04. Not released, as before.

**Order AC** (one resume; a note, no code of the solver).
- `stageB/STAGE2_SOLVER_NOTE.md`, at most 150 lines: the five readings, each
  with what the term is under it and the reason for the one proposed; the
  known answer of one generation (what is computed without the solver, what
  is exact, in which limit the column part alone must meet it and at what
  order it falls short, the sizes [e], the cost); a proposal for item 7 from
  it, as a text without a limit taken from any number seen; the cost per
  vector again; which vectors and orders a pilot needs at the least.
- One run is allowed: item 1 with the committed code alone (process b1 of
  vector 0 from the export, cores 0 to 3, into a new directory, timed, the
  memory check of the drivers), compared with the stored arrays. About 0.93
  core-h; a guard of 1.5.
- Limits as for order AB otherwise. No existing file changed. No commit.

**Compute.** Order AB: none. Stage B is unchanged.

Stage B stands at 262.75 core-h, forty-nine solves (no solve running).

**2026-12-07, 16:00. Order AC has come back: the stored tangents reproduce bit
for bit; the agent's note fixes five readings of the term and proposes a known
answer for item 7 of G2.16; the cost per vector is larger again. The text of
G2.16 is settled here, before any of its code exists. Order AD (the code) is
sent. No solve.**

**The hand-back.** `WP_SOLVER_REPORT_AC.md` (65 lines, 5159f142d1d0592a…) and
`stageB/STAGE2_SOLVER_NOTE.md` (125 lines, 47f2940aff437500…), read-only.
Checked: the working tree is clean; no existing file changed; nothing in
`gates/` or `solves/`.

**The run of item 1** (`stageB/pilot_item1/`, the committed code alone, the
export `code_9075ac0`, process b1 of vector 0, cores 0 to 3, 15:21 to 15:54).
- 4660.95 core-s, 32:46 wall, peak 19.81 GB, exit 0; the guard (5400 s) was not
  reached. The stored run took 3340 core-s; the node was loaded.
- The manager's own comparison (`stageB_check/AC_check/`): the 16 arrays of
  `tangents_b1.npz`, the primal and the five tangents with their layers, are
  the stored ones bit for bit. `cost_json` differs, in its timings (the agent).
- So item 1 of G2.16 can hold, with 4 threads and this environment.

**What the note says** (the agent's statements, not checked by the manager).
- (a) The lever. Stage 1 reads the member at the layer's node for what is
  emitted in the layer. The term to add is H with its origin at the point that
  emits (a1). What a1 leaves against the node is the attachment within a
  layer, which G2.4(c2) measures. A lever between layers would be the double
  counting; a1 excludes it.
- (b) The vertical part of P^T grad u cannot be dropped. Proposed: taken at
  three radii (10, 30, 50 km) and interpolated (b2); at the node of every
  layer (b1) as its check.
- (c) The horizontal part of the direction couples the order m to m ± 1: H is
  solved after f_g of all orders is at hand (c1), node fields on disk.
- (d) "Collided": the uncollided part, the chain scan of the top value at the
  full interaction rate, is subtracted (d1).
- (e) The rotation can be carried to first order with one more solve per
  component (e1); dropped (e0) it leaves a part that grows with the decay
  length.
- A known answer of one generation can be built: a kernel set in memory, the
  solver's own geometry and orders, a deficit linear in the arc on the top;
  the reference is an integral along straight lines written in the test.
  About 2 core-h [e].
- Cost per vector [e]: 9 solves, 31 core-h, with b2 and e0; 11 solves, 38
  core-h, with b2 and e1; about 100 core-h with b1. The least that shows the
  term in the cells: vector 0, all orders, the component north alone, e0: 5
  solves, 17.5 core-h. Batches of 3 tangents hold 16.5 GB, at about +10%.

**The manager's reading.**
- The cost of the full set has grown twice in a day: 10.5, then 17.5, now 31
  to 38 core-h per vector; 41 vectors at 38 are about 1560 core-h [e], and one
  solve at a time makes that about 19 days. It was told to the PI as 330 to
  430. It is not released, and it is not the pilot's question. It goes to the
  PI with this entry, before the pilot's solves start.
- The known answer is what item 7 lacked. It reads the whole term against
  something the solver did not compute, so it holds the readings (a) to (d)
  too. It does not hold the transfer to the real kernels; nothing but the
  cells does.
- The pilot is taken at its least: the component north alone and the rotation
  dropped. It then shows a part of the term, and is reported as that. The
  component east and the rotation do not fit the ceiling of 28 core-h and are
  not started. The check b1 of the reading b2 (about 42 core-h) is not in the
  pilot either; the known answer sees a wrong vertical part in its own case.

**G2.16 as it stands from here.** No code of it exists. Items 1 to 6 and 8,
the rules and the pilot's report stand as registered at 14:40. Entered:
- *The readings* a1, b2, c1, d1 and e0. Item 6 is read with d1: the source of
  H on the uncollided part is zero exactly. The rotation (e1) is not built
  now; it gets its own gate before its code exists.
- *Item 1* is run as the run above: 4 threads, cores 0 to 3, the same
  environment.
- *Item 7, in place of the sentence that left its test open.* With the kernel
  set of one generation of the note (built in the test), the solver's own
  geometry and orders, a top deficit linear in the arc on the injection
  sphere, decay length 4 km, at 16, 32 and 64 times the Earth's radius:
  the cells of stage 1, of stage 1 with the term, and of the reference.
  e1 is the reference less stage 1, the residue the reference less stage 1
  with the term, both as the part linear in the deficit's slope, the largest
  over the cells read. Pass, all four:
  - (i) for a uniform deficit the term is zero exactly;
  - (ii) from 16 to 32 and from 32 to 64 the residue falls by at least 1.7,
    or it is at most 0.02 of |e1| at both radii of the pair;
  - (iii) at 64 the residue is at most 0.1 of |e1|;
  - (iv) with H taken with its origin at the cell, built in the test as a
    wrong reading, the residue at 64 is at least 0.5 of |e1|.
  Reasons. (ii): a form right to first order leaves a residue that falls as
  1/R or faster; 1.7 leaves room below 2; under 0.02 of |e1| the solver's own
  discretisation is what is read. (iii) and (iv): the term absent leaves 1,
  the term right goes to 0, a lever between layers leaves more than 1; 0.1
  and 0.5 stand between them. None of the four is taken from a number seen:
  the test does not exist.
- *Valid only if* the solver against the reference for the uniform deficit
  (E0) and the reference against itself with its quadrature halved are each
  at most 0.02 of |e1| in the cells read, in the same run. If not, the item is
  NOT MET and it comes to the manager; no limit is moved.
- The cells read, the slope and the kernel set's numbers are fixed in the
  test's file before its first run and are entered before the gate runs.
- This is not lighter than the text of 14:40, which named no test.

**Order AD** (one resume). The source input, f_g, H and the reading in the
cells as G2.16 has them, in new files where it can be; the tests of items 1
to 8; `gates/g2_16.py`; the driver of the pilot (not started). Ceiling 4.5
core-h for all its runs, counted: with order AC that is the 6 core-h of the
pilot's tests. No solve of the real kernel set beyond item 1. No commit.
Stop rules: the known answer cannot be built as entered; an item cannot hold
for a reason that is not the code; memory.

**Compute.** Order AC: 4661.25 core-s = 1.29 core-h, a run again of a stored
process, not a new solve.

Stage B stands at 264.04 core-h, forty-nine solves (no solve running).

**2026-12-07, 16:50. Order AD stopped by its own rule: the code of the term
exists, uncommitted, and the agent's preview of item 7 of G2.16 is outside the
limits entered at 16:00. The gate has not been run. No text and no limit is
changed. It goes to the PI with the numbers. No solve.**

**The hand-back.** `WP_SOLVER_REPORT_AD.md` (90 lines, 3cdc4e53329f0d29…),
read-only. `stageB/pilot/ITEM7_FIXED.md` (ea69a9d2c3c87ac7…), written 16:09:32,
before the first run of the test's file at 16:11:41 (the file system agrees).
Hashes and the uncommitted difference: `stageB_check/AD_check/`.

**What exists, uncommitted in the working tree.**
- Changed: `solver3d.py` (+73 −6: a source in the tangent solve, off unless
  asked for) and `family.py` (+7: `offset_point` on the vertical).
- New: `stage2_term.py`, `stage2_reading.py`, three test files,
  `gates/g2_16.py`, the pilot's driver and report scripts.
- Nothing is committed: the gate's rule is that the code is committed
  unchanged before the gate runs, and the gate is not run now.

**The agent's previews** (`stageB/pilot/dev/`; previews, no run of the gate).
- Items 2, 3, 4, 5, 6 and 8 on the toy kernel set at small size: met.
- Item 1: the existing tests pass with the changed files (319 passed); the
  solve was not run again.
- Item 7: NOT MET. Valid: no. (i) met, (ii) not, (iii) not, (iv) met.

| radius | residue / e1 | wrong reading / e1 | reference halved / e1 |
|---|---|---|---|
| 16 | 0.120 | 19.2 | 0.088 |
| 32 | 0.119 | 19.2 | 0.613 |
| 64 | 0.154 | 19.9 | 0.608 |

  Limits: residue at 64 at most 0.1; a fall of 1.7 per doubling; the
  reference against itself at most 0.02. In the two cells at mu0 = 0.6 the
  reference holds (0.006) and the term is larger than e1 by 14 to 15% at
  all three radii, with no fall. In the two cells at mu0 = 0.3 the reference
  of the test is not converged.

**The manager's reading.**
- Two things failed and they are not the same. The reference at mu0 = 0.3 is
  the test's own construction. The 15% at mu0 = 0.6 is on cells where the
  test is valid.
- The agent's account of the 15%: under the reading a1 the offset within a
  layer stays with stage 1; the known answer's e1 holds it; it does not fall
  with the radius. That is an estimate. A fault of the code or of the
  reading b2 would look the same in these four cells. Nothing here tells
  them apart.
- If the account is right, the limits (ii) and (iii) were written by the
  manager on a claim of the note ("the term right goes to 0") that the
  note's own section 0 contradicts for a1. That is the manager's error of
  16:00. It is not mended by moving the limit: the numbers are seen.
- If the account is right, it also says something of substance: the offset
  within a coarse layer is 15% of e1 in this case, not the few 1e-4 of K
  that the note took from G2.4(c2).
- The pilot's driver as built is 42 processes, about 26.9 core-h [e], not
  17.5; the guard of 28 could stop it before its end.

**What follows, by the rules.** A preview outside a gate's limit goes to the
PI with the numbers. G2.16 is not run. The pilot's solves do not start. The
code stays uncommitted and untouched. What would tell the cases apart (the
same test under the reading a2, or with stage 1 on the fine layers) is a
change of what was entered and is the PI's to release.

**Compute.** Order AD: 3801.2 core-s = 1.06 core-h. The pilot's tests stand
at 2.35 of 6 core-h; its solves at 0 of 28.

Stage B stands at 265.10 core-h, forty-nine solves (no solve running).

**2026-12-07, 17:25. The PI's word on the preview of item 7: "Yes, diagnose
first". Entered with the manager's reading before anything is run on it.
Order AE, a diagnosis without a limit, is sent. G2.16 is not run. No solve.**

**What was put to the PI** (about 16:52): (1) diagnose first: the same test
with the lever from the layer's node and with stage 1 on the finer layers,
and the reference mended at the low cells, about 1 to 2 core-h, no solve of
the pilot; (2) run the gate as registered; (3) stop the second stage. The
manager recommended (1). The PI's answer, whole: "Yes, diagnose first".

**The reading.**
- Released: the diagnosis of (1), and nothing else. It is a measurement. It
  carries no limit and gives no verdict. Its runs are previews.
- The text of G2.16 as entered at 16:00 stands, with its limits. The preview
  of 16:35 stands as entered. Neither is replaced by the diagnosis.
- Whatever the diagnosis shows, a changed text of item 7 or a changed reading
  goes to the PI before it is entered. The record keeps that the first
  text's preview was outside its limits.
- Not released: the run of G2.16; any solve of the pilot; a change of the
  code of the term. A fault found in the code is reported with its place and
  not mended in this order.

**Order AE** (one resume). In new files only, under `stageB/pilot/diag/`:
- the agent's expectation for each case, written and timed before the first
  run;
- the test's case again, unchanged, as the base;
- the lever from the layer's node (the reading a2);
- stage 1 on the fine layers, with a1 and with a2;
- the reference at the low cells with a quadrature that holds, shown by
  halving it;
- for each case and radius: e1, the residue, the wrong reading, cell by cell;
  what the cases tell apart and what they do not.
Ceiling 2.5 core-h, counted. No existing file changed, the uncommitted ones
included. No commit.

**Compute.** None by this entry. The pilot's tests stand at 2.35 of 6 core-h.

Stage B stands at 265.10 core-h, forty-nine solves (no solve running).

**2026-12-07, 18:00. Order AE was stopped by its guard before the cases that
tell the readings apart had run. What it shows is entered. The one case that
is missing is run by the manager with the agent's function unchanged, under a
ceiling set here. No limit. No solve.**

**The hand-back.** `WP_SOLVER_REPORT_AE.md` (67 lines, 89606d61…), read-only;
`stageB/pilot/diag/EXPECTATION_AE.md`, written 17:31:22, before the first run
(17:33:13). No existing file changed; the uncommitted code is as it was.

**Two faults of the agent's run, as it reports them.** Its first launcher
started 18 processes at once on cores 8 to 15, for about 70 s, against the
limit of 8; it stopped its own tree and started again within the limit. Its
sizing of the solver cases was wrong by more than a factor of two, so the
guard (2.5 core-h) stopped the order with those cases unfinished.

**What the diagnosis shows so far** (previews; no limit).
- The references of the preview reproduce bit for bit.
- The reference at the low cells: the agent expected a break at the ground
  horizon to mend the halving. It changes nothing. Against a doubled
  quadrature the preview's full one stands within 0.8%, 0.9% and 2.6% of e1
  at 16, 32 and 64 radii. So the halved grid was the coarse one, and the
  validity condition of 16:00 was written on the wrong side.
- With that reference the low cells read as the others: the term is 12 to
  15% above e1 at all four cells and all three radii, with no fall.
- Not run: the lever from the node (a2), the fine layers, the vertical part
  at every layer. Whether the 15% is the reading a1, the code or the vertical
  part is not shown.

**The missing case.** `stageB_check/AE_check/run_coarse.py` calls the agent's
`diag7.solver_case` unchanged for the coarse layers with b2, which returns
stage 1, the term under a1 and the part that a2 adds, per cell. Three radii,
one process each, cores 4 to 6, about 800 core-s each as the agent measured.
Ceiling 1.0 core-h; a guard is a stop. The fine layers are not run: too dear
for what is left. The agent's expectation, written before: with a2 the
residue falls to a few % of e1 or less; if it does not move, its account is
wrong. The manager adds none.

**Compute.** Order AE: 8450 core-s = 2.35 core-h. The pilot's tests stand at
4.70 of 6 core-h; with this run at most 5.70.

Stage B stands at 267.45 core-h, forty-nine solves (no solve running).

**2026-12-07, 18:20. The missing case of the diagnosis has run. The lever
within a layer accounts for about two thirds of the 15%; about 5% of e1 stays
at the cells where the reference is good, does not fall with the radius, and
is not explained. No limit, no verdict. To the PI. No solve.**

**The run** (`stageB_check/AE_check/`, 18:03 to 18:17, cores 4 to 6): the
agent's `diag7.solver_case` unchanged, coarse layers, b2, at 16, 32 and 64
radii; 811, 814 and 821 core-s, 3.6 GB each; the CPU limit was not reached.
Stage 1 and the term under a1 come out as in the preview, digit for digit.

**What came out** (`assemble.txt`; the reference is the preview's full one;
a preview, no limit). Residue over e1, the term under a1 and under a2:

| radius | mu0 = 0.6: a1 | a2 | mu0 = 0.3: a1 | a2 |
|---|---|---|---|---|
| 16 | −0.144 | −0.047 | −0.120 | −0.011 |
| 32 | −0.151 | −0.052 | −0.119 | −0.009 |
| 64 | −0.154 | −0.054 | −0.154 | −0.039 |

The two azimuths agree. The reference is good to 0.006 of e1 at mu0 = 0.6
and to 0.008, 0.009 and 0.026 at mu0 = 0.3 (against the doubled quadrature).

**Beside the agent's expectation** (written 17:31): "falls to a few % of e1
or less and falls with R". The first half holds. The second does not: at
mu0 = 0.6 the rest is 4.7, 5.2, 5.4%, well above the reference's 0.6%.

**The manager's reading.**
- Shown: the agent's account holds for the larger part. Under a1 the term
  overshoots because the offset within a coarse layer is left with stage 1;
  with the lever from the node about 10 of the 15 points go.
- Not shown: what the remaining 5% is. The vertical part at three radii,
  the second order of the layer thickness, or a fault of the code would each
  fit. The fine layers and the vertical part at every layer would tell; they
  cost several thousand core-s each and are beyond the 6 core-h of the
  pilot's tests.
- The size, for scale and not as a limit: e1 in the cells was sized at 0.35
  to 1.0% of K by the note of order Z, so 15% of e1 is about 0.05 to 0.15%
  of K and 5% about 0.02 to 0.05%, against the 0.5% of G2.4(c1). The wrong
  reading stands at 19 times e1.
- The text of item 7 as entered at 16:00 would not pass under a1 nor under
  a2: neither falls with the radius. Its limits and its validity condition
  were written by the manager on a claim that does not hold. A new text is
  the PI's to release, said openly as written after the numbers were seen.

**Compute.** This run: 2445.5 core-s = 0.68 core-h. The pilot's tests stand
at 5.38 of 6 core-h; its solves at 0 of 28.

Stage B stands at 268.13 core-h, forty-nine solves (no solve running).

**2026-12-10, 20:50. The PI's word on item 7 of G2.16: "Go with 1". Entered
with the manager's reading before anything is run on it. Item 7 has a new
text, written after its numbers were seen and said so. Order AF (the gate's
script follows the text; no change of the term's code) is sent. No solve.**

**What was put to the PI** (2026-12-07, about 18:25), option 1, the manager's
recommendation: "Re-register the test as a separation test and go on. Keep
the cheaper lever (the emitting point). The pass rule becomes: the leftover
is at most 25% of the stage-1 error at all three radii, and the wrong version
at least 5 times it. The record states that this was set after seeing 12–15%
and 19 times. The gate then runs once, and if it passes the pilot starts
(about 27 core-h, within the 28 ceiling but tight). The catch is that the 5%
stays unexplained." The other options: explain the 5% first; stop the second
stage. The PI's answer, whole (2026-12-10): "Go with 1".

**The reading.**
- Item 7 is entered anew, as below. The text of 2026-12-07, 16:00, and its
  preview (NOT MET) stay on record as they are. The new limits were chosen
  with the numbers of the preview and of the diagnosis in sight: 0.12 to
  0.154 for the residue, 19 to 20 for the wrong reading, 0.021 and 0.026 for
  the two validity numbers. The item now shows less than the first text
  asked: that the term has no lever between layers and is right to about a
  quarter of e1 in this case. It does not show a form right to first order.
- The reading a1 stays. The 5% that the lever from the node leaves is not
  explained and is carried as an open point into the pilot's report.
- G2.16 is run once by the manager after the code is committed unchanged.
  Its cost is the PI's release too: about 3 core-h [e] (item 1 about 1.3,
  item 7 with the doubled reference about 1.5, the rest small); ceiling 5
  core-h; a guard is a stop. With it the pilot's tests go beyond the 6
  core-h of 2026-12-07 (5.38 used): said here, and to the PI.
- If G2.16 passes, the PI is told and the pilot's solves start: vector 0,
  the component north, e0, one process at a time, guard 28 core-h. If the
  guard stops it before its end, it is not started again without the PI.
- If G2.16 fails, it stands as failed and comes to the PI.
- Not released, as before: the component east, the rotation, a second
  vector, the full set, the fine layers, anything beyond the pilot.

**Item 7 of G2.16, from here.** The case, the cells, the slope, the kernel
set, the radii and the reference are those of `stageB/pilot/ITEM7_FIXED.md`,
unchanged; the term under a1, b2, c1, d1, e0. Per cell and radius, e1 is the
reference less stage 1 and the residue the reference less stage 1 with the
term, linear parts. Pass, all three:
- (i) for a uniform deficit the term is zero exactly;
- (ii) at 16, 32 and 64 radii, in every cell read, the residue is at most
  0.25 of |e1| of that cell;
- (iii) at 16, 32 and 64 radii, in every cell read, the residue of the wrong
  reading (the origin at the cell) is at least 5 times |e1| of that cell.
Valid only if, in every cell and at every radius, E0 as the file has it is at
most 0.05 of gamma |e1|, and the reference with its full quadrature against
the doubled one (mu' and phi' doubled, the line's breaks doubled) differs by
at most 0.05 of |e1|. If not, the item is NOT MET.
Reasons: between the term right in its lever (a fraction of e1, by the
thickness of a layer) and a lever between layers (many times e1) the two
limits leave a factor of 20; 0.05 is small against that. Reported, no rule:
the residue's change with the radius; the halved quadrature.

**Order AF** (one resume). `test_g216_item7.py` and `gates/g2_16.py` follow
this text (the pass rule, the validity with the doubled reference, the text
quoted from this entry's copy); the fixed lines of the docstring stay, the
new rule is added below them with its date. No change of `solver3d.py`,
`family.py`, `stage2_term.py`, `stage2_reading.py` or the other tests. No run
of the gate; a short check that the scripts start. Ceiling 0.5 core-h.

**Compute.** None by this entry.

Stage B stands at 268.13 core-h, forty-nine solves (no solve running).

**2026-12-10, 21:00. Order AF is back: the gate's script follows the new
text of item 7. The code of the term and of the gate is committed with this
entry, unchanged. G2.16 is then run once by the manager. No solve of the
pilot before its result has gone to the PI.**

**Order AF** (`WP_SOLVER_REPORT_AF.md`, 77729acc…; 0.8 core-s). Changed:
`test_g216_item7.py` (2ab161c5…) and `gates/g2_16.py` (c2cb4b17…), and no
other file; the manager compared both with their earlier versions line by
line and the nine other files by their sums (`stageB_check/AF_check/`). The
fixed lines of the test's docstring stand; the rule of 20:50 is added below
them and applied cell by cell; the doubled reference is that of order AE's
`diag7.py`. The first text's rule is still computed and reported beside,
without a verdict. The agent applied the new rule to the stored numbers, no
new integral: nothing new came of it, the doubled reference exists for 3 of
the 12 cells only.

**Said before the run.** In the cells at mu0 = 0.6 the wrong reading stood at
8 times e1 in the preview, not at 19: the 19 to 20 of the entry of 20:50 and
of the word to the PI are the cells at mu0 = 0.3. The limit of 5 was written
with the 19 in mind. It is not changed.

**The settings of item 7,** entered before the run as the text of 16:00
asks: `stageB/pilot/ITEM7_FIXED.md` (ea69a9d2…), unchanged. Cells: mu0 = 0.6
and 0.3, azimuths 90 and 270 degrees, the neutrino at the ground. Slope:
gamma = 0.005 per km. Kernel set: `kernelset.toy_cascade`, interaction
length 90 g/cm2, angular law 0.25 forward and 0.75 with kappa 2, decay
length 4 km, degree 32, M = 8; coarse layers; vertical part at 10, 30 and
50 km. Radii 16, 32 and 64.

**The run.** `gates/g2_16.py --outdir gates/G2.16 --cores-item1 0-3
--cores-item8 0-3`, the gate's process on cores 4 to 7, at the commit of this
entry. The agent's estimate is 4.5 core-h, above the 3 of 20:50. The ceiling
stays at 5 core-h (18000 core-s over all descendants; memory 30 GB) and is a
stop: a run stopped by it is no result, is entered as stopped, and is not
started again without the PI.

**Compute.** Order AF: 0.8 core-s. The pilot's tests stand at 5.38 core-h.

Stage B stands at 268.13 core-h, forty-nine solves (no solve running).

**2026-12-10, 23:25. G2.16 has been run once: FAIL, on item 1. Its solve
reproduces bit for bit; four of the existing tests failed inside the gate's
run. Items 2 to 8 are met. The cause found is in the gate's script, not in
the term. The fail stands. To the PI. The pilot is not started.**

**The run** (`gates/G2.16/G2.16.md`, 21:00 to 23:15, at commit 85e00df, the
tree clean; `stageB_check/G216_run/`). The guard did not stop it.
- Item 1: NOT met. The 16 arrays of process b1 of vector 0 are bit for bit
  those of the stored solve (3935 core-s, 19.83 GB). The existing tests with
  the two new files: 317 passed, 4 failed.
- Items 2 to 6: met. Item 8: met.
- Item 7 (the text of 20:50): valid, met. Residue over e1, cell by cell:
  −0.144 and −0.120 at 16 radii, −0.151 and −0.119 at 32, −0.154 and −0.154
  at 64 (limit 0.25). Wrong reading: 7.9 to 8.0 and 19.2 to 19.9 times e1
  (limit 5). Full against doubled reference: at most 0.0006 and 0.026 of e1;
  E0 at most 0.021 (limits 0.05). The first text's rule, computed beside,
  without a verdict: not valid, (ii) and (iii) not met, as in its preview.

**The four tests.** `test_aa.py::test_g214_out_paths`,
`test_g2_14k.py::test_preview_n07_gives_the_preview_of_order_S`,
`test_gates_in.py::test_cols_and_refusals`,
`test_stageB_Q.py::test_preview_paths`. Each stopped on "a preview never
writes into gates/": the gate's script puts the tests' temporary directory
under its own output, `gates/G2.16/pytest_tmp1`, and these four write a
preview into that directory, which the scripts under test refuse by the rule
on previews. The script was written in order AD and not caught by the
manager's reading of it.

**A check after the run, no gate** (`stageB_check/G216_after/`; 57 core-s):
the same four tests at the same commit, the temporary directory outside
`gates/`: 4 passed. In order AD the suite passed in full with the changed
files (319), its temporary directory outside too.

**The manager's reading.** By rule 2 the gate is failed and stays so on
record. Nothing in the result points at the code of the term. A second run
is the PI's to release, not the manager's: it would be the same gate with
the one line of the script mended (the temporary directory outside
`gates/`), reported beside this one. Its cost is that of this run. The
pilot's solves were released for a pass and are not started.

**Compute.** The gate's run: 13227 core-s = 3.67 core-h (ceiling 5). The
check after: 0.02. The pilot's tests stand at 9.07 core-h, beyond the 6 of
2026-12-07 as said at 20:50; its solves at 0 of 28.

Stage B stands at 271.82 core-h, forty-nine solves (no solve running).
