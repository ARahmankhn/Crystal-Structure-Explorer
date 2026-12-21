# v0.6 native verification evidence (not calibrated alloy predictions)

All thermodynamic and kinetic fixture values are illustrative. The two
synthetic TDB files are original pedagogical models, not real assessed
Al–Cu/Ni–Ti thermodynamic descriptions. The solidification job uses the
prior v0.4 synthetic Cu–Ni fit. Request JSON files reproduce the respective
handoffs (solidification uses the prior fit-model).

The pinned OpenPhase source archive (revision f201751168f55eb5bd9539aa925fb8d61e5c3649)
was built locally, academic serial/OpenMP, GCC 14, FFTW3, -O0.
Native jobs each executed one requested step with outputs numbered 0 and 1.
No source, OPI template, executable or full VTK file is distributed.
Manifest hashes describe the originally staged input files; these directories
are extracted evidence, **not runnable job folders**. Use the verified
template and source to reproduce. Snapshot slices are actual numeric
subsamples of native VTS arrays (not generated illustrations).

| Driver | Native return | Numerical output |
|---|---|---|
| NormalGG | 0 | 32³ grid; 200 majority grain IDs at both steps. |
| SolidificationAlCu | 0 | 70 × 450 active grid; mean solid field rose from ~1.14e-13 to ~6.57e-12. |
| EutecticII | 0 | 50 × 100 active grid; mean liquid 0.914183 to 0.914167; both solid fields present. |
| PrecipitationNiTi | 0 | 32³ coarse, 64³ dual-res VTS; reported dt 4.26667 s; native generated two candidate nucleation sites, no resolved precipitate fraction in saved steps. |

MACE small and CHGNet 0.3.0 were actually evaluated on the two provided
artificially displaced Cu structures. These are **not valid bicrystals**;
neither passed the force threshold or qualifies for an interface energy.
MACE excess estimate 0.00384045 J/m², CHGNet 0.00262240 J/m², only a
calculator/reference-contract check. Both report JSONs record actual
checkpoint and input fingerprints.

MACE B2 NiTi static elastic estimate (relaxed cubic lattice 3.001279 Å):
C11 = 153.001603 GPa, C12 = 152.735283 GPa, C44 = 35.005951 GPa.
Its C11−C12 margin is only 0.26632 GPa. It passed the implemented
numerical cubic/Born criteria but is a near-instability pilot, not a
validated finite-temperature elasticity model. This report was actually
applied to the NiTi native job. An independent CHGNet B2 relaxation
yielded 3.004892 Å; its subsequent stiffness failed the implemented
cubic/Born check, so no report was accepted or substituted.

No steady grain growth, calibrated solidification, mature eutectic
morphology or actual precipitation kinetics established. The results
verify end-to-end execution and array collection only.
