# Actual Cu-Ni CPU checkpoint smoke benchmark

These CSV/JSON files contain actual output of the v0.2 runner using
MACE-MP small and CHGNet 0.3.0, torch 2.7.1+cpu. Three candidates:
primitive FCC Cu, FCC Ni and an eight-site 50% Ni random FCC supercell
(seed 0). FIRE cell/position relaxation; fmax=0.05 eV/angstrom,
stress tolerance 0.01 eV/angstrom^3, maximum 120 steps.
Both runs converged for all three candidates.

This checks execution and independent energy reference handling, not
accuracy against experiment or DFT, global ground-state stability, nor
a full phase diagram. The finite candidate set omits other prototypes,
configurations, entropy and zero-point effects. Run instructions are
in docs/atomistic-workflow.md.
