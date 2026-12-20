# Scientific methods and limitations

## Database-based phase equilibria

At each fixed T, P and total composition, pycalphad minimises molar Gibbs energy over
the selected candidate phases with conservation of each component. Temperature is
in kelvin, P in pascal, phase compositions and fractions on a component mole basis.
The mesh reports one row per requested condition; vertices are separate rows even
when both vertices have the same phase name (e.g. a miscibility gap).

Near-pure compositions are evaluated at 1e-9 and 1-1e-9 rather than exactly zero
or one. Phase fractions below 1e-7 are ignored for display. Conditions are labelled
unresolved when Gibbs energy is nonfinite, no valid vertices are present, the
phase fraction sum differs from unity by more than 2e-5, or the component balance
deviates by more than 2e-5. These checks detect numerical inconsistencies, not
thermodynamic model error or local minima.

The interactive plot is deliberately a sampled-region map, not an interpolation of
phase-boundary positions. Coexistence markers come directly from equilibrium
vertices. The independent optional boundary-line plot uses pycalphad's binary
mapping algorithm; phases or invariants may be missed. Decreasing increments and
comparison with independent references are essential. A TDB may contain functions
with limited temperature/pressure validity; users must verify those bounds and
the phase set. No high-pressure interpretation, experimental agreement, or
suitability for processing design is asserted.

## Educational Cu–Ni model

For both FCC_A1 and LIQUID, ideal substitutional mixing is assumed:

G = (1-x) G_Cu + x G_Ni + RT[(1-x)ln(1-x) + x ln(x)].

FCC pure-component endmembers are assigned zero reference energy. The liquid
endmember offsets are ΔH(1 - T/Tm), with deliberately rounded model constants:

| Component | Tm (K) | ΔH (J/mol) |
| --- | ---: | ---: |
| Cu | 1358 | 13000 |
| Ni | 1728 | 17500 |

These are illustrative inputs, not fit to experimental phase boundaries; the
model neglects non-ideal interactions, magnetic and other thermal contributions.
The model is defined for 298.15–3000 K and has no pressure dependence.

For the analytical tie-line regression, equality of ideal-solution chemical
potentials gives k_i = exp(ΔG_i/RT), x_i^solid = k_i x_i^liquid.
For B, x_B^liquid = (1-k_A)/(k_B-k_A), and x_B^solid = k_B x_B^liquid.
The test at 1500 K uses the midpoint overall composition to give equal phase
fractions and checks both end compositions against the thermodynamic solver.
This verifies implementation against its model, not the model against nature.

## Crystal parsing

Pymatgen parses the supplied single structure without requesting a primitive cell.
SpacegroupAnalyzer infers symmetry from atomic positions and lattice at the
selected tolerance. Plotly shows Cartesian positions and the unit-cell edges.
The ideal sample FCC Cu CIF is authored for demonstration, not measured data.

## References

- pycalphad documentation: https://pycalphad.org/docs/latest/
- Binary phase diagrams: https://pycalphad.org/docs/latest/examples/1_Phase_Diagrams/1_BinaryExamples.html
- Pymatgen: https://pymatgen.org/
- ASE: https://wiki.fysik.dtu.dk/ase/

Any independent reference datasets incorporated later must retain their licence,
citation, reference state, valid temperature range and parameter provenance.
