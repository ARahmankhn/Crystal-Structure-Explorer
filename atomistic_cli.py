"""Run an atomistic batch on a local workstation or within an HPC allocation."""
import argparse
from pathlib import Path
from utils.atomistics.structures import generate_candidates, from_cif, METALS
from utils.atomistics.calculators import ModelSpec
from utils.atomistics.runner import RelaxSpec, run_batch

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("a",choices=METALS)
    p.add_argument("b",choices=METALS)
    p.add_argument("--engine",choices=["MACE","CHGNet","DFT (Quantum ESPRESSO)"],required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--prototypes",nargs="+",choices=["FCC","BCC","HCP"],default=["FCC","BCC","HCP"])
    p.add_argument("--compositions",nargs="+",type=float,default=[.25,.5,.75],help="Atomic fractions B")
    p.add_argument("--repeat",type=int,choices=[2,3],default=2)
    p.add_argument("--seeds",type=int,choices=[1,2,3],default=1)
    p.add_argument("--no-ordered",action="store_true")
    p.add_argument("--cif",action="append",type=Path,default=[])
    p.add_argument("--list-candidates",action="store_true")
    p.add_argument("--only-candidate",action="append",default=[],help="Repeat to run selected candidate IDs only.")
    p.add_argument("--mode",choices=["cell+positions","positions","single-point"],default="cell+positions")
    p.add_argument("--fmax",type=float,default=.05)
    p.add_argument("--stress-tol",type=float,default=.01)
    p.add_argument("--steps",type=int,default=120)
    p.add_argument("--ecutwfc",type=float,default=80.)
    p.add_argument("--ecutrho",type=float,default=640.)
    p.add_argument("--kspacing",type=float,default=.08)
    p.add_argument("--degauss",type=float,default=.02)
    p.add_argument("--conv-thr",type=float,default=1e-8)
    p.add_argument("--mixing-beta",type=float,default=.3)
    p.add_argument("--spin",action="store_true")
    p.add_argument("--spin-a",type=float,default=0.)
    p.add_argument("--spin-b",type=float,default=0.)
    p.add_argument("--acknowledge-qe-pseudos",action="store_true")
    p.add_argument("--output",type=Path,default=Path("runs"))
    args=p.parse_args()
    candidates=generate_candidates(args.a,args.b,args.prototypes,args.compositions,args.repeat,args.seeds,not args.no_ordered)
    for i,file in enumerate(args.cif):
        candidates.append(from_cif(file.read_bytes(),f"custom-{i+1}-{file.name}",args.a,args.b))
    if args.list_candidates:
        for c in candidates:
            print(c.name, len(c.atoms), f"x_B={float(c.fraction(args.b)):.6f}")
        return 0
    if args.only_candidate:
        missing=set(args.only_candidate)-{c.name for c in candidates}
        if missing:
            p.error("Unknown candidate IDs: "+", ".join(sorted(missing)))
        candidates=[c for c in candidates if c.name in args.only_candidate]
    model=ModelSpec(args.engine,args.model,args.device,args.ecutwfc,args.ecutrho,args.kspacing,
                    args.degauss,args.conv_thr,args.spin,args.spin_a,args.spin_b,args.acknowledge_qe_pseudos,args.mixing_beta)
    result=run_batch(args.a,args.b,candidates,model,RelaxSpec(args.mode,args.fmax,args.stress_tol,args.steps),
                     args.output,progress=lambda i,n,c:print(f"{i}/{n} {c}",flush=True))
    print(result.table[["candidate","x_B","energy_eV_atom","formation_eV_atom","above_hull_eV_atom","status","message"]].to_string(index=False))
    print(f"Artifacts: {result.directory}")
    return 0 if result.provenance["all_candidates_eligible"] and not result.hull.empty else 2

if __name__=="__main__":
    raise SystemExit(main())
