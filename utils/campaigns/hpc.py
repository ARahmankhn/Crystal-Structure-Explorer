"""Generate scheduler-specific task arrays, without submitting anything."""
from pathlib import Path
import re,shlex
from .campaign import load_campaign,collect

def stage_hpc(root,output,scheduler="slurm",indices=None,cpus=4,walltime="02:00:00",memory_gb=8,
              concurrency=4,gpus=0,queue=None,repo_dir=None,python="python",retry=False,mpi_ranks=1):
    import json
    if json.loads((Path(root)/"manifest.json").read_text()).get("schema")=="ti-grid-v1":
        from .ti_grid import load_ti_grid,collect_ti_grid
        root,m=load_ti_grid(root); worker="ti-worker"; collector=collect_ti_grid
    else:
        root,m=load_campaign(root); worker="worker"; collector=collect
    output=Path(output).resolve()
    if scheduler not in ("slurm","pbs") or not 1<=cpus<=128 or not 1<=memory_gb<=512 or not 1<=concurrency<=1000 or not 0<=gpus<=8 or not 1<=mpi_ranks<=128 or cpus*mpi_ranks>256:
        raise ValueError("Invalid scheduler resources.")
    if not re.fullmatch(r"\d{1,3}:[0-5]\d:[0-5]\d",walltime) or queue is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+",queue):
        raise ValueError("Invalid walltime or queue.")
    if indices is None:
        table,_=collector(root); indices=table[table.status.ne("ok") if retry else table.status.eq("pending_or_interrupted")].task.tolist()
    indices=[int(i) for i in indices]
    if not indices or len(indices)!=len(set(indices)) or min(indices)<0 or max(indices)>=len(m["tasks"]): raise ValueError("No unique valid task indices.")
    # Separate GPU and CPU arrays; no accidental CUDA calls on CPU workers.
    selected=[m["model"] for i in indices] if worker=="ti-worker" else [m["models"][m["tasks"][i]["model_index"]] for i in indices]
    if mpi_ranks>1 and any(s["engine"]!="DFT (Quantum ESPRESSO)" for s in selected):raise ValueError("MPI ranks are for QE-only tasks; MLIP/TI worker is a single process.")
    if any(s["device"]=="cuda" for s in selected) and (not gpus or any(s["device"]!="cuda" for s in selected)):
        raise ValueError("Stage CUDA tasks separately with GPUs allocated.")
    if gpus and any(s["device"]!="cuda" for s in selected): raise ValueError("GPU allocation requested for CPU tasks.")
    repo=Path(repo_dir or Path(__file__).resolve().parents[2]).resolve()
    cli=repo/"campaign_cli.py"
    if any("\n" in str(p) or "\r" in str(p) for p in [repo,root,output,python]): raise ValueError("Newlines in paths are invalid.")
    output.mkdir(parents=True,exist_ok=False)
    (output/"logs").mkdir()
    (output/"task_indices.txt").write_text("\n".join(map(str,indices))+"\n")
    if scheduler=="slurm":
        directives=["#SBATCH --job-name=alloyphase",f"#SBATCH --array=0-{len(indices)-1}%{concurrency}",
                    f"#SBATCH --cpus-per-task={cpus}",f"#SBATCH --mem={memory_gb}G",f"#SBATCH --time={walltime}",
                    "#SBATCH --nodes=1",f"#SBATCH --ntasks={mpi_ranks}",
                    f"#SBATCH --output={shlex.quote(str(output/'logs'/'%A_%a.log'))}"]
        if queue: directives.append(f"#SBATCH --partition={queue}")
        if gpus: directives.append(f"#SBATCH --gpus={gpus}")
        index="SLURM_ARRAY_TASK_ID"
    else:
        directives=["#PBS -N alloyphase",f"#PBS -J 0-{len(indices)-1}%{concurrency}",
                    f"#PBS -l select=1:ncpus={cpus*mpi_ranks}:mem={memory_gb}gb:mpiprocs={mpi_ranks}:ompthreads={cpus}"+(f":ngpus={gpus}" if gpus else ""),
                    f"#PBS -l walltime={walltime}","#PBS -j oe"]
        if queue: directives.append(f"#PBS -q {queue}")
        index="PBS_ARRAY_INDEX"
        if len(indices)==1: directives=[d for d in directives if not d.startswith("#PBS -J ")]
    script=["#!/usr/bin/env bash",*directives,"set -euo pipefail",
            f"export OMP_NUM_THREADS={cpus}",f"export MKL_NUM_THREADS={cpus}",f"export OPENBLAS_NUM_THREADS={cpus}",
            "ARRAY_INDEX=0" if scheduler=="pbs" and len(indices)==1 else f'ARRAY_INDEX="${{{index}:?Missing array index}}"',
            f'TASK_ID="$(sed -n "$((ARRAY_INDEX+1))p" {shlex.quote(str(output/"task_indices.txt"))})"',
            '[[ "$TASK_ID" =~ ^[0-9]+$ ]] || { echo "Invalid array task mapping" >&2; exit 2; }',
            f"cd {shlex.quote(str(repo))}",
            f'exec {shlex.quote(str(python))} {shlex.quote(str(cli))} {worker} {shlex.quote(str(root))} --index "$TASK_ID"'+(" --retry" if retry else "")]
    job=output/("job.slurm" if scheduler=="slurm" else "job.pbs");job.write_text("\n".join(script)+"\n")
    return job
