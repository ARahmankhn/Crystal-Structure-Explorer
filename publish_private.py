"""Create a private standalone repository from the committed platform snapshot."""
import io
import tempfile
import subprocess
import zipfile
from pathlib import Path

def main():
    root=Path(__file__).resolve().parent
    owner=subprocess.check_output(["gh","api","user","--jq",".login"],text=True).strip()
    if owner.lower()!="arahmankhn":
        raise SystemExit("Sign into GitHub CLI as ARahmankhn.")
    data=subprocess.check_output(["git","archive","--format=zip","HEAD"],cwd=root)
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extractall(tmp)
        def run(*args):
            subprocess.run(args,cwd=tmp,check=True)
        run("git","init","-b","main")
        run("git","add","-f",".")
        run("git","commit","-m","Initial AlloyPhase research platform")
        run("gh","repo","create",owner+"/AlloyPhase","--private","--source=.","--remote=origin","--push")

if __name__=="__main__":
    main()
