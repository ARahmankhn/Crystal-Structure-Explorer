"""Local single-user project store. Archives are opaque downloads."""
import hashlib
import sqlite3
from pathlib import Path
from contextlib import closing, contextmanager

@contextmanager
def connect(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(root/"projects.sqlite3",timeout=10)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS records (
          id INTEGER PRIMARY KEY, project TEXT, workflow TEXT, notes TEXT,
          created TEXT DEFAULT CURRENT_TIMESTAMP, digest TEXT, archive BLOB,
          UNIQUE(project, workflow, digest, notes))""")
        yield db

def save(root,project,workflow,notes,data):
    project=project.strip()
    if not project or len(project)>100 or not data or len(data)>100*1024**2:
        raise ValueError("Use a project name of 1–100 characters and a nonempty archive up to 100 MiB.")
    digest=hashlib.sha256(data).hexdigest()
    with connect(root) as db:
        db.execute("INSERT OR IGNORE INTO records(project,workflow,notes,digest,archive) VALUES(?,?,?,?,?)",
                   (project,workflow,notes,digest,data))
    return digest

def records(root):
    with connect(root) as db:
        return db.execute("SELECT id,project,workflow,notes,created,digest FROM records ORDER BY id DESC").fetchall()

def retrieve(root,key):
    with connect(root) as db:
        data,digest=db.execute("SELECT archive,digest FROM records WHERE id=?",(key,)).fetchone()
    if hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError("Stored archive failed integrity verification.")
    return data
