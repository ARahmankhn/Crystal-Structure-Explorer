"""Read an actual serial ASCII OpenPhase VTS slice without inventing microstructure."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def read_slice(path,field,axis=None,index=None,stride=1):
    p=Path(path)
    if p.stat().st_size>200_000_000:raise ValueError("Use ParaView for VTS larger than 200 MB.")
    if field!="PhaseFields" and field not in ("PhaseFraction_0","PhaseFraction_1","PhaseFraction_2"):
        raise ValueError("Only native phase fractions or majority grain IDs are supported.")
    tree=ET.parse(p);pieces=tree.findall(".//Piece")
    if len(pieces)==1:
        node=pieces[0];ext=node.attrib["Extent"]
    elif not pieces:
        node=tree.find("./StructuredGrid")
        if node is None:raise ValueError("Expected serial structured grid.")
        ext=node.attrib["WholeExtent"]
    else:raise ValueError("Parallel VTS data requires ParaView.")
    ext=list(map(int,ext.split()))
    if len(ext)!=6 or any(ext[j+1]<ext[j] for j in (0,2,4)):raise ValueError("Invalid grid extent.")
    nx,ny,nz=[ext[j+1]-ext[j]+1 for j in (0,2,4)]
    shape=(nz,ny,nx)
    arr=node.find(f".//PointData/DataArray[@Name='{field}']")
    if arr is None or arr.get("format","ascii").lower()!="ascii":raise ValueError("Requested ASCII scalar field is missing.")
    v=np.fromstring(arr.text or "",sep=" ")
    if len(v)!=math.prod(shape) or not np.isfinite(v).all():raise ValueError("Invalid scalar field.")
    if field=="PhaseFields" and (np.any(v<0) or not np.allclose(v,np.round(v))):raise ValueError("Invalid grain IDs.")
    if field!="PhaseFields" and np.any((v< -1e-5)|(v>1+1e-5)):raise ValueError("Nonphysical phase fractions.")
    # Native VTK writer traverses z, then y, then x; x varies fastest.
    data=v.reshape(shape)
    chosen=axis or ("x" if nx==1 else "y" if ny==1 else "z")
    if chosen not in "xyz" or len(chosen)!=1:raise ValueError("Choose x/y/z axis.")
    dim={"z":0,"y":1,"x":2}[chosen]
    idx=shape[dim]//2 if index is None else index
    if type(idx)!=int or not 0<=idx<shape[dim] or type(stride)!=int or not 1<=stride<=20:
        raise ValueError("Invalid slice index or sampling stride.")
    sl=np.take(data,idx,axis=dim)[::stride,::stride]
    axes={"x":["y","z"],"y":["x","z"],"z":["x","y"]}[chosen]
    return {"field":field,"axis":chosen,"index":idx,"stride":stride,"grid_shape_xyz":[nx,ny,nz],
            "horizontal_axis":axes[0],"vertical_axis":axes[1],"source":p.name,
            "values":sl.astype(int).tolist() if field=="PhaseFields" else sl.tolist()}
