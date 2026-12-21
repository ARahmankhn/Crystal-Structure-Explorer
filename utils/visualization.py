"""Interactive Cartesian unit-cell visualisation."""
from itertools import product
import numpy as np
import plotly.graph_objects as go


def plot_structure(structure):
    fig = go.Figure()
    groups = {}
    for site in structure:
        groups.setdefault(site.species_string, []).append(site.coords)
    for species, coords in sorted(groups.items()):
        xyz = np.asarray(coords)
        fig.add_trace(go.Scatter3d(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers",
            name=species, marker=dict(size=9, opacity=0.9),
            hovertemplate="%{x:.3f}, %{y:.3f}, %{z:.3f} Å<extra>" + species + "</extra>",
        ))
    corners = list(product((0, 1), repeat=3))
    lines = [[], [], []]
    for i, a in enumerate(corners):
        for b in corners[i+1:]:
            if sum(u != v for u, v in zip(a, b)) == 1:
                p, q = np.asarray([a, b]) @ structure.lattice.matrix
                for k in range(3):
                    lines[k].extend([p[k], q[k], None])
    fig.add_trace(go.Scatter3d(x=lines[0], y=lines[1], z=lines[2],
        mode="lines", name="Unit cell", line=dict(color="#8294ac", width=3),
        hoverinfo="skip"))
    fig.update_layout(height=530, margin=dict(l=0, r=0, t=0, b=0),
        scene=dict(aspectmode="data", xaxis_title="X (Å)", yaxis_title="Y (Å)",
                   zaxis_title="Z (Å)"), legend=dict(orientation="h"))
    return fig
