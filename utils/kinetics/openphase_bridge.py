"""Export condition-scoped coefficients into v0.6 native material schemas."""
from utils.phasefield.transformations import material_schema


def native_material(mode,handoff,db,temperature,bulk_x,phase_x,other):
    """Only supported native scenarios; no generalized OpenPhase driver fabrication.
    other supplies gamma, entropy, nucleation, etc. Mobility and D are evaluated
    from the database; physical sources/uncertainties remain in the report.
    """
    if mode not in ("solidification","grain-growth","eutectic","precipitation"):
        raise ValueError("Unknown supported native scenario.")
    if mode!="solidification" and handoff.get("mode")!=mode:
        raise ValueError("Native coupling mode does not match handoff.")
    el=handoff["elements"]
    if mode=="solidification":
        labels=[handoff["phases"]["liquid"],handoff["phases"]["solid"]]
    else:
        q=handoff["phase_index"];labels=[q.get(str(i),q.get(i)) for i in range(len(q))]
    if len(phase_x)!=len(labels) or not all(0<=x<=1 for x in phase_x) or not handoff["temperature_range_K"][0]<=temperature<=handoff["temperature_range_K"][1] or not 0<=bulk_x<=1:
        raise ValueError("Use phase compositions and a temperature within the native handoff.")
    D=[db.evaluate("chemical_diffusion",el,p,temperature,x) for p,x in zip(labels,phase_x)] if mode!="grain-growth" else []
    M={f"{i}_{j}":db.evaluate("interface_mobility",el,p,temperature,bulk_x,labels[j])
        for i,p in enumerate(labels) for j in range(i,len(labels))}
    if "bulk_x_B" in handoff and abs(handoff["bulk_x_B"]-bulk_x)>1e-8:raise ValueError("Bulk composition differs from native handoff.")
    result=dict(other)
    if mode=="solidification":
        result.update(diffusion_liquid_m2_s=D[0],diffusion_solid_m2_s=D[1],mobility_ll_m4_J_s=M["0_0"],
                      mobility_ls_m4_J_s=M["0_1"],mobility_ss_m4_J_s=M["1_1"])
    else:
        result["mobility_m4_J_s"]=M
        if mode!="grain-growth":result["diffusion_m2_s"]=D
    if set(result)!=set(material_schema(mode)):raise ValueError("Provide all remaining native material coefficients.")
    return result,{"kinetic_sha256":db.sha256,"elements":el,"phase_labels":labels,"temperature_K":temperature,"bulk_x_B":bulk_x,
                   "phase_x_B":phase_x,"qualification":"Frozen local evaluated kinetics; valid only for the supplied state. Stage via v0.6 driver; not variable-composition OpenPhase integration."}
