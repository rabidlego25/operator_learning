import openpmd_api as io

series = io.Series(
    "/bigdata/hplsim/aipp/tabbi31/runs/warm_plasma_runv03/simOutput/openPMD/simData_%T.bp",
    io.Access.read_only
)

iters = sorted(series.iterations)
print(f"# iterations: {len(iters)}  range: {iters[0]} -> {iters[-1]}")

# Middle iteration so initial-condition artifacts are gone
i = series.iterations[500]

print("\n=== Meshes ===")
for mesh_name in i.meshes:
    mesh = i.meshes[mesh_name]
    for comp in mesh:
        rc = mesh[comp]
        print(f"  {mesh_name}.{comp}: shape={rc.shape}, dtype={rc.dtype}, unit_SI={rc.unit_SI}")

print("\n=== Particles ===")
for sp_name in i.particles:
    sp = i.particles[sp_name]
    print(f"\n  Species: {sp_name}")
    for record in sp:
        for comp in sp[record]:
            rc = sp[record][comp]
            print(f"    {record}.{comp}: shape={rc.shape}, dtype={rc.dtype}")
