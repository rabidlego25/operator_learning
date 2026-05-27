import argparse
from pathlib import Path

import os
import numpy as np
import openpmd_api as io

DEFAULT_OUTPUT_DIR = Path(os.environ.get("OPERATOR_LEARNING_BIGDATA", "."))


def read_component(component, series):
    data = component.load_chunk()
    series.flush()

    unit = getattr(component, "unit_SI", 1.0)
    return np.asarray(data) * unit


def read_vector_mesh(iteration, name, series):
    mesh = iteration.meshes[name]
    parts = []

    for comp in ("x", "y", "z"):
        parts.append(read_component(mesh[comp], series))

    return np.stack(parts, axis=0)


def read_scalar_mesh(iteration, name, series):
    mesh = iteration.meshes[name]

    try:
        comp = mesh[io.Record_Component.SCALAR]
    except Exception:
        comp_names = list(mesh)
        if len(comp_names) != 1:
            raise RuntimeError(f"mesh {name} is not scalar: {comp_names}")
        comp = mesh[comp_names[0]]

    return read_component(comp, series)


def read_vector_particle_record(species, name, series):
    rec = species[name]
    parts = []

    for comp in ("x", "y", "z"):
        parts.append(read_component(rec[comp], series))

    return np.stack(parts, axis=0)


def read_scalar_particle_record(species, name, series):
    rec = species[name]

    try:
        comp = rec[io.Record_Component.SCALAR]
    except Exception:
        comp_names = list(rec)
        if len(comp_names) != 1:
            raise RuntimeError(f"record {name} is not scalar: {comp_names}")
        comp = rec[comp_names[0]]

    return read_component(comp, series)


def read_particles(iteration, species_name, series, max_particles=None):
    species = iteration.particles[species_name]

    pos = read_vector_particle_record(species, "position", series)
    off = read_vector_particle_record(species, "positionOffset", series)
    mom = read_vector_particle_record(species, "momentum", series)

    out = {
        "position": pos + off,
        "momentum": mom,
    }

    for name in ("weighting", "charge", "mass"):
        if name in list(species):
            out[name] = read_scalar_particle_record(species, name, series)

    if max_particles is not None:
        n = min(max_particles, out["position"].shape[1])
        for key, val in out.items():
            if val.ndim == 1:
                out[key] = val[:n]
            else:
                out[key] = val[:, :n]

    return out


def pick_pair(iterations, start=None):
    if start is None:
        return iterations[0], iterations[1]

    if start not in iterations:
        raise ValueError(f"iteration {start} not found")

    idx = iterations.index(start)
    if idx + 1 >= len(iterations):
        raise ValueError(f"iteration {start} has no following output")

    return iterations[idx], iterations[idx + 1]


def print_shape(name, value):
    if value is None:
        print(f"{name:20s} missing")
    else:
        print(f"{name:20s} {value.shape}")


def read_pair(series, it0, it1, species_names, max_particles=None):
    i0 = series.iterations[it0]
    i1 = series.iterations[it1]

    meshes0 = set(list(i0.meshes))
    meshes1 = set(list(i1.meshes))

    data = {}

    for name in ("E", "B"):
        if name in meshes0:
            data[f"{name}_i"] = read_vector_mesh(i0, name, series)
        if name in meshes1:
            data[f"{name}_ip1"] = read_vector_mesh(i1, name, series)

    if "J" in meshes0:
        data["J_i"] = read_vector_mesh(i0, "J", series)

    if "rho" in meshes0:
        data["rho_i"] = read_scalar_mesh(i0, "rho", series)
    if "rho" in meshes1:
        data["rho_ip1"] = read_scalar_mesh(i1, "rho", series)

    data["particles_i"] = {}
    data["particles_ip1"] = {}

    for sp in species_names:
        data["particles_i"][sp] = read_particles(i0, sp, series, max_particles)
        data["particles_ip1"][sp] = read_particles(i1, sp, series, max_particles)

    return data


def save_npz(path, data):
    arrays = {}

    for key, val in data.items():
        if key.startswith("particles"):
            for sp, fields in val.items():
                for field_name, arr in fields.items():
                    arrays[f"{key}/{sp}/{field_name}"] = arr
        else:
            arrays[key] = val

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("series", help="openPMD series path, e.g. simData_%T.bp")
    parser.add_argument("--iteration", type=int, default=None)
    parser.add_argument("--species", nargs="+", default=None)
    parser.add_argument("--max-particles", type=int, default=20000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    series = io.Series(args.series, io.Access.read_only)

    try:
        iterations = sorted(list(series.iterations))
        if len(iterations) < 2:
            raise RuntimeError("need at least two iterations")

        it0, it1 = pick_pair(iterations, args.iteration)
        first = series.iterations[it0]

        if args.species is None:
            species_names = list(first.particles)
        else:
            species_names = args.species

        print(f"series      {args.series}")
        print(f"pair        {it0} -> {it1}")
        print(f"species     {', '.join(species_names)}")
        print(f"max parts   {args.max_particles}")

        data = read_pair(series, it0, it1, species_names, args.max_particles)

        print("\nmesh arrays")
        for name in ("E_i", "B_i", "J_i", "rho_i", "E_ip1", "B_ip1", "rho_ip1"):
            print_shape(name, data.get(name))

        print("\nparticle arrays")
        for block in ("particles_i", "particles_ip1"):
            for sp, fields in data[block].items():
                print(f"  {block}/{sp}")
                for name, arr in fields.items():
                    print(f"    {name:12s} {arr.shape}")

        if args.out is not None:
            save_npz(args.out, data)
            print(f"\nwrote {args.out}")

    finally:
        try:
            series.close()
        except AttributeError:
            del series


if __name__ == "__main__":
    main()
