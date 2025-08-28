#!/usr/bin/env python3
"""
Hybrid quantum-classical TSP solver for 4 places inside Visakhapatnam (Vizag):
Aganampoodi, NAD, Gajuwaka, Maddilapalem.

This is a small modification of your original 4-city solver script.
"""

import json
import math
import random
import time
import itertools
from typing import List, Tuple, Dict

import numpy as np
import matplotlib.pyplot as plt

# Qiskit imports (wrapped in try/except so we gracefully fall back if a module is missing)
try:
    from qiskit_optimization import QuadraticProgram
    from qiskit_optimization.converters import QuadraticProgramToQubo
    from qiskit_optimization.algorithms import MinimumEigenOptimizer
    from qiskit.algorithms import QAOA
    from qiskit.algorithms.optimizers import COBYLA
    from qiskit.utils import QuantumInstance
    from qiskit_aer import Aer
    QISKIT_OK = True
except Exception as e:
    print("Warning: some Qiskit Optimization / QAOA imports failed. Will fall back to classical solver for base route.")
    print("Import error:", e)
    QISKIT_OK = False


# -----------------------
# User-tweakable settings
# -----------------------
SCALE = 1.0             # scale distances (set to e.g. 0.01 if you want smaller QUBO coefficients)
QAOA_REPS = 1           # QAOA circuit repetitions (p)
COBYLA_MAXITER = 100    # optimizer maximum iterations (COBYLA)
SHOTS = 1024            # measurement shots for quantum sim
DO_2OPT = True          # whether to run 2-opt after decoding the quantum solution
SEED = 42               # RNG seed for reproducibility
OUTPUT_JSON = "hybrid_full_result_vizag_neigh.json"
OUTPUT_PNG = "final_route_vizag_neigh.png"

random.seed(SEED)
np.random.seed(SEED)


# -----------------------
# Problem data (4 places in Vizag)
# -----------------------
CITY_NAMES = ["Aganampoodi", "NAD", "Gajuwaka", "Maddilapalem"]  # Aganampoodi fixed as start/finish
N = len(CITY_NAMES)

# Approximate pairwise distances (km) between the neighbourhoods - symmetric matrix, zero diagonal
# These are rough, small-city distances suitable for plotting and local TSP study.
D_km = np.array([
    [0.0, 10.0, 6.0, 4.0],   # Aganampoodi -> [Aganampoodi, NAD, Gajuwaka, Maddilapalem]
    [10.0, 0.0, 8.0, 7.0],    # NAD -> ...
    [6.0, 8.0, 0.0, 5.0],     # Gajuwaka -> ...
    [4.0, 7.0, 5.0, 0.0]      # Maddilapalem -> ...
])

# If you want to scale distances for numerical stability in QUBO, set SCALE accordingly
D_scaled = D_km * (1.0 / SCALE)


# -----------------------
# Utility functions
# -----------------------
def route_length(route: List[int], D: np.ndarray) -> float:
    """Compute total length for a route expressed as ordered city indices,
    assuming the route returns to the start at the end."""
    total = 0.0
    for a, b in zip(route, route[1:] + [route[0]]):
        total += float(D[a, b])
    return total


def two_opt_improve(route: List[int], D: np.ndarray) -> List[int]:
    """Simple 2-opt improvement that keeps the first city fixed (Aganampoodi).
    Operates on the sublist route[1:].
    Returns improved route (same format)."""
    if len(route) <= 3:
        return route[:]  # nothing to do
    best = route[:]
    improved = True
    while improved:
        improved = False
        # Operate on indices 1..n-1 (keep index 0 fixed)
        for i in range(1, len(route) - 1):
            for j in range(i + 1, len(route)):
                new_route = best[:1] + best[i:j + 1][::-1] + best[j + 1:]
                if route_length(new_route, D) < route_length(best, D):
                    best = new_route
                    improved = True
    return best


# -----------------------
# Build QUBO (QuadraticProgram)
# -----------------------
def build_tsp_quadratic_program(D: np.ndarray) -> QuadraticProgram:
    """Build a QuadraticProgram for the TSP using position encoding:
    x_i_k = 1 if city i is in position k (k from 0..n-1).
    Constraints:
     - each city appears exactly once
     - each position is occupied by exactly one city
    Objective: sum of distances between consecutive positions.
    """
    n = D.shape[0]
    qp = QuadraticProgram()
    # create binary variables x_{i}_{k}
    for i in range(n):
        for k in range(n):
            qp.binary_var(name=f"x_{i}_{k}")

    # Objective: quadratic terms Q_{(i,k),(j,k+1)} = D[i,j]
    quad = {}
    for k in range(n):
        next_k = (k + 1) % n
        for i in range(n):
            for j in range(n):
                var1 = f"x_{i}_{k}"
                var2 = f"x_{j}_{next_k}"
                # increase coefficient (if same pair appears multiple times)
                quad_key = (var1, var2)
                quad[quad_key] = quad.get(quad_key, 0.0) + float(D[i, j])

    qp.minimize(linear={}, quadratic=quad)

    # Constraints: each city appears exactly once
    for i in range(n):
        linear = {f"x_{i}_{k}": 1 for k in range(n)}
        qp.linear_constraint(linear=linear, sense="==", rhs=1, name=f"city_once_{i}")


    # Constraints: each position occupied by exactly one city
    for k in range(n):
        linear = {f"x_{i}_{k}": 1 for i in range(n)}
        qp.linear_constraint(linear=linear, sense="==", rhs=1, name=f"city_once_{k}")


    return qp


# -----------------------
# QAOA wrapper (MinimumEigenOptimizer)
# -----------------------
def run_qaoa_on_qubo(qubo_program: QuadraticProgram,
                     reps: int = 1,
                     cobyla_maxiter: int = 100,
                     shots: int = 1024,
                     seed: int = None):
    """Runs QAOA wrapped in MinimumEigenOptimizer on the given QUBO QuadraticProgram.
    Returns (optimization_result, runtime_seconds).
    """
    if not QISKIT_OK:
        raise RuntimeError("Qiskit optimization/QAOA not available in this environment.")

    backend = Aer.get_backend("aer_simulator")  # qiskit-aer simulator
    quantum_instance = QuantumInstance(backend,
                                       shots=shots,
                                       seed_simulator=seed,
                                       seed_transpiler=seed)

    optimizer = COBYLA(maxiter=cobyla_maxiter)
    qaoa = QAOA(reps=reps, optimizer=optimizer, quantum_instance=quantum_instance)

    meo = MinimumEigenOptimizer(min_eigen_solver=qaoa)

    t0 = time.time()
    result = meo.solve(qubo_program)
    t1 = time.time()
    runtime = t1 - t0
    return result, runtime


# -----------------------
# Decode solution
# -----------------------
def decode_solution_to_route(result, n: int) -> List[int]:
    """Given an optimization result (from MinimumEigenOptimizer.solve),
    returns a route as list of city indices [start,...] with length n,
    where the first city is Aganampoodi (index 0) if it was chosen as position 0.
    We decode position-wise: for each position k pick city i with highest x_{i,k}.
    If duplicate/missing cities appear — repair greedily.
    """
    # Try to get a dict var->value
    var_dict = None
    if hasattr(result, "variables_dict") and result.variables_dict:
        var_dict = result.variables_dict
    else:
        # fall back to result.x and names
        names = None
        if hasattr(result, "variable_names"):
            names = result.variable_names
        elif hasattr(result, "variable_names_"):
            names = result.variable_names_
        elif hasattr(result, "variables"):
            names = [v.name for v in result.variables]
        else:
            names = []

        values = getattr(result, "x", None)
        if values is not None and len(names) == len(values):
            var_dict = {n: float(v) for n, v in zip(names, values)}

    if var_dict is None:
        raise RuntimeError("Cannot decode optimization result: no variable data found.")

    # For each position k, choose city i maximizing x_{i,k}
    n = int(n)
    chosen = [-1] * n
    # Build a helper mapping position -> dict(city->value)
    pos_city_vals = {k: {} for k in range(n)}
    for varname, val in var_dict.items():
        # expecting names like x_i_k
        if not varname.startswith("x_"):
            continue
        parts = varname.split("_")
        if len(parts) != 3:
            continue
        _, i_str, k_str = parts
        try:
            i = int(i_str); k = int(k_str)
        except:
            continue
        pos_city_vals[k][i] = float(val)

    for k in range(n):
        city_vals = pos_city_vals.get(k, {})
        if city_vals:
            # pick argmax
            chosen_city = max(city_vals.items(), key=lambda kv: kv[1])[0]
            chosen[k] = int(chosen_city)

    # Repair duplicates / missing:
    assigned = [c for c in chosen if c != -1]
    assigned_set = set(assigned)
    missing = [i for i in range(n) if i not in assigned_set]
    # Replace any -1 with missing in order
    for idx, c in enumerate(chosen):
        if c == -1:
            chosen[idx] = missing.pop(0)

    # Now if duplicates remain, keep first occurrence and replace later duplicates with remaining missing
    seen = set()
    missing = [i for i in range(n) if i not in seen and i not in chosen]  # usually empty
    for idx, c in enumerate(chosen):
        if c in seen:
            # pick a missing city to replace
            if not missing:
                # fallback: pick smallest index not in seen:
                missing = [i for i in range(n) if i not in seen and i not in chosen]
                if not missing:
                    raise RuntimeError("Unable to repair duplicate/missing cities.")
            chosen[idx] = missing.pop(0)
        else:
            seen.add(c)

    return chosen


# -----------------------
# Dynamic penalties (traffic & weather)
# -----------------------
def sample_penalties_for_leg(city_from: int, city_to: int, rng=random.Random) -> Tuple[float, str]:
    """Sample a penalty (equivalent km) and textual reason for the leg between city_from and city_to.

    Traffic:
      - none: +0 km
      - light: +60 km
      - heavy: +180 km

    Weather:
      - clear: +0 km
      - rain: +100 km
      - storm: +260 km
    """
    traffic_choices = [("none", 0), ("light", 60), ("heavy", 180)]
    traffic_probs = [0.6, 0.3, 0.1]

    weather_choices = [("clear", 0), ("rain", 100), ("storm", 260)]
    weather_probs = [0.7, 0.25, 0.05]

    t = rng.choices(traffic_choices, weights=traffic_probs, k=1)[0]
    w = rng.choices(weather_choices, weights=weather_probs, k=1)[0]
    penalty = float(t[1] + w[1])
    reason = f"Traffic: {t[0]}, Weather: {w[0]}"
    return penalty, reason


# -----------------------
# Candidate route generation & evaluation
# -----------------------
def evaluate_all_candidates(base_D: np.ndarray, rng=random.Random):
    """Generate all permutations of non-start cities (start=Aganampoodi at index 0)
    and evaluate each candidate with sampled dynamic penalties (cached per leg).
    Returns a list of candidate dicts and the best candidate dict.
    """
    n = base_D.shape[0]
    other_cities = list(range(1, n))  # fix Aganampoodi (0) as start
    all_perms = list(itertools.permutations(other_cities))
    penalty_cache: Dict[Tuple[int, int], Tuple[float, str]] = {}

    candidates = []
    for perm in all_perms:
        route = [0] + list(perm)  # do NOT append start again here; route_length will wrap back to 0
        legs = []
        total_base = 0.0
        total_adj = 0.0

        for a, b in zip(route, route[1:] + [route[0]]):
            base_km = float(base_D[a, b])
            key = tuple(sorted((a, b)))
            if key not in penalty_cache:
                penalty_cache[key] = sample_penalties_for_leg(a, b, rng)
            pen_km, reason = penalty_cache[key]
            legs.append({
                "from_idx": int(a),
                "from": CITY_NAMES[a],
                "to_idx": int(b),
                "to": CITY_NAMES[b],
                "base_km": float(base_km),
                "penalty_km": float(pen_km),
                "reason": reason,
                "adjusted_km": float(base_km + pen_km)
            })
            total_base += base_km
            total_adj += (base_km + pen_km)

        candidates.append({
            "route_idx_list": [int(i) for i in route],
            "route": [CITY_NAMES[i] for i in route],
            "base_distance_km": float(total_base),
            "adjusted_distance_km": float(total_adj),
            "legs": legs
        })

    # pick minimum adjusted_distance_km
    best = min(candidates, key=lambda c: c["adjusted_distance_km"])
    return candidates, best


# -----------------------
# Main pipeline
# -----------------------
def main():
    print("Hybrid TSP (4 Vizag neighbourhoods) - starting...")
    print("Places:", CITY_NAMES)
    print("Distance matrix (km):\n", D_km)
    print(f"SCALE = {SCALE}   (scaled distances used in quantum formulation)")

    # Build Quadratic Program
    try:
        qp = build_tsp_quadratic_program(D_scaled)
        print("Built QuadraticProgram with", qp.get_num_vars(), "binary variables.")
    except Exception as e:
        print("Failed to build QuadraticProgram:", e)
        qp = None

    quantum_base_route = None
    qaoa_runtime = None
    qaoa_info = None
    fallback_classical_route = None

    # Try quantum solver
    if qp is not None and QISKIT_OK:
        try:
            qubo_converter = QuadraticProgramToQubo()
            qubo = qubo_converter.convert(qp)
            print("Converted to QUBO.")

            print("Running QAOA (this may take a few seconds)...")
            result, qaoa_runtime = run_qaoa_on_qubo(qubo,
                                                   reps=QAOA_REPS,
                                                   cobyla_maxiter=COBYLA_MAXITER,
                                                   shots=SHOTS,
                                                   seed=SEED)
            print("QAOA finished in {:.3f} seconds.".format(qaoa_runtime))
            qaoa_info = {
                "reps": QAOA_REPS,
                "cobyla_maxiter": COBYLA_MAXITER,
                "shots": SHOTS
            }
            # decode
            try:
                decoded = decode_solution_to_route(result, N)
                print("Decoded quantum solution (position -> city):", decoded)
                quantum_base_route = decoded
            except Exception as e:
                print("Failed to decode quantum result:", e)
                quantum_base_route = None

        except Exception as e:
            print("Quantum solver failed with error:", e)
            quantum_base_route = None

    # If quantum didn't produce a usable route, fall back to classical brute-force base-solver
    if quantum_base_route is None:
        print("Falling back to classical brute-force base solver for the base route.")
        other_cities = list(range(1, N))
        best_route = None
        best_len = float("inf")
        for perm in itertools.permutations(other_cities):
            route = [0] + list(perm)
            total = route_length(route, D_km)
            if total < best_len:
                best_len = total
                best_route = route
        print("Classical best base route:", [CITY_NAMES[i] for i in best_route], "length:", best_len)
        fallback_classical_route = best_route
        quantum_base_route = best_route
        qaoa_runtime = None
        qaoa_info = {"method": "classical_fallback"}

    # Optionally run 2-opt on the base route (keeps starting city fixed)
    if DO_2OPT:
        improved = two_opt_improve(quantum_base_route, D_km)
        if improved != quantum_base_route:
            print("2-opt improved the base route:", [CITY_NAMES[i] for i in improved])
            quantum_base_route = improved

    base_distance = route_length(quantum_base_route, D_km)
    print("Final quantum/classical base route:", [CITY_NAMES[i] for i in quantum_base_route])
    print(f"Base distance (km): {base_distance:.2f}")
    if qaoa_runtime is not None:
        print(f"QAOA runtime: {qaoa_runtime:.3f} s")

    # Generate all candidate permutations and evaluate with sampled penalties
    rng = random.Random(SEED)
    candidates, best_candidate = evaluate_all_candidates(D_km, rng=rng)

    print("\nEvaluated candidates under sampled dynamic penalties:")
    for c in candidates:
        print(f"  Route: {' -> '.join(c['route'])}  | base: {c['base_distance_km']:.1f} km  "
              f"| adjusted: {c['adjusted_distance_km']:.1f} km")

    print("\nChosen best route after penalties:")
    print(f"  {' -> '.join(best_candidate['route'])}  | adjusted distance: {best_candidate['adjusted_distance_km']:.1f} km")
    for leg in best_candidate["legs"]:
        print(f"    {leg['from']} -> {leg['to']}: base {leg['base_km']:.1f} km, +{leg['penalty_km']:.1f} km  ({leg['reason']})")

    # Save output JSON
    out = {
        "cities": CITY_NAMES,
        "distance_matrix_km": D_km.tolist(),
        "scale": SCALE,
        "quantum_base_solution": {
            "route_idx_list": [int(i) for i in quantum_base_route],
            "route": [CITY_NAMES[i] for i in quantum_base_route],
            "base_distance_km": float(base_distance),
            "qaoa_runtime_s": None if qaoa_runtime is None else float(qaoa_runtime),
            "qaoa_info": qaoa_info
        },
        "candidates": candidates,
        "final_choice": best_candidate
    }

    with open(OUTPUT_JSON, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved result to {OUTPUT_JSON}")

    # Plot the final chosen route (simple scatter with lat/lon-like coordinates)
    # Using approximate coordinates for the four neighbourhoods (for plotting only)
    coords = {
        "Aganampoodi": (83.25, 17.72),
        "NAD": (83.20, 17.74),
        "Gajuwaka": (83.30, 17.67),
        "Maddilapalem": (83.23, 17.70)
    }
    # Build coordinates list for route + returning to start
    route_names = best_candidate["route"]
    xs = [coords[name][0] for name in route_names] + [coords[route_names[0]][0]]
    ys = [coords[name][1] for name in route_names] + [coords[route_names[0]][1]]

    plt.figure(figsize=(8, 6))
    plt.plot(xs, ys, marker='o')
    for name, x, y in zip(route_names, xs[:-1], ys[:-1]):
        plt.text(x + 0.002, y + 0.002, name, fontsize=9)
    plt.title("Final chosen route (after penalties) - Vizag neighbourhoods")
    plt.xlabel("Longitude (approx)")
    plt.ylabel("Latitude (approx)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_PNG, dpi=150)
    plt.close()
    print(f"Saved route plot to {OUTPUT_PNG}")

    print("\nDone.")


if __name__ == "__main__":
    main()
