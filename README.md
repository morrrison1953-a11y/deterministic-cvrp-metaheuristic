# deterministic-cvrp-metaheuristic

Pure Python 3.11+ Capacitated Vehicle Routing Problem (CVRP) metaheuristic solver combining Clarke-Wright savings, randomized sweep initialization, Prins exact Split DP, multi-neighborhood VND, Simulated Annealing, and Large Neighborhood Search with exact `Decimal` route verification.

## Problem

Heuristic CVRP solvers often break on subtle constraints during evaluation: floating-point rounding drift across leg distances, overlooked route capacity violations after perturbation moves, or unverified customer coverage. At the same time, pulling compiled C++ solver extensions can complicate quick verification in minimal Python environments.

## Architecture

1. **Construction & Exact Split DP (`clarke_wright`, `sweep_init`, `split_giant_tour`):** Generates diverse elite starting solutions and optimally partitions giant TSP tours into feasible vehicle routes via Prins dynamic programming.
2. **Rich Variable Neighborhood Descent (`local_search_vnd`):** Applies intra-route `2-opt`, `Or-opt (1..3)`, and `3-opt`, followed by inter-route `Relocate (1..3)`, `Swap (1-1, 2-1, 2-2)`, `2-opt*`, and cyclic 3-route exchange (`R1 -> R2 -> R3 -> R1`).
3. **Diversification & Tunneling (`sa_refine`, `sa_penalized_refine`, `ruin_and_recreate`, `order_crossover`):** Escapes local minima using capacity-penalized Simulated Annealing with exact capacity repair, Shaw/route/string ruin + regret-2/3 recreate, and Order Crossover.
4. **Exact Verification (`exact_verify_routes`):** Independently validates every customer ID (`1..N`, zero duplicates or omissions), vehicle load limits (`load <= capacity`), and both `round()` and `Decimal(..., ROUND_HALF_UP)` leg sums down to `0.01`.

## Verification

Compile and run the automated unit tests against the bundled synthetic 25-customer benchmark (`samples/synthetic-cvrp-25.json`):

```bash
python -B -X utf8 -W error -m py_compile solver.py tests/testsolver.py
python -B -X utf8 -W error tests/testsolver.py
```

Or with `pytest`:

```bash
pytest
```

Verified checks cover:
- Exact distance rounding parity (`round` vs `Decimal ROUND_HALF_UP`)
- Strict rejection of overloaded routes and missing customer nodes
- Seeded single-worker determinism (`workers=1` produces reproducible routes for a fixed seed and budget)
- End-to-end CLI execution writing verified JSON solutions

## Quickstart

Solve the bundled 25-customer synthetic CVRP instance:

```bash
python -B -X utf8 -W error solver.py --seconds 1.5 --workers 1
```

Save routes and verification metrics to JSON:

```bash
python -B -X utf8 -W error solver.py --input samples/synthetic-cvrp-25.json --output solved-routes.json --seconds 2.0 --workers 4
```

## License

MIT License - see [LICENSE](LICENSE).
