# -*- coding: utf-8 -*-
"""
Deterministic Capacitated Vehicle Routing Problem (CVRP) Metaheuristic Solver.
Combines Clarke-Wright savings, randomized polar sweep, Prins exact Split DP,
rich Variable Neighborhood Descent (2-opt, 3-opt, Or-opt, Relocate 1..3,
Swap 1-1/2-1/2-2, 2-opt*, cyclic 3-route exchange), Simulated Annealing
(feasible and capacity-penalized tunneling), and Large Neighborhood Search
(Shaw/route/string ruin + regret-2/3 recreate) with Decimal route verification.
"""

from __future__ import annotations

import argparse
import json
import math
import os
# Deterministic heuristic search only (non-cryptographic)
import random  # nosec B311
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Optional

sys.dont_write_bytecode = True

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SAMPLE_PATH = BASE_DIR / "samples" / "synthetic-cvrp-25.json"


def build_dist_matrix(coords: list[list[float]]) -> list[list[int]]:
    """Build symmetric integer-cent Euclidean distance matrix rounded to 2 decimals."""
    n = len(coords)
    mat = [[0] * n for _ in range(n)]
    for i in range(n):
        xi, yi = coords[i]
        for j in range(i + 1, n):
            xj, yj = coords[j]
            d = round(math.hypot(xi - xj, yi - yj), 2)
            c = int(round(d * 100))
            mat[i][j] = c
            mat[j][i] = c
    return mat


def build_neighbors(dist: list[list[int]], depot: int = 0, k: int = 24) -> list[list[int]]:
    """Precompute up to k nearest non-depot neighbors for each customer."""
    n = len(dist)
    nbrs: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        if i == depot:
            continue
        cands = [j for j in range(n) if j != depot and j != i]
        cands.sort(key=lambda j: dist[i][j])
        nbrs[i] = cands[:k]
    return nbrs


def route_cost_cents(route: list[int], dist: list[list[int]], depot: int = 0) -> int:
    """Compute single route cost in integer cents including depot departure and return."""
    if not route:
        return 0
    total = dist[depot][route[0]]
    for i in range(len(route) - 1):
        total += dist[route[i]][route[i + 1]]
    total += dist[route[-1]][depot]
    return total


def solution_cost_cents(routes: list[list[int]], dist: list[list[int]], depot: int = 0) -> int:
    """Compute total solution cost across all non-empty routes in integer cents."""
    return sum(route_cost_cents(r, dist, depot) for r in routes if r)


def exact_verify_routes(data: dict[str, Any], routes: list[list[int]]) -> dict[str, Any]:
    """Verify customer coverage, vehicle capacity limits, and exact Decimal distance sums."""
    coords = data["coords"]
    demand = data["demand"]
    cap = int(data["capacity"])
    depot = int(data.get("depot", 0))
    n = len(coords)
    expected = set(range(n)) - {depot}
    seen: list[int] = []
    max_load = 0
    route_loads: list[int] = []
    total_float = 0.0
    total_dec = Decimal("0.00")

    for r in routes:
        if not r:
            raise ValueError("Empty route in solution")
        load = 0
        prev = depot
        for node in r:
            if (
                not isinstance(node, int)
                or isinstance(node, bool)
                or node == depot
                or node < 0
                or node >= n
            ):
                raise ValueError(f"Invalid customer id: {node!r}")
            seen.append(node)
            load += int(demand[node])
            leg_raw = math.hypot(
                coords[prev][0] - coords[node][0],
                coords[prev][1] - coords[node][1],
            )
            total_float += round(leg_raw, 2)
            total_dec += Decimal(str(leg_raw)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            prev = node
        leg_raw = math.hypot(
            coords[prev][0] - coords[depot][0],
            coords[prev][1] - coords[depot][1],
        )
        total_float += round(leg_raw, 2)
        total_dec += Decimal(str(leg_raw)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if load > cap:
            raise ValueError(f"Capacity exceeded: {load} > {cap} in route {r}")
        route_loads.append(load)
        if load > max_load:
            max_load = load

    if len(seen) != len(expected) or set(seen) != expected:
        missing = expected - set(seen)
        raise ValueError(
            f"Customer coverage mismatch: seen={len(seen)}, expected={len(expected)}, missing={sorted(missing)[:5]}"
        )

    length_round = round(total_float, 2)
    length_dec = float(total_dec)
    raw_baseline = data.get("baseline_length")
    baseline = float(raw_baseline) if raw_baseline is not None else None
    improvement_abs = round(baseline - length_round, 2) if baseline else None
    improvement_pct = (
        round((baseline - length_round) / baseline * 100.0, 2)
        if baseline and baseline > 0
        else None
    )

    return {
        "valid": True,
        "length_python_round": length_round,
        "length_decimal_half_up": length_dec,
        "rounding_exact_match": abs(length_round - length_dec) < 1e-9,
        "baseline_length": baseline,
        "improvement_abs": improvement_abs,
        "improvement_pct": improvement_pct,
        "num_routes": len(routes),
        "max_load": max_load,
        "capacity": cap,
        "route_loads": route_loads,
    }


def clarke_wright(
    demand: list[int],
    cap: int,
    dist: list[list[int]],
    depot: int = 0,
    lam: float = 1.0,
) -> list[list[int]]:
    """Construct feasible initial routes via parameterized Clarke-Wright savings."""
    n = len(demand)
    customers = [i for i in range(n) if i != depot]
    routes: dict[int, list[int]] = {i: [i] for i in customers}
    loads: dict[int, int] = {i: demand[i] for i in customers}
    node_to_rid: dict[int, int] = {i: i for i in customers}

    savings = []
    for idx_i in range(len(customers)):
        i = customers[idx_i]
        di = dist[depot][i]
        for idx_j in range(idx_i + 1, len(customers)):
            j = customers[idx_j]
            s = di + dist[depot][j] - lam * dist[i][j]
            savings.append((s, i, j))
    savings.sort(reverse=True)

    for _, i, j in savings:
        ri = node_to_rid[i]
        rj = node_to_rid[j]
        if ri == rj or loads[ri] + loads[rj] > cap:
            continue
        r1 = routes[ri]
        r2 = routes[rj]
        merged = None
        if r1[-1] == i and r2[0] == j:
            merged = r1 + r2
        elif r1[0] == i and r2[-1] == j:
            merged = r2 + r1
        elif r1[-1] == i and r2[-1] == j:
            merged = r1 + r2[::-1]
        elif r1[0] == i and r2[0] == j:
            merged = r1[::-1] + r2
        if merged is not None:
            routes[ri] = merged
            loads[ri] += loads[rj]
            for node in r2:
                node_to_rid[node] = ri
            del routes[rj]
            del loads[rj]
    return list(routes.values())


def sweep_init(
    coords: list[list[float]],
    demand: list[int],
    cap: int,
    rng: random.Random,
    depot: int = 0,
) -> list[list[int]]:
    """Construct feasible routes using a randomized polar angle sweep around the depot."""
    dx0, dy0 = coords[depot]
    angle_offset = rng.uniform(0.0, 2.0 * math.pi)
    reverse = rng.choice([True, False])  # nosec B311
    items = []
    for i in range(len(coords)):
        if i == depot:
            continue
        ang = (math.atan2(coords[i][1] - dy0, coords[i][0] - dx0) - angle_offset) % (
            2.0 * math.pi
        )
        items.append((ang, i))
    items.sort(reverse=reverse)
    routes: list[list[int]] = []
    cur: list[int] = []
    cur_load = 0
    for _, node in items:
        if cur_load + demand[node] > cap and cur:
            routes.append(cur)
            cur = [node]
            cur_load = demand[node]
        else:
            cur.append(node)
            cur_load += demand[node]
    if cur:
        routes.append(cur)
    return routes


def split_giant_tour(
    tour: list[int],
    demand: list[int],
    cap: int,
    dist: list[list[int]],
    depot: int = 0,
) -> list[list[int]]:
    """Partition a giant TSP tour into optimal feasible CVRP routes via Prins Split DP."""
    m = len(tour)
    inf = 10**15
    v = [inf] * (m + 1)
    pred = [0] * (m + 1)
    v[0] = 0
    for i in range(m):
        load = 0
        cost = 0
        prev = depot
        for j in range(i, m):
            node = tour[j]
            load += demand[node]
            if load > cap:
                break
            cost += dist[prev][node]
            total = v[i] + cost + dist[node][depot]
            if total < v[j + 1]:
                v[j + 1] = total
                pred[j + 1] = i
            prev = node
    routes: list[list[int]] = []
    cur = m
    while cur > 0:
        start = pred[cur]
        routes.append(tour[start:cur])
        cur = start
    routes.reverse()
    return routes


def two_opt_route(r: list[int], dist: list[list[int]], depot: int = 0) -> bool:
    """Apply intra-route best-improvement 2-opt."""
    n = len(r)
    if n < 3:
        return False
    improved = False
    while True:
        best_delta = 0
        best_pair = None
        for i in range(n - 1):
            a = depot if i == 0 else r[i - 1]
            b = r[i]
            dab = dist[a][b]
            for j in range(i + 1, n):
                c = r[j]
                d = depot if j == n - 1 else r[j + 1]
                delta = (dist[a][c] + dist[b][d]) - (dab + dist[c][d])
                if delta < best_delta:
                    best_delta = delta
                    best_pair = (i, j)
        if best_pair is not None:
            i, j = best_pair
            r[i : j + 1] = reversed(r[i : j + 1])
            improved = True
        else:
            break
    return improved


def or_opt_route(r: list[int], dist: list[list[int]], depot: int = 0) -> bool:
    """Apply intra-route Or-opt relocating segments of length 1..3 (forward and reversed)."""
    improved_any = False
    while True:
        found = False
        n = len(r)
        for seg_len in (1, 2, 3):
            if n <= seg_len:
                continue
            for i in range(n - seg_len + 1):
                prev_i = depot if i == 0 else r[i - 1]
                first = r[i]
                last = r[i + seg_len - 1]
                next_i = depot if i + seg_len == n else r[i + seg_len]
                rem_delta = dist[prev_i][next_i] - dist[prev_i][first] - dist[last][next_i]
                for pos in range(n - seg_len + 1):
                    if pos == i:
                        continue
                    if pos < i:
                        a = depot if pos == 0 else r[pos - 1]
                        b = r[pos]
                    else:
                        idx_b = pos + seg_len
                        a = r[idx_b - 1]
                        b = depot if idx_b == n else r[idx_b]
                    ins_delta = dist[a][first] + dist[last][b] - dist[a][b]
                    if rem_delta + ins_delta < 0:
                        seg = r[i : i + seg_len]
                        del r[i : i + seg_len]
                        r[pos:pos] = seg
                        found = True
                        improved_any = True
                        break
                    ins_rev = dist[a][last] + dist[first][b] - dist[a][b]
                    if seg_len > 1 and rem_delta + ins_rev < 0:
                        seg = list(reversed(r[i : i + seg_len]))
                        del r[i : i + seg_len]
                        r[pos:pos] = seg
                        found = True
                        improved_any = True
                        break
                if found:
                    break
            if found:
                break
        if not found:
            break
    return improved_any


def three_opt_route(r: list[int], dist: list[list[int]], depot: int = 0) -> bool:
    """Apply exact intra-route 3-opt over all 3-cut reconnections."""
    n = len(r)
    if n < 5:
        return False
    improved_any = False
    while True:
        best_cost = route_cost_cents(r, dist, depot)
        best_cand: Optional[list[int]] = None
        for i in range(1, n - 3):
            for j in range(i + 1, n - 1):
                for k in range(j + 1, n):
                    a = r[:i]
                    b = r[i:j]
                    c = r[j:k]
                    d = r[k:]
                    br = b[::-1]
                    cr = c[::-1]
                    cands = (
                        a + br + cr + d,
                        a + c + b + d,
                        a + c + br + d,
                        a + cr + b + d,
                    )
                    for cand in cands:
                        cc = route_cost_cents(cand, dist, depot)
                        if cc < best_cost:
                            best_cost = cc
                            best_cand = cand
        if best_cand is not None:
            r[:] = best_cand
            improved_any = True
        else:
            break
    return improved_any


def polish_route(r: list[int], dist: list[list[int]], depot: int = 0) -> None:
    """Run intra-route 2-opt, Or-opt, and 3-opt to a local optimum."""
    while two_opt_route(r, dist, depot) or or_opt_route(r, dist, depot) or three_opt_route(r, dist, depot):
        pass


def local_search_vnd(
    routes: list[list[int]],
    demand: list[int],
    cap: int,
    dist: list[list[int]],
    depot: int = 0,
) -> list[list[int]]:
    """Run inter-route VND (Relocate 1..3, Swap 1-1/2-1/2-2, 2-opt*, cyclic 3-route exchange)."""
    routes = [list(r) for r in routes if r]
    loads = [sum(demand[u] for u in r) for r in routes]
    for r in routes:
        polish_route(r, dist, depot)

    while True:
        improved = False
        nr = len(routes)

        # 1. Inter-route Relocate(1)
        best_delta = 0
        best_move = None
        for ri in range(nr):
            r1 = routes[ri]
            n1 = len(r1)
            for i in range(n1):
                u = r1[i]
                du = demand[u]
                prev_u = depot if i == 0 else r1[i - 1]
                next_u = depot if i == n1 - 1 else r1[i + 1]
                rem = dist[prev_u][next_u] - dist[prev_u][u] - dist[u][next_u]
                for rj in range(nr):
                    if ri == rj or loads[rj] + du > cap:
                        continue
                    r2 = routes[rj]
                    n2 = len(r2)
                    for pos in range(n2 + 1):
                        a = depot if pos == 0 else r2[pos - 1]
                        b = depot if pos == n2 else r2[pos]
                        delta = rem + dist[a][u] + dist[u][b] - dist[a][b]
                        if delta < best_delta:
                            best_delta = delta
                            best_move = (ri, i, rj, pos)
        if best_move is not None:
            ri, i, rj, pos = best_move
            u = routes[ri].pop(i)
            routes[rj].insert(pos, u)
            du = demand[u]
            loads[ri] -= du
            loads[rj] += du
            polish_route(routes[rj], dist, depot)
            if not routes[ri]:
                routes.pop(ri)
                loads.pop(ri)
            else:
                polish_route(routes[ri], dist, depot)
            improved = True
            continue

        # 2. Inter-route Relocate(2) and Relocate(3)
        best_delta = 0
        best_rel_seg = None
        for seg_len in (2, 3):
            for ri in range(nr):
                r1 = routes[ri]
                n1 = len(r1)
                if n1 < seg_len:
                    continue
                for i in range(n1 - seg_len + 1):
                    seg = r1[i : i + seg_len]
                    dseg = sum(demand[x] for x in seg)
                    a1 = depot if i == 0 else r1[i - 1]
                    b1 = depot if i + seg_len == n1 else r1[i + seg_len]
                    seg_internal = sum(dist[seg[t]][seg[t + 1]] for t in range(seg_len - 1))
                    rem = dist[a1][b1] - (dist[a1][seg[0]] + seg_internal + dist[seg[-1]][b1])
                    for rj in range(nr):
                        if ri == rj or loads[rj] + dseg > cap:
                            continue
                        r2 = routes[rj]
                        n2 = len(r2)
                        for pos in range(n2 + 1):
                            a2 = depot if pos == 0 else r2[pos - 1]
                            b2 = depot if pos == n2 else r2[pos]
                            d_fwd = rem + dist[a2][seg[0]] + seg_internal + dist[seg[-1]][b2] - dist[a2][b2]
                            if d_fwd < best_delta:
                                best_delta = d_fwd
                                best_rel_seg = (ri, i, seg_len, rj, pos, False)
                            d_rev = rem + dist[a2][seg[-1]] + seg_internal + dist[seg[0]][b2] - dist[a2][b2]
                            if d_rev < best_delta:
                                best_delta = d_rev
                                best_rel_seg = (ri, i, seg_len, rj, pos, True)
        if best_rel_seg is not None:
            ri, i, seg_len, rj, pos, rev = best_rel_seg
            seg = routes[ri][i : i + seg_len]
            del routes[ri][i : i + seg_len]
            if rev:
                seg = seg[::-1]
            routes[rj][pos:pos] = seg
            dseg = sum(demand[x] for x in seg)
            loads[ri] -= dseg
            loads[rj] += dseg
            polish_route(routes[rj], dist, depot)
            if not routes[ri]:
                routes.pop(ri)
                loads.pop(ri)
            else:
                polish_route(routes[ri], dist, depot)
            improved = True
            continue

        # 3. Inter-route Swap(1, 1)
        best_delta = 0
        best_swap = None
        for ri in range(nr):
            r1 = routes[ri]
            n1 = len(r1)
            for rj in range(ri + 1, nr):
                r2 = routes[rj]
                n2 = len(r2)
                for i in range(n1):
                    u = r1[i]
                    du = demand[u]
                    a1 = depot if i == 0 else r1[i - 1]
                    b1 = depot if i == n1 - 1 else r1[i + 1]
                    base1 = dist[a1][u] + dist[u][b1]
                    for j in range(n2):
                        v = r2[j]
                        dv = demand[v]
                        if loads[ri] - du + dv > cap or loads[rj] - dv + du > cap:
                            continue
                        a2 = depot if j == 0 else r2[j - 1]
                        b2 = depot if j == n2 - 1 else r2[j + 1]
                        delta = (dist[a1][v] + dist[v][b1] - base1) + (
                            dist[a2][u] + dist[u][b2] - dist[a2][v] - dist[v][b2]
                        )
                        if delta < best_delta:
                            best_delta = delta
                            best_swap = (ri, i, rj, j)
        if best_swap is not None:
            ri, i, rj, j = best_swap
            u, v = routes[ri][i], routes[rj][j]
            routes[ri][i], routes[rj][j] = v, u
            diff = demand[v] - demand[u]
            loads[ri] += diff
            loads[rj] -= diff
            polish_route(routes[ri], dist, depot)
            polish_route(routes[rj], dist, depot)
            improved = True
            continue

        # 4. Inter-route Swap(2, 1)
        best_delta = 0
        best_s21 = None
        for ri in range(nr):
            r1 = routes[ri]
            n1 = len(r1)
            if n1 < 2:
                continue
            for i in range(n1 - 1):
                u1, u2 = r1[i], r1[i + 1]
                du = demand[u1] + demand[u2]
                a1 = depot if i == 0 else r1[i - 1]
                b1 = depot if i + 2 == n1 else r1[i + 2]
                base1 = dist[a1][u1] + dist[u1][u2] + dist[u2][b1]
                for rj in range(nr):
                    if ri == rj:
                        continue
                    r2 = routes[rj]
                    n2 = len(r2)
                    for j in range(n2):
                        v = r2[j]
                        dv = demand[v]
                        if loads[ri] - du + dv > cap or loads[rj] - dv + du > cap:
                            continue
                        a2 = depot if j == 0 else r2[j - 1]
                        b2 = depot if j == n2 - 1 else r2[j + 1]
                        base2 = dist[a2][v] + dist[v][b2]
                        d1 = dist[a1][v] + dist[v][b1] - base1
                        d2_fwd = dist[a2][u1] + dist[u1][u2] + dist[u2][b2] - base2
                        d2_rev = dist[a2][u2] + dist[u2][u1] + dist[u1][b2] - base2
                        if d1 + d2_fwd < best_delta:
                            best_delta = d1 + d2_fwd
                            best_s21 = (ri, i, rj, j, False)
                        if d1 + d2_rev < best_delta:
                            best_delta = d1 + d2_rev
                            best_s21 = (ri, i, rj, j, True)
        if best_s21 is not None:
            ri, i, rj, j, rev = best_s21
            u1, u2 = routes[ri][i], routes[ri][i + 1]
            v = routes[rj][j]
            routes[ri][i : i + 2] = [v]
            routes[rj][j : j + 1] = [u2, u1] if rev else [u1, u2]
            diff = demand[v] - (demand[u1] + demand[u2])
            loads[ri] += diff
            loads[rj] -= diff
            polish_route(routes[ri], dist, depot)
            polish_route(routes[rj], dist, depot)
            improved = True
            continue

        # 5. Inter-route Swap(2, 2)
        best_delta = 0
        best_s22 = None
        for ri in range(nr):
            r1 = routes[ri]
            n1 = len(r1)
            if n1 < 2:
                continue
            for rj in range(ri + 1, nr):
                r2 = routes[rj]
                n2 = len(r2)
                if n2 < 2:
                    continue
                for i in range(n1 - 1):
                    u1, u2 = r1[i], r1[i + 1]
                    du = demand[u1] + demand[u2]
                    a1 = depot if i == 0 else r1[i - 1]
                    b1 = depot if i + 2 == n1 else r1[i + 2]
                    base1 = dist[a1][u1] + dist[u1][u2] + dist[u2][b1]
                    for j in range(n2 - 1):
                        v1, v2 = r2[j], r2[j + 1]
                        dv = demand[v1] + demand[v2]
                        if loads[ri] - du + dv > cap or loads[rj] - dv + du > cap:
                            continue
                        a2 = depot if j == 0 else r2[j - 1]
                        b2 = depot if j + 2 == n2 else r2[j + 2]
                        base2 = dist[a2][v1] + dist[v1][v2] + dist[v2][b2]
                        d1_f = dist[a1][v1] + dist[v1][v2] + dist[v2][b1] - base1
                        d1_r = dist[a1][v2] + dist[v2][v1] + dist[v1][b1] - base1
                        d2_f = dist[a2][u1] + dist[u1][u2] + dist[u2][b2] - base2
                        d2_r = dist[a2][u2] + dist[u2][u1] + dist[u1][b2] - base2
                        rev_u = d2_r < d2_f
                        rev_v = d1_r < d1_f
                        tot = (d1_r if rev_v else d1_f) + (d2_r if rev_u else d2_f)
                        if tot < best_delta:
                            best_delta = tot
                            best_s22 = (ri, i, rj, j, rev_u, rev_v)
        if best_s22 is not None:
            ri, i, rj, j, rev_u, rev_v = best_s22
            u1, u2 = routes[ri][i], routes[ri][i + 1]
            v1, v2 = routes[rj][j], routes[rj][j + 1]
            routes[ri][i : i + 2] = [v2, v1] if rev_v else [v1, v2]
            routes[rj][j : j + 2] = [u2, u1] if rev_u else [u1, u2]
            diff = (demand[v1] + demand[v2]) - (demand[u1] + demand[u2])
            loads[ri] += diff
            loads[rj] -= diff
            polish_route(routes[ri], dist, depot)
            polish_route(routes[rj], dist, depot)
            improved = True
            continue

        # 6. Inter-route 2-opt*
        best_delta = 0
        best_2star = None
        for ri in range(nr):
            r1 = routes[ri]
            n1 = len(r1)
            pref1 = [0] * (n1 + 1)
            for k in range(n1):
                pref1[k + 1] = pref1[k] + demand[r1[k]]
            l1 = loads[ri]
            for rj in range(ri + 1, nr):
                r2 = routes[rj]
                n2 = len(r2)
                pref2 = [0] * (n2 + 1)
                for k in range(n2):
                    pref2[k + 1] = pref2[k] + demand[r2[k]]
                l2 = loads[rj]
                for i in range(n1 + 1):
                    head1_l = pref1[i]
                    tail1_l = l1 - head1_l
                    a1 = depot if i == 0 else r1[i - 1]
                    b1 = depot if i == n1 else r1[i]
                    d_a1_b1 = dist[a1][b1]
                    for j in range(n2 + 1):
                        head2_l = pref2[j]
                        tail2_l = l2 - head2_l
                        a2 = depot if j == 0 else r2[j - 1]
                        b2 = depot if j == n2 else r2[j]
                        cut = d_a1_b1 + dist[a2][b2]
                        if head1_l + tail2_l <= cap and head2_l + tail1_l <= cap:
                            delta = dist[a1][b2] + dist[a2][b1] - cut
                            if delta < best_delta:
                                best_delta = delta
                                best_2star = (ri, rj, i, j, False)
                        if head1_l + head2_l <= cap and tail1_l + tail2_l <= cap:
                            delta = dist[a1][a2] + dist[b1][b2] - cut
                            if delta < best_delta:
                                best_delta = delta
                                best_2star = (ri, rj, i, j, True)
        if best_2star is not None:
            ri, rj, i, j, rev_cross = best_2star
            r1, r2 = routes[ri], routes[rj]
            if not rev_cross:
                nr1 = r1[:i] + r2[j:]
                nr2 = r2[:j] + r1[i:]
            else:
                nr1 = r1[:i] + r2[:j][::-1]
                nr2 = r1[i:][::-1] + r2[j:]
            new_routes = []
            for k in range(nr):
                if k == ri:
                    if nr1:
                        new_routes.append(nr1)
                elif k == rj:
                    if nr2:
                        new_routes.append(nr2)
                else:
                    new_routes.append(routes[k])
            routes = new_routes
            loads = [sum(demand[u] for u in r) for r in routes]
            for r in routes:
                polish_route(r, dist, depot)
            improved = True
            continue

        if not improved:
            break

    # 7. Cyclic 3-route exchange (R1 -> R2 -> R3 -> R1)
    while True:
        improved_3 = False
        nr = len(routes)
        if nr >= 3:
            best_ins: dict[tuple[int, int], tuple[int, int]] = {}
            for rj in range(nr):
                r2 = routes[rj]
                n2 = len(r2)
                for u in range(len(demand)):
                    if u == depot:
                        continue
                    best_d = 10**12
                    best_p = 0
                    for pos in range(n2 + 1):
                        a = depot if pos == 0 else r2[pos - 1]
                        b = depot if pos == n2 else r2[pos]
                        d_ins = dist[a][u] + dist[u][b] - dist[a][b]
                        if d_ins < best_d:
                            best_d = d_ins
                            best_p = pos
                    best_ins[(u, rj)] = (best_d, best_p)

            best_cycle = None
            best_cycle_delta = 0
            arcs_12: list[tuple[int, int, int, int, int]] = []
            for ri in range(nr):
                r1 = routes[ri]
                n1 = len(r1)
                for i in range(n1):
                    u = r1[i]
                    a1 = depot if i == 0 else r1[i - 1]
                    b1 = depot if i == n1 - 1 else r1[i + 1]
                    rem_u = dist[a1][b1] - dist[a1][u] - dist[u][b1]
                    for rj in range(nr):
                        if ri == rj:
                            continue
                        ins_d, ins_p = best_ins[(u, rj)]
                        arcs_12.append((rem_u + ins_d, ri, i, rj, ins_p))
            arcs_12.sort(key=lambda x: x[0])

            for d12, ri, i, rj, pos_u in arcs_12[:60]:
                if d12 > 300:
                    break
                u = routes[ri][i]
                du = demand[u]
                r2 = routes[rj]
                n2 = len(r2)
                for j in range(n2):
                    v = r2[j]
                    dv = demand[v]
                    if loads[rj] + du - dv > cap:
                        continue
                    a2 = depot if j == 0 else r2[j - 1]
                    b2 = depot if j == n2 - 1 else r2[j + 1]
                    rem_v = dist[a2][b2] - dist[a2][v] - dist[v][b2]
                    for rk in range(nr):
                        if rk == ri or rk == rj:
                            continue
                        ins_v, pos_v = best_ins[(v, rk)]
                        d123 = d12 + rem_v + ins_v
                        if d123 > 350:
                            continue
                        r3 = routes[rk]
                        n3 = len(r3)
                        for k in range(n3):
                            w = r3[k]
                            dw = demand[w]
                            if loads[rk] + dv - dw > cap or loads[ri] - du + dw > cap:
                                continue
                            a3 = depot if k == 0 else r3[k - 1]
                            b3 = depot if k == n3 - 1 else r3[k + 1]
                            rem_w = dist[a3][b3] - dist[a3][w] - dist[w][b3]
                            ins_w, pos_w = best_ins[(w, ri)]
                            tot_est = d123 + rem_w + ins_w
                            if tot_est < best_cycle_delta:
                                nr1 = list(routes[ri])
                                nr1.pop(i)
                                p_w = min(pos_w, len(nr1))
                                nr1.insert(p_w, w)
                                nr2 = list(routes[rj])
                                nr2.pop(j)
                                p_u = min(pos_u, len(nr2))
                                nr2.insert(p_u, u)
                                nr3 = list(routes[rk])
                                nr3.pop(k)
                                p_v = min(pos_v, len(nr3))
                                nr3.insert(p_v, v)
                                old_3 = (
                                    route_cost_cents(routes[ri], dist, depot)
                                    + route_cost_cents(routes[rj], dist, depot)
                                    + route_cost_cents(routes[rk], dist, depot)
                                )
                                new_3 = (
                                    route_cost_cents(nr1, dist, depot)
                                    + route_cost_cents(nr2, dist, depot)
                                    + route_cost_cents(nr3, dist, depot)
                                )
                                exact_d = new_3 - old_3
                                if exact_d < best_cycle_delta:
                                    best_cycle_delta = exact_d
                                    best_cycle = (ri, nr1, rj, nr2, rk, nr3)
            if best_cycle is not None:
                ri, nr1, rj, nr2, rk, nr3 = best_cycle
                routes[ri] = nr1
                routes[rj] = nr2
                routes[rk] = nr3
                routes = [r for r in routes if r]
                loads = [sum(demand[x] for x in r) for r in routes]
                for r in routes:
                    polish_route(r, dist, depot)
                improved_3 = True
        if not improved_3:
            break

    return [r for r in routes if r]


def sa_refine(
    routes: list[list[int]],
    demand: list[int],
    cap: int,
    dist: list[list[int]],
    nbrs: list[list[int]],
    rng: random.Random,
    steps: int = 8000,
    t_start: float = 250.0,
    t_end: float = 5.0,
    depot: int = 0,
) -> tuple[list[list[int]], int]:
    """Run feasible Simulated Annealing with neighbor-list filtering."""
    work = [list(r) for r in routes if r]
    loads = [sum(demand[u] for u in r) for r in work]
    cur_cost = solution_cost_cents(work, dist, depot)
    best_cost = cur_cost
    best_routes = [list(r) for r in work]

    pos_map: dict[int, tuple[int, int]] = {}
    for ri, r in enumerate(work):
        for idx, u in enumerate(r):
            pos_map[u] = (ri, idx)

    nodes = list(pos_map.keys())
    cool = (t_end / max(1.0, t_start)) ** (1.0 / max(1, steps))
    temp = t_start

    for _ in range(steps):
        u = rng.choice(nodes)  # nosec B311
        ri, i = pos_map[u]
        r1 = work[ri]
        n1 = len(r1)
        v = rng.choice(nbrs[u])  # nosec B311
        rj, j = pos_map[v]
        if ri == rj:
            if n1 >= 4:
                a_idx = rng.randint(0, n1 - 2)  # nosec B311
                b_idx = rng.randint(a_idx + 1, n1 - 1)  # nosec B311
                a = depot if a_idx == 0 else r1[a_idx - 1]
                b = r1[a_idx]
                c = r1[b_idx]
                d = depot if b_idx == n1 - 1 else r1[b_idx + 1]
                delta = (dist[a][c] + dist[b][d]) - (dist[a][b] + dist[c][d])
                if delta <= 0 or rng.random() < math.exp(-delta / max(0.5, temp)):  # nosec B311
                    r1[a_idx : b_idx + 1] = reversed(r1[a_idx : b_idx + 1])
                    for p in range(a_idx, b_idx + 1):
                        pos_map[r1[p]] = (ri, p)
                    cur_cost += delta
                    if cur_cost < best_cost:
                        best_cost = cur_cost
                        best_routes = [list(x) for x in work]
            temp *= cool
            continue

        r2 = work[rj]
        n2 = len(r2)
        op = rng.random()  # nosec B311

        if op < 0.45:
            du = demand[u]
            if loads[rj] + du <= cap:
                prev_u = depot if i == 0 else r1[i - 1]
                next_u = depot if i == n1 - 1 else r1[i + 1]
                rem = dist[prev_u][next_u] - dist[prev_u][u] - dist[u][next_u]
                ins_pos = j if rng.random() < 0.5 else j + 1  # nosec B311
                a2 = depot if ins_pos == 0 else r2[ins_pos - 1]
                b2 = depot if ins_pos == n2 else r2[ins_pos]
                delta = rem + dist[a2][u] + dist[u][b2] - dist[a2][b2]
                if delta <= 0 or rng.random() < math.exp(-delta / max(0.5, temp)):  # nosec B311
                    r1.pop(i)
                    r2.insert(ins_pos, u)
                    loads[ri] -= du
                    loads[rj] += du
                    cur_cost += delta
                    if not r1:
                        work.pop(ri)
                        loads.pop(ri)
                        pos_map.clear()
                        for ridx, rr in enumerate(work):
                            for pidx, node in enumerate(rr):
                                pos_map[node] = (ridx, pidx)
                    else:
                        for pidx in range(i, len(r1)):
                            pos_map[r1[pidx]] = (ri, pidx)
                        for pidx in range(ins_pos, len(r2)):
                            pos_map[r2[pidx]] = (rj, pidx)
                    if cur_cost < best_cost:
                        best_cost = cur_cost
                        best_routes = [list(x) for x in work]
        elif op < 0.80:
            du, dv = demand[u], demand[v]
            if loads[ri] - du + dv <= cap and loads[rj] - dv + du <= cap:
                a1 = depot if i == 0 else r1[i - 1]
                b1 = depot if i == n1 - 1 else r1[i + 1]
                a2 = depot if j == 0 else r2[j - 1]
                b2 = depot if j == n2 - 1 else r2[j + 1]
                delta = (dist[a1][v] + dist[v][b1] - dist[a1][u] - dist[u][b1]) + (
                    dist[a2][u] + dist[u][b2] - dist[a2][v] - dist[v][b2]
                )
                if delta <= 0 or rng.random() < math.exp(-delta / max(0.5, temp)):  # nosec B311
                    r1[i], r2[j] = v, u
                    pos_map[v] = (ri, i)
                    pos_map[u] = (rj, j)
                    loads[ri] += dv - du
                    loads[rj] += du - dv
                    cur_cost += delta
                    if cur_cost < best_cost:
                        best_cost = cur_cost
                        best_routes = [list(x) for x in work]
        else:
            rev_cross = rng.random() < 0.4  # nosec B311
            h1 = sum(demand[x] for x in r1[:i])
            t1 = loads[ri] - h1
            h2 = sum(demand[x] for x in r2[:j])
            t2 = loads[rj] - h2
            a1 = depot if i == 0 else r1[i - 1]
            b1 = r1[i]
            a2 = depot if j == 0 else r2[j - 1]
            b2 = r2[j]
            cut = dist[a1][b1] + dist[a2][b2]
            if not rev_cross and h1 + t2 <= cap and h2 + t1 <= cap:
                delta = dist[a1][b2] + dist[a2][b1] - cut
                if delta <= 0 or rng.random() < math.exp(-delta / max(0.5, temp)):  # nosec B311
                    nr1 = r1[:i] + r2[j:]
                    nr2 = r2[:j] + r1[i:]
                    work[ri], work[rj] = nr1, nr2
                    work = [x for x in work if x]
                    loads = [sum(demand[x] for x in rr) for rr in work]
                    pos_map.clear()
                    for ridx, rr in enumerate(work):
                        for pidx, node in enumerate(rr):
                            pos_map[node] = (ridx, pidx)
                    cur_cost += delta
                    if cur_cost < best_cost:
                        best_cost = cur_cost
                        best_routes = [list(x) for x in work]
            elif rev_cross and h1 + h2 <= cap and t1 + t2 <= cap:
                delta = dist[a1][a2] + dist[b1][b2] - cut
                if delta <= 0 or rng.random() < math.exp(-delta / max(0.5, temp)):  # nosec B311
                    nr1 = r1[:i] + r2[:j][::-1]
                    nr2 = r1[i:][::-1] + r2[j:]
                    work[ri], work[rj] = nr1, nr2
                    work = [x for x in work if x]
                    loads = [sum(demand[x] for x in rr) for rr in work]
                    pos_map.clear()
                    for ridx, rr in enumerate(work):
                        for pidx, node in enumerate(rr):
                            pos_map[node] = (ridx, pidx)
                    cur_cost += delta
                    if cur_cost < best_cost:
                        best_cost = cur_cost
                        best_routes = [list(x) for x in work]
        temp *= cool

    return best_routes, best_cost


def repair_capacity(
    routes: list[list[int]],
    demand: list[int],
    cap: int,
    dist: list[list[int]],
    depot: int = 0,
) -> list[list[int]]:
    """Repair overloaded routes with minimum insertion cost increase."""
    work = [list(r) for r in routes if r]
    loads = [sum(demand[u] for u in r) for r in work]
    while any(ld > cap for ld in loads):
        over_ri = max(range(len(work)), key=lambda idx: loads[idx] - cap)
        r_over = work[over_ri]
        best_action = None
        best_delta = 10**12
        for i, u in enumerate(r_over):
            du = demand[u]
            a1 = depot if i == 0 else r_over[i - 1]
            b1 = depot if i == len(r_over) - 1 else r_over[i + 1]
            rem = dist[a1][b1] - dist[a1][u] - dist[u][b1]
            for rj, r2 in enumerate(work):
                if rj == over_ri or loads[rj] + du > cap:
                    continue
                n2 = len(r2)
                for pos in range(n2 + 1):
                    a2 = depot if pos == 0 else r2[pos - 1]
                    b2 = depot if pos == n2 else r2[pos]
                    d_move = rem + dist[a2][u] + dist[u][b2] - dist[a2][b2]
                    if d_move < best_delta:
                        best_delta = d_move
                        best_action = ("rel", i, rj, pos)
            for rj, r2 in enumerate(work):
                if rj == over_ri:
                    continue
                for j, v in enumerate(r2):
                    dv = demand[v]
                    if dv >= du or loads[rj] - dv + du > cap:
                        continue
                    a2 = depot if j == 0 else r2[j - 1]
                    b2 = depot if j == len(r2) - 1 else r2[j + 1]
                    d_sw = (dist[a1][v] + dist[v][b1] - dist[a1][u] - dist[u][b1]) + (
                        dist[a2][u] + dist[u][b2] - dist[a2][v] - dist[v][b2]
                    )
                    if d_sw < best_delta:
                        best_delta = d_sw
                        best_action = ("swap", i, rj, j)
        if best_action is None:
            best_i = max(range(len(r_over)), key=lambda idx: demand[r_over[idx]])
            u = r_over.pop(best_i)
            loads[over_ri] -= demand[u]
            work.append([u])
            loads.append(demand[u])
        elif best_action[0] == "rel":
            _, i, rj, pos = best_action
            u = r_over.pop(i)
            work[rj].insert(pos, u)
            loads[over_ri] -= demand[u]
            loads[rj] += demand[u]
        else:
            _, i, rj, j = best_action
            u = r_over[i]
            v = work[rj][j]
            r_over[i], work[rj][j] = v, u
            loads[over_ri] += demand[v] - demand[u]
            loads[rj] += demand[u] - demand[v]
        work = [r for r in work if r]
        loads = [sum(demand[u] for u in r) for r in work]
    return work


def sa_penalized_refine(
    routes: list[list[int]],
    demand: list[int],
    cap: int,
    dist: list[list[int]],
    nbrs: list[list[int]],
    rng: random.Random,
    steps: int = 6000,
    max_overflow: int = 10,
    pen_per_unit: int = 160,
    depot: int = 0,
) -> list[list[int]]:
    """Run capacity-penalized Simulated Annealing to tunnel across tightly packed routes."""
    work = [list(r) for r in routes if r]
    loads = [sum(demand[u] for u in r) for r in work]
    cur_dist = solution_cost_cents(work, dist, depot)
    cur_pen = sum(max(0, ld - cap) for ld in loads) * pen_per_unit

    best_feas_dist = cur_dist if cur_pen == 0 else 10**18
    best_feas_routes = [list(r) for r in work] if cur_pen == 0 else None

    pos_map: dict[int, tuple[int, int]] = {}
    for ri, r in enumerate(work):
        for idx, u in enumerate(r):
            pos_map[u] = (ri, idx)
    nodes = list(pos_map.keys())

    t_start = 320.0
    t_end = 8.0
    cool = (t_end / t_start) ** (1.0 / max(1, steps))
    temp = t_start

    for _ in range(steps):
        u = rng.choice(nodes)  # nosec B311
        ri, i = pos_map[u]
        r1 = work[ri]
        n1 = len(r1)
        v = rng.choice(nbrs[u])  # nosec B311
        rj, j = pos_map[v]
        if ri == rj:
            temp *= cool
            continue

        r2 = work[rj]
        n2 = len(r2)
        if rng.random() < 0.55:  # nosec B311
            du = demand[u]
            if loads[rj] + du <= cap + max_overflow:
                prev_u = depot if i == 0 else r1[i - 1]
                next_u = depot if i == n1 - 1 else r1[i + 1]
                rem = dist[prev_u][next_u] - dist[prev_u][u] - dist[u][next_u]
                ins_pos = j if rng.random() < 0.5 else j + 1  # nosec B311
                a2 = depot if ins_pos == 0 else r2[ins_pos - 1]
                b2 = depot if ins_pos == n2 else r2[ins_pos]
                d_delta = rem + dist[a2][u] + dist[u][b2] - dist[a2][b2]
                pen_old = (max(0, loads[ri] - cap) + max(0, loads[rj] - cap)) * pen_per_unit
                pen_new = (max(0, loads[ri] - du - cap) + max(0, loads[rj] + du - cap)) * pen_per_unit
                delta_obj = d_delta + (pen_new - pen_old)
                if delta_obj <= 0 or rng.random() < math.exp(-delta_obj / max(0.5, temp)):  # nosec B311
                    r1.pop(i)
                    r2.insert(ins_pos, u)
                    loads[ri] -= du
                    loads[rj] += du
                    cur_dist += d_delta
                    cur_pen += pen_new - pen_old
                    if not r1:
                        work.pop(ri)
                        loads.pop(ri)
                        pos_map.clear()
                        for ridx, rr in enumerate(work):
                            for pidx, node in enumerate(rr):
                                pos_map[node] = (ridx, pidx)
                    else:
                        for pidx in range(i, len(r1)):
                            pos_map[r1[pidx]] = (ri, pidx)
                        for pidx in range(ins_pos, len(r2)):
                            pos_map[r2[pidx]] = (rj, pidx)
                    if cur_pen == 0 and cur_dist < best_feas_dist:
                        best_feas_dist = cur_dist
                        best_feas_routes = [list(x) for x in work]
        else:
            du, dv = demand[u], demand[v]
            new_l1 = loads[ri] - du + dv
            new_l2 = loads[rj] - dv + du
            if new_l1 <= cap + max_overflow and new_l2 <= cap + max_overflow:
                a1 = depot if i == 0 else r1[i - 1]
                b1 = depot if i == n1 - 1 else r1[i + 1]
                a2 = depot if j == 0 else r2[j - 1]
                b2 = depot if j == n2 - 1 else r2[j + 1]
                d_delta = (dist[a1][v] + dist[v][b1] - dist[a1][u] - dist[u][b1]) + (
                    dist[a2][u] + dist[u][b2] - dist[a2][v] - dist[v][b2]
                )
                pen_old = (max(0, loads[ri] - cap) + max(0, loads[rj] - cap)) * pen_per_unit
                pen_new = (max(0, new_l1 - cap) + max(0, new_l2 - cap)) * pen_per_unit
                delta_obj = d_delta + (pen_new - pen_old)
                if delta_obj <= 0 or rng.random() < math.exp(-delta_obj / max(0.5, temp)):  # nosec B311
                    r1[i], r2[j] = v, u
                    pos_map[v] = (ri, i)
                    pos_map[u] = (rj, j)
                    loads[ri] = new_l1
                    loads[rj] = new_l2
                    cur_dist += d_delta
                    cur_pen += pen_new - pen_old
                    if cur_pen == 0 and cur_dist < best_feas_dist:
                        best_feas_dist = cur_dist
                        best_feas_routes = [list(x) for x in work]
        temp *= cool

    repaired = repair_capacity(work, demand, cap, dist, depot)
    if best_feas_routes is not None:
        return (
            best_feas_routes
            if solution_cost_cents(best_feas_routes, dist, depot)
            <= solution_cost_cents(repaired, dist, depot)
            else repaired
        )
    return repaired


def ruin_and_recreate(
    routes: list[list[int]],
    demand: list[int],
    cap: int,
    dist: list[list[int]],
    rng: random.Random,
    depot: int = 0,
) -> list[list[int]]:
    """Perturb routes via LNS ruin operators and rebuild using regret-2 / regret-3 insertion."""
    work = [list(r) for r in routes if r]
    all_nodes = [u for r in work for u in r]
    max_k = min(28, max(2, len(all_nodes) // 2))
    min_k = min(10, max_k)
    k = rng.randint(min_k, max_k)  # nosec B311
    mode = rng.random()  # nosec B311
    if mode < 0.35:
        seed = rng.choice(all_nodes)  # nosec B311
        all_nodes.sort(key=lambda u: dist[seed][u])
        removed = set(all_nodes[:k])
    elif mode < 0.65 and len(work) >= 3:
        r_seed = rng.randrange(len(work))  # nosec B311
        anchor_u = rng.choice(work[r_seed])  # nosec B311
        r_dists = sorted(
            range(len(work)),
            key=lambda idx: min(dist[anchor_u][x] for x in work[idx]),
        )
        take_r = 2 if rng.random() < 0.65 else min(3, len(work))  # nosec B311
        removed = {u for idx in r_dists[:take_r] for u in work[idx]}
    elif mode < 0.85:
        removed_list: list[int] = []
        r_order = list(range(len(work)))
        rng.shuffle(r_order)
        for ri in r_order:
            rr = work[ri]
            if len(removed_list) >= k:
                break
            take = min(len(rr), rng.randint(2, max(2, k - len(removed_list))))  # nosec B311
            start = rng.randint(0, len(rr) - take)  # nosec B311
            removed_list.extend(rr[start : start + take])
        removed = set(removed_list[:k])
    else:
        removed = set(rng.sample(all_nodes, k))

    new_routes = [[u for u in r if u not in removed] for r in work]
    new_routes = [r for r in new_routes if r]
    loads = [sum(demand[u] for u in r) for r in new_routes]

    rem_list = list(removed)
    order_mode = rng.random()  # nosec B311
    if order_mode < 0.35:
        rem_list.sort(key=lambda u: demand[u], reverse=True)
    elif order_mode < 0.65:
        rem_list.sort(key=lambda u: dist[depot][u], reverse=True)
    else:
        rng.shuffle(rem_list)

    use_regret3 = rng.random() < 0.4  # nosec B311
    blink = 0.05 if rng.random() < 0.35 else 0.0  # nosec B311

    while rem_list:
        best_choice: Optional[tuple[int, int, int]] = None
        best_score = -10**12
        for u in rem_list:
            du = demand[u]
            options: list[tuple[int, int, int]] = []
            for ri, r in enumerate(new_routes):
                if loads[ri] + du > cap:
                    continue
                nr = len(r)
                for pos in range(nr + 1):
                    if blink > 0.0 and rng.random() < blink and options:  # nosec B311
                        continue
                    a = depot if pos == 0 else r[pos - 1]
                    b = depot if pos == nr else r[pos]
                    inc = dist[a][u] + dist[u][b] - dist[a][b]
                    options.append((inc, ri, pos))
            options.append((dist[depot][u] + dist[u][depot], len(new_routes), 0))
            options.sort(key=lambda x: x[0])
            b0 = options[0][0]
            b1 = options[1][0] if len(options) > 1 else b0 + 1500
            b2 = options[2][0] if len(options) > 2 else b1 + 1500
            regret = (b1 - b0) + (0.6 * (b2 - b0) if use_regret3 else 0.0)
            score = regret * 10 - b0
            if score > best_score:
                best_score = score
                best_choice = (u, options[0][1], options[0][2])
        if best_choice is None:
            raise RuntimeError("No valid insertion candidate found during LNS recreate")
        u, ri, pos = best_choice
        rem_list.remove(u)
        if ri == len(new_routes):
            new_routes.append([u])
            loads.append(demand[u])
        else:
            new_routes[ri].insert(pos, u)
            loads[ri] += demand[u]
    return new_routes


def order_crossover(p1: list[int], p2: list[int], rng: random.Random) -> list[int]:
    """Perform Order Crossover (OX) over two giant customer permutations."""
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [-1] * n
    child[a : b + 1] = p1[a : b + 1]
    used = set(child[a : b + 1])
    fill = [x for x in p2 if x not in used]
    it = iter(fill)
    for idx in range(n):
        if child[idx] == -1:
            child[idx] = next(it)
    return child


def _worker_solve(
    args: tuple[dict[str, Any], Optional[list[list[int]]], float, int, bool],
) -> tuple[list[list[int]], int, int]:
    data, seed_routes, time_budget_sec, seed, blind_start = args
    t0 = time.monotonic()
    rng = random.Random(seed)  # nosec B311
    coords = data["coords"]
    demand = data["demand"]
    cap = int(data["capacity"])
    depot = int(data.get("depot", 0))
    dist = build_dist_matrix(coords)
    nbrs = build_neighbors(dist, depot=depot, k=24)

    elite: list[tuple[int, list[list[int]]]] = []

    def add_elite(r_cand: list[list[int]]) -> None:
        c = solution_cost_cents(r_cand, dist, depot)
        for ec, _ in elite:
            if ec == c:
                return
        elite.append((c, [list(r) for r in r_cand]))
        elite.sort(key=lambda x: x[0])
        if len(elite) > 12:
            elite.pop()

    if seed_routes and not blind_start:
        polished_seed = local_search_vnd(seed_routes, demand, cap, dist, depot)
        add_elite(polished_seed)

    for lam in (0.4, 0.55, 0.7, 0.85, 1.0, 1.15, 1.35, 1.65, 2.0):
        cand = local_search_vnd(
            clarke_wright(demand, cap, dist, depot, lam=lam), demand, cap, dist, depot
        )
        add_elite(cand)

    for _ in range(8):
        sw = sweep_init(coords, demand, cap, rng, depot)
        cand = local_search_vnd(sw, demand, cap, dist, depot)
        add_elite(cand)

    best_cost, best_routes = elite[0]
    cur_routes = [list(r) for r in best_routes]
    cur_cost = best_cost

    iters = 0
    stagn = 0
    while time.monotonic() - t0 < time_budget_sec:
        iters += 1
        r_choice = rng.random()  # nosec B311
        if r_choice < 0.30:
            pen_r = sa_penalized_refine(
                cur_routes,
                demand,
                cap,
                dist,
                nbrs,
                rng,
                steps=4000,
                max_overflow=12,
                pen_per_unit=rng.choice((55, 85, 120, 180)),  # nosec B311
                depot=depot,
            )
            cand = local_search_vnd(pen_r, demand, cap, dist, depot)
        elif r_choice < 0.55:
            sa_r, _ = sa_refine(
                cur_routes,
                demand,
                cap,
                dist,
                nbrs,
                rng,
                steps=4000,
                t_start=max(120.0, cur_cost * 0.012),
                t_end=3.0,
                depot=depot,
            )
            cand = local_search_vnd(sa_r, demand, cap, dist, depot)
        elif r_choice < 0.85 or len(elite) < 2:
            pert = ruin_and_recreate(cur_routes, demand, cap, dist, rng, depot)
            cand = local_search_vnd(pert, demand, cap, dist, depot)
        else:
            p1 = [u for r in rng.choice(elite)[1] for u in r]  # nosec B311
            p2 = [u for r in rng.choice(elite)[1] for u in r]  # nosec B311
            child_tour = order_crossover(p1, p2, rng)
            split_r = split_giant_tour(child_tour, demand, cap, dist, depot)
            cand = local_search_vnd(split_r, demand, cap, dist, depot)

        c = solution_cost_cents(cand, dist, depot)
        if c < best_cost:
            best_cost = c
            best_routes = [list(r) for r in cand]
            cur_routes = [list(r) for r in cand]
            cur_cost = c
            stagn = 0
            add_elite(cand)
        else:
            stagn += 1
            add_elite(cand)
            if c <= cur_cost or rng.random() < math.exp(-(c - cur_cost) / 180.0):  # nosec B311
                cur_routes = [list(r) for r in cand]
                cur_cost = c
        if stagn >= 30:
            cur_routes = [list(r) for r in rng.choice(elite[: min(4, len(elite))])[1]]  # nosec B311
            cur_cost = solution_cost_cents(cur_routes, dist, depot)
            stagn = 0

    return best_routes, best_cost, iters


def solve_cvrp_parallel(
    data: dict[str, Any],
    seed_routes: Optional[list[list[int]]] = None,
    time_budget_sec: float = 3.0,
    workers: int = 1,
    base_seed: int = 20261229,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Solve CVRP with one or more seeded worker portfolios and exact post-verification."""
    t0 = time.monotonic()
    n_workers = max(1, min(workers, os.cpu_count() or 4))
    tasks = [
        (data, seed_routes, time_budget_sec, base_seed + w * 97, (w % 2 == 1) if n_workers > 1 else False)
        for w in range(n_workers)
    ]

    best_routes: Optional[list[list[int]]] = None
    best_cost = 10**18
    total_iters = 0

    if n_workers == 1:
        r, c, it = _worker_solve(tasks[0])
        best_routes, best_cost, total_iters = r, c, it
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_worker_solve, t) for t in tasks]
            for fut in as_completed(futs):
                r, c, it = fut.result()
                total_iters += it
                if c < best_cost:
                    best_cost = c
                    best_routes = r

    if best_routes is None:
        raise RuntimeError("CVRP solver failed to produce any feasible routes")

    dist = build_dist_matrix(data["coords"])
    demand = data["demand"]
    cap = int(data["capacity"])
    depot = int(data.get("depot", 0))
    rng = random.Random(base_seed + 999)  # nosec B311
    for _ in range(30):
        perm_routes = list(best_routes)
        rng.shuffle(perm_routes)
        tour = [u for r in perm_routes for u in r]
        split_cand = local_search_vnd(
            split_giant_tour(tour, demand, cap, dist, depot), demand, cap, dist, depot
        )
        sc = solution_cost_cents(split_cand, dist, depot)
        if sc < best_cost:
            best_cost = sc
            best_routes = split_cand

    verify = exact_verify_routes(data, best_routes)
    verify["total_meta_iters"] = total_iters
    verify["workers"] = n_workers
    verify["elapsed_sec"] = round(time.monotonic() - t0, 2)
    return best_routes, verify


def generate_synthetic_instance(
    num_customers: int = 25,
    capacity: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a reproducible synthetic Euclidean CVRP benchmark instance with baseline."""
    rng = random.Random(seed)  # nosec B311
    coords: list[list[float]] = [[50.0, 50.0]]
    demand: list[int] = [0]
    for idx in range(num_customers):
        angle = (2.0 * math.pi * idx) / num_customers + rng.uniform(-0.18, 0.18)
        radius = rng.uniform(12.0, 45.0)
        x = round(50.0 + radius * math.cos(angle), 2)
        y = round(50.0 + radius * math.sin(angle), 2)
        coords.append([x, y])
        demand.append(rng.randint(6, 15))  # nosec B311

    # Compute a naive sequential baseline route split for reference comparison
    naive_routes: list[list[int]] = []
    cur: list[int] = []
    cur_load = 0
    for cid in range(1, num_customers + 1):
        if cur_load + demand[cid] > capacity and cur:
            naive_routes.append(cur)
            cur = [cid]
            cur_load = demand[cid]
        else:
            cur.append(cid)
            cur_load += demand[cid]
    if cur:
        naive_routes.append(cur)

    inst: dict[str, Any] = {
        "name": f"synthetic-cvrp-{num_customers}",
        "depot": 0,
        "capacity": capacity,
        "coords": coords,
        "demand": demand,
    }
    base_metrics = exact_verify_routes(inst, naive_routes)
    inst["baseline_length"] = base_metrics["length_python_round"]
    return inst


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic CVRP Metaheuristic Solver")
    parser.add_argument("--input", type=Path, default=DEFAULT_SAMPLE_PATH, help="Input CVRP JSON path")
    parser.add_argument("--output", type=Path, default=None, help="Optional output JSON path for solved routes")
    parser.add_argument("--seconds", type=float, default=1.0, help="Search time budget per worker (sec)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker count")
    parser.add_argument("--seed", type=int, default=20261229, help="Base PRNG seed")
    args = parser.parse_args(argv)

    data = json.loads(args.input.read_text(encoding="utf-8"))
    routes, metrics = solve_cvrp_parallel(
        data,
        time_budget_sec=args.seconds,
        workers=args.workers,
        base_seed=args.seed,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({"routes": routes, "verification": metrics}, indent=2),
            encoding="utf-8",
        )
    print(json.dumps({"routes": routes, "verification": metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
