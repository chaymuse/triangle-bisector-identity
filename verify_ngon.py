#!/usr/bin/env python3
"""Numerical verification of the n-gon results in NGON.md.

For each vertex i, the ear triangle is (V_{i-1}, V_i, V_{i+1}); T_i, H_i,
M_i are computed independently from coordinates inside that triangle, and
P_i = T_i*sqrt(M_i^2-H_i^2)/H_i, S_i = P_i/H_i.
"""
import math
import random
import numpy as np

def bis_prod(V, P, Q):
    u = (P - V) / np.linalg.norm(P - V)
    w = (Q - V) / np.linalg.norm(Q - V)
    out = []
    for dv in (u + w, u - w):
        Mx = np.column_stack([dv, -(Q - P)])
        try:
            sol = np.linalg.solve(Mx, P - V)
        except np.linalg.LinAlgError:
            return None
        out.append(abs(sol[0]) * np.linalg.norm(dv))
    return out[0] * out[1]

def ear(Vs, i):
    n = len(Vs)
    Vm, V, Vp = Vs[i - 1], Vs[i], Vs[(i + 1) % n]
    T = bis_prod(V, Vm, Vp)
    H = abs(np.cross(Vp - Vm, Vm - V)) / np.linalg.norm(Vp - Vm)
    M = np.linalg.norm(V - (Vm + Vp) / 2)
    if T is None or M <= H:
        return None
    R = math.sqrt(M * M - H * H)
    return T, H, M, T * R / H, T * R / H ** 2  # T, H, M, P, S

def sides(Vs):
    n = len(Vs)
    return [np.linalg.norm(Vs[(i + 1) % n] - Vs[i]) for i in range(n)]

def rel(x, y):
    return abs(x - y) / max(abs(y), 1e-12)

def concyc_dev(Vs):
    A, B, C = Vs[0], Vs[1], Vs[2]
    d = 2 * (A[0] * (B[1] - C[1]) + B[0] * (C[1] - A[1]) + C[0] * (A[1] - B[1]))
    ux = ((A[0]**2 + A[1]**2) * (B[1] - C[1]) + (B[0]**2 + B[1]**2) * (C[1] - A[1])
          + (C[0]**2 + C[1]**2) * (A[1] - B[1])) / d
    uy = ((A[0]**2 + A[1]**2) * (C[0] - B[0]) + (B[0]**2 + B[1]**2) * (A[0] - C[0])
          + (C[0]**2 + C[1]**2) * (B[0] - A[0])) / d
    O = np.array([ux, uy]); R = np.linalg.norm(A - O)
    return max(abs(np.linalg.norm(v - O) - R) for v in Vs)

def rand_poly(rng, n, cyclic=False):
    angs = sorted(rng.uniform(0, 2 * math.pi) for _ in range(n))
    rads = [3.0] * n if cyclic else [rng.uniform(0.6, 1.6) for _ in range(n)]
    return [r * np.array([math.cos(t), math.sin(t)]) for r, t in zip(rads, angs)]

def main(seed=1999):
    rng = random.Random(seed)
    # lemma + product identities on random convex n-gons
    for n in (5, 6, 7, 8):
        cnt = 0
        while cnt < 120:
            Vs = rand_poly(rng, n)
            ears = [ear(Vs, i) for i in range(n)]
            if any(e is None for e in ears):
                continue
            s = sides(Vs)
            Ps = [e[3] for e in ears]
            for i in range(n):
                assert rel(Ps[i], s[i - 1] * s[i]) < 1e-8
            if n % 2 == 0:
                assert rel(math.prod(Ps[0::2]), math.prod(Ps[1::2])) < 1e-8
            else:
                assert rel(math.prod(Ps), math.prod(s) ** 2) < 1e-8
            cnt += 1
        print(f"PASS: n={n} lemma P_i=s_(i-1)s_i and product identity "
              f"on {cnt} random convex polygons")
    # cyclic polygons: all S_i equal 2R
    for n in (5, 6, 7):
        cnt = 0
        while cnt < 100:
            Vs = rand_poly(rng, n, cyclic=True)
            ears = [ear(Vs, i) for i in range(n)]
            if any(e is None for e in ears):
                continue
            if min(e[2] - e[1] for e in ears) < 0.02:
                continue  # near-isosceles ear: T is ill-conditioned
            assert all(rel(e[4], 6.0) < 1e-8 for e in ears)  # R=3 -> 2R=6
            cnt += 1
        print(f"PASS: n={n} cyclic polygons have S_1=...=S_n=2R on {cnt} cases")
    # equiangular alternating hexagon is cyclic with all S equal (NGON.md §3)
    a, b = 1.0, 1.6
    ss = [a, b, a, b, a, b]
    Vs = [np.array([0., 0.])]
    for k in range(5):
        phi = math.radians(60 * k)
        Vs.append(Vs[-1] + ss[k] * np.array([math.cos(phi), math.sin(phi)]))
    assert concyc_dev(Vs) < 1e-9
    ears = [ear(Vs, i) for i in range(6)]
    assert max(e[4] for e in ears) - min(e[4] for e in ears) < 1e-9
    print("PASS: equiangular alternating hexagon is cyclic, all S_i equal")
    # P all equal does NOT imply cyclic: equilateral pentagon counterexample.
    # Every ear here is isosceles (s_{i-1}=s_i), so T_i diverges and P_i, S_i
    # are taken as their continuous limits: P_i = s_{i-1}s_i and
    # S_i = ear circumdiameter, computed directly from coordinates.
    P5 = [np.array(p) for p in [(0, 0), (1, 0), (1.1736, 0.9848),
                                (0.5, 1.7239), (-0.1736, 0.9848)]]
    s5 = sides(P5)
    Ps = [s5[i - 1] * s5[i] for i in range(5)]
    Ss = []
    for i in range(5):
        A, B, C = P5[i - 1], P5[i], P5[(i + 1) % 5]
        x, y, z = (np.linalg.norm(B - C), np.linalg.norm(A - C),
                   np.linalg.norm(A - B))
        area = abs(np.cross(B - A, C - A)) / 2
        Ss.append(x * y * z / (2 * area))
    assert max(Ps) - min(Ps) < 1e-3 and max(Ss) - min(Ss) > 0.5  # coords given to 4 decimals
    assert concyc_dev(P5) > 0.05
    print("PASS: equilateral pentagon has all P_i equal but S_i unequal, "
          "not cyclic (counterexample)")

if __name__ == "__main__":
    main()
