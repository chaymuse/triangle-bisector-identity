#!/usr/bin/env python3
"""Numerical verification of the quadrilateral results in QUADRILATERAL.md.

Definitions (diagonal version): for vertex A use triangle ABD (bisector
product T_A to diagonal BD, altitude H_A to BD, median M_A to the midpoint
of BD); C uses triangle CBD; B uses triangle ABC (diagonal AC); D uses ADC.
All quantities are computed independently from coordinates.
"""
import math
import random
import numpy as np

def bis_prod(V, P, Q):
    """Product of internal and external bisector lengths at V in triangle VPQ."""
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

def alt(V, P, Q):
    return abs(np.cross(Q - P, P - V)) / np.linalg.norm(Q - P)

def THM(V, P, Q):
    return bis_prod(V, P, Q), alt(V, P, Q), np.linalg.norm(V - (P + Q) / 2)

def sides(A, B, C, D):
    return (np.linalg.norm(A - B), np.linalg.norm(B - C),
            np.linalg.norm(C - D), np.linalg.norm(D - A))

def quad_quantities(A, B, C, D):
    TA, HA, MA = THM(A, B, D)
    TC, HC, MC = THM(C, B, D)
    TB, HB, MB = THM(B, A, C)
    TD, HD, MD = THM(D, A, C)
    return dict(TA=TA, HA=HA, MA=MA, TC=TC, HC=HC, MC=MC,
                TB=TB, HB=HB, MB=MB, TD=TD, HD=HD, MD=MD)

def rel(x, y):
    return abs(x - y) / max(abs(y), 1e-12)

def P_of(T, H, M):
    return T * math.sqrt(M * M - H * H) / H

def S_of(T, H, M):
    return T * math.sqrt(M * M - H * H) / H ** 2

def tri_R(V, P, Q):
    x, y, z = np.linalg.norm(V - P), np.linalg.norm(V - Q), np.linalg.norm(P - Q)
    area = abs(np.cross(P - V, Q - V)) / 2
    return x * y * z / (4 * area)

def rand_quad(rng, cyclic=False):
    angs = sorted(rng.uniform(0, 2 * math.pi) for _ in range(4))
    rads = [3.0] * 4 if cyclic else [rng.uniform(0.6, 1.6) for _ in range(4)]
    return [r * np.array([math.cos(t), math.sin(t)]) for r, t in zip(rads, angs)]

def ok_shape(A, B, C, D):
    s = sides(A, B, C, D)
    return min(abs(s[0] - s[3]), abs(s[1] - s[2]),
               abs(s[0] - s[1]), abs(s[2] - s[3])) > 0.08

def main(n=300, seed=1999):
    rng = random.Random(seed)
    cnt = 0
    while cnt < n:
        A, B, C, D = rand_quad(rng)
        if not ok_shape(A, B, C, D):
            continue
        q = quad_quantities(A, B, C, D)
        if min(q["MA"] - q["HA"], q["MC"] - q["HC"],
               q["MB"] - q["HB"], q["MD"] - q["HD"]) < 0.02:
            continue
        a, b, c, d = sides(A, B, C, D)
        # pair formulas (section 2)
        assert rel(q["TA"] / q["TC"],
                   (a * d / (b * c)) * (q["HA"] / q["HC"]) *
                   abs(b * b - c * c) / abs(a * a - d * d)) < 1e-8
        assert rel(q["TB"] / q["TD"],
                   (a * b / (c * d)) * (q["HB"] / q["HD"]) *
                   abs(c * c - d * d) / abs(a * a - b * b)) < 1e-8
        # P lemma and main pure identity (section 3)
        PA, PB = P_of(q["TA"], q["HA"], q["MA"]), P_of(q["TB"], q["HB"], q["MB"])
        PC, PD = P_of(q["TC"], q["HC"], q["MC"]), P_of(q["TD"], q["HD"], q["MD"])
        assert rel(PA, a * d) < 1e-8 and rel(PB, a * b) < 1e-8
        assert rel(PC, b * c) < 1e-8 and rel(PD, c * d) < 1e-8
        assert rel(PA * PC, PB * PD) < 1e-8
        # S lemma (section 4): S_i = 2 * circumradius of the diagonal triangle
        assert rel(S_of(q["TA"], q["HA"], q["MA"]), 2 * tri_R(A, B, D)) < 1e-8
        assert rel(S_of(q["TC"], q["HC"], q["MC"]), 2 * tri_R(C, B, D)) < 1e-8
        # diagonal recovery (section 5)
        def Phi(T, H, M):
            return T * T * (M * M - H * H) / (H * H) - M ** 4
        q2 = ((Phi(q["TA"], q["HA"], q["MA"]) - Phi(q["TC"], q["HC"], q["MC"])) /
              ((q["HA"] ** 2 - q["HC"] ** 2) - (q["MA"] ** 2 - q["MC"] ** 2) / 2))
        assert rel(q2, np.linalg.norm(B - D) ** 2) < 1e-6
        cnt += 1
    print(f"PASS: pair formulas, P lemma, P_A*P_C=P_B*P_D, S lemma, "
          f"diagonal recovery on {cnt} random convex quadrilaterals")

    # cyclic quadrilaterals: S_A=S_B=S_C=S_D=2R and the sides-only ratio
    cnt = 0
    while cnt < 200:
        A, B, C, D = rand_quad(rng, cyclic=True)
        if not ok_shape(A, B, C, D):
            continue
        q = quad_quantities(A, B, C, D)
        if min(q["MA"] - q["HA"], q["MC"] - q["HC"],
               q["MB"] - q["HB"], q["MD"] - q["HD"]) < 0.02:
            continue
        a, b, c, d = sides(A, B, C, D)
        for key, args in [("TA", (q["TA"], q["HA"], q["MA"])),
                          ("TB", (q["TB"], q["HB"], q["MB"])),
                          ("TC", (q["TC"], q["HC"], q["MC"])),
                          ("TD", (q["TD"], q["HD"], q["MD"]))]:
            assert rel(S_of(*args), 6.0) < 1e-8, key  # 2R with R=3
        assert rel(q["TA"] / q["TC"],
                   (a * d / (b * c)) ** 2 * abs(b * b - c * c) / abs(a * a - d * d)) < 1e-8
        cnt += 1
    print(f"PASS: cyclic case S_A=S_B=S_C=S_D=2R and squared side-ratio "
          f"on {cnt} random cyclic quadrilaterals")

    # parallelogram: all T equal, all P equal (= a*b)
    for _ in range(100):
        a_, b_ = rng.uniform(1, 4), rng.uniform(1, 4)
        if abs(a_ - b_) < 0.2:
            continue
        th = rng.uniform(0.4, 2.6)
        A = np.array([0., 0.]); B = np.array([a_, 0.])
        D = b_ * np.array([math.cos(th), math.sin(th)]); C = B + D
        q = quad_quantities(A, B, C, D)
        Ts = [q["TA"], q["TB"], q["TC"], q["TD"]]
        pred = 2 * a_ * a_ * b_ * b_ * math.sin(th) / abs(a_ * a_ - b_ * b_)
        assert all(rel(t, pred) < 1e-8 for t in Ts)
        Ps = [P_of(q["TA"], q["HA"], q["MA"]), P_of(q["TB"], q["HB"], q["MB"]),
              P_of(q["TC"], q["HC"], q["MC"]), P_of(q["TD"], q["HD"], q["MD"])]
        assert all(rel(p_, a_ * b_) < 1e-8 for p_ in Ps)
    print("PASS: parallelogram T_A=T_B=T_C=T_D and P_A=P_B=P_C=P_D=ab "
          "on 100 random parallelograms")

if __name__ == "__main__":
    main()
