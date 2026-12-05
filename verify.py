#!/usr/bin/env python3
"""Numerical verification of the triangle bisector identity.

Theorem (scalene triangle, notation as in README.md):
    (t1*t1')/(t2*t2') = (h1/h2) * |m1^2 - m3^2| / |m2^2 - m3^2|   (and cyclic)

All quantities are computed independently from coordinates:
  - internal/external bisector feet via the section formulas,
  - altitudes via point-to-line distance,
  - medians via midpoints.
No formula from the proof is used to compute the quantities themselves.
"""
import random
import numpy as np

def quantities(pts):
    """pts: dict 'A','B','C' -> np.array. Returns dict keyed by vertex."""
    out = {}
    for v in "ABC":
        V = pts[v]
        others = [k for k in "ABC" if k != v]
        P, Q = (pts[k] for k in others)
        vp = np.linalg.norm(V - P)   # adjacent side along V-P
        vq = np.linalg.norm(V - Q)   # adjacent side along V-Q
        # internal foot: divides PQ in ratio vp:vq
        D = (vq * P + vp * Q) / (vp + vq)
        # external foot: divides PQ externally in ratio vp:vq (signed)
        E = (-vq * P + vp * Q) / (vp - vq)
        t = np.linalg.norm(V - D)
        tp = np.linalg.norm(V - E)
        m = np.linalg.norm(V - (P + Q) / 2)
        h = abs(np.cross(Q - P, P - V)) / np.linalg.norm(Q - P)
        out[v] = dict(t=t, tp=tp, m=m, h=h, prod=t * tp)
    return out

def check(pts):
    q = quantities(pts)
    A, B, C = q["A"], q["B"], q["C"]
    triples = [(A, B, C), (B, C, A), (C, A, B)]
    for x, y, z in triples:
        lhs = x["prod"] / y["prod"]
        rhs = (x["h"] / y["h"]) * abs(x["m"] ** 2 - z["m"] ** 2) / abs(y["m"] ** 2 - z["m"] ** 2)
        assert abs(lhs - rhs) / lhs < 1e-8, (lhs, rhs)
    # intermediate lemma: t*t' = 2*a*b*c*h / |adjacent sides squared diff|
    sides = {"A": np.linalg.norm(pts["B"] - pts["C"]),
             "B": np.linalg.norm(pts["C"] - pts["A"]),
             "C": np.linalg.norm(pts["A"] - pts["B"])}
    abc = sides["A"] * sides["B"] * sides["C"]
    adj = {"A": (sides["B"], sides["C"]),
           "B": (sides["C"], sides["A"]),
           "C": (sides["A"], sides["B"])}
    for v in "ABC":
        s1, s2 = adj[v]
        lemma = 2 * abc * q[v]["h"] / abs(s1 ** 2 - s2 ** 2)
        assert abs(q[v]["prod"] - lemma) / lemma < 1e-8, (v, q[v]["prod"], lemma)

def main(n=10000, seed=1999):
    rng = random.Random(seed)
    done = 0
    while done < n:
        pts = {k: np.array([rng.uniform(-10, 10), rng.uniform(-10, 10)])
               for k in "ABC"}
        s = [np.linalg.norm(pts["B"] - pts["C"]),
             np.linalg.norm(pts["C"] - pts["A"]),
             np.linalg.norm(pts["A"] - pts["B"])]
        # keep only genuine scalene triangles, comfortably non-degenerate
        if min(s) < 1 or abs(np.cross(pts["B"] - pts["A"], pts["C"] - pts["A"])) < 5:
            continue
        if min(abs(s[i] - s[j]) for i in range(3) for j in range(i + 1, 3)) < 0.5:
            continue
        check(pts)
        done += 1
    print(f"PASS: theorem (3 cyclic forms) + intermediate lemma verified "
          f"on {n} random scalene triangles (rel. tol. 1e-8)")

if __name__ == "__main__":
    main()
