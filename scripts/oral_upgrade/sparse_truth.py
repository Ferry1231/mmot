from campaign import np, F
from itertools import product


def path_lp(laws, payoff, martingale=True):
    """Recover exact rational primal/dual witnesses from a finite simplex basis."""
    import highspy
    import sympy as sp
    from scipy.sparse import csc_matrix

    paths = list(product(*(range(len(l.x)) for l in laws)))
    rows = []
    rhs = []
    for t, l in enumerate(laws):
        for j, p in enumerate(l.exact_p):
            rows.append([int(path[t] == j) for path in paths])
            rhs.append(p)
    for t in range(len(laws) - 1) if martingale else ():
        for past in sorted({path[: t + 1] for path in paths}):
            rows.append(
                [
                    laws[t + 1].exact_x[path[t + 1]] - laws[t].exact_x[path[t]]
                    if path[: t + 1] == past
                    else 0
                    for path in paths
                ]
            )
            rhs.append(0)
    A = sp.Matrix(rows)
    c = sp.Matrix(
        [payoff(tuple(l.exact_x[j] for l, j in zip(laws, path))) for path in paths]
    )
    b = sp.Matrix(rhs)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("presolve", "off")
    ix = np.array(rhs, float)
    mat = csc_matrix(np.array(A, float))
    h.addRows(len(b), ix, ix, 0, [], [], [])
    h.addCols(
        len(c),
        -np.array(c, float).ravel(),
        np.zeros(len(c)),
        np.full(len(c), highspy.kHighsInf),
        mat.nnz,
        mat.indptr,
        mat.indices,
        mat.data,
    )
    h.run()
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(h.modelStatusToString(h.getModelStatus()))
    _, basic = h.getBasicVariables()
    identity = sp.eye(len(b))
    basis = sp.Matrix.hstack(
        *(A[:, int(j)] if j >= 0 else identity[:, -int(j) - 1] for j in basic)
    )
    inv = basis.inv()
    basic_x = inv * b
    x = sp.zeros(len(c), 1)
    for j, v in zip(basic, basic_x):
        if j >= 0:
            x[int(j)] = v
    if min(x) < 0 or A * x != b:
        raise ValueError("simplex basis failed exact primal verification")
    y = inv.T * sp.Matrix([c[int(j)] if j >= 0 else 0 for j in basic])
    debt = max(0, max(c - A.T * y))
    lower = F(c.dot(x))
    upper = F(b.dot(y) + debt)
    if not upper >= lower:
        raise ArithmeticError("inverted rational price interval")
    return lower, upper
