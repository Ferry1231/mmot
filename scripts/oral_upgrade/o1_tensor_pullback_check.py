"""Cross-check the alternative order: tensor Jackson projection after affine composition."""

from campaign import np, save, parallel
from run_o1_jackson_neumann_gate import lam, value
from scipy.fft import dctn
from numpy.polynomial import chebyshev as C
from itertools import product


def check(job):
    name, a = job
    rows = []

    def target(x, y):
        return (
            a * np.abs(y - x)
            if name == "difference"
            else value(name, a * x + (1 - a) * y)
        )

    def coeff(n):
        z = np.cos(np.arange(n + 1) * np.pi / n)
        co = dctn(target(z[:, None], z[None, :]), type=1) / n**2
        co[0, :] /= 2
        co[:, 0] /= 2
        return co[:21, :21].copy()

    c1 = coeff(512)
    c2 = coeff(1024)
    x = np.cos(np.linspace(0, np.pi, 769))
    truth = target(x[:, None], x[None, :])
    for m, p in product([6, 10, 16, 24, 32], [0.25, 0.4, 0.5, 0.6]):
        k = max(1, int(m * p))
        # Allocate a total degree budget over the two active dimensions.
        j2 = (k // 4) * 2
        j1 = ((k - j2) // 2) * 2
        l1 = np.array([float(lam(j1 // 2 + 1, j)) for j in range(j1 + 1)])
        l2 = np.array([float(lam(j2 // 2 + 1, j)) for j in range(j2 + 1)])
        co = c2[: j1 + 1, : j2 + 1] * np.outer(l1, l2)
        inv = co / np.outer(
            [float(lam(m, i)) for i in range(j1 + 1)],
            [float(lam(m, j)) for j in range(j2 + 1)],
        )
        V = C.chebvander(x, j1)
        W = C.chebvander(x, j2)
        er = np.max(abs(V @ co @ W.T - truth))
        neg = max(0.0, -np.min(V @ inv @ W.T))
        rows.append(
            dict(
                function=name,
                a=a,
                m=m,
                requested_ratio=p,
                k=k,
                degree_s=j1,
                degree_y=j2,
                coeff_grid_difference=np.max(
                    abs(c1[: j1 + 1, : j2 + 1] - c2[: j1 + 1, : j2 + 1])
                ),
                approximation_grid=er,
                inverse_grid_negative_part=neg,
                slack_grid=er + neg,
            )
        )
    return rows


if __name__ == "__main__":
    rows = [
        r
        for g in parallel(
            check,
            list(
                product(
                    ["0.15", "difference", "smooth_transfer", "quartic"], [0.5, 0.8]
                )
            ),
            8,
        )
        for r in g
    ]
    save(rows, "o1_tensor_after_pullback.csv")
