from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

RAIZ = Path(__file__).resolve().parent
SAIDA = RAIZ / "resultados"
SAIDA.mkdir(parents=True, exist_ok=True)
D = np.load(RAIZ.parent / "A" / "resultados" / "scans_icp.npz")
GT, ICP, REL, RANGES, SEGS = D["gt"], D["icp"], D["rel"], D["ranges"], D["segs"]
ANG = np.deg2rad(np.arange(RANGES.shape[1]))

Q = np.diag([0.08, 0.08, np.deg2rad(2.0)]) ** 2
R = np.diag([0.10, np.deg2rad(1.5)]) ** 2
GATE = 9.21
NOVO = 1.5


def ang(a):
    return np.arctan2(np.sin(a), np.cos(a))


def detectar_cantos(r, braco=0.6, ang_max=120.0, salto=0.5):
    ok = np.isfinite(r)
    p = np.column_stack([r * np.cos(ANG), r * np.sin(ANG)])
    cantos = []
    i, n = 0, len(r)
    while i < n:
        if not ok[i]:
            i += 1; continue
        j = i
        while j + 1 < n and ok[j + 1] and abs(r[j + 1] - r[j]) < salto:
            j += 1
        pts = p[i:j + 1]
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        angs = np.full(len(pts), 180.0)
        for m in range(len(pts)):
            a, b = np.searchsorted(s, s[m] - braco), np.searchsorted(s, s[m] + braco)
            if s[m] < braco or s[m] + braco > s[-1] or b >= len(pts):
                continue
            v1, v2 = pts[a] - pts[m], pts[b] - pts[m]
            cosv = v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
            angs[m] = np.degrees(np.arccos(np.clip(cosv, -1, 1)))
        for m in range(len(pts)):
            viz = np.abs(s - s[m]) < braco
            if angs[m] < ang_max and angs[m] == angs[viz].min():
                cantos.append((r[i + m], ANG[i + m]))
        i = j + 1
    return cantos


def predicao(mu, P, u):
    x, y, th = mu[:3]
    dx, dy, dth = u
    c, s = np.cos(th), np.sin(th)
    mu = mu.copy()
    mu[:3] = [x + c * dx - s * dy, y + s * dx + c * dy, ang(th + dth)]
    n = len(mu)
    G = np.eye(n)
    G[0, 2] = -s * dx - c * dy
    G[1, 2] = c * dx - s * dy
    V = np.zeros((n, 3))
    V[:2, :2] = [[c, -s], [s, c]]; V[2, 2] = 1
    P = G @ P @ G.T + V @ Q @ V.T
    return mu, P


def h_e_H(mu, j):
    x, y, th = mu[:3]
    lx, ly = mu[3 + 2 * j: 5 + 2 * j]
    dx, dy = lx - x, ly - y
    q = dx * dx + dy * dy
    sq = np.sqrt(q)
    z = np.array([sq, ang(np.arctan2(dy, dx) - th)])
    H = np.zeros((2, len(mu)))
    H[:, :3] = [[-dx / sq, -dy / sq, 0], [dy / q, -dx / q, -1]]
    H[:, 3 + 2 * j: 5 + 2 * j] = [[dx / sq, dy / sq], [-dy / q, dx / q]]
    return z, H


def adicionar_landmark(mu, P, z):
    x, y, th = mu[:3]
    r, phi = z
    a = th + phi
    l = np.array([x + r * np.cos(a), y + r * np.sin(a)])
    Gx = np.array([[1, 0, -r * np.sin(a)], [0, 1, r * np.cos(a)]])
    Gz = np.array([[np.cos(a), -r * np.sin(a)], [np.sin(a), r * np.cos(a)]])
    n = len(mu)
    P2 = np.zeros((n + 2, n + 2))
    P2[:n, :n] = P
    P2[n:, n:] = Gx @ P[:3, :3] @ Gx.T + Gz @ R @ Gz.T
    P2[n:, :n] = Gx @ P[:3, :n]
    P2[:n, n:] = P2[n:, :n].T
    return np.concatenate([mu, l]), P2


def atualizacao(mu, P, cantos):
    usados = 0
    for z in cantos:
        z = np.array(z)
        n_lm = (len(mu) - 3) // 2
        melhor, d2_min = None, np.inf
        x, y, th = mu[:3]
        pos = np.array([x + z[0] * np.cos(th + z[1]), y + z[0] * np.sin(th + z[1])])
        for j in range(n_lm):
            if np.linalg.norm(mu[3 + 2 * j: 5 + 2 * j] - pos) > 3 * NOVO:
                continue
            zh, H = h_e_H(mu, j)
            S = H @ P @ H.T + R
            v = z - zh; v[1] = ang(v[1])
            d2 = v @ np.linalg.solve(S, v)
            if d2 < d2_min:
                melhor, d2_min, Hm, Sm, vm = j, d2, H, S, v
        if melhor is not None and d2_min < GATE:
            K = P @ Hm.T @ np.linalg.inv(Sm)
            mu = mu + K @ vm
            mu[2] = ang(mu[2])
            P = (np.eye(len(mu)) - K @ Hm) @ P
            usados += 1
        elif melhor is None or np.linalg.norm(mu[3 + 2 * melhor: 5 + 2 * melhor] - pos) > NOVO:
            mu, P = adicionar_landmark(mu, P, z)
    return mu, P, usados


def elipse(ax, media, cov, nsig=2, **kw):
    val, vec = np.linalg.eigh(cov)
    angulo = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
    w, h = 2 * nsig * np.sqrt(np.maximum(val[::-1], 1e-12))
    ax.add_patch(Ellipse(media, w, h, angle=angulo, fill=False, **kw))


if __name__ == "__main__":
    mu = GT[0].copy()
    P = np.diag([1e-4, 1e-4, 1e-6])
    traj = [mu[:3].copy()]
    mu, P, _ = atualizacao(mu, P, detectar_cantos(RANGES[0]))
    total_det, total_assoc = 0, 0
    for k in range(1, len(GT)):
        mu, P = predicao(mu, P, REL[k - 1])
        cantos = detectar_cantos(RANGES[k])
        mu, P, a = atualizacao(mu, P, cantos)
        total_det += len(cantos); total_assoc += a
        traj.append(mu[:3].copy())
    traj = np.array(traj)
    n_lm = (len(mu) - 3) // 2
    print(f"Cantos detectados: {total_det} ({total_det / (len(GT) - 1):.1f} por scan) | associados a landmarks existentes: {total_assoc}")
    print(f"Landmarks no mapa: {n_lm}")

    e_icp = np.linalg.norm(ICP[:, :2] - GT[:, :2], axis=1)
    e_ekf = np.linalg.norm(traj[:, :2] - GT[:, :2], axis=1)
    th_icp = np.rad2deg(np.abs(ang(ICP[-1, 2] - GT[-1, 2])))
    th_ekf = np.rad2deg(np.abs(ang(traj[-1, 2] - GT[-1, 2])))
    print("\nERRO DE POSICAO (x ground truth)   odometria ICP  |  EKF-SLAM")
    print(f"  medio (m)                          {e_icp.mean():8.3f}     | {e_ekf.mean():8.3f}")
    print(f"  final (m)                          {e_icp[-1]:8.3f}     | {e_ekf[-1]:8.3f}")
    print(f"  maximo (m)                         {e_icp.max():8.3f}     | {e_ekf.max():8.3f}")
    print(f"  heading final (graus)              {th_icp:8.2f}     | {th_ekf:8.2f}")
    print(f"REDUCAO do erro medio de posicao: {100 * (1 - e_ekf.mean() / e_icp.mean()):.1f}% | "
          f"do erro final: {100 * (1 - e_ekf[-1] / e_icp[-1]):.1f}%")

    fig, ax = plt.subplots(figsize=(11, 7))
    for s in SEGS:
        ax.plot([s[0], s[2]], [s[1], s[3]], color="0.8", lw=3, zorder=0)
    for j in range(n_lm):
        m = mu[3 + 2 * j: 5 + 2 * j]
        elipse(ax, m, P[3 + 2 * j: 5 + 2 * j, 3 + 2 * j: 5 + 2 * j], nsig=2, color="tab:purple", lw=1.2)
        ax.plot(*m, "+", color="tab:purple", ms=8)
    elipse(ax, traj[-1, :2], P[:2, :2], nsig=2, color="b", lw=2)
    ax.plot(GT[:, 0], GT[:, 1], "g-", lw=2, label="ground truth")
    ax.plot(ICP[:, 0], ICP[:, 1], "r--", lw=1.5, label="odometria pura (ICP)")
    ax.plot(traj[:, 0], traj[:, 1], "b-", lw=2, label="EKF-SLAM")
    ax.plot([], [], "+", color="tab:purple", label=f"landmarks ({n_lm}) + elipse 2 sigma")
    ax.set_aspect("equal"); ax.grid(alpha=.3); ax.legend(loc="upper right")
    ax.set_title("EKF-SLAM: mapa de landmarks com elipses de incerteza")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    fig.tight_layout(); fig.savefig(SAIDA / "mapa_landmarks_elipses.png", dpi=130)

    fig2, ax2 = plt.subplots(figsize=(9, 4))
    ax2.plot(e_icp, "r--", label=f"odometria ICP (medio {e_icp.mean():.2f} m)")
    ax2.plot(e_ekf, "b-", label=f"EKF-SLAM (medio {e_ekf.mean():.2f} m)")
    ax2.set_xlabel("scan"); ax2.set_ylabel("erro de posicao (m)"); ax2.grid(alpha=.3); ax2.legend()
    ax2.set_title("Erro de posicao: EKF-SLAM x odometria pura")
    fig2.tight_layout(); fig2.savefig(SAIDA / "ekf_vs_odometria.png", dpi=130)
    print("\nFiguras salvas em:", SAIDA)
    plt.show()
