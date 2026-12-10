from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

SAIDA = Path(__file__).resolve().parent / "resultados"
SAIDA.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(7)
N_RAIOS, ALCANCE, SIGMA = 360, 30.0, 0.05
N_SCANS = 50


def retangulo(cx, cy, w, h):
    p = np.array([[cx - w/2, cy - h/2], [cx + w/2, cy - h/2], [cx + w/2, cy + h/2], [cx - w/2, cy + h/2]])
    return [(p[i], p[(i + 1) % 4]) for i in range(4)]


def montar_mundo():
    segs = retangulo(20, 12, 40, 24)
    for cx, cy, w, h in [(8, 5, 2, 4.5), (14, 19, 4.5, 2), (21, 12, 3, 3), (30, 5, 2, 4.5),
                         (34, 18, 3, 2), (5, 17, 2, 2), (26, 20, 2, 2), (13, 9, 1.5, 1.5)]:
        segs += retangulo(cx, cy, w, h)
    return segs


def trajetoria_gt():
    t = np.linspace(0, 1.6 * np.pi, N_SCANS)
    x = 20 + 11 * np.cos(t)
    y = 12 + 6.5 * np.sin(t)
    th = np.arctan2(np.gradient(y), np.gradient(x))
    return np.column_stack([x, y, th])


def lidar(pose, segs, ruido=True):
    x, y, th = pose
    ang = np.deg2rad(np.arange(N_RAIOS)) + th
    d = np.column_stack([np.cos(ang), np.sin(ang)])
    r = np.full(N_RAIOS, np.inf)
    o = np.array([x, y])
    for a, b in segs:
        e = b - a
        den = d[:, 0] * (-e[1]) - d[:, 1] * (-e[0])
        ok = np.abs(den) > 1e-9
        w = a - o
        t = (w[0] * (-e[1]) - w[1] * (-e[0])) / np.where(ok, den, 1)
        u = (d[:, 0] * w[1] - d[:, 1] * w[0]) / np.where(ok, den, 1)
        hit = ok & (t > 0) & (u >= 0) & (u <= 1)
        r = np.where(hit & (t < r), t, r)
    r[r > ALCANCE] = np.inf
    if ruido:
        r = r + RNG.normal(0, SIGMA, N_RAIOS)
    rel = np.deg2rad(np.arange(N_RAIOS))
    ok = np.isfinite(r)
    return np.column_stack([r[ok] * np.cos(rel[ok]), r[ok] * np.sin(rel[ok])]), r


def melhor_transformacao(A, B):
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[1] *= -1
        R = Vt.T @ U.T
    return R, cb - R @ ca


def icp(fonte, alvo, iters=40, tol=1e-6, max_dist=1.0):
    arvore = cKDTree(alvo)
    T = np.eye(3)
    src = fonte.copy()
    erro_ant = np.inf
    for _ in range(iters):
        dist, idx = arvore.query(src)
        m = dist < max_dist
        R, t = melhor_transformacao(src[m], alvo[idx[m]])
        src = src @ R.T + t
        Ti = np.eye(3); Ti[:2, :2] = R; Ti[:2, 2] = t
        T = Ti @ T
        erro = dist[m].mean()
        if abs(erro_ant - erro) < tol:
            break
        erro_ant = erro
    return T, erro


def pose_para_T(p):
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1]])


def T_para_pose(T):
    return np.array([T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])])


if __name__ == "__main__":
    segs = montar_mundo()
    gt = trajetoria_gt()
    scans, ranges = zip(*[lidar(p, segs) for p in gt])
    print(f"{N_SCANS} scans de {N_RAIOS} raios (sigma={SIGMA} m); pontos validos por scan ~ {np.mean([len(s) for s in scans]):.0f}")

    T = pose_para_T(gt[0])
    est = [gt[0].copy()]
    rel = []
    for k in range(1, N_SCANS):
        T_rel, e = icp(scans[k], scans[k - 1])
        rel.append(T_para_pose(T_rel))
        T = T @ T_rel
        est.append(T_para_pose(T))
        if k % 10 == 0 or k == 1:
            print(f"scan {k:02d}: dx={rel[-1][0]:+.3f} m dy={rel[-1][1]:+.3f} m dtheta={np.rad2deg(rel[-1][2]):+.2f} graus | erro medio ICP={e:.3f} m")
    est = np.array(est)

    erro_pos = np.linalg.norm(est[:, :2] - gt[:, :2], axis=1)
    erro_th = np.rad2deg(np.abs(np.arctan2(np.sin(est[:, 2] - gt[:, 2]), np.cos(est[:, 2] - gt[:, 2]))))
    comprimento = np.sum(np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1))
    print("\nDRIFT ACUMULADO (ICP x ground truth)")
    print(f"  trajeto percorrido: {comprimento:.1f} m")
    print(f"  erro de posicao final: {erro_pos[-1]:.3f} m ({100 * erro_pos[-1] / comprimento:.2f}% da distancia)")
    print(f"  erro de posicao medio: {erro_pos.mean():.3f} m | maximo: {erro_pos.max():.3f} m")
    print(f"  erro de heading final: {erro_th[-1]:.2f} graus")

    mapa = np.vstack([s @ pose_para_T(p)[:2, :2].T + p[:2] for s, p in zip(scans, est)])
    fig, ax = plt.subplots(figsize=(11, 7))
    for a, b in segs:
        ax.plot([a[0], b[0]], [a[1], b[1]], color="0.75", lw=3, zorder=0)
    ax.scatter(mapa[:, 0], mapa[:, 1], s=1, c="tab:blue", alpha=.4, label="mapa acumulado (pontos LiDAR)")
    ax.plot(gt[:, 0], gt[:, 1], "g-o", ms=3, label="ground truth")
    ax.plot(est[:, 0], est[:, 1], "r-o", ms=3, label="trajeto estimado (ICP)")
    ax.set_aspect("equal"); ax.grid(alpha=.3); ax.legend(loc="upper right")
    ax.set_title(f"Mapa 2D acumulado por ICP | drift final = {erro_pos[-1]:.2f} m")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    fig.tight_layout(); fig.savefig(SAIDA / "mapa_icp.png", dpi=130)

    fig2, ax2 = plt.subplots(1, 2, figsize=(12, 4))
    ax2[0].plot(erro_pos, "r"); ax2[0].set_title("Erro de posicao x scan"); ax2[0].set_ylabel("m")
    ax2[1].plot(erro_th, "m"); ax2[1].set_title("Erro de heading x scan"); ax2[1].set_ylabel("graus")
    for a in ax2:
        a.set_xlabel("scan"); a.grid(alpha=.3)
    fig2.tight_layout(); fig2.savefig(SAIDA / "drift.png", dpi=130)

    np.savez(SAIDA / "scans_icp.npz", gt=gt, icp=est, rel=np.array(rel),
             ranges=np.array(ranges), segs=np.array([[*a, *b] for a, b in segs]))
    print("\nFiguras e dados salvos em:", SAIDA)
    plt.show()
