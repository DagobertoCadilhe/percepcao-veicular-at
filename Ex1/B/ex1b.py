from pathlib import Path
import argparse
import csv
import gc
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from componentes import (PID, TP1LaneDetector, YOLOTrafficDetector, assess_hazards, DecisionFSM,
                         FluxoOptico, frame_from_observation, collision_flags, criar_ambiente)

SAIDA = Path(__file__).resolve().parent / "resultados"
SAIDA.mkdir(parents=True, exist_ok=True)
MODULOS = ["faixas", "yolo", "fluxo", "planejamento", "controle"]


def salvar_csvs(passos_csv, eps):
    for nome, linhas in (("steps_latencia.csv", passos_csv), ("episodios.csv", eps)):
        with open(SAIDA / nome, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(linhas[0])); w.writeheader(); w.writerows(linhas)


class Percepcao:
    def __init__(self, dt, imgsz):
        self.faixas, self.yolo, self.fluxo = TP1LaneDetector(), YOLOTrafficDetector(imgsz=imgsz), FluxoOptico(dt)

    def reset(self):
        self.faixas.reset(); self.fluxo.reset()

    def processar(self, frame, t):
        t0 = time.perf_counter(); lane = self.faixas.detect(frame)
        t1 = time.perf_counter(); dets = self.yolo.detect(frame)
        t2 = time.perf_counter(); fluxo = self.fluxo.estimar(frame, dets)
        t3 = time.perf_counter()
        t["faixas"], t["yolo"], t["fluxo"] = (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3
        return lane, dets, fluxo


class Planejamento:
    def __init__(self):
        self.fsm = DecisionFSM()

    def decidir(self, lane, dets, fluxo, w, h, step, t):
        t0 = time.perf_counter()
        haz = assess_hazards(dets, w, h)
        if fluxo["ttc_visual_s"] < 3.0:
            haz["front_vehicle"] = True
        estado, alvo_lateral, motivo = self.fsm.update(haz, lane, step)
        t["planejamento"] = (time.perf_counter() - t0) * 1e3
        return estado, alvo_lateral, motivo


class Execucao:
    def __init__(self, dt):
        self.dt = dt
        self.pid_lat, self.pid_vel = PID(1.00, .015, .08), PID(.18, .015, .01)
        self.ult_offset = 0.0

    def agir(self, estado, alvo_lateral, lane, velocidade, t):
        t0 = time.perf_counter()
        if lane["valid"]:
            self.ult_offset = lane["offset_norm"]
        steer = -self.pid_lat.update(alvo_lateral, self.ult_offset, self.dt)
        v_alvo = 0.0 if estado == "FREAR" else (4.0 if estado == "ULTRAPASSAR" else 3.5)
        acel = -.85 if estado == "FREAR" else self.pid_vel.update(v_alvo, velocidade, self.dt)
        t["controle"] = (time.perf_counter() - t0) * 1e3
        return np.array([steer, acel], np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--no-render", dest="render", action="store_false")
    a = ap.parse_args()

    dt = 5 * .02
    print("Carregando YOLOv8n...")
    percepcao, execucao = Percepcao(dt, a.imgsz), None
    env = None
    passos_csv, eps = [], []
    try:
        for ep in range(a.episodes):
            if env is not None:
                env.close(); gc.collect()
            env = criar_ambiente(a.render, a.steps, a.seed, a.episodes)
            obs, _ = env.reset(seed=a.seed + ep)
            percepcao.reset(); planejamento, execucao = Planejamento(), Execucao(dt)
            pos_ant = np.asarray(env.agent.position, float)
            dist, colidiu, eventos, ant = 0.0, False, 0, False
            for step in range(a.steps):
                t = {}
                t0 = time.perf_counter()
                frame = frame_from_observation(obs)
                lane, dets, fluxo = percepcao.processar(frame, t)
                estado, alvo, motivo = planejamento.decidir(lane, dets, fluxo, frame.shape[1], frame.shape[0], step, t)
                acao = execucao.agir(estado, alvo, lane, float(env.agent.speed), t)
                t["pipeline_total"] = (time.perf_counter() - t0) * 1e3
                obs, _, term, trunc, info = env.step(acao)
                pos = np.asarray(env.agent.position, float)
                dist += float(np.linalg.norm(pos - pos_ant)); pos_ant = pos
                bateu = any(collision_flags(info, env.agent).values())
                eventos += int(bateu and not ant); ant = bateu; colidiu |= bateu
                passos_csv.append({"episodio": ep + 1, "step": step + 1, "estado": estado,
                                   **{f"{m}_ms": round(t[m], 3) for m in MODULOS},
                                   "pipeline_total_ms": round(t["pipeline_total"], 3), "colisao": int(bateu)})
                if a.render or step in (50, 150, 250):
                    vis = percepcao.yolo.annotate(lane["overlay"] if lane["valid"] else frame, dets)
                    for p, q in fluxo["vetores"]:
                        cv2.arrowedLine(vis, tuple(map(int, p)), tuple(map(int, q)), (255, 0, 255), 1)
                    cv2.putText(vis, f"{estado} | {t['pipeline_total']:.0f} ms | TTC visual {fluxo['ttc_visual_s']:.1f}s",
                                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
                    if step in (50, 150, 250):
                        cv2.imwrite(str(SAIDA / f"camera_ep{ep + 1}_step{step}.png"), vis)
                    if a.render:
                        cv2.imshow("Ex1b - camera (percepcao)", vis); cv2.waitKey(1)
                if (step + 1) % 100 == 0:
                    print(f"ep {ep + 1} step {step + 1}: estado={estado} | pipeline={t['pipeline_total']:.1f} ms")
                if term or trunc:
                    break
            lat = [p["pipeline_total_ms"] for p in passos_csv if p["episodio"] == ep + 1]
            eps.append({"episodio": ep + 1, "steps": len(lat), "latencia_media_ms": round(float(np.mean(lat)), 2),
                        "latencia_p95_ms": round(float(np.percentile(lat, 95)), 2), "colisao": int(colidiu),
                        "eventos_colisao": eventos, "distancia_m": round(dist, 1)})
            print("Episodio:", eps[-1])
            salvar_csvs(passos_csv, eps)
    finally:
        if env is not None:
            env.close()
        if a.render:
            cv2.destroyAllWindows()


    medias = {m: float(np.mean([p[f"{m}_ms"] for p in passos_csv])) for m in MODULOS}
    total = float(np.mean([p["pipeline_total_ms"] for p in passos_csv]))
    print(f"\n{'Episodio':<9}| {'Steps':>5} | {'Latencia media':>14} | {'p95':>8} | {'Colisao':>7} | {'Distancia':>9}")
    for e in eps:
        print(f"{e['episodio']:<9}| {e['steps']:>5} | {e['latencia_media_ms']:>11.1f} ms | {e['latencia_p95_ms']:>5.1f} ms | "
              f"{e['colisao']:>7} | {e['distancia_m']:>7.1f} m")
    print(f"Taxa de colisoes: {100 * np.mean([e['colisao'] for e in eps]):.0f}% dos episodios | "
          f"distancia media: {np.mean([e['distancia_m'] for e in eps]):.1f} m")
    print("\nLatencia media por modulo (ms):")
    for m, v in sorted(medias.items(), key=lambda kv: -kv[1]):
        print(f"  {m:<13} {v:7.2f} ms  ({100 * v / total:4.1f}% do pipeline)")
    print(f"  {'TOTAL':<13} {total:7.2f} ms  (~{1000 / total:.1f} FPS) | gargalo: {max(medias, key=medias.get)}")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(list(medias), list(medias.values()), color=["tab:green", "tab:red", "tab:purple", "tab:orange", "tab:blue"])
    ax.set_ylabel("latencia media por step (ms)"); ax.set_title(f"Latencia por modulo (total {total:.1f} ms)")
    ax.grid(axis="y", alpha=.3); fig.tight_layout(); fig.savefig(SAIDA / "latencia_modulos.png", dpi=140)
    print("Saidas em:", SAIDA)
