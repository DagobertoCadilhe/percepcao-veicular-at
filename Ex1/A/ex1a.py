from pathlib import Path
import argparse
import csv
import numpy as np
import gymnasium as gym
import highway_env
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from simple_pid import PID

SAIDA = Path(__file__).resolve().parent / "resultados"
SAIDA.mkdir(parents=True, exist_ok=True)
PASSOS = 500
V_SET = 30.0
V_MIN = 24.0
T_GAP = 1.5
D0 = 8.0
TTC_EMERG = 2.0
CORES = {"SEGUIR_FAIXA": "tab:green", "ULTRAPASSAR": "tab:orange",
         "FREAR_EMERGENCIA": "tab:red", "PARADO": "tab:gray"}


def criar_ambiente(render):
    cfg = {"action": {"type": "ContinuousAction", "acceleration_range": [-5.0, 5.0],
                      "steering_range": [-np.pi / 3, np.pi / 3], "longitudinal": True,
                      "lateral": True, "clip": True},
           "lanes_count": 4, "vehicles_count": 25, "vehicles_density": 1.2, "controlled_vehicles": 1,
           "initial_lane_id": 1, "duration": 120, "simulation_frequency": 15, "policy_frequency": 5,
           "offroad_terminal": False}
    return gym.make("highway-v0", config=cfg, render_mode="human" if render else None)


def ang(a):
    return float(np.arctan2(np.sin(a), np.cos(a)))


def percepcao(base, faixa_idx):
    ego = base.vehicle
    faixa = base.road.network.get_lane(faixa_idx)
    frente, tras = base.road.neighbour_vehicles(ego, faixa_idx)
    s_ego = faixa.local_coordinates(ego.position)[0]
    if frente is None:
        return None, np.inf, 0.0, np.inf
    d = faixa.local_coordinates(frente.position)[0] - s_ego - ego.LENGTH
    v_rel = ego.speed - frente.speed
    ttc = d / v_rel if v_rel > 0.1 else np.inf
    return frente, d, v_rel, ttc


def lacuna_livre(base, faixa_idx, v_frente_atual, margem_frente=25.0, margem_tras=15.0):
    if not 0 <= faixa_idx[2] < base.config["lanes_count"]:
        return False
    ego = base.vehicle
    faixa = base.road.network.get_lane(faixa_idx)
    s = faixa.local_coordinates(ego.position)[0]
    frente, tras = base.road.neighbour_vehicles(ego, faixa_idx)
    ok_f = frente is None or faixa.local_coordinates(frente.position)[0] - s > margem_frente
    ok_t = tras is None or s - faixa.local_coordinates(tras.position)[0] > margem_tras
    d_f = np.inf if frente is None else faixa.local_coordinates(frente.position)[0] - s
    ganha = d_f > 60 or frente.speed > v_frente_atual + 2.0
    return ok_f and ok_t and ganha


class FSM:
    def __init__(self, nivel):
        self.nivel, self.estado = nivel, "SEGUIR_FAIXA"
        self.faixa_alvo, self.spline, self.k0 = None, None, 0
        self.k_fim = -100

    def atualizar(self, base, k, faixa_atual, d, v_rel, ttc):
        ego = base.vehicle
        e = self.estado
        if ttc < TTC_EMERG or d < D0:
            self.estado = "PARADO" if ego.speed < 0.5 else "FREAR_EMERGENCIA"
            return self.estado, "TTC=%.1fs d=%.1fm" % (ttc, d)
        if e in ("FREAR_EMERGENCIA", "PARADO"):
            if ego.speed < 0.5 and d < D0 + 6:
                self.estado = "PARADO"
                return self.estado, "veiculo parado a frente (d=%.1fm)" % d
            if ttc > 3.0 and d > D0 + 4:
                self.estado = "SEGUIR_FAIXA"
                return self.estado, "risco eliminado (d=%.1fm)" % d
            return e, ""
        if e == "ULTRAPASSAR":
            s, lat = base.road.network.get_lane(self.faixa_alvo).local_coordinates(ego.position)
            h = ang(ego.heading - base.road.network.get_lane(self.faixa_alvo).heading_at(s))
            if k - self.k0 > 8 and abs(lat) < 0.3 and abs(h) < np.deg2rad(3):
                self.estado, self.k_fim = "SEGUIR_FAIXA", k
                return self.estado, "mudanca de faixa concluida"
            return e, ""
        if self.nivel == "L3" and ego.speed < V_MIN and d < 45 and k - self.k_fim > 25:
            for delta in (-1, +1):
                alvo = (faixa_atual[0], faixa_atual[1], faixa_atual[2] + delta)
                v_frente = base.road.neighbour_vehicles(ego, faixa_atual)[0].speed
                if lacuna_livre(base, alvo, v_frente):
                    self.faixa_alvo, self.k0 = alvo, k
                    lat0 = base.road.network.get_lane(alvo).local_coordinates(ego.position)[1]
                    self.spline = CubicSpline([0, 20], [lat0, 0.0], bc_type=((1, 0), (1, 0)))
                    self.estado = "ULTRAPASSAR"
                    return self.estado, "v=%.1f<%.0f m/s, faixa %d livre" % (ego.speed, V_MIN, alvo[2])
        return e, ""


def rodar(nivel, render):
    env = criar_ambiente(render)
    env.reset(seed=11)
    base = env.unwrapped
    dt = 1.0 / base.config["policy_frequency"]
    pid_lat = PID(0.20, 0.0, 0.08, setpoint=0, sample_time=None, output_limits=(-0.8, 0.8))
    pid_vel = PID(0.15, 0.015, 0.01, setpoint=V_SET, sample_time=None, output_limits=(-1, 1))
    fsm = FSM(nivel)
    faixa_ref = base.vehicle.lane_index
    estados, log, colisoes, frente_alvo = [], [], 0, None
    for k in range(PASSOS):
        ego = base.vehicle
        if fsm.estado != "ULTRAPASSAR":
            faixa_ref = base.road.network.get_closest_lane_index(ego.position, ego.heading)
        frente, d, v_rel, ttc = percepcao(base, faixa_ref)
        if k == 320 and frente is not None:
            frente_alvo = frente
            frente_alvo.target_speed = 0.0
            frente_alvo.speed *= 0.5
        if k == 380 and frente_alvo is not None:
            frente_alvo.target_speed = 25.0
        antes = fsm.estado
        estado, motivo = fsm.atualizar(base, k, faixa_ref, d, v_rel, ttc)
        if estado != antes:
            linha = {"step": k, "t_s": round(k * dt, 1), "de": antes, "para": estado, "motivo": motivo,
                     "vel_kmh": round(ego.speed * 3.6, 1), "dist_frente_m": round(min(d, 999), 1)}
            log.append(linha)
            print(f"[{nivel}] step {k:3d} (t={k * dt:5.1f}s) {antes:>16} -> {estado:<16} | {motivo}")
        estados.append(estado)

        faixa_ctrl = fsm.faixa_alvo if estado == "ULTRAPASSAR" else faixa_ref
        lane = base.road.network.get_lane(faixa_ctrl)
        s, lat = lane.local_coordinates(ego.position)
        ref = float(fsm.spline(min(k - fsm.k0, 20))) if estado == "ULTRAPASSAR" else 0.0
        steer = float(pid_lat(lat - ref, dt=dt))
        if estado in ("FREAR_EMERGENCIA", "PARADO"):
            acel = -1.0 if ego.speed > 1.0 else float(np.clip(-ego.speed / 5.0, -1, 0))
            pid_vel.reset()
        else:
            v_ref = V_SET
            if np.isfinite(d) and frente is not None:
                v_ref = min(V_SET, max(0.0, frente.speed + 0.4 * (d - (D0 + T_GAP * ego.speed))))
            pid_vel.setpoint = v_ref
            acel = float(pid_vel(ego.speed, dt=dt))
        _, _, term, trunc, _ = env.step(np.array([acel, steer], np.float32))
        if base.vehicle.crashed:
            colisoes += 1
            print(f"[{nivel}] step {k}: COLISAO -> reiniciando episodio")
            env.reset(seed=11 + colisoes); pid_lat.reset(); pid_vel.reset()
            fsm = FSM(nivel); faixa_ref = base.vehicle.lane_index
        elif term or trunc:
            env.reset(seed=100 + k)
    env.close()
    return estados, log, colisoes, dt


def gantt(estados, dt, nivel, ax):
    nomes = list(CORES)
    ini = 0
    for k in range(1, len(estados) + 1):
        if k == len(estados) or estados[k] != estados[ini]:
            y = nomes.index(estados[ini])
            ax.broken_barh([(ini * dt, (k - ini) * dt)], (y - .35, .7), color=CORES[estados[ini]])
            ini = k
    ax.set_yticks(range(len(nomes))); ax.set_yticklabels(nomes)
    ax.set_xlabel("tempo (s)"); ax.grid(axis="x", alpha=.3)
    ax.set_title(f"Diagrama de Gantt dos estados da FSM - modo {nivel} ({len(estados)} steps)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nivel", choices=["L2", "L3", "ambos"], default="ambos")
    ap.add_argument("--sem-janela", action="store_true")
    a = ap.parse_args()
    niveis = ["L2", "L3"] if a.nivel == "ambos" else [a.nivel]
    fig, axs = plt.subplots(len(niveis), 1, figsize=(12, 3.2 * len(niveis)), squeeze=False)
    for ax, nivel in zip(axs[:, 0], niveis):
        estados, log, col, dt = rodar(nivel, not a.sem_janela)
        with open(SAIDA / f"transicoes_{nivel}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["step", "t_s", "de", "para", "motivo", "vel_kmh", "dist_frente_m"])
            w.writeheader(); w.writerows(log)
        tempo = {e: 100 * estados.count(e) / len(estados) for e in CORES}
        print(f"[{nivel}] {len(log)} transicoes | colisoes: {col} | tempo por estado: "
              + ", ".join(f"{e}={p:.0f}%" for e, p in tempo.items()))
        gantt(estados, dt, nivel, ax)
    fig.tight_layout(); fig.savefig(SAIDA / "gantt_estados.png", dpi=140)
    print("Saidas em:", SAIDA)
    # COMENTARIO - por que a diferenca entre L2 e L3 e critica (legal e seguranca):
    # L2: o sistema so AJUDA (LKA + ACC). O motorista vigia a estrada o tempo todo e decide
    #     as manobras; se algo der errado, a responsabilidade legal e dele. Por isso aqui o
    #     modo L2 nunca entra em ULTRAPASSAR sozinho.
    # L3: o sistema DIRIGE sozinho dentro do seu dominio de operacao (ex.: rodovia) e o
    #     motorista pode tirar a atencao da via. Enquanto o sistema esta ligado, a
    #     responsabilidade passa a ser do fabricante. Por seguranca, o L3 precisa detectar
    #     as proprias falhas, ter sensores redundantes, avisar o motorista com antecedencia
    #     para ele reassumir e, se ele nao responder, parar o carro de forma segura.
    #     O ponto mais perigoso e a troca de controle: um motorista distraido leva segundos
    #     para reagir.
    plt.show()
