from pathlib import Path
import argparse
import json
import time
import numpy as np
import gymnasium as gym
import highway_env
import matplotlib.pyplot as plt
from torch import nn
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

RAIZ = Path(__file__).resolve().parent
MODELOS, LOGS = RAIZ / "modelos", RAIZ / "logs"
SAIDA = RAIZ / "resultados"
for p in (MODELOS, LOGS, SAIDA):
    p.mkdir(parents=True, exist_ok=True)
ACOES = {0: "LANE_LEFT", 1: "IDLE", 2: "LANE_RIGHT", 3: "FASTER", 4: "SLOWER"}


def make_env(render_mode=None, monitor=False):
    cfg = {"observation": {"type": "Kinematics", "vehicles_count": 5,
                           "features": ["presence", "x", "y", "vx", "vy"],
                           "absolute": False, "normalize": True},
           "action": {"type": "DiscreteMetaAction"},
           "vehicles_count": 30, "vehicles_density": 1.0, "duration": 40,
           "simulation_frequency": 15, "policy_frequency": 1,
           "collision_reward": -1.0, "high_speed_reward": 0.4, "right_lane_reward": 0.1,
           "lane_change_reward": 0.0, "reward_speed_range": [20, 30]}
    env = gym.make("highway-v0", config=cfg, render_mode=render_mode)
    return Monitor(env) if monitor else env


def treinar(algo, passos=100_000, eval_freq=5_000):
    env, env_eval = make_env(monitor=True), make_env(monitor=True)
    env_eval.reset(seed=2027)
    cb = EvalCallback(env_eval, best_model_save_path=str(LOGS / algo / "best"), log_path=str(LOGS / algo),
                      eval_freq=eval_freq, n_eval_episodes=5, deterministic=True, verbose=1)
    if algo == "PPO":
        modelo = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=1024, batch_size=64, gamma=0.99,
                     gae_lambda=0.95, ent_coef=0.01, seed=42, verbose=1,
                     policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}, "activation_fn": nn.ReLU})
    else:
        modelo = DQN("MlpPolicy", env, learning_rate=1e-4, buffer_size=50_000, learning_starts=1_000,
                     batch_size=64, gamma=0.99, train_freq=4, gradient_steps=1, target_update_interval=1_000,
                     exploration_fraction=0.30, exploration_final_eps=0.05, seed=42, verbose=1,
                     policy_kwargs={"net_arch": [64, 64]})
    t0 = time.perf_counter()
    modelo.learn(total_timesteps=passos, callback=cb)
    seg = time.perf_counter() - t0
    modelo.save(MODELOS / f"{algo.lower()}_highway_final")
    (SAIDA / f"{algo.lower()}_tempo_treino.json").write_text(
        json.dumps({"algoritmo": algo, "timesteps": passos, "tempo_s": seg}, indent=2), encoding="utf-8")
    print(f"{algo} treinado em {seg / 60:.1f} min")


def avaliar(politica, episodios=20, seed=4000, render_mode=None):
    env = make_env(render_mode=render_mode)
    rec, vel, col, passos = [], [], [], []
    for ep in range(episodios):
        obs, _ = env.reset(seed=seed + ep)
        fim, total, v, bateu, n = False, 0.0, [], False, 0
        while not fim:
            obs, r, term, trunc, info = env.step(int(politica(obs)))
            total += float(r); n += 1
            carro = env.unwrapped.vehicle
            v.append(float(carro.speed) * 3.6)
            bateu = bateu or bool(carro.crashed)
            fim = term or trunc
        rec.append(total); vel.append(np.mean(v)); col.append(bateu); passos.append(n)
    env.close()
    return {"recompensa_media": float(np.mean(rec)), "recompensa_dp": float(np.std(rec)),
            "velocidade_media_kmh": float(np.mean(vel)), "taxa_colisao_pct": 100 * float(np.mean(col)),
            "passos_medios": float(np.mean(passos))}


def carregar(algo):
    cls = PPO if algo == "PPO" else DQN
    p = LOGS / algo / "best" / "best_model.zip"
    return cls.load(p if p.exists() else MODELOS / f"{algo.lower()}_highway_final.zip")


def curva(algo, logs=LOGS):
    d = np.load(logs / algo / "evaluations.npz")
    return d["timesteps"], d["results"].mean(axis=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--treinar", choices=["PPO", "DQN"])
    ap.add_argument("--passos", type=int, default=100_000)
    ap.add_argument("--eval-freq", type=int, default=5_000)
    ap.add_argument("--episodios", type=int, default=20)
    ap.add_argument("--ver", choices=["PPO", "DQN"])
    a = ap.parse_args()
    if a.treinar:
        treinar(a.treinar, a.passos, a.eval_freq)
        raise SystemExit
    if a.ver:
        m = carregar(a.ver)
        avaliar(lambda o: m.predict(o, deterministic=True)[0], episodios=3, render_mode="human")
        raise SystemExit

    fig, ax = plt.subplots(figsize=(10, 5))
    for algo, cor in (("PPO", "tab:blue"), ("DQN", "tab:orange")):
        t, r = curva(algo)
        ax.plot(t, r, "-o", ms=3, color=cor, label=algo)
        alvo = 0.9 * r.max()
        k = int(np.argmax(r >= alvo))
        print(f"{algo}: melhor recompensa de avaliacao {r.max():.2f} em {t[int(np.argmax(r))]} steps | "
              f"atinge 90% do melhor em {t[k]} steps")
    ax.set_xlabel("Timesteps de treino"); ax.set_ylabel("Recompensa media por episodio (EvalCallback, 5 ep.)")
    ax.set_title("highway-v0: PPO x DQN"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(SAIDA / "ppo_vs_dqn_recompensa.png", dpi=140)

    linhas = {}
    for algo in ("PPO", "DQN"):
        m = carregar(algo)
        linhas[algo] = avaliar(lambda o: m.predict(o, deterministic=True)[0], episodios=a.episodios)
        linhas[algo]["tempo_treino_s"] = json.loads((SAIDA / f"{algo.lower()}_tempo_treino.json").read_text())["tempo_s"]
    print(f"\n{'Agente':<6}| {'Recompensa':>11} | {'Velocidade (km/h)':>17} | {'Colisoes':>9} | {'Treino (min)':>12}")
    print("-" * 66)
    for algo, m in linhas.items():
        print(f"{algo:<6}| {m['recompensa_media']:>6.2f} ± {m['recompensa_dp']:<4.1f}| {m['velocidade_media_kmh']:>17.1f} | "
              f"{m['taxa_colisao_pct']:>8.0f}% | {m['tempo_treino_s'] / 60:>12.1f}")
    (SAIDA / "avaliacao_20_episodios.json").write_text(json.dumps(linhas, indent=2), encoding="utf-8")
    print("\nResultados em:", SAIDA)
    plt.show()
