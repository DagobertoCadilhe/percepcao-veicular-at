from pathlib import Path
import argparse
import json
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import SubprocVecEnv
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "A"))
from ex3a import make_env, avaliar, carregar, curva, LOGS as LOGS_A, SAIDA as SAIDA_A

RAIZ = Path(__file__).resolve().parent
SAIDA, MODELOS, LOGS = RAIZ / "resultados", RAIZ / "modelos", RAIZ / "logs"
for p in (SAIDA, MODELOS, LOGS):
    p.mkdir(parents=True, exist_ok=True)


def acao_perito(obs):
    v = np.asarray(obs, np.float32)
    outros = v[1:][v[1:, 0] > .5]
    frente = outros[(outros[:, 1] > 0) & (np.abs(outros[:, 2]) < .035)]
    if len(frente) and float(frente[:, 1].min()) < .22:
        return 4
    return 3 if v[0, 3] < .80 else 1


def coletar(episodios=30):
    env = make_env()
    X, y = [], []
    obs, _ = env.reset(seed=42)
    feitos = 0
    while feitos < episodios:
        a = acao_perito(obs)
        X.append(np.asarray(obs, np.float32).reshape(-1)); y.append(a)
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            feitos += 1
            obs, _ = env.reset(seed=42 + feitos)
    env.close()
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


class BCPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2, self.fc3 = nn.Linear(25, 64), nn.Linear(64, 64), nn.Linear(64, 5)

    def forward(self, x):
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))


def treinar_bc(X, y, epocas=30):
    torch.manual_seed(42)
    ordem = np.random.default_rng(42).permutation(len(y))
    tr, va = ordem[:int(.8 * len(y))], ordem[int(.8 * len(y)):]
    dl = DataLoader(TensorDataset(torch.tensor(X[tr]), torch.tensor(y[tr])), batch_size=128, shuffle=True)
    m = BCPolicy()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    t0 = time.perf_counter()
    for ep in range(epocas):
        for xb, yb in dl:
            opt.zero_grad(); loss = nn.functional.cross_entropy(m(xb), yb); loss.backward(); opt.step()
        with torch.no_grad():
            acc = float((m(torch.tensor(X[va])).argmax(1).numpy() == y[va]).mean())
        if (ep + 1) % 10 == 0:
            print(f"  BC epoca {ep + 1}/{epocas} | loss={loss.item():.3f} | acuracia val={acc:.3f}")
    return m.eval(), time.perf_counter() - t0


def politica_bc(m):
    return lambda o: int(m(torch.tensor(np.asarray(o, np.float32).reshape(1, -1))).argmax(1).item())


def transferir_pesos(bc, ppo):
    ator = [l for l in ppo.policy.mlp_extractor.policy_net if isinstance(l, nn.Linear)]
    with torch.no_grad():
        for dst, src in zip(ator, (bc.fc1, bc.fc2)):
            dst.weight.copy_(src.weight); dst.bias.copy_(src.bias)
        ppo.policy.action_net.weight.copy_(bc.fc3.weight); ppo.policy.action_net.bias.copy_(bc.fc3.bias)


def _env_treino():
    return make_env(monitor=True)


def fine_tuning(bc, passos, eval_freq, n_envs=4):
    env = SubprocVecEnv([_env_treino for _ in range(n_envs)]) if n_envs > 1 else make_env(monitor=True)
    env_eval = make_env(monitor=True)
    cb = EvalCallback(env_eval, best_model_save_path=str(LOGS / "BC_PPO" / "best"), log_path=str(LOGS / "BC_PPO"),
                      eval_freq=max(1, eval_freq // n_envs), n_eval_episodes=5, deterministic=True, verbose=1)
    ppo = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=1024 // n_envs, batch_size=64, gamma=0.99, seed=42, verbose=1,
              policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}, "activation_fn": nn.ReLU})
    transferir_pesos(bc, ppo)
    t0 = time.perf_counter()
    ppo.learn(total_timesteps=passos, callback=cb)
    seg = time.perf_counter() - t0
    ppo.save(MODELOS / "ppo_bc_finetuned")
    env.close()
    return ppo, seg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--passos-ft", type=int, default=50_000)
    ap.add_argument("--eval-freq", type=int, default=5_000)
    ap.add_argument("--episodios", type=int, default=20)
    ap.add_argument("--n-envs", type=int, default=4, help="simuladores em paralelo no fine-tuning (1 = versao original)")
    a = ap.parse_args()

    print("1) Coletando demonstracoes do perito (30 episodios)...")
    X, y = coletar()
    print(f"   {len(y)} pares (obs, acao) | distribuicao de acoes: "
          + ", ".join(f"{n}={int((y == k).sum())}" for k, n in enumerate(["LEFT", "IDLE", "RIGHT", "FASTER", "SLOWER"])))
    print("2) Treinando BC (MLP 25-64-64-5, 30 epocas)...")
    bc, t_bc = treinar_bc(X, y)
    torch.save(bc.state_dict(), MODELOS / "bc_highway.pt")

    av_a = json.loads((SAIDA_A / "avaliacao_20_episodios.json").read_text())
    melhor = max(av_a, key=lambda k: av_a[k]["recompensa_media"])
    rl = carregar(melhor)
    print(f"3) Avaliando BC e {melhor} (melhor do item A) em 20 episodios com as mesmas seeds...")
    res = {"BC": avaliar(politica_bc(bc), episodios=a.episodios, seed=5000),
           melhor: avaliar(lambda o: rl.predict(o, deterministic=True)[0], episodios=a.episodios, seed=5000)}
    res["BC"]["tempo_treino_s"] = t_bc
    res[melhor]["tempo_treino_s"] = av_a[melhor]["tempo_treino_s"]

    print(f"4) Fine-tuning BC -> PPO por {a.passos_ft} steps ({a.n_envs} simuladores em paralelo)...")
    ft, t_ft = fine_tuning(bc, a.passos_ft, a.eval_freq, a.n_envs)
    res["BC->PPO"] = avaliar(lambda o: ft.predict(o, deterministic=True)[0], episodios=a.episodios, seed=5000)
    res["BC->PPO"]["tempo_treino_s"] = t_bc + t_ft

    complexidade = {"BC": "Baixa: dataset do perito + treino supervisionado (segundos)",
                    melhor: "Alta: interacao com o simulador, recompensa e hiperparametros de RL",
                    "BC->PPO": "Alta: BC + transferencia de pesos + RL"}
    print(f"\n{'Modelo':<8}| {'Recompensa':>11} | {'Colisoes':>9} | {'Vel. (km/h)':>11} | {'Treino (s)':>10} | Complexidade")
    print("-" * 110)
    for nome, m in res.items():
        print(f"{nome:<8}| {m['recompensa_media']:>11.2f} | {m['taxa_colisao_pct']:>8.0f}% | {m['velocidade_media_kmh']:>11.1f} | "
              f"{m['tempo_treino_s']:>10.1f} | {complexidade[nome]}")
    ganho = res["BC->PPO"]["recompensa_media"] - res["BC"]["recompensa_media"]
    print(f"\nFine-tuning: recompensa BC {res['BC']['recompensa_media']:.2f} -> BC->PPO {res['BC->PPO']['recompensa_media']:.2f} "
          f"({'melhora' if ganho > 0 else ('sem mudanca' if ganho == 0 else 'piora')}: {ganho:+.2f})")
    (SAIDA / "comparacao_bc_rl.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(10, 5))
    t, r = curva("BC_PPO", LOGS)
    ax.plot(t, r, "-o", ms=3, color="tab:green", label="BC -> PPO (fine-tuning)")
    t0, r0 = curva("PPO")
    ax.plot(t0[t0 <= t.max()], r0[t0 <= t.max()], "--", color="tab:blue", label="PPO do zero (item A)")
    ax.axhline(res["BC"]["recompensa_media"], color="tab:red", ls=":", label="BC puro (20 ep.)")
    ax.set_xlabel("Timesteps de RL"); ax.set_ylabel("Recompensa media (EvalCallback)")
    ax.set_title("Fine-tuning BC -> PPO no highway-v0"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(SAIDA / "curva_finetuning_bc_ppo.png", dpi=140)
    print("Resultados em:", SAIDA)
    plt.show()
