# -*- coding: utf-8 -*-
"""
single_run_train.py - Isolated subprocess runner for one training run.
Usage: python single_run_train.py <run_idx> <episodes> <save_path> <best_path> <resume 0|1>
"""
import os, sys, json, time, gc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from environment        import SupplyChainEnv
from strategic_policy   import StrategicPolicy
from tactical_policy    import TacticalPolicy
from hierarchical_agent import HierarchicalAgent

DATA_PATH = "data/processed/processed_data_m5.csv"

def main():
    run_idx   = int(sys.argv[1])  if len(sys.argv) > 1 else 0
    episodes  = int(sys.argv[2])  if len(sys.argv) > 2 else 200
    save_path = sys.argv[3]       if len(sys.argv) > 3 else "results/hierarchical_training"
    best_path = sys.argv[4]       if len(sys.argv) > 4 else "results/hierarchical_training/best"
    resume    = sys.argv[5] == "1" if len(sys.argv) > 5 else False

    print(f"  [RUN {run_idx+1}] Training {episodes} episodes (resume={resume})", flush=True)
    t0 = time.time()

    # TF32 gives ~10% faster matmul on Ampere GPUs (RTX 30xx) with no accuracy loss
    import torch as _torch
    _torch.backends.cuda.matmul.allow_tf32 = True

    env = SupplyChainEnv(data_path=DATA_PATH)
    tac_dim = env.observation_space.shape[0]
    sp = StrategicPolicy(state_dim=7, action_dim=3, hidden_dims=[128,64],
                         lr=1e-4, gamma=0.95, epsilon=1.0,
                         epsilon_min=0.25,          # raised from 0.15 — guarantees 25% random mode selection throughout short run
                         batch_size=64,
                         buffer_capacity=15_000)
    tp = TacticalPolicy(tactical_state_dim=tac_dim, strategic_mode_dim=3, action_dim=8,
                        hidden_dims=[256,128,64], lr=3e-4, gamma=0.99,
                        epsilon=1.0,
                        batch_size=128,            # was 64 — better gradient quality, still <2MB
                        lstm_hidden=64,
                        buffer_capacity=75_000)    # was 50k — longer memory for diverse experiences
    agent = HierarchicalAgent(sp, tp, strategic_decision_interval=30)
    os.makedirs(save_path, exist_ok=True)
    os.makedirs(best_path, exist_ok=True)

    if resume and os.path.exists(os.path.join(best_path, "agent_meta.json")):
        agent.load_checkpoint(best_path)
        agent.strategic_policy.epsilon = max(0.40, agent.strategic_policy.epsilon)  # was 0.20 — strategic needs more exploration on warm start
        agent.tactical_policy.epsilon  = max(0.15, agent.tactical_policy.epsilon)
        print("    Warm start from best checkpoint", flush=True)

    ep_rewards = []
    for ep in range(1, episodes + 1):
        obs, _ = env.reset()
        agent.begin_episode(env)
        ep_r, done, info = 0.0, False, {}
        while not done:
            _, r, done, info = agent.step(env, eval_mode=False)
            ep_r += r
        ep_rewards.append(ep_r)
        if ep % 50 == 0:
            gc.collect()  # was every 10 — model is <1MB, GC overhead dominates at high frequency
        if ep % 20 == 0:
            m20  = float(np.mean(ep_rewards[-20:]))
            sl   = info.get("service_level", 0.0)
            ms   = ["CON","BAL","AGG"]
            mh   = sp.mode_history
            n_mh = max(len(mh), 1)
            dist = f"C={mh.count(0)/n_mh*100:.0f}% B={mh.count(1)/n_mh*100:.0f}% A={mh.count(2)/n_mh*100:.0f}%"
            print(f"    Ep {ep:3d}/{episodes} | r={ep_r:9.2f} | mean20={m20:9.2f} | SL={sl:.2%} | {dist} | et={tp.epsilon:.3f} es={sp.epsilon:.3f}", flush=True)

    agent.save_checkpoint(save_path)
    print(f"  [RUN {run_idx+1}] Evaluating 10 episodes ...", flush=True)

    rewards, sls, stockouts, profits, mode_hist = [], [], [], [], []
    # Per-mode tracking: verifies strategic decisions influence tactical order quantities
    mode_actions = {0: [], 1: [], 2: []}
    for _ in range(10):
        obs, _ = env.reset()
        agent.begin_episode(env)
        ep_r = ep_so = ep_profit = 0.0
        done, info = False, {}
        while not done:
            tac_state = env.get_tactical_state()
            action = tp.select_action(tac_state, agent.current_mode, eval_mode=True)
            mode_actions[agent.current_mode].append(action)
            _, r, done, info = agent.step(env, eval_mode=True)
            ep_r += r; ep_so += float(info.get("stockout",0)); ep_profit += float(info.get("profit",0))
        rewards.append(ep_r); sls.append(float(info.get("service_level",0))); stockouts.append(ep_so); profits.append(ep_profit)
        mode_hist.extend(sp.mode_history[-60:])
        gc.collect()

    n  = max(len(mode_hist), 1)
    md = {str(m): mode_hist.count(m)/n for m in range(3)}
    metrics = dict(
        mean_reward=float(np.mean(rewards)), max_reward=float(np.max(rewards)),
        min_reward=float(np.min(rewards)), std_reward=float(np.std(rewards)),
        service_level=float(np.mean(sls))*100, total_stockout=float(np.mean(stockouts)),
        mean_profit=float(np.mean(profits)), mode_dist=md, diversity=1-max(md.values()),
        elapsed=time.time()-t0, mode_changes=agent.mode_changes,
    )
    out = os.path.join(save_path, f"run_{run_idx}_metrics.json")
    with open(out, "w") as f: json.dump(metrics, f, indent=2)
    print(f"  Metrics -> {out}", flush=True)

    # ── Hierarchical Validation ───────────────────────────────────────────────
    ACTION_QTY = [0, 50, 150, 300, 500, 750, 1000, 1500]
    MNAMES     = ["CON", "BAL", "AGG"]
    SEP        = "  " + "-"*44

    total_steps = max(sum(len(v) for v in mode_actions.values()), 1)

    # Mode-switch count from full training history
    mhist       = sp.mode_history
    switches    = sum(1 for i in range(1, len(mhist)) if mhist[i] != mhist[i-1])
    switch_rate = switches / max(len(mhist) - 1, 1) * 100

    print(SEP, flush=True)
    print("  ## [HIERARCHICAL CHECK]", flush=True)
    print(SEP, flush=True)
    for m, mname in enumerate(MNAMES):
        acts    = mode_actions[m]
        pct     = len(acts) / total_steps * 100
        avg_qty = float(np.mean([ACTION_QTY[a] for a in acts])) if acts else 0.0
        print(f"  {mname}  {pct:5.1f}%  avg_order={avg_qty:.0f}u", flush=True)
    print(f"  Mode switches: {switches} / {len(mhist)} decisions ({switch_rate:.1f}%)", flush=True)
    print(SEP, flush=True)

    # Forced-mode probe — definitive hierarchical proof.
    # Same trained tactical policy, each mode locked for one full episode.
    # Differing avg_order across modes proves strategic → tactical influence.
    print("  Forced-mode probe (tactical fixed, mode locked):", flush=True)
    probe_env = SupplyChainEnv(data_path=DATA_PATH)
    probe_env.reset()                              # warm up data structures
    for forced_mode in range(3):
        obs, _ = probe_env.reset()
        probe_env.set_strategic_mode(forced_mode)
        tp.reset_episode()
        probe_acts, probe_profit, done, step_info = [], 0.0, False, {}
        while not done:
            a = tp.select_action(probe_env.get_tactical_state(), forced_mode, eval_mode=True)
            probe_acts.append(a)
            _, _, done, _, step_info = probe_env.step(a)
            probe_profit += float(step_info.get("profit", 0.0))
        avg_q  = float(np.mean([ACTION_QTY[a] for a in probe_acts]))
        sl_p   = step_info.get("service_level", 0.0)
        print(f"  {MNAMES[forced_mode]}  avg_order={avg_q:6.1f}u  SL={sl_p:.1%}  profit={probe_profit:,.0f}", flush=True)

    diversity = 1 - max(len(mode_actions[m]) for m in range(3)) / total_steps
    verdict   = "GOOD" if diversity >= 0.15 else ("PARTIAL" if diversity >= 0.08 else "COLLAPSED")
    print(f"  Eval diversity: {diversity*100:.1f}% [{verdict}]", flush=True)
    print(SEP, flush=True)

if __name__ == "__main__":
    main()
