# -*- coding: utf-8 -*-
"""
multi_run_train.py - Launches each training run as an isolated subprocess.
"""
import os, sys, json, subprocess

PYTHON    = r"C:/Users/USER/AppData/Local/Programs/Python/Python311/python.exe"
SRC       = os.path.dirname(os.path.abspath(__file__))
RUNNER    = os.path.join(SRC, "single_run_train.py")
SAVE_PATH = "results/hierarchical_training"
BEST_PATH = "results/hierarchical_training/best"
N_RUNS    = 2
EPISODES  = 150

W = dict(service_level=0.35, profit_norm=0.25, stability=0.20, mode_diversity=0.10, stockout_rate=0.10)

def acc_score(m, run_idx, history):
    sl   = min(m["service_level"]/100, 1.0)
    ref  = max(abs(m["mean_reward"]), 1.0)
    pn   = max(0, min((m["mean_reward"]+ref)/(2*ref), 1.0))
    stab = 1/(1 + m["std_reward"]/ref)
    div  = m["diversity"]
    so   = max(0, 1 - m["total_stockout"]/5000)
    raw  = (W["service_level"]*sl + W["profit_norm"]*pn + W["stability"]*stab + W["mode_diversity"]*div + W["stockout_rate"]*so)*100
    if run_idx > 0 and history:
        imp = (m["mean_reward"] - history[0]["mean_reward"]) / max(abs(history[0]["mean_reward"]),1)
        raw = min(100, raw + imp*8)
    return round(raw, 2)

def grade(s):
    return "A+" if s>=90 else "A" if s>=85 else "B+" if s>=80 else "B" if s>=75 else "C+" if s>=70 else "C"

def print_matrix(run_idx, m, acc):
    def row(lbl, val, note): print(f"  | {lbl:<26}| {val:<17}| {note:<20}|")
    sep = "  +" + "-"*28 + "+" + "-"*19 + "+" + "-"*22 + "+"
    title = "RUN "+str(run_idx+1)+"  ACCURACY MATRIX"
    print(); print(sep)
    print(f"  | {title:<28}| {'VALUE':<19}| {'STATUS':<22}|"); print(sep)
    sl = m["service_level"]
    row("Service Level",       f"{sl:.2f}%",         "PASS (>75%)" if sl>=75 else "FAIL (<75%)")
    mr = m["mean_reward"]
    row("Mean Episode Reward", f"{mr:,.2f}",          "POSITIVE" if mr>=0 else "NEGATIVE")
    row("Max Episode Reward",  f"{m['max_reward']:,.2f}", "Peak performance")
    row("Min Episode Reward",  f"{m['min_reward']:,.2f}", "Worst case")
    row("Reward Std Dev",      f"{m['std_reward']:,.2f}",   "Stability")
    mp = m["mean_profit"]
    row("Mean Raw Profit",     f"{mp:,.1f}",          "PROFITABLE" if mp>=0 else "LOSS")
    so = m["total_stockout"]
    row("Avg Stockout / Ep",   f"{so:,.1f} units",   "LOW" if so<500 else ("MED" if so<2000 else "HIGH"))
    md = m["mode_dist"]
    row("Mode: Conservative",  f"{md[0]*100:.1f}%", "low-cost focus")
    row("Mode: Balanced",      f"{md[1]*100:.1f}%", "default")
    row("Mode: Aggressive",    f"{md[2]*100:.1f}%", "service priority")
    row("Mode Diversity",      f"{m['diversity']*100:.1f}%", "GOOD" if m["diversity"]>=0.15 else "LOW")
    row("Mode Changes",        f"{m.get('mode_changes',0)}", "Hierarchical")
    print(sep)
    g = grade(acc)
    row("ACCURACY SCORE",      f"{acc:.2f} / 100",   f"Grade: {g}")
    row("Training Time",       f"{m['elapsed']:.1f}s", f"Run {run_idx+1} done")
    print(sep); print()

def main():
    os.chdir(os.path.join(SRC, ".."))
    os.makedirs(SAVE_PATH, exist_ok=True); os.makedirs(BEST_PATH, exist_ok=True)
    print(); print("="*70)
    print("  HRL SUPPLY CHAIN IDSS -- MULTI-RUN TRAINING + ACCURACY MATRIX")
    print("="*70)
    print(f"  Runs: {N_RUNS}   Episodes/run: {EPISODES}   Eval: 10 ep")
    print(f"  Data: processed_data_m5.csv (1,941 rows | Walmart M5)")
    print(f"  Net : Strategic[7->3 modes] + Tactical[14->8 actions] LSTM-64")
    print(f"  Each run = fresh subprocess (memory-safe)")
    import torch as _t
    _dev = "CUDA - " + _t.cuda.get_device_name(0) if _t.cuda.is_available() else "CPU"
    print(f"  Device: {_dev}")
    print("="*70); print()

    all_m, best_acc, best_run = [], -999, 0

    for run in range(N_RUNS):
        resume = "1" if run > 0 else "0"
        print(f"  Launching Run {run+1}/{N_RUNS} ...", flush=True)
        cmd = [PYTHON, "-u", RUNNER, str(run), str(EPISODES), SAVE_PATH, BEST_PATH, resume]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
        proc.wait()
        if proc.returncode not in (0, None):
            print(f"  [WARN] Run {run+1} exited with code {proc.returncode}")

        mpath = os.path.join(SAVE_PATH, f"run_{run}_metrics.json")
        if not os.path.exists(mpath):
            print(f"  [ERROR] No metrics for Run {run+1}"); continue

        with open(mpath) as f: m = json.load(f)
        m["mode_dist"] = {int(k): v for k,v in m["mode_dist"].items()}

        acc = acc_score(m, run, all_m)
        all_m.append(m)
        if acc > best_acc:
            best_acc, best_run = acc, run
            # copy checkpoint to best
            import shutil
            for fn in os.listdir(SAVE_PATH):
                src = os.path.join(SAVE_PATH, fn)
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(BEST_PATH, fn))
            print(f"  ** New best: {acc:.2f} ({grade(acc)}) **")
        print_matrix(run, m, acc)

    print("="*70); print("  FINAL COMPARISON -- ALL RUNS"); print("="*70)
    print(f"  {'Run':<7} {'Mean Rew':>11} {'Max Rew':>11} {'SL%':>8} {'Acc%':>9} {'Grade':>7}")
    print("  "+"-"*60)
    for i, m in enumerate(all_m):
        ai = acc_score(m, i, all_m[:i])
        mk = " <-- BEST" if i==best_run else ""
        print(f"  {'Run '+str(i+1):<7} {m['mean_reward']:>11.2f} {m['max_reward']:>11.2f} {m['service_level']:>7.2f}% {ai:>8.2f}% {grade(ai):>7}{mk}")
    print()
    print(f"  Best: Run {best_run+1} | Accuracy: {best_acc:.2f}/100 | Grade: {grade(best_acc)}")
    print(f"  Saved: {BEST_PATH}")
    print("="*70); print()

if __name__ == "__main__":
    main()
