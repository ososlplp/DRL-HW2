"""
Multi-Armed Bandit Strategy Comparison Simulation
===================================================
Compares 6 exploration-exploitation strategies:
  1. A/B Testing
  2. Optimistic Initial Values
  3. ε-Greedy
  4. Softmax (Boltzmann)
  5. Upper Confidence Bound (UCB)
  6. Thompson Sampling

Problem setup:
  - Budget: $10,000 (each dollar = 1 pull)
  - 3 Bernoulli bandits: A(mean=0.8), B(mean=0.7), C(mean=0.5)
"""

import numpy as np
import matplotlib.pyplot as plt

# ─── Problem Setup ──────────────────────────────────────────────────────────
TRUE_MEANS = np.array([0.8, 0.7, 0.5])       # Arms A, B, C
ARM_NAMES = ["A", "B", "C"]
BUDGET = 10_000                                # Total pulls
N_RUNS = 2_000                                 # Monte Carlo runs
BEST_MEAN = np.max(TRUE_MEANS)                 # Optimal expected return per pull

np.random.seed(42)


# ─── Utility: pull a Bernoulli arm ──────────────────────────────────────────
def pull(arm_idx: int) -> float:
    """Return 1.0 with probability TRUE_MEANS[arm_idx], else 0.0."""
    return 1.0 if np.random.random() < TRUE_MEANS[arm_idx] else 0.0


# ═══════════════════════════════════════════════════════════════════════════
#  Strategy Implementations
#  Each returns an array of per-step rewards of length BUDGET.
# ═══════════════════════════════════════════════════════════════════════════

def ab_testing():
    """A/B Testing: allocate first $2000 equally to all 3 arms, then exploit."""
    rewards = np.zeros(BUDGET)
    counts = np.zeros(3)
    totals = np.zeros(3)
    explore_per_arm = 2000 // 3   # ≈666 each, remaining 2 pulls go to first arms

    # Exploration phase: $2,000
    t = 0
    for arm in range(3):
        n = explore_per_arm + (1 if arm < 2000 % 3 else 0)
        for _ in range(n):
            r = pull(arm)
            rewards[t] = r
            totals[arm] += r
            counts[arm] += 1
            t += 1

    # Exploitation phase: remaining budget
    best_arm = np.argmax(totals / np.maximum(counts, 1))
    for i in range(t, BUDGET):
        rewards[i] = pull(best_arm)

    return rewards


def optimistic_initial_values(init_val=1.0, lr=0.1):
    """Optimistic Initial Values: start Q high, always pick greedy."""
    rewards = np.zeros(BUDGET)
    Q = np.full(3, init_val)

    for t in range(BUDGET):
        arm = np.argmax(Q)
        r = pull(arm)
        rewards[t] = r
        Q[arm] += lr * (r - Q[arm])

    return rewards


def epsilon_greedy(epsilon=0.1):
    """ε-Greedy: with probability ε pick random arm, else pick best."""
    rewards = np.zeros(BUDGET)
    counts = np.zeros(3)
    totals = np.zeros(3)

    for t in range(BUDGET):
        if np.random.random() < epsilon:
            arm = np.random.randint(3)
        else:
            if np.min(counts) == 0:
                arm = np.argmin(counts)
            else:
                arm = np.argmax(totals / counts)

        r = pull(arm)
        rewards[t] = r
        counts[arm] += 1
        totals[arm] += r

    return rewards


def softmax_boltzmann(tau=0.1):
    """Softmax (Boltzmann): probabilistic selection based on temperature τ."""
    rewards = np.zeros(BUDGET)
    counts = np.zeros(3)
    totals = np.zeros(3)

    for t in range(BUDGET):
        if np.min(counts) == 0:
            arm = np.argmin(counts)
        else:
            Q = totals / counts
            # Shift for numerical stability
            exp_q = np.exp((Q - np.max(Q)) / tau)
            probs = exp_q / exp_q.sum()
            arm = np.random.choice(3, p=probs)

        r = pull(arm)
        rewards[t] = r
        counts[arm] += 1
        totals[arm] += r

    return rewards


def ucb(c=2.0):
    """Upper Confidence Bound: select arm maximizing Q + c*sqrt(ln(t)/N_a)."""
    rewards = np.zeros(BUDGET)
    counts = np.zeros(3)
    totals = np.zeros(3)

    for t in range(BUDGET):
        if np.min(counts) == 0:
            arm = np.argmin(counts)
        else:
            Q = totals / counts
            bonus = c * np.sqrt(np.log(t + 1) / counts)
            arm = np.argmax(Q + bonus)

        r = pull(arm)
        rewards[t] = r
        counts[arm] += 1
        totals[arm] += r

    return rewards


def thompson_sampling():
    """Thompson Sampling: sample from Beta posteriors, pick highest."""
    rewards = np.zeros(BUDGET)
    alpha = np.ones(3)   # successes + 1
    beta_ = np.ones(3)   # failures + 1

    for t in range(BUDGET):
        samples = np.array([np.random.beta(alpha[a], beta_[a]) for a in range(3)])
        arm = np.argmax(samples)

        r = pull(arm)
        rewards[t] = r
        alpha[arm] += r
        beta_[arm] += (1 - r)

    return rewards


# ═══════════════════════════════════════════════════════════════════════════
#  Run Monte Carlo Simulations
# ═══════════════════════════════════════════════════════════════════════════

STRATEGIES = {
    "A/B Testing":              ab_testing,
    "Optimistic Init Values":   optimistic_initial_values,
    "ε-Greedy (ε=0.1)":        epsilon_greedy,
    "Softmax (τ=0.1)":         softmax_boltzmann,
    "UCB (c=2)":                ucb,
    "Thompson Sampling":        thompson_sampling,
}

COLORS = {
    "A/B Testing":              "#e74c3c",
    "Optimistic Init Values":   "#e67e22",
    "ε-Greedy (ε=0.1)":        "#2ecc71",
    "Softmax (τ=0.1)":         "#3498db",
    "UCB (c=2)":                "#9b59b6",
    "Thompson Sampling":        "#1abc9c",
}


def run_all():
    print(f"Running {N_RUNS} simulations per strategy (budget={BUDGET})...\n")
    results = {}

    for name, fn in STRATEGIES.items():
        print(f"  - {name} ...", end=" ", flush=True)
        all_rewards = np.zeros((N_RUNS, BUDGET))
        for run in range(N_RUNS):
            all_rewards[run] = fn()
        results[name] = all_rewards
        print("done")

    return results


def plot_results(results):
    x = np.arange(1, BUDGET + 1)
    optimal_cumulative = BEST_MEAN * x

    # ── Figure 1: Cumulative Reward ─────────────────────────────────────
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(x, optimal_cumulative, "k--", linewidth=1.5, label="Optimal (always A)")
    for name, all_rewards in results.items():
        avg_cum = np.mean(np.cumsum(all_rewards, axis=1), axis=0)
        ax1.plot(x, avg_cum, label=name, color=COLORS[name], linewidth=1.5)

    ax1.set_xlabel("Dollars Spent", fontsize=12)
    ax1.set_ylabel("Average Cumulative Reward", fontsize=12)
    ax1.set_title("Cumulative Reward vs. Budget Spent  (3-Arm Bernoulli Bandit)", fontsize=14)
    ax1.legend(fontsize=10, loc="upper left")
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig("cumulative_reward.png", dpi=150)
    print("\n[OK] Saved cumulative_reward.png")

    # ── Figure 2: Cumulative Regret ─────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(12, 6))
    for name, all_rewards in results.items():
        avg_cum = np.mean(np.cumsum(all_rewards, axis=1), axis=0)
        regret = optimal_cumulative - avg_cum
        ax2.plot(x, regret, label=name, color=COLORS[name], linewidth=1.5)

    ax2.set_xlabel("Dollars Spent", fontsize=12)
    ax2.set_ylabel("Average Cumulative Regret", fontsize=12)
    ax2.set_title("Cumulative Regret vs. Budget Spent  (3-Arm Bernoulli Bandit)", fontsize=14)
    ax2.legend(fontsize=10, loc="upper left")
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig("cumulative_regret.png", dpi=150)
    print("[OK] Saved cumulative_regret.png")

    # ── Figure 3: Average Reward per Step (smoothed) ────────────────────
    fig3, ax3 = plt.subplots(figsize=(12, 6))
    ax3.axhline(BEST_MEAN, color="k", ls="--", lw=1.5, label="Optimal (0.8)")
    window = 100
    for name, all_rewards in results.items():
        avg_reward = np.mean(all_rewards, axis=0)
        smoothed = np.convolve(avg_reward, np.ones(window)/window, mode="valid")
        ax3.plot(np.arange(window, BUDGET + 1), smoothed,
                 label=name, color=COLORS[name], linewidth=1.5)

    ax3.set_xlabel("Dollars Spent", fontsize=12)
    ax3.set_ylabel("Average Reward per Pull (smoothed)", fontsize=12)
    ax3.set_title("Average Reward per Pull vs. Budget Spent  (window=100)", fontsize=14)
    ax3.legend(fontsize=10, loc="lower right")
    ax3.grid(True, alpha=0.3)
    fig3.tight_layout()
    fig3.savefig("avg_reward_per_pull.png", dpi=150)
    print("\n[OK] Saved avg_reward_per_pull.png")

    # ── Figure 4: Summary Bar Chart (Total Reward) ──────────────────────
    fig4, ax4 = plt.subplots(figsize=(12, 6))
    methods = list(results.keys())
    totals = [np.mean(np.sum(res, axis=1)) for res in results.values()]
    colors = [COLORS[m] for m in methods]
    
    bars = ax4.bar(methods, totals, color=colors, alpha=0.8)
    ax4.axhline(BEST_MEAN * BUDGET, color="k", ls="--", lw=1.5, label="Optimal (8000)")
    
    ax4.set_ylim(min(totals) - 200, BEST_MEAN * BUDGET + 100)
    ax4.set_ylabel("Total Expected Reward", fontsize=12)
    ax4.set_title("Total Expected Reward by Strategy (Budget = 10,000)", fontsize=14)
    ax4.legend(fontsize=10, loc="upper left")
    
    # Add text labels on bars
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 10,
                 f'{height:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
                 
    # Add regret text
    for i, bar in enumerate(bars):
        regret = (BEST_MEAN * BUDGET) - totals[i]
        ax4.text(bar.get_x() + bar.get_width()/2., bar.get_y() + 50,
                 f'Regret:\n{regret:.1f}', ha='center', va='bottom', fontsize=9, color='white', fontweight='bold')

    # Rotate x labels for better readability
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=15, ha="right", rotation_mode="anchor")

    fig4.tight_layout()
    fig4.savefig("summary_comparison_bar_chart.png", dpi=150)
    print("[OK] Saved summary_comparison_bar_chart.png")


def print_comparison_table(results):
    optimal_total = BEST_MEAN * BUDGET
    print("\n" + "=" * 85)
    print(f"{'Method':<25} {'Total Reward':>14} {'Regret':>10} {'Regret %':>10}   Notes")
    print("-" * 85)

    notes = {
        "A/B Testing":             "Simple but wastes exploration budget",
        "Optimistic Init Values":  "Front-loaded implicit exploration",
        "ε-Greedy (ε=0.1)":       "Easy baseline; never stops exploring",
        "Softmax (τ=0.1)":        "Smooth probabilistic exploration",
        "UCB (c=2)":               "Confidence-based; efficient",
        "Thompson Sampling":       "Bayesian; best practical performance",
    }

    for name, all_rewards in results.items():
        total = np.mean(np.sum(all_rewards, axis=1))
        regret = optimal_total - total
        pct = regret / optimal_total * 100
        print(f"  {name:<23} {total:>12.1f}   {regret:>8.1f}   {pct:>7.2f}%   {notes[name]}")

    print("-" * 85)
    print(f"  {'Optimal (always A)':<23} {optimal_total:>12.1f}   {0:>8.1f}   {0:>7.2f}%   Theoretical upper bound")
    print("=" * 85)


# ═══════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    results = run_all()
    plot_results(results)
    print_comparison_table(results)
    plt.show()
