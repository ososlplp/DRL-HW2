"""
Cliff Walking: Q-learning vs SARSA Comparison
================================================
Implements and compares two classic RL algorithms on
the Cliff Walking gridworld (4×12 grid).

Environment:
  - Start: bottom-left (3, 0)
  - Goal:  bottom-right (3, 11)
  - Cliff: bottom row positions (3, 1) to (3, 10)
  - Step reward: -1
  - Cliff penalty: -100 (agent returns to start)

Parameters:
  - ε = 0.1  (epsilon-greedy)
  - α = 0.5  (learning rate)
  - γ = 1.0  (discount factor — undiscounted episodic)
  - Episodes: 500
  - Runs: 50 (for averaging)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

# ─── Environment Setup ──────────────────────────────────────────────────────
ROWS = 4
COLS = 12
START = (3, 0)
GOAL = (3, 11)
CLIFF = [(3, c) for c in range(1, 11)]

# Actions: 0=Up, 1=Down, 2=Left, 3=Right
ACTIONS = [0, 1, 2, 3]
ACTION_NAMES = ["↑", "↓", "←", "→"]
ACTION_DELTAS = {
    0: (-1, 0),   # Up
    1: (1, 0),    # Down
    2: (0, -1),   # Left
    3: (0, 1),    # Right
}

# Hyperparameters
EPSILON = 0.1
ALPHA = 0.5
GAMMA = 1.0
EPISODES = 500
N_RUNS = 50

np.random.seed(42)


# ─── Environment Functions ──────────────────────────────────────────────────

def step(state, action):
    """Take an action in the environment. Returns (next_state, reward, done)."""
    dr, dc = ACTION_DELTAS[action]
    r, c = state
    nr, nc = r + dr, c + dc

    # Boundary check — stay in place if hitting wall
    if nr < 0 or nr >= ROWS or nc < 0 or nc >= COLS:
        nr, nc = r, c

    next_state = (nr, nc)

    # Check if fell off cliff
    if next_state in CLIFF:
        return START, -100, False

    # Check if reached goal
    if next_state == GOAL:
        return next_state, -1, True

    return next_state, -1, False


def epsilon_greedy(Q, state, epsilon):
    """Choose action using ε-greedy policy."""
    if np.random.random() < epsilon:
        return np.random.choice(ACTIONS)
    else:
        q_values = Q[state[0], state[1], :]
        # Break ties randomly
        max_q = np.max(q_values)
        best_actions = [a for a in ACTIONS if q_values[a] == max_q]
        return np.random.choice(best_actions)


def greedy_action(Q, state):
    """Choose the greedy action (for policy extraction)."""
    q_values = Q[state[0], state[1], :]
    return np.argmax(q_values)


# ═══════════════════════════════════════════════════════════════════════════
#  Q-learning (Off-policy TD Control)
# ═══════════════════════════════════════════════════════════════════════════

def q_learning(episodes=EPISODES, alpha=ALPHA, gamma=GAMMA, epsilon=EPSILON):
    """
    Q-learning update rule:
      Q(S, A) ← Q(S, A) + α [R + γ max_a Q(S', a) - Q(S, A)]
    """
    Q = np.zeros((ROWS, COLS, len(ACTIONS)))
    episode_rewards = np.zeros(episodes)

    for ep in range(episodes):
        state = START
        total_reward = 0

        while True:
            action = epsilon_greedy(Q, state, epsilon)
            next_state, reward, done = step(state, action)
            total_reward += reward

            # Q-learning update: use max over next actions (off-policy)
            best_next = np.max(Q[next_state[0], next_state[1], :])
            Q[state[0], state[1], action] += alpha * (
                reward + gamma * best_next - Q[state[0], state[1], action]
            )

            state = next_state
            if done:
                break

        episode_rewards[ep] = total_reward

    return Q, episode_rewards


# ═══════════════════════════════════════════════════════════════════════════
#  SARSA (On-policy TD Control)
# ═══════════════════════════════════════════════════════════════════════════

def sarsa(episodes=EPISODES, alpha=ALPHA, gamma=GAMMA, epsilon=EPSILON):
    """
    SARSA update rule:
      Q(S, A) ← Q(S, A) + α [R + γ Q(S', A') - Q(S, A)]
    """
    Q = np.zeros((ROWS, COLS, len(ACTIONS)))
    episode_rewards = np.zeros(episodes)

    for ep in range(episodes):
        state = START
        action = epsilon_greedy(Q, state, epsilon)
        total_reward = 0

        while True:
            next_state, reward, done = step(state, action)
            total_reward += reward

            # SARSA: choose next action with ε-greedy (on-policy)
            next_action = epsilon_greedy(Q, next_state, epsilon)

            Q[state[0], state[1], action] += alpha * (
                reward + gamma * Q[next_state[0], next_state[1], next_action]
                - Q[state[0], state[1], action]
            )

            state = next_state
            action = next_action
            if done:
                break

        episode_rewards[ep] = total_reward

    return Q, episode_rewards


# ═══════════════════════════════════════════════════════════════════════════
#  Multi-Run Experiment
# ═══════════════════════════════════════════════════════════════════════════

def run_experiments():
    """Run both algorithms N_RUNS times and collect results."""
    print(f"Running {N_RUNS} experiments × {EPISODES} episodes each ...\n")

    q_rewards_all = np.zeros((N_RUNS, EPISODES))
    s_rewards_all = np.zeros((N_RUNS, EPISODES))

    for run in range(N_RUNS):
        if (run + 1) % 10 == 0:
            print(f"  Run {run + 1}/{N_RUNS}")

        _, q_rewards = q_learning()
        _, s_rewards = sarsa()

        q_rewards_all[run] = q_rewards
        s_rewards_all[run] = s_rewards

    # Get final Q-tables from one last run (for policy visualization)
    Q_q, _ = q_learning()
    Q_s, _ = sarsa()

    return q_rewards_all, s_rewards_all, Q_q, Q_s


# ═══════════════════════════════════════════════════════════════════════════
#  Plotting Functions
# ═══════════════════════════════════════════════════════════════════════════

def plot_reward_curves(q_rewards_all, s_rewards_all):
    """Plot 1: Episode reward curves (averaged over runs) with smoothing."""
    fig, ax = plt.subplots(figsize=(12, 6))

    q_avg = np.mean(q_rewards_all, axis=0)
    s_avg = np.mean(s_rewards_all, axis=0)

    episodes = np.arange(1, EPISODES + 1)

    # Smoothing with running average (window=10)
    window = 10
    q_smooth = np.convolve(q_avg, np.ones(window)/window, mode='valid')
    s_smooth = np.convolve(s_avg, np.ones(window)/window, mode='valid')
    ep_smooth = np.arange(window, EPISODES + 1)

    # Light raw curves
    ax.plot(episodes, q_avg, color='#e74c3c', alpha=0.15, linewidth=0.8)
    ax.plot(episodes, s_avg, color='#00bcd4', alpha=0.15, linewidth=0.8)

    # Bold smoothed curves
    ax.plot(ep_smooth, q_smooth, color='#e74c3c', linewidth=2.5, label='Q-learning')
    ax.plot(ep_smooth, s_smooth, color='#00bcd4', linewidth=2.5, label='SARSA')

    ax.set_xlabel('Episodes', fontsize=13)
    ax.set_ylabel('Reward Sum per Episode', fontsize=13)
    ax.set_title(f'SARSA vs. Q-Learning: Cliff Walking\n'
                 f'ε={EPSILON}, α={ALPHA}  (averaged over {N_RUNS} runs)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=12, loc='lower right')
    ax.set_ylim(-100, 0)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig('reward_comparison.png', dpi=150)
    print("[OK] Saved reward_comparison.png")


def plot_policy(Q, title, filename):
    """Plot the greedy policy as arrows on the grid."""
    fig, ax = plt.subplots(figsize=(14, 5))

    # Arrow directions (dx, dy in plot coordinates)
    arrow_map = {
        0: (0, 0.3),    # Up
        1: (0, -0.3),   # Down
        2: (-0.3, 0),   # Left
        3: (0.3, 0),    # Right
    }

    for r in range(ROWS):
        for c in range(COLS):
            # Plot coordinates: x=c, y=ROWS-1-r (flip vertical)
            px, py = c, ROWS - 1 - r

            if (r, c) == START:
                ax.add_patch(plt.Rectangle((px - 0.5, py - 0.5), 1, 1,
                             facecolor='#4CAF50', alpha=0.6))
                ax.text(px, py - 0.35, 'Start', ha='center', va='center',
                        fontsize=8, fontweight='bold', color='white')
            elif (r, c) == GOAL:
                ax.add_patch(plt.Rectangle((px - 0.5, py - 0.5), 1, 1,
                             facecolor='#FF9800', alpha=0.6))
                ax.text(px, py - 0.35, 'Goal', ha='center', va='center',
                        fontsize=8, fontweight='bold', color='white')
            elif (r, c) in CLIFF:
                ax.add_patch(plt.Rectangle((px - 0.5, py - 0.5), 1, 1,
                             facecolor='#B0C4DE', alpha=0.7))
                if c == 5:  # Only label once in middle
                    ax.text(px, py, 'Cliff', ha='center', va='center',
                            fontsize=10, fontweight='bold', color='#333')
            else:
                ax.add_patch(plt.Rectangle((px - 0.5, py - 0.5), 1, 1,
                             facecolor='white', edgecolor='#ccc'))

            # Draw arrow for non-cliff, non-goal cells
            if (r, c) not in CLIFF and (r, c) != GOAL:
                best = greedy_action(Q, (r, c))
                dx, dy = arrow_map[best]
                ax.annotate('', xy=(px + dx, py + dy),
                           xytext=(px - dx, py - dy),
                           arrowprops=dict(arrowstyle='->', color='black',
                                          lw=2.0, mutation_scale=15))

    # Draw grid
    for r in range(ROWS + 1):
        ax.axhline(r - 0.5, color='#999', linewidth=0.5)
    for c in range(COLS + 1):
        ax.axvline(c - 0.5, color='#999', linewidth=0.5)

    ax.set_xlim(-0.5, COLS - 0.5)
    ax.set_ylim(-0.5, ROWS - 0.5)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axis('off')

    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"[OK] Saved {filename}")


def plot_optimal_path(Q, title, filename):
    """Trace and highlight the greedy path from start to goal."""
    fig, ax = plt.subplots(figsize=(14, 5))

    # First, trace the path
    path = []
    state = START
    path.append(state)
    max_steps = 100
    for _ in range(max_steps):
        action = greedy_action(Q, state)
        next_state, _, done = step(state, action)
        path.append(next_state)
        state = next_state
        if done:
            break

    arrow_map = {
        0: (0, 0.3),
        1: (0, -0.3),
        2: (-0.3, 0),
        3: (0.3, 0),
    }

    for r in range(ROWS):
        for c in range(COLS):
            px, py = c, ROWS - 1 - r

            if (r, c) == START:
                ax.add_patch(plt.Rectangle((px - 0.5, py - 0.5), 1, 1,
                             facecolor='#4CAF50', alpha=0.7))
                ax.text(px, py - 0.35, 'Start', ha='center', va='center',
                        fontsize=8, fontweight='bold', color='white')
            elif (r, c) == GOAL:
                ax.add_patch(plt.Rectangle((px - 0.5, py - 0.5), 1, 1,
                             facecolor='#FF9800', alpha=0.7))
                ax.text(px, py - 0.35, 'Goal', ha='center', va='center',
                        fontsize=8, fontweight='bold', color='white')
            elif (r, c) in CLIFF:
                ax.add_patch(plt.Rectangle((px - 0.5, py - 0.5), 1, 1,
                             facecolor='#B0C4DE', alpha=0.7))
                if c == 5:
                    ax.text(px, py, 'Cliff', ha='center', va='center',
                            fontsize=10, fontweight='bold', color='#333')
            elif (r, c) in path:
                ax.add_patch(plt.Rectangle((px - 0.5, py - 0.5), 1, 1,
                             facecolor='#2196F3', alpha=0.3))
            else:
                ax.add_patch(plt.Rectangle((px - 0.5, py - 0.5), 1, 1,
                             facecolor='white', edgecolor='#ccc'))

            # Draw arrows only for path cells (excluding goal)
            if (r, c) in path and (r, c) != GOAL and (r, c) not in CLIFF:
                best = greedy_action(Q, (r, c))
                dx, dy = arrow_map[best]
                ax.annotate('', xy=(px + dx, py + dy),
                           xytext=(px - dx, py - dy),
                           arrowprops=dict(arrowstyle='->', color='#1565C0',
                                          lw=2.5, mutation_scale=18))

    # Grid
    for r in range(ROWS + 1):
        ax.axhline(r - 0.5, color='#999', linewidth=0.5)
    for c in range(COLS + 1):
        ax.axvline(c - 0.5, color='#999', linewidth=0.5)

    ax.set_xlim(-0.5, COLS - 0.5)
    ax.set_ylim(-0.5, ROWS - 0.5)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axis('off')

    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"[OK] Saved {filename}")


def plot_stability_analysis(q_rewards_all, s_rewards_all):
    """Plot the standard deviation of rewards across runs (stability)."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    episodes = np.arange(1, EPISODES + 1)

    # ── Subplot 1: Reward with confidence bands ─────────────────────────
    ax = axes[0]
    for data, label, color in [
        (q_rewards_all, 'Q-learning', '#e74c3c'),
        (s_rewards_all, 'SARSA', '#00bcd4')
    ]:
        mean = np.mean(data, axis=0)
        std = np.std(data, axis=0)

        # Smooth
        window = 20
        mean_s = np.convolve(mean, np.ones(window)/window, mode='valid')
        std_s = np.convolve(std, np.ones(window)/window, mode='valid')
        ep_s = np.arange(window, EPISODES + 1)

        ax.plot(ep_s, mean_s, color=color, linewidth=2, label=label)
        ax.fill_between(ep_s, mean_s - std_s, mean_s + std_s,
                        color=color, alpha=0.15)

    ax.set_xlabel('Episodes', fontsize=12)
    ax.set_ylabel('Reward per Episode', fontsize=12)
    ax.set_title('Mean Reward ± 1 Std Dev', fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.set_ylim(-150, 0)
    ax.grid(True, alpha=0.3)

    # ── Subplot 2: Rolling std dev ──────────────────────────────────────
    ax2 = axes[1]
    window = 50
    for data, label, color in [
        (q_rewards_all, 'Q-learning', '#e74c3c'),
        (s_rewards_all, 'SARSA', '#00bcd4')
    ]:
        std_per_ep = np.std(data, axis=0)
        rolling_std = np.convolve(std_per_ep, np.ones(window)/window, mode='valid')
        ep_s = np.arange(window, EPISODES + 1)
        ax2.plot(ep_s, rolling_std, color=color, linewidth=2, label=label)

    ax2.set_xlabel('Episodes', fontsize=12)
    ax2.set_ylabel('Std Dev of Reward', fontsize=12)
    ax2.set_title(f'Rolling Std Dev (window={window})', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    fig.suptitle('Stability Analysis: Q-learning vs SARSA', fontsize=15, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig('stability_analysis.png', dpi=150, bbox_inches='tight')
    print("[OK] Saved stability_analysis.png")


def plot_combined_policies(Q_q, Q_s):
    """Plot both policies side by side in a single figure."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))

    arrow_map = {
        0: (0, 0.3),
        1: (0, -0.3),
        2: (-0.3, 0),
        3: (0.3, 0),
    }

    titles = ['Q-learning Policy (Off-policy)', 'SARSA Policy (On-policy)']
    Qs = [Q_q, Q_s]

    # For highlighting path
    paths = []
    for Q in Qs:
        path = []
        state = START
        path.append(state)
        for _ in range(100):
            action = greedy_action(Q, state)
            next_state, _, done = step(state, action)
            path.append(next_state)
            state = next_state
            if done:
                break
        paths.append(path)

    for idx, (ax, Q, title, path) in enumerate(zip(axes, Qs, titles, paths)):
        for r in range(ROWS):
            for c in range(COLS):
                px, py = c, ROWS - 1 - r

                if (r, c) == START:
                    ax.add_patch(plt.Rectangle((px - 0.5, py - 0.5), 1, 1,
                                 facecolor='#4CAF50', alpha=0.6))
                    ax.text(px, py - 0.35, 'Start', ha='center', va='center',
                            fontsize=7, fontweight='bold', color='white')
                elif (r, c) == GOAL:
                    ax.add_patch(plt.Rectangle((px - 0.5, py - 0.5), 1, 1,
                                 facecolor='#FF9800', alpha=0.6))
                    ax.text(px, py - 0.35, 'Goal', ha='center', va='center',
                            fontsize=7, fontweight='bold', color='white')
                elif (r, c) in CLIFF:
                    ax.add_patch(plt.Rectangle((px - 0.5, py - 0.5), 1, 1,
                                 facecolor='#B0C4DE', alpha=0.7))
                    if c == 5:
                        ax.text(px, py, 'Cliff', ha='center', va='center',
                                fontsize=9, fontweight='bold', color='#333')
                elif (r, c) in path:
                    ax.add_patch(plt.Rectangle((px - 0.5, py - 0.5), 1, 1,
                                 facecolor='#2196F3', alpha=0.2))
                else:
                    ax.add_patch(plt.Rectangle((px - 0.5, py - 0.5), 1, 1,
                                 facecolor='white', edgecolor='#ddd'))

                # Arrows for all non-cliff, non-goal
                if (r, c) not in CLIFF and (r, c) != GOAL:
                    best = greedy_action(Q, (r, c))
                    dx, dy = arrow_map[best]
                    arrow_color = '#1565C0' if (r, c) in path else 'black'
                    arrow_lw = 2.5 if (r, c) in path else 1.5
                    ax.annotate('', xy=(px + dx, py + dy),
                               xytext=(px - dx, py - dy),
                               arrowprops=dict(arrowstyle='->', color=arrow_color,
                                              lw=arrow_lw, mutation_scale=14))

        # Grid
        for r in range(ROWS + 1):
            ax.axhline(r - 0.5, color='#999', linewidth=0.5)
        for c in range(COLS + 1):
            ax.axvline(c - 0.5, color='#999', linewidth=0.5)

        ax.set_xlim(-0.5, COLS - 0.5)
        ax.set_ylim(-0.5, ROWS - 0.5)
        ax.set_aspect('equal')
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.axis('off')

    # Add path legend
    path_patch = mpatches.Patch(facecolor='#2196F3', alpha=0.3, label='Optimal path')
    fig.legend(handles=[path_patch], loc='lower center', fontsize=11, ncol=1)

    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig('policy_comparison.png', dpi=150, bbox_inches='tight')
    print("[OK] Saved policy_comparison.png")


def print_summary(q_rewards_all, s_rewards_all):
    """Print a text summary of the comparison."""
    print("\n" + "=" * 75)
    print("  Cliff Walking: Q-learning vs SARSA — Summary")
    print("=" * 75)

    q_avg = np.mean(q_rewards_all, axis=0)
    s_avg = np.mean(s_rewards_all, axis=0)

    # Last 100 episodes performance
    q_last100 = np.mean(q_avg[-100:])
    s_last100 = np.mean(s_avg[-100:])

    # Convergence: first episode where reward > -50 (for smoothed)
    window = 20
    q_smooth = np.convolve(q_avg, np.ones(window)/window, mode='valid')
    s_smooth = np.convolve(s_avg, np.ones(window)/window, mode='valid')

    q_converge = next((i + window for i, v in enumerate(q_smooth) if v > -50), EPISODES)
    s_converge = next((i + window for i, v in enumerate(s_smooth) if v > -25), EPISODES)

    # Stability (std of last 100 episodes)
    q_std_last = np.mean(np.std(q_rewards_all[:, -100:], axis=0))
    s_std_last = np.mean(np.std(s_rewards_all[:, -100:], axis=0))

    print(f"\n  {'Metric':<35} {'Q-learning':>12} {'SARSA':>12}")
    print("  " + "-" * 60)
    print(f"  {'Avg Reward (last 100 episodes)':<35} {q_last100:>12.2f} {s_last100:>12.2f}")
    print(f"  {'Std Dev (last 100 episodes)':<35} {q_std_last:>12.2f} {s_std_last:>12.2f}")
    print(f"  {'Overall Mean Reward':<35} {np.mean(q_avg):>12.2f} {np.mean(s_avg):>12.2f}")
    print("  " + "-" * 60)

    print(f"""
  Key Observations:
  -----------------
  * Q-learning learns the OPTIMAL path (right along the cliff edge)
    but suffers higher variance due to e-exploration falling off cliff.
    -> Avg reward ~ {q_last100:.1f} (optimal = -13, but exploration penalty)

  * SARSA learns a SAFER path (further from cliff, usually row 2)
    because on-policy updates account for exploratory actions.
    -> Avg reward ~ {s_last100:.1f} (longer path but fewer cliff falls)

  * Q-learning is RISKIER during training (off-policy: updates toward
    max Q, but actually follows e-greedy which sometimes falls off cliff).

  * SARSA is MORE STABLE (on-policy: updates reflect actual behavior
    including exploration, leading to cliff-avoiding strategies).
""")
    print("=" * 75)


# ═══════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Run experiments
    q_rewards_all, s_rewards_all, Q_q, Q_s = run_experiments()

    # Plot 1: Reward comparison curve
    plot_reward_curves(q_rewards_all, s_rewards_all)

    # Plot 2: Combined policy visualization
    plot_combined_policies(Q_q, Q_s)

    # Plot 3: Individual policy + path
    plot_optimal_path(Q_q, "Q-learning: Optimal Path", "path_qlearning.png")
    plot_optimal_path(Q_s, "SARSA: Optimal Path", "path_sarsa.png")

    # Plot 4: Stability analysis
    plot_stability_analysis(q_rewards_all, s_rewards_all)

    # Print text summary
    print_summary(q_rewards_all, s_rewards_all)

    plt.show()
