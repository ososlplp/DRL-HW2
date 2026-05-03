# 🎮 深度強化學習 HW2

> 國立中興大學 — 深度強化學習課程作業

本專案包含兩份實驗，涵蓋多臂吃角子老虎機探索策略比較，以及經典 Cliff Walking 環境中 Q-learning 與 SARSA 的實作與分析。

---

## 📑 目錄

- [實驗一：Multi-Armed Bandit 策略比較](#實驗一multi-armed-bandit-策略比較)
- [實驗二：Cliff Walking — Q-learning vs SARSA](#實驗二cliff-walking--q-learning-vs-sarsa)
- [專案結構](#-專案結構)
- [快速開始](#-快速開始)

---

## 實驗一：Multi-Armed Bandit 策略比較

比較六種經典的探索-開發策略在三臂 Bernoulli Bandit 問題上的表現。

### 🎰 問題設定

| 設定 | 值 |
|------|------|
| 手臂數量 | 3（A=0.8, B=0.7, C=0.5） |
| 總預算 | $10,000（每次 $1） |
| Monte Carlo 次數 | 2,000 runs |

### 📊 六種策略

| # | 策略 | 說明 |
|---|------|------|
| 1 | **A/B Testing** | 先平均探索 $2,000，再全力開發最佳手臂 |
| 2 | **Optimistic Initial Values** | 初始 Q 值設高，自然驅動探索 |
| 3 | **ε-Greedy (ε=0.1)** | 10% 機率隨機探索，90% 選最佳 |
| 4 | **Softmax (τ=0.1)** | Boltzmann 分佈的機率性選擇 |
| 5 | **UCB (c=2)** | 使用信心上界平衡探索與開發 |
| 6 | **Thompson Sampling** | 貝氏方法，從 Beta 後驗分佈取樣 |

### 📈 結果圖表

<p align="center">
  <img src="cumulative_reward.png" width="48%"/>
  <img src="cumulative_regret.png" width="48%"/>
</p>
<p align="center">
  <img src="avg_reward_per_pull.png" width="48%"/>
  <img src="summary_comparison_bar_chart.png" width="48%"/>
</p>

---

## 實驗二：Cliff Walking — Q-learning vs SARSA

在經典的 Cliff Walking 環境中，實作並比較 **Q-learning**（離策略）與 **SARSA**（同策略）兩種 TD 控制演算法。

### 🌍 環境描述

```
┌───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┐
│   │   │   │   │   │   │   │   │   │   │   │   │  Row 0
├───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┤
│   │   │   │   │   │   │   │   │   │   │   │   │  Row 1
├───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┤
│   │   │   │   │   │   │   │   │   │   │   │   │  Row 2
├───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┤
│ S │ C │ C │ C │ C │ C │ C │ C │ C │ C │ C │ G │  Row 3
└───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┘
  S = Start    C = Cliff (-100)    G = Goal
```

- **網格大小**：4 × 12
- **每步獎勵**：-1
- **掉入懸崖**：-100，並回到起點
- **到達終點**：回合結束

### ⚙️ 參數設定

| 參數 | 值 |
|------|------|
| ε (epsilon-greedy) | 0.1 |
| α (learning rate) | 0.5 |
| γ (discount factor) | 1.0 |
| 訓練回合數 | 500 |
| 平均次數 | 50 runs |

### 🧮 演算法

**Q-learning（Off-policy）** — 更新基於下一狀態的**最佳**行動：

$$Q(S, A) \leftarrow Q(S, A) + \alpha \left[ R + \gamma \max_{a} Q(S', a) - Q(S, A) \right]$$

**SARSA（On-policy）** — 更新基於**實際採取的**行動：

$$Q(S, A) \leftarrow Q(S, A) + \alpha \left[ R + \gamma Q(S', A') - Q(S, A) \right]$$

### 📈 結果分析

#### 1. 學習曲線

<p align="center">
  <img src="reward_comparison.png" width="80%"/>
</p>

| 指標 | Q-learning | SARSA |
|------|-----------|-------|
| 最後 100 回合平均獎勵 | -50.08 | **-27.79** |
| 最後 100 回合標準差 | 68.49 | **28.22** |
| 全部回合平均獎勵 | -56.13 | **-37.01** |

- **SARSA** 的平均獎勵顯著高於 Q-learning（-28 vs -50）
- 兩者都在約 50 回合後初步收斂
- Q-learning 收斂後仍然波動劇烈（因 ε-探索時掉落懸崖）

#### 2. 策略行為

<p align="center">
  <img src="policy_comparison.png" width="85%"/>
</p>

**Q-learning** 學到沿懸崖邊走的**最短路徑**（Row 2 → 理論最優 -13 步），但訓練時 ε-探索會掉落懸崖。

**SARSA** 學到遠離懸崖的**安全路徑**（繞道 Row 0 頂部），路徑較長但避免了探索時的高額懲罰。

<p align="center">
  <img src="path_qlearning.png" width="48%"/>
  <img src="path_sarsa.png" width="48%"/>
</p>

#### 3. 穩定性分析

<p align="center">
  <img src="stability_analysis.png" width="85%"/>
</p>

- **Q-learning** 標準差持續維持在 ~70，即使收斂後仍極不穩定
- **SARSA** 標準差逐漸降至 ~25，學習過程平穩

### 🔑 核心差異

| 比較項目 | Q-learning | SARSA |
|---------|-----------|-------|
| 更新方式 | Off-policy（用 max Q） | On-policy（用實際行動） |
| 學到的路徑 | 最短路徑（沿懸崖邊） | 安全路徑（遠離懸崖） |
| 收斂穩定性 | 較差（σ ≈ 68） | 較好（σ ≈ 28） |
| 實際表現 | 平均 -50 | **平均 -28** |
| 策略風格 | 冒險型 | 保守型 |

### 💡 結論

1. **收斂速度**：兩者相近（~50 回合）
2. **穩定性**：**SARSA 勝出**，波動小且一致
3. **最優性**：Q-learning 學到理論最短路徑，但實際訓練中因探索而受懲罰
4. **適用場景**：
   - **Q-learning**：訓練與部署策略不同時（如訓練時探索、部署時 ε=0）
   - **SARSA**：訓練策略即部署策略的在線學習場景，或安全性優先

---

## 📂 專案結構

```
.
├── README.md                        # 本文件
├── requirements.txt                 # Python 依賴套件
│
├── ── 實驗一：Bandit ──
├── bandit_simulation.py             # 多臂吃角子老虎機模擬
├── cumulative_reward.png            # 累積獎勵圖
├── cumulative_regret.png            # 累積遺憾圖
├── avg_reward_per_pull.png          # 平均獎勵圖
├── summary_comparison_bar_chart.png # 總獎勵長條圖
│
├── ── 實驗二：Cliff Walking ──
├── cliff_walking.py                 # Q-learning vs SARSA 實作
├── reward_comparison.png            # 獎勵曲線比較圖
├── policy_comparison.png            # 策略箭頭圖比較
├── path_qlearning.png               # Q-learning 最優路徑
├── path_sarsa.png                   # SARSA 最優路徑
└── stability_analysis.png           # 穩定性分析圖
```

---

## 🚀 快速開始

### 環境需求

- Python 3.8+
- NumPy
- Matplotlib

### 安裝依賴

```bash
pip install numpy matplotlib
```

### 執行

```bash
# 實驗一：Bandit 模擬
python bandit_simulation.py

# 實驗二：Cliff Walking
python cliff_walking.py
```
