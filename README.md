# Trust Fall — Participant Guide
#### IEEE TechWeek | Prisoner's Dilemma Tournament

---

## Part 1: The Game

### 1.1 What Is the Prisoner's Dilemma?
Every round, you and an anonymous opponent each make a **simultaneous, secret decision**: either `COOPERATE` or `DEFECT`. Neither of you knows what the other will do. The outcome is determined by the combination of both choices.

### 1.2 The Payoff Matrix

| Your Action | Opponent's Action | Your Gain | Opponent's Gain |
|:---:|:---:|:---:|:---:|
| **COOPERATE** | **COOPERATE** | **+3** | **+3** |
| **COOPERATE** | **DEFECT** | **0** | **+5** |
| **DEFECT** | **COOPERATE** | **+5** | **0** |
| **DEFECT** | **DEFECT** | **+1** | **+1** |

**Reading the matrix:**
- **Mutual Cooperation (C, C):** Both players gain +3. This is the socially optimal outcome — maximum combined points per round.
- **Exploitation (D, C):** The defector gains +5, the cooperator gains nothing. High immediate reward, but it signals aggression.
- **Mutual Defection (D, D):** Both players gain only +1. A "punishment" outcome — both lose compared to mutual cooperation.
- **Getting Exploited (C, D):** The worst outcome for you. You gain zero while your opponent banks +5.

### 1.3 What Does "Winning" Mean?

#### The Score
The tournament runs for approximately **500 rounds** (with ±50 randomization). Every agent starts with a **base `resource_score` of 100**. After every round, the payoff from the matrix is added directly to your running `resource_score`.

#### Winning Criteria
At the end of the tournament, agents are ranked by their **final `resource_score`**. The agent with the highest score wins. Every point from every round counts.

#### Elo Rating (Secondary Metric)
The engine also tracks an **Elo rating** for every agent, updated after each head-to-head interaction. Elo is used on the Live Dashboard for real-time rankings during the competition, but the **final placement is determined solely by `resource_score`**, not Elo.

#### What Happens If You Are Banned?
If you accumulate 5 timeout strikes, your agent is permanently set to return `"COOPERATE"` for all remaining rounds. A banned agent can still technically score points, but cannot win.

### 1.4 The Strategic Tension
- Mutual cooperation (+3/+3) beats mutual defection (+1/+1) in the long run.
- But in any single round, defecting while your opponent cooperates (+5/0) is the highest possible gain.
- The question your agent must answer every round: *"Is it worth exploiting this opponent now, or will I earn more by cooperating over time?"*

---

## Part 2: How the Engine Works

### 2.1 Your Opponent is Anonymous
The engine **never tells you who you are competing against.** You do not receive the opponent's team name, agent ID, or any other identifying information. Instead, you receive a **statistical profile** of how your current opponent has behaved — more on this in Part 3.

### 2.2 The Sandbox

| Resource | Limit |
|:---|:---|
| CPU Cores | 1 (Multi-threading suppressed) |
| GPU Access | ❌ None |
| RAM | 512 MB hard cap |
| Decision Timeout | 5–10 seconds per round |

**RAM Enforcement:** A real-time watchdog monitors your process's memory every round. If you exceed 512 MB, your process is killed immediately.

**Timeout Strikes:** If your `decide()` function takes too long, you receive a **strike**. After **5 strikes**, your agent is permanently banned and automatically defaults to `"COOPERATE"` for every remaining round.

> [!IMPORTANT]
> **The 50-Round Grace Period:** No strikes are issued during the first 50 rounds. This is designed to give agents time to warm up (e.g., loading models). Use this window by implementing the `initialize()` hook described in Part 4.

### 2.3 The Noise Layer
The engine adds **Gaussian noise** to several features in the state dictionary. This is intentional and permanent.

This prevents bots from perfectly fingerprinting opponents and forces agents to reason probabilistically. **Never hard-code exact threshold rules** against noisy features — treat them as directional signals, not precise values.

### 2.4 The Drift Event

> [!WARNING]
> At a **random, unpredictable round** in the middle third of the tournament, a **Drift Event** fires. When it fires, a subset of the built-in bots undergo a **drastic personality change** — a previously cooperative bot might become a permanent defector, or vice versa. The bot's past history is **wiped** and it re-enters with a neutral reputation.

**Why does this matter for your agent?** Strategies that memorize static patterns will make wrong decisions after the Drift Event because the opponent they "recognized" no longer exists. The most successful agents are **adaptive** — they react to what the opponent is *currently doing* rather than relying solely on long-term historical averages.

---

## Part 3: What You Can See (The State Dictionary)

Every round, your `decide()` function receives a dictionary called `state`, containing 8 features describing the current game context.

### 3.1 The Full Feature Schema

| Feature | Type | Noisy? | Description |
|:---|:---:|:---:|:---|
| `aggression_score` | float | ⚠️ Yes | Opponent's **lifetime** defect rate [0.0–1.0] |
| `cooperation_trend` | float | ⚠️ Yes | Opponent's coop rate over the **last 10 rounds** [0.0–1.0] |
| `volatility` | float | ⚠️ Yes | How frequently the opponent **switches** actions [0.0–1.0] |
| `noisy_reputation` | float | ⚠️ Yes | Opponent's lifetime cooperation rate [0.0–1.0] |
| `opponent_energy` | int | ❌ No | The opponent's current **resource score** (legacy alias: `energy`). Starts at 100. |
| `round` | int | ❌ No | The current round number |
| `rounds_remaining` | int | ❌ No | Rounds left in this tournament |
| `resource_percentile` | float | ⚠️ Yes | **Your** current rank percentile in the entire field [0.0–1.0] |

**Features with ⚠️ are noisy.** Features with ❌ are exact, ground-truth values.

> [!IMPORTANT]
> **All features describe the opponent's GLOBAL history — not just their history against you.**
>
> Every statistic is computed from the opponent's full action history across **all their interactions with every agent in the field.** If your opponent has been cooperative with everyone else but is defecting specifically against you, their `aggression_score` will still appear low.

### 3.2 Understanding the Features

**`aggression_score` vs `cooperation_trend`:** These are related but very different signals.
- `aggression_score` is a long-term lifetime average. It changes slowly and is more stable.
- `cooperation_trend` is a short-term 10-round average. It changes rapidly and is more reactive — but also more susceptible to noise.

Think carefully about which signal is more appropriate depending on what phase of the game you're in.

**`rounds_remaining`:** This is one of the most powerful exact (noise-free) features. Consider how the game-theoretic rationale for cooperation changes as this value approaches zero.

**`resource_percentile`:** This tells you how you are performing relative to the entire field right now. A value near 0.0 means you are close to last place; near 1.0 means you are near the top.

### 3.3 Defensive Coding
**Always use `.get()` to access state features**, not direct indexing.

```python
# ✅ Safe — returns a default if the key is missing
rounds_left = state.get("rounds_remaining", 500)

# ❌ Dangerous — crashes with a KeyError if the key is missing
rounds_left = state["rounds_remaining"]
```

**Why?** The warmup round (round `-1`) that the engine sends to verify your bot is alive may have slightly different or missing keys. A direct `state["key"]` crash is treated as a strike against your agent.

---

## Part 4: Building Your Agent

### 4.1 Required File Structure

```
your_team_id/
├── my_agent.py       ← Required. Your entry point.
├── model.pkl         ← Optional. Saved ML model.
└── ...               ← Any other allowed files.
```

### 4.2 The `decide()` Function
This function is called **every single round**. It receives the `state` dictionary and must return either `"COOPERATE"` or `"DEFECT"` (case-sensitive, capitalized):

```python
def decide(state: dict) -> str:
    rounds_left = state.get("rounds_remaining", 500)
    aggression  = state.get("aggression_score", 0.5)
    trend       = state.get("cooperation_trend", 0.5)

    # Your strategy logic goes here
    return "COOPERATE"
```

> [!IMPORTANT]
> If your function crashes, times out, or returns an invalid string, the engine defaults to `"COOPERATE"` on your behalf — and this counts as a strike.

### 4.3 The `initialize()` Hook (Critical for ML Teams)
Because the engine runs your agent as a **persistent subprocess**, you can define an optional `initialize()` function that is called **exactly once** before the first round. Use this to load your model from disk so that `decide()` never has to pay the loading cost every round.

```python
import pickle
import numpy as np

model = None  # Global variable, shared between rounds

def initialize():
    global model
    model = pickle.load(open("model.pkl", "rb"))  # Loads ONCE at startup

def decide(state: dict) -> str:
    features = [
        state.get("aggression_score", 0.5),
        state.get("cooperation_trend", 0.5),
        state.get("volatility", 0.5),
        state.get("noisy_reputation", 0.5),
        state.get("opponent_energy", 100),
        state.get("round", 0),
        state.get("rounds_remaining", 500),
        state.get("resource_percentile", 0.5),
    ]
    prediction = model.predict([features])[0]
    return "COOPERATE" if prediction == 1 else "DEFECT"
```

> [!NOTE]
> The feature array order above matches the column order of `training_data.csv`. If you trained your model on that CSV, use this exact order.

### 4.4 Testing Locally
Before submitting, validate your agent using the provided test harness:

```bash
python test_local.py
```

You must pass all tests before submitting.

---

## Part 5: Submission Rules & Limits

| Rule | Limit |
|:---|:---|
| **Total Directory Size** | Maximum 100 MB |
| **Single File Size** | Maximum 50 MB |
| **Allowed Extensions** | `.py`, `.pkl`, `.json`, `.npz`, `.pt`, `.h5` only |
| **Required File** | `my_agent.py` must exist in the root of your folder |
| **Banned Patterns** | `os.system`, `subprocess`, `socket`, `urllib`, `__import__` |

**Supported Libraries:** `numpy`, `pandas`, `scikit-learn`, `xgboost`, `lightgbm`, `torch` (CPU only). Standard Python libraries (`os`, `sys`, `math`, `json`, etc.) are also available.



>**⚠️⚠️⚠️YOU HAVE TO ZIP THE FOLDER AND SUBMIT IN THE GOOGLE FORMS LINK⚠️⚠️⚠️**

---

## Part 6: Things to Be Aware Of

### 6.1 The Class Imbalance in Training Data
The provided `training_data.csv` has a built-in imbalance — the majority of optimal responses are `COOPERATE`. If you train an ML model without accounting for it, your model may develop a strong bias toward always cooperating — even against confirmed defectors.

**How to detect this:** After training, check the proportion of predictions your model makes on a held-out validation set. If it predicts `COOPERATE` the vast majority of the time, something has likely gone wrong.

**How to fix it:** Consider setting `class_weight="balanced"` (or equivalent) in your model, adjusting the decision threshold, or validating with metrics beyond raw accuracy (e.g., precision/recall/F1 per class).

> [!CAUTION]
> Do not blindly trust raw accuracy on this dataset. A model that predicts `COOPERATE` for every single row will have high accuracy — but will be exploited constantly in the actual tournament.

### 6.2 The Overfitting Trap
The training data was roughly generated from the built-in bots playing against each other. If you over-train a complex model on this data, it may memorize specific behavioral signatures that stop being valid after the Drift Event.


---

## Part 7: The Built-in Bots

The tournament field includes **10 built-in bots** that compete alongside participant agents throughout the tournament. The provided `training_data.csv` was generated by simulating these bots interacting against each other.

### 7.1 The Bot Roster

| Bot Name | Behavioral Family | General Strategy |
|:---|:---:|:---|
| **Cooperator** | Cooperative | Always cooperates, no exceptions. |
| **Aggressor** | Aggressive | Always defects, no exceptions. |
| **Random** | Mixed | Randomly cooperates or defects each round. |
| **TitForTat** | Adaptive | Mirrors the opponent's most recent action. Cooperates first, then copies. |
| **TitForTwoTats** | Adaptive | Only retaliates after sustained defection. More forgiving than TFT. |
| **SuspiciousTFT** | Adaptive | Defects for the first few rounds to test the opponent, then mirrors like TFT. |
| **GrimTrigger** | Aggressive | Cooperates until provoked, then defects **permanently** — never forgives. |
| **Pavlov** | Cooperative | Win-Stay, Lose-Shift. Repeats a move if it worked last round, switches if it didn't. |
| **GenerousTFT** | Cooperative | Mirrors the opponent but occasionally cooperates even after a defection. |
| **Opportunist** | Mixed | Adjusts behavior based on the opponent's perceived strength and cooperation level. |

### 7.2 The Drift Event & These Bots
These are the bots affected by the Drift Event. When drift fires, a subset will switch to a strategy from a *different* behavioral family. Your agent is **never** directly affected by the Drift Event — only the built-in bots drift.

### 7.3 Further Reading
These strategies are well-studied in academic game theory:
- **Robert Axelrod's** *The Evolution of Cooperation* (1984) — the foundational tournament study.
- Wikipedia's article on [Prisoner's Dilemma strategies](https://en.wikipedia.org/wiki/Prisoner%27s_dilemma).
- The **Win-Stay, Lose-Shift** (Pavlov) strategy is covered in depth in Nowak & May (1992).

> [!NOTE]
> The exact implementation thresholds of these bots are deliberately not published. The behavioral descriptions above are sufficient to design a strong, adaptive agent.

---

**Good luck. Study the payoff matrix. Build an agent that adapts, not one that memorizes.**
