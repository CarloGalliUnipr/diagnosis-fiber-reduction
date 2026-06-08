"""
Diagnosis as Fiber Reduction

Toy simulations accompanying:

Carlo Galli
Diagnosis as Fiber Reduction: A Formal Theory of Clinical Reasoning

The simulations are conceptual and illustrative.
They are not intended for clinical use.
"""

# ============================================================
# Diagnosis as Fiber Reduction
# Toy simulation for Appendix A and Appendix B
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)

# ------------------------------------------------------------
# 1. Generate latent patient space H
# ------------------------------------------------------------

N = 5000

# Latent biological coordinates
inflammation = np.random.beta(2, 3, N)
temperature = np.random.normal(37 + 2 * inflammation, 0.4, N)
biomarker = np.clip(inflammation + np.random.normal(0, 0.15, N), 0, 1)

# Latent experiential coordinates
# symptom trajectory: 0 = abrupt, 1 = progressive, 2 = fluctuating
trajectory = np.random.choice([0, 1, 2], size=N, p=[0.35, 0.40, 0.25])

# fatigue pattern: 0 = absent/mild, 1 = persistent, 2 = post-exertional
fatigue_pattern = np.random.choice([0, 1, 2], size=N, p=[0.30, 0.45, 0.25])

functional_limitation = np.clip(
    0.4 * inflammation +
    0.25 * (trajectory == 1) +
    0.25 * (fatigue_pattern == 2) +
    np.random.normal(0, 0.15, N),
    0,
    1
)

# Latent social/contextual coordinates
# occupation: 0 = low exposure, 1 = healthcare, 2 = mining/industrial, 3 = office
occupation = np.random.choice([0, 1, 2, 3], size=N, p=[0.35, 0.20, 0.10, 0.35])

# environmental exposure: 0 = no, 1 = yes
environmental_exposure = ((occupation == 2) | (np.random.rand(N) < 0.12)).astype(int)

# access to care: 0 = good, 1 = limited
limited_access = np.random.choice([0, 1], size=N, p=[0.75, 0.25])

# A hidden "true condition type" for illustration
# This is not meant to be clinically realistic.
condition = np.select(
    [
        (inflammation > 0.65) & (trajectory == 1) & (fatigue_pattern == 2),
        (inflammation > 0.55) & (environmental_exposure == 1),
        (inflammation > 0.50) & (trajectory == 0),
        (functional_limitation > 0.70) & (biomarker < 0.45),
    ],
    [
        "Autoimmune-like",
        "Exposure-related",
        "Infection-like",
        "Functional/syndromic",
    ],
    default="Non-specific"
)

patients = pd.DataFrame({
    "inflammation": inflammation,
    "temperature": temperature,
    "biomarker": biomarker,
    "trajectory": trajectory,
    "fatigue_pattern": fatigue_pattern,
    "functional_limitation": functional_limitation,
    "occupation": occupation,
    "environmental_exposure": environmental_exposure,
    "limited_access": limited_access,
    "condition": condition
})

patients.head()

# ------------------------------------------------------------
# 2. Define coarse projections
# ------------------------------------------------------------

def biomedical_projection(df):
    """
    Coarse biomedical projection π_D.
    It bins continuous biomedical variables.
    """
    return pd.DataFrame({
        "inflam_bin": pd.cut(df["inflammation"], bins=[0, 0.4, 0.7, 1.0], labels=["low", "mid", "high"]),
        "temp_bin": pd.cut(df["temperature"], bins=[35, 37.5, 38.5, 42], labels=["normal", "mild_fever", "high_fever"]),
        "bio_bin": pd.cut(df["biomarker"], bins=[0, 0.4, 0.7, 1.0], labels=["low", "mid", "high"]),
    })

def narrative_projection(df):
    """
    Experiential/narrative projection π_E.
    """
    return pd.DataFrame({
        "trajectory": df["trajectory"],
        "fatigue_pattern": df["fatigue_pattern"],
        "limitation_bin": pd.cut(df["functional_limitation"], bins=[0, 0.35, 0.7, 1.0], labels=["low", "mid", "high"]),
    })

def social_projection(df):
    """
    Social/contextual projection π_S.
    """
    return pd.DataFrame({
        "occupation": df["occupation"],
        "environmental_exposure": df["environmental_exposure"],
        "limited_access": df["limited_access"],
    })

D = biomedical_projection(patients)
E = narrative_projection(patients)
S = social_projection(patients)

patients_proj = pd.concat([patients, D.add_prefix("D_"), E.add_prefix("E_"), S.add_prefix("S_")], axis=1)
patients_proj.head()

# ------------------------------------------------------------
# 3. Select a target patient
# ------------------------------------------------------------

# Pick a target with a somewhat interesting profile
target_idx = patients_proj[
    (patients_proj["condition"] == "Autoimmune-like")
].sample(1, random_state=1).index[0]

target = patients_proj.loc[target_idx]
target

# ------------------------------------------------------------
# 4. Fiber functions
# ------------------------------------------------------------

def match_rows(df, columns, target_row):
    mask = np.ones(len(df), dtype=bool)
    for col in columns:
        mask &= (df[col].astype(str).values == str(target_row[col]))
    return df[mask]

D_cols = ["D_inflam_bin", "D_temp_bin", "D_bio_bin"]
E_cols = ["E_trajectory", "E_fatigue_pattern", "E_limitation_bin"]
S_cols = ["S_occupation", "S_environmental_exposure", "S_limited_access"]

F_D = match_rows(patients_proj, D_cols, target)
F_DE = match_rows(patients_proj, D_cols + E_cols, target)
F_DES = match_rows(patients_proj, D_cols + E_cols + S_cols, target)

print("Target condition:", target["condition"])
print("|F(d)| =", len(F_D))
print("|F(d,e)| =", len(F_DE))
print("|F(d,e,s)| =", len(F_DES))

fiber_sizes = pd.DataFrame({
    "Fiber": ["F(d)", "F(d,e)", "F(d,e,s)"],
    "Size": [len(F_D), len(F_DE), len(F_DES)]
})

fiber_sizes

plt.figure(figsize=(6, 4))
plt.bar(fiber_sizes["Fiber"], fiber_sizes["Size"])
plt.ylabel("Number of compatible latent conditions")
plt.title("Fiber reduction through heterogeneous evidence")
plt.show()

def condition_distribution(df):
    return df["condition"].value_counts(normalize=False).rename("count").to_frame()

print("Condition composition in F(d)")
display(condition_distribution(F_D))

print("Condition composition in F(d,e)")
display(condition_distribution(F_DE))

print("Condition composition in F(d,e,s)")
display(condition_distribution(F_DES))

# Relative proportions
dist_df = pd.DataFrame({
    "F(d)": F_D["condition"].value_counts(normalize=True),
    "F(d,e)": F_DE["condition"].value_counts(normalize=True),
    "F(d,e,s)": F_DES["condition"].value_counts(normalize=True),
}).fillna(0)

dist_df.plot(kind="bar", figsize=(8, 4))
plt.ylabel("Proportion")
plt.title("Changing diagnostic composition of the fiber")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 5. Bias as premature exclusion
# ------------------------------------------------------------

def biased_restriction(fiber_df):
    """
    Artificial biased exclusion rule.
    Example: prematurely remove Autoimmune-like and Exposure-related conditions
    under a social assumption.
    """
    excluded_conditions = ["Autoimmune-like", "Exposure-related"]
    return fiber_df[~fiber_df["condition"].isin(excluded_conditions)]

F_biased = biased_restriction(F_DES)

print("|F(d,e,s)| before bias =", len(F_DES))
print("|F*(d,e,s)| after bias =", len(F_biased))
print("Target condition:", target["condition"])
print("Is target still in biased fiber?", target_idx in F_biased.index)

bias_sizes = pd.DataFrame({
    "Fiber": ["F(d,e,s)", "F*(d,e,s)"],
    "Size": [len(F_DES), len(F_biased)]
})

bias_sizes

plt.figure(figsize=(6, 4))
plt.bar(bias_sizes["Fiber"], bias_sizes["Size"])
plt.ylabel("Number of compatible latent conditions")
plt.title("Bias as premature fiber reduction")
plt.show()

print("Condition composition before bias:")
display(condition_distribution(F_DES))

print("Condition composition after bias:")
display(condition_distribution(F_biased))

Appendix B

# ------------------------------------------------------------
# 6. Diagnostic gain of candidate questions
# ------------------------------------------------------------

candidate_questions = {
    "trajectory": "E_trajectory",
    "fatigue pattern": "E_fatigue_pattern",
    "functional limitation": "E_limitation_bin",
    "occupation": "S_occupation",
    "environmental exposure": "S_environmental_exposure",
    "access to care": "S_limited_access",
}

def observed_gain(fiber_df, question_col, target_row):
    current_size = len(fiber_df)
    answer = target_row[question_col]
    reduced = fiber_df[fiber_df[question_col].astype(str) == str(answer)]
    return current_size - len(reduced), len(reduced)

def expected_gain(fiber_df, question_col):
    current_size = len(fiber_df)
    counts = fiber_df[question_col].value_counts()
    probs = counts / current_size
    expected_remaining = np.sum(probs * counts)
    return current_size - expected_remaining

gain_rows = []

for q_name, q_col in candidate_questions.items():
    g_obs, remaining = observed_gain(F_D, q_col, target)
    g_exp = expected_gain(F_D, q_col)
    gain_rows.append({
        "Question": q_name,
        "Column": q_col,
        "Observed gain": g_obs,
        "Expected gain": g_exp,
        "Remaining after target answer": remaining
    })

gain_df = pd.DataFrame(gain_rows).sort_values("Expected gain", ascending=False)
gain_df

plt.figure(figsize=(8, 4))
plt.bar(gain_df["Question"], gain_df["Expected gain"])
plt.ylabel("Expected diagnostic gain")
plt.title("Expected value of candidate questions")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 7. Adaptive search: expert vs novice
# ------------------------------------------------------------

def reduce_by_answer(fiber_df, question_col, target_row):
    answer = target_row[question_col]
    return fiber_df[fiber_df[question_col].astype(str) == str(answer)]

def expert_strategy(initial_fiber, target_row, question_cols, max_steps=5):
    fiber = initial_fiber.copy()
    remaining_questions = question_cols.copy()
    sizes = [len(fiber)]
    asked = []
    
    for _ in range(max_steps):
        if len(fiber) <= 1 or not remaining_questions:
            break
        
        gains = {q: expected_gain(fiber, q) for q in remaining_questions}
        best_q = max(gains, key=gains.get)
        asked.append(best_q)
        
        fiber = reduce_by_answer(fiber, best_q, target_row)
        sizes.append(len(fiber))
        remaining_questions.remove(best_q)
    
    return sizes, asked

def novice_strategy(initial_fiber, target_row, question_cols, max_steps=5, seed=10):
    rng = np.random.default_rng(seed)
    fiber = initial_fiber.copy()
    remaining_questions = question_cols.copy()
    sizes = [len(fiber)]
    asked = []
    
    for _ in range(max_steps):
        if len(fiber) <= 1 or not remaining_questions:
            break
        
        q = rng.choice(remaining_questions)
        asked.append(q)
        
        fiber = reduce_by_answer(fiber, q, target_row)
        sizes.append(len(fiber))
        remaining_questions.remove(q)
    
    return sizes, asked

question_cols = list(candidate_questions.values())

expert_sizes, expert_asked = expert_strategy(F_D, target, question_cols, max_steps=6)
novice_sizes, novice_asked = novice_strategy(F_D, target, question_cols, max_steps=6)

print("Expert asked:", expert_asked)
print("Expert fiber sizes:", expert_sizes)

print("Novice asked:", novice_asked)
print("Novice fiber sizes:", novice_sizes)

plt.figure(figsize=(7, 4))
plt.plot(range(len(expert_sizes)), expert_sizes, marker="o", label="Expert strategy")
plt.plot(range(len(novice_sizes)), novice_sizes, marker="o", label="Novice strategy")
plt.xlabel("Question step")
plt.ylabel("Fiber size")
plt.title("Adaptive diagnostic search")
plt.legend()
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 8. Repeated target-patient simulations
# ------------------------------------------------------------

def run_one_target(target_idx, max_steps=6, novice_seed=0):
    target = patients_proj.loc[target_idx]
    F_D = match_rows(patients_proj, D_cols, target)
    
    if len(F_D) <= 1:
        return None
    
    expert_sizes, _ = expert_strategy(F_D, target, question_cols, max_steps=max_steps)
    novice_sizes, _ = novice_strategy(F_D, target, question_cols, max_steps=max_steps, seed=novice_seed)
    
    return {
        "target_idx": target_idx,
        "condition": target["condition"],
        "initial_size": len(F_D),
        "expert_final": expert_sizes[-1],
        "novice_final": novice_sizes[-1],
        "expert_reduction": len(F_D) - expert_sizes[-1],
        "novice_reduction": len(F_D) - novice_sizes[-1],
    }

results = []
sample_targets = patients_proj.sample(300, random_state=123).index

for j, idx in enumerate(sample_targets):
    out = run_one_target(idx, max_steps=5, novice_seed=j)
    if out is not None:
        results.append(out)

results_df = pd.DataFrame(results)
results_df.head()

results_df[["initial_size", "expert_final", "novice_final", "expert_reduction", "novice_reduction"]].describe()

plt.figure(figsize=(6, 4))
plt.scatter(results_df["novice_reduction"], results_df["expert_reduction"], alpha=0.6)
max_val = max(results_df["novice_reduction"].max(), results_df["expert_reduction"].max())
plt.plot([0, max_val], [0, max_val], linestyle="--")
plt.xlabel("Novice reduction")
plt.ylabel("Expert reduction")
plt.title("Expert vs novice fiber reduction")
plt.tight_layout()
plt.show()

mean_reductions = pd.DataFrame({
    "Strategy": ["Expert", "Novice"],
    "Mean reduction": [
        results_df["expert_reduction"].mean(),
        results_df["novice_reduction"].mean()
    ]
})

plt.figure(figsize=(5, 4))
plt.bar(mean_reductions["Strategy"], mean_reductions["Mean reduction"])
plt.ylabel("Mean fiber reduction")
plt.title("Mean diagnostic gain by strategy")
plt.show()

mean_reductions