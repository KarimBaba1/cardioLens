# Brief: CardioLens presentation (HTML + JS)

This brief is for an agent that will build a slide presentation as a single HTML page with
JavaScript. It contains every fact, number and message to use. Do not invent numbers. If a
number is not in this brief or in the repository's `results/` folder, leave it out.

---

## 1. Context

| Item | Value |
|---|---|
| Project | CardioLens: a 10-year coronary heart disease (CHD) risk screening assistant |
| Course | UFCE3P-30-3, Essentials and Applications of AI, AY26/27, group project |
| Team | BABA Karim, WONG Chun Yan, WONG Yau Wai, ZHANG Yaohui (4 members) |
| Audience | The course teacher |
| Status | Academic prototype. **Not for clinical use.** Say this on the title or closing slide. |
| Repository | `/home/karim/git/cardioLens` (README.md, DEMO.md, `results/`, `src/`, `app/`) |
| Session length | Unknown. The team said "2 hours", but this may be the whole session for all groups. Build about 45 to 60 minutes of slides, plus a live demo and Q&A. |

---

## 2. The main story (use this as the spine of the deck)

**Question:** AI and large language models (LLMs) are promoted as better tools for medical
risk prediction. Are they really better than the formula doctors already use (the Framingham
Risk Score)?

**What we did:** We tested 4 AI methods against the Framingham formula on the same patients,
with a fair test. Then we built a working app on the evidence.

**What we found:**
1. No method beat the formula on our data. All methods reach about AUC 0.70.
2. The limit is the data, not the method. More patients or more measurements from this
   dataset do not help. Age and sex alone give almost all of the result.
3. An untrained LLM is clearly weaker. A trained (fine-tuned) LLM only equals simple ML.
4. Our small test agrees with large published studies (47,000+ patients).
5. To adapt the formula to a new population, a simple adjustment (recalibration) works as well
   as complex AI. This links to Hong Kong, where Framingham is known to give wrong risk.

**Closing message:** "AI can beat the formula only with very large, rich data. With a normal,
public dataset, it cannot. Use simple ML to predict and the LLM to explain."

---

## 3. Suggested opening statement (spoken, about 30 seconds)

> Good afternoon. Our project is CardioLens, a 10-year coronary heart disease risk screening
> assistant. Doctors already use a fixed formula, the Framingham Risk Score. AI and large
> language models are now promoted as better tools. We asked a simple question: are they
> really better? We tested 4 AI methods against the formula on the same patients: 2 machine
> learning models, and a large language model, untrained and trained. We then built CardioLens
> on the evidence. It shows the risk, the factors behind it, what-if scenarios, and a
> plain-language summary. Our main finding: on the public Framingham dataset, no method beat
> the formula. We will show you why, and what AI needs to do better.

Wording rules for the whole deck:
- Say "on the public Framingham dataset", **not** "on the data available in public" (we tested
  only 1 dataset).
- Say "they explain little", **not** "traditional tools do not explain" (QRISK3 shows a heart
  age, for example).
- Never say "we are the first". Say "this question is rare and new".
- For other people's results, always say "published studies show / a recent study reports".
  Never "we found".

---

## 4. Data

| Item | Value |
|---|---|
| Dataset | Kaggle Framingham Heart Study dataset, `data/raw/framingham.csv` |
| Rows | 4,238 patients, 15 measurements + label `TenYearCHD` |
| Positive rate | about 15% had a CHD event within 10 years (class imbalance) |
| Split | Stratified 70 / 15 / 15 (train 2,966 / val / test 636), seed 42 |
| Missing values | 582 rows have at least 1 missing value (glucose 388, education 105, BPMeds 53, totChol 50). Imputed with train-only medians. |
| Fairness rule | Test labels never appear in LLM prompts or fine-tuning data. Thresholds are chosen on the validation set, never on the test set. |
| Measurements | sex, age, education, current smoker, cigarettes per day, BP medication, previous stroke, hypertension, diabetes, total cholesterol, systolic BP, diastolic BP, BMI, heart rate, glucose |

---

## 5. The 5 methods

| ID | Method | Type | Where it ran |
|---|---|---|---|
| M1 | Framingham Risk Score (D'Agostino 2008, BMI version) | Clinical formula, the baseline | Laptop |
| M2 | Logistic Regression | Machine learning (used in the app) | Laptop, about 1 s |
| M3 | Random Forest | Machine learning | Laptop |
| M4 | Qwen2.5-7B-Instruct, zero-shot (4-bit) | LLM, not trained on the data | Google Colab, T4 GPU |
| M5 | Same LLM, fine-tuned with QLoRA (r=16, alpha=32, best at epoch 2 of 3) | LLM, trained on the data | Google Colab, T4 GPU (about 100 min) |

Note on M1: the BMI Framingham model predicts general cardiovascular disease, which is broader
than CHD. State this as a limitation.

---

## 6. Main results (same 294 test patients, 46 CHD events)

Source: `results/comparison/common.csv`. The LLMs ran on a 300-patient stratified subset, so
the fair table uses the 294 patients that every method scored.

| Method | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression (in app) | 0.219 | 0.348 | 0.269 | **0.690** |
| Framingham formula | 0.229 | 0.543 | 0.323 | 0.684 |
| LLM fine-tuned (QLoRA) | 0.217 | 0.435 | 0.290 | 0.680 |
| Random Forest | 0.245 | 0.261 | 0.253 | 0.676 |
| LLM zero-shot | 0.187 | 0.435 | 0.261 | 0.591 |

Chart idea: horizontal bar chart of ROC-AUC with a dashed line at 0.5 ("coin toss") and the
Framingham bar highlighted as the baseline.

Explain AUC on 1 slide: "AUC measures how well a method ranks sick patients above healthy
patients. 0.5 = coin toss, 1.0 = perfect. Each method gets its own AUC. Differences of about
0.01 are not meaningful here, because only 46 test patients are sick."

Extra LLM point: the fine-tuned LLM had validation AUC 0.751 but test AUC 0.680. Its zero-shot
version had validation 0.707 and test 0.590. A drop from validation to test is a warning sign
of overfitting or of a small, noisy validation set.

---

## 7. New experiments run in this session (not yet in the repository)

These 3 tests ran on the laptop with the project's `.venv`. Scripts are temporary at
`/tmp/claude-1000/s/238885749705/scratchpad/` (`hybrid_test.py`, `learning_curve.py`,
`feature_test.py`). They are **not** committed. If the deck shows them, label them as
"additional analysis". Ask the team to add them to the repository before the presentation.

### 7.1 Hybrid and recalibration (full test set, 636 patients, 97 events)

| Method | AUC | 95% range of AUC | Average predicted risk | Real CHD rate |
|---|---|---|---|---|
| Framingham (original formula) | 0.695 | 0.641 to 0.748 | 12.3% | 15.3% |
| Framingham recalibrated to our data | 0.695 | 0.641 to 0.748 | 14.9% | 15.3% |
| Logistic Regression (ML only) | 0.697 | 0.646 to 0.748 | 14.8% | 15.3% |
| Hybrid: Framingham score + ML on all 15 measurements | 0.697 | 0.645 to 0.748 | 14.8% | 15.3% |

- Difference ML vs Framingham: +0.002, 95% range −0.024 to +0.030 (bootstrap, 2,000 samples).
  So the methods are **statistically equal**.
- The hybrid adds nothing.
- The 1 real gain: the original formula gives risk that is too low on this data (12.3% vs
  15.3%). A simple recalibration corrects the average risk. ML gives no more than that.

### 7.2 More patients (learning curve, Logistic Regression, test AUC)

| Training patients | AUC |
|---|---|
| 296 | 0.667 |
| 741 | 0.689 |
| 1,483 | 0.695 |
| 2,966 (all) | 0.697 |
| Framingham formula (reference) | 0.695 |

Message: the curve is flat after about 1,500 patients. More patients of the same type do not
help. Chart idea: line chart with a horizontal dashed line for Framingham.

### 7.3 More measurements (Logistic Regression, test AUC)

| Measurements used | AUC |
|---|---|
| Age and sex only (2) | 0.678 |
| Framingham inputs (7) | 0.704 |
| + cholesterol, cigarettes per day, glucose (10) | 0.697 |
| All 15 | 0.697 |

Message: **age and sex alone give almost all of the result.** The extra measurements add
nothing. This explains why all methods end up close to each other.

Supporting evidence from patient groups (`results/comparison/by_group.csv`): inside the 55+ age
group, every method falls to AUC about 0.49 to 0.55, almost a coin toss. Once age is fixed, the
other measurements barely separate sick from healthy patients.

### 7.4 Why the formula is hard to beat here

The Framingham formula was built from the Framingham Heart Study, the same study our dataset
comes from (1950s to 1960s). It has a "home advantage", and the dataset has only the basic
factors the formula already uses.

---

## 8. Patient groups (responsible AI)

Source: `results/comparison/by_group.csv` (full test set for ML and Framingham).

| Group | LR recall | LR AUC | Framingham recall |
|---|---|---|---|
| Women (371, 42 events) | 0.21 | 0.676 | 0.32 |
| Men (265, 55 events) | 0.47 | 0.691 | 0.76 |
| Age < 45 (213, 15 events) | 0.07 | 0.762 | 0.20 |
| Age 55+ (200, 49 events) | 0.55 | 0.550 | 0.71 |

Message: performance is uneven. Every method misses more sick women than sick men. The < 45
group has too few events to trust (marked "not reliable" in the file). This shows uneven
performance but does not prove fairness.

---

## 9. Published research (for a "related work" slide and a "we agree with big studies" slide)

| ID | Study | Result | Link to our project |
|---|---|---|---|
| P1 | GPT-4 for 10-year CVD risk, UK Biobank (47,468 patients) and Korean KoGES cohort | AUC: GPT-4 0.725, ACC/AHA 0.733, Framingham 0.728 (UK). Korea: GPT-4 0.664, ACC/AHA 0.674. | An LLM **equals** the formula, the same as our result (0.680 vs 0.684). |
| P2 | AdaCVD, fine-tuned LLM on UK Biobank (arXiv 2025, preprint) | Beats clinical scores, but only **matches** standard ML | A trained LLM reaches the level of ML, not above it. Same as our result. |
| P3 | Weng et al., 2017, PLOS ONE, about 378,000 UK patients | Best ML (neural network) AUC 0.764 vs ACC/AHA formula 0.728 | ML wins only with very large data **and** many more factors. |
| P4 | Framingham in 66,820 older Hong Kong Chinese adults (HKMJ, 2018) | Framingham overestimated risk, even after recalibration | Links the project to Hong Kong. |
| P5 | Framingham in Hong Kong adults aged 25 to 74 (CRISPS cohort) | OK for women, needs local recalibration for men | Supports our recalibration test (7.1). |
| P6 | China-PAR | China built its own score because Western formulas give wrong risk for Chinese patients | Shows the "adapt the formula to the population" problem is real. |

What makes large private data different (1 slide):
- More types of information: 30+ factors, for example kidney disease, atrial fibrillation,
  rheumatoid arthritis, medications, family history, ethnicity, area deprivation.
- More patients: hundreds of thousands, tens of thousands with events.
- Measurements over time: many visits, not 1.
- Even then the gain is moderate (0.728 to 0.764 in P3).
- Such data is usually private (hospital or GP records). UK Biobank needs an approved research
  application.

**CAUTION:** P1 and P2 are partly preprints. Say "a recent study reports". The P1 numbers come
from a search summary. Check them in the source before the slide is final.

Sources:
- P1: https://doaj.org/article/eb6d0fa27b8a41a6b76eebf94d9e998d and
  https://www.medrxiv.org/content/10.1101/2023.05.22.23289842.full.pdf
- P2: https://arxiv.org/html/2505.24655v1
- P4: https://hkmj.org/node/9741 (PDF: https://www.hkmj.org/system/files/hkmj1804sp4p8.pdf)
- P5: https://pmc.ncbi.nlm.nih.gov/articles/PMC4188120
- Decision curve analysis method: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10243069/

---

## 10. The app (for the demo section)

- FastAPI backend + single-page UI. Run `./run_app.sh`, open http://127.0.0.1:8000.
- Functions: input check, 10-year risk (Logistic Regression), factor explanation (which
  factors push risk up or down vs an average patient), what-if sliders, LLM plain-language
  summary, model comparison view, patient-group view.
- Demo shortcuts: `/?example=0|1|2` (lower / average / higher risk patient),
  add `&summary=1` for the summary, `/#evidence` for the comparison.
- LLM summary needs Ollama + `qwen2.5:7b` (about 5 GB, or `qwen2.5:3b` on < 16 GB RAM).
  First summary about 25 s, later about 15 s. Without Ollama the app shows a template summary.
- **Target risk calculator** (by team member WONG Yau Wai, merged into `main` on
  17 December 2026 as pull request #9). Files: `app/static/enhancements.js`,
  `app/static/enhancements.css`, changes in `app/static/index.html`.
  - The user picks a target risk: 10%, 20% or 30%.
  - The app tries many combinations of the factors a patient can change: systolic blood
    pressure, total cholesterol, BMI and smoking. It never changes age or sex.
  - It shows the scenario that brings the risk closest to the target, which inputs changed,
    and the risk difference against the original. The user can apply that scenario to the
    form.
  - It works in 2 directions: changes that lower the risk and changes that raise it.
  - The risk card turns red with a warning banner when the risk is above 50%.
  - It uses only the ML model (`/api/predict`), so it does not need Ollama.
  - Present it as an upgrade of the manual what-if sliders: "What must change to reach a 10%
    risk?" This is a simple form of counterfactual explanation.
  - Same caution as the sliders: the result shows how the model responds, not the proven
    effect of treatment.
  - Give it 1 slide before the demo, and show it live in the demo.
  - It sends many prediction requests (up to 4 at the same time). Test its speed on the demo
    laptop before the presentation.
- Existing presenter guide: `DEMO.md` (checklist, running order, Q&A, fallbacks).

---

## 11. Limitations (1 slide)

- Moderate accuracy (AUC about 0.69). Small test set (46 to 97 events), so differences of
  about 0.01 are noise.
- Historical US cohort (1950s to 1960s). Not representative of Hong Kong patients today.
- The Framingham BMI model predicts general CVD, not CHD only.
- LLM results use a 300-patient subset and a 4-bit model.
- What-if and factor results are associations, not causes.
- Group results show uneven performance but do not prove fairness.
- Not for clinical use.

---

## 12. Suggested slide order

| # | Slide | Content source |
|---|---|---|
| 1 | Title, team, "academic prototype, not for clinical use" | §1 |
| 2 | The question: "Is AI really better than the doctors' formula?" | §2, §3 |
| 3 | Why it matters: heart disease in Hong Kong; Framingham gives wrong risk for Chinese patients | §9 P4–P6 |
| 4 | Data and fair-test rules | §4 |
| 5 | The 5 methods | §5 |
| 6 | What is AUC (simple) | §6 |
| 7 | Results: who wins? (bar chart) | §6 |
| 8 | They are statistically equal (95% ranges) | §7.1 |
| 9 | Why? 1: more patients do not help (line chart) | §7.2 |
| 10 | Why? 2: age and sex give almost all of the result | §7.3, §7.4 |
| 11 | Can we improve the formula? Hybrid vs recalibration | §7.1 |
| 12 | Patient groups | §8 |
| 13 | Our results agree with large studies | §9 P1–P3 |
| 14 | What AI needs to win: large, rich data | §9 |
| 15 | New feature: target risk calculator ("What must change to reach 10%?") | §10 |
| 16 | Live demo (switch to the app), including the target calculator | §10 |
| 17 | Limitations and ethics | §11 |
| 18 | Conclusion: "Use simple ML to predict, the LLM to explain" | §2 |
| 19 | Questions | |

---

## 13. Build requirements for the HTML deck

- 1 self-contained `index.html` (inline CSS and JS). It must work offline in a classroom: no
  CDN. If a chart library is needed, copy `app/static/vendor/chart.umd.min.js` (Chart.js is
  already in the repository) or draw simple SVG charts.
- Keyboard navigation: arrow keys and space; slide number visible; `F` for full screen.
- Large, readable text (the room reads it from a distance). 1 message per slide.
- Calm medical style, consistent with the app (teal / slate colours, red only for risk).
- Speaker notes per slide (hidden; toggle with `N`), with the spoken text for that slide.
- Put a small "Source:" line on every slide that shows an outside study.
- Mark numbers from §7 as "additional analysis".
- Do not include personal email addresses.
