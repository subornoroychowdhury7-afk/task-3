# LinkedIn Post & Demo Video Script (Draft Only)

## Draft LinkedIn Post

Just wrapped up **Task 3 (Restaurant Cuisine Classification)** for my Machine Learning internship at **Cognifyz Technologies**!

Instead of running a quick random split and celebrating an inflated accuracy number, I focused on building an honest, leakage-free pipeline across 9,551 restaurant listings:

- **Prevented chain-memorisation leakage:** Nearly 30% of rows belong to repeating chains (like *Cafe Coffee Day*, *Domino's Pizza*, and *Subway*). Grouping outlets by normalised brand name kept shared chains out of the test fold — exposing **+8.94 Macro-F1 points** (`0.5857` random vs. `0.4963` strict) of hidden leakage inflation!
- **Cleaned disguised missing values & currency defects:** Handled 2,148 zero-coded `"Not rated"` venues, 497 zero GPS coordinates, and cross-border cost differences using training-only country-median normalisation.
- **Interpretable results:** Balanced Multinomial Logistic Regression over character n-grams achieved **`0.4963` Strict Macro-F1** (`95% CI [0.4686, 0.5198]`) and **`81.18%` Top-3 Accuracy** on unseen restaurants — with clear bias diagnostics across single- vs. multi-cuisine menus and India vs. non-India listings.

Full reproducible notebook, packaged `joblib` model, `pytest` suite, and executive slide deck are available in my repository:
`https://github.com/subornoroychowdhury7-afk/task-3`

Thank you **@Cognifyz Technologies** for the practical, real-world problem!

#cognifyz #cognifyzTech #cognifyzTechnologies #MachineLearning #DataScience #Python #ScikitLearn

---

## 60–90 Second Demo Video Script

- **[0:00–0:15] Problem & Dataset:**  
  "Hi everyone, I'm sharing my Task 3 project for the Cognifyz Technologies Machine Learning internship: Restaurant Cuisine Classification. We have 9,551 restaurant listings across 15 countries, and the goal is to predict a restaurant's primary cuisine from its name, location, price tier, and ratings."

- **[0:15–0:35] Data Reality & Leakage Protection:**  
  "Looking closely at the raw data uncovered disguised missing values—over 2,100 unrated restaurants coded as zero, nearly 500 at zero GPS coordinates, and mislabelled currencies. More importantly, 734 restaurant chains repeat across almost 30% of the data. Using a standard random split lets chains leak across train and test, inflating Macro-F1 by nearly 9 percentage points (`0.5857` vs `0.4963`). So I used a strict chain-grouped split where zero chains cross between training and testing."

- **[0:35–0:60] Modeling & Results:**  
  "Inside a leak-free scikit-learn pipeline, I compared Dummy, Logistic Regression, Random Forest, and LightGBM on 5-fold grouped cross-validation. Balanced Logistic Regression won cleanly (`0.4316` CV Macro-F1) and achieved `0.4963` Macro-F1 and `81.18%` Top-3 accuracy on unseen test restaurants. Permutation importance shows that character patterns inside the restaurant name drive most of the signal."

- **[0:60–0:80] Error Analysis & Live Packaging:**  
  "Error analysis highlighted strong performance on self-describing categories like Bakery (`0.761`) and Pizza (`0.757`), while multi-cuisine ordering ambiguity and India-heavy skew (`90.6%`) limit harder classes like Desserts and non-India venues. Finally, I packaged the model with `joblib`, verified reproducibility with `pytest`, and built a live top-3 prediction CLI. Thank you, Cognifyz Technologies!"
