# Oral defense practice

Use these answers as study notes, not a script to memorize. Explain the code and your own contribution in your own words.

### 1. What is the problem?
Predict academic risk, defined as G3 below 10/20, using data that may be available early. It is a binary classification task.

### 2. Why use only nine predictors?
I focus on plausible early educational indicators and reduce unnecessary personal data. E6 compares nine, fifteen and twenty-eight inputs. The original nine give the best RF F1, although wider sets improve its AUC. Timing remains uncertain.

### 3. Why not merge both UCI files?
Some students occur in both courses. Combining them could introduce overlap and make evaluation less reliable.

### 4. Why is accuracy misleading?
549 of 649 records are not at risk. The dummy model achieves 84.6% test accuracy by predicting everyone as not at risk, but finds zero of 20 positive cases.

### 5. Why choose Random Forest?
It gave the highest original development F1 (0.5448), before inspecting the test set. On the test it achieved F1 0.3243 and recall 0.30.

### 6. What does nested CV add?
The inner loop selects hyperparameters, and the outer loop estimates performance on separate validation folds. E2 used only the development data.

### 7. Did logistic regression beat Random Forest?
It had higher mean nested ROC-AUC and AP, but lower mean F1 and recall. The answer depends on the metric. It was not evaluated on the original test.

### 8. Why did the neural network perform worse?
The small development sample and 80 risk cases limit learning. Early stopping reserves 10% of each fit for internal validation and monitors accuracy, while the forest used balanced class weights. These are plausible explanations, not proven causes.

### 9. How do you prevent leakage?
Exclude G3 from the predictors, keep the original test separate, and fit imputation, scaling and encoding inside the pipeline in each training fold.

### 10. What is the threshold trade-off?
At 0.30 the balanced RF identified 68 of 80 development risk cases but generated 295 false alarms. At 0.50 it detected 47 and generated 48 false alarms. These are exploratory out-of-fold results.

### 11. What are the most useful predictors?
Previous failures and intention to pursue higher education, according to permutation importance. This does not show causation.

### 12. What is the best later prediction result?
RF using G1 and G2 had mean nested F1 0.7428, recall 0.85 and ROC-AUC 0.9614. It is a development estimate, not an independent test.

### 13. Is the model fair?
Both sex groups had observed recall 0.30, but only ten positive cases each. That is insufficient evidence of general fairness.

### 14. Would you deploy this system?
No. It missed 14 of 20 test risk cases. Use new local data, independent evaluation and human oversight before considering practical use.

### 15. How could NEOM or SDAIA use the method?
The evaluation pipeline could be adapted to a relevant database problem. There is no evidence that these organizations use this specific model.

### 16. What did AI assistance contribute?
I used ChatGPT for planning, code preparation and explanation, interpretation of results, reference checking and document preparation. I used Claude to review the package and draft explanatory text on predictor choice and why the MLP performed worse. That text was adapted into the report. E1–E5 were run in Google Colab and the results were exported. ChatGPT ran the standalone script and E6 in a separate CPU environment and compared the reproduced tables with the original results. No pretrained model was used. I am responsible for verifying the work, describing my actual contribution accurately and explaining the methods and results.

### 17. What did E6 show?
RF F1 was 0.5386, 0.4494 and 0.4919 with 9, 15 and 28 inputs; RF AUC increased from 0.7249 to 0.8293 with 28. This supports keeping a smaller feature set if F1 is the priority, not a universal conclusion.

### 18. Was the standalone script tested?
Yes. It completed E1–E6 on a separate CPU environment and the 13 original E1–E5 CSV tables matched numerically, excluding timing columns. Software versions differed from Colab.
