"""Explanations for the notebook: one intro (markdown) per code cell and one comment per statement.

annotate(nb) inserts them. Only comments and markdown are added: the code is checked to be identical (same AST),
so the results of the notebook cannot change.
"""
from __future__ import annotations

import ast

import nbformat as nbf

# (what the cell does, [one comment per statement, in order])
NOTES: list[tuple[str, list[str]]] = [
    ("Load the libraries and the project modules, fix the random seed and define a helper that saves and shows figures.", [
        "Standard library: paths, warnings, JSON", "Path makes file handling independent of the operating system",
        "Find the project root whether the notebook runs from notebooks/ or from the root",
        "Let Python import the project package src/", "Hide library warnings to keep the output readable",
        "Numerical, table, plotting and model-saving libraries", "display() renders tables nicely",
        "Project modules: helpers, preprocessing, plots, evaluation", "Dataset loader and the source links",
        "Project modules: outliers, classification, clustering, association rules",
        "Fix the seed, set the plot style and create the output folders", "Show wide tables without cutting columns",
        "Show the figures inside the notebook", "Helper: save a figure to outputs/figures and show it here",
        "Save, show, then free the memory", "Confirm which folder is used"]),
    ("Read the CSV file and check that it really is the published dataset (columns, number of rows, number of frauds).", [
        "Load the CSV; an error is raised if the size or the columns are wrong", "Print the original source of the data",
        "Print the file that is used", "Number of rows and columns", "Show the first five and the last five transactions"]),
    ("Look at the columns, their data types and the summary statistics.", [
        "List all column names", "Count the columns of each data type", "Separate numerical columns from text columns",
        "Print how many there are of each", "Summary statistics (count, mean, sd, min, quartiles, max) of every column"]),
    ("Count the two classes to see how imbalanced the target is.", [
        "Number of transactions in each class", "Table with the count and the percentage of each class", "Show the table",
        "How many legitimate transactions there are for each fraud", "Accuracy of a useless model that never predicts fraud"]),
    ("Draw the class counts as a bar chart and the class shares as a pie chart.", ["Create, save and show the bar and pie charts"]),
    ("**Requirement 2.1 - missing values:** count the missing values and their percentage in each column.", [
        "isnull().sum() and the missing percentage for every column", "Show the result (one column per feature)",
        "Total number of missing values in the dataset"]),
    ("**Requirement 2.2 - irrelevant variables:** search for constant and ID-like columns.", [
        "Columns with a single value carry no information", "Columns that only number the rows carry no information",
        "Explain why Time and Amount are kept"]),
    ("**Requirement 2.3 - duplicates:** detect repeated rows with `duplicated()` and remove them.", [
        "Count the exact duplicate rows", "Drop the duplicates and keep a summary of what was removed",
        "Show the summary (rows before and after, duplicates per class)", "Compare the shape before and after"]),
    ("**Requirement 2.4 - outliers:** check for impossible values (data errors) and count the IQR outliers in each feature.", [
        "Negative amounts or times, invalid classes, infinite values", "Number and percentage of values outside the 1.5 x IQR limits",
        "Save the table and show the ten features with the most outliers"]),
    ("Box plots of the features **before** cleaning.", ["Create, save and show the box plots of the raw values"]),
    ("Box plots of the features **after** cleaning.", ["Create, save and show the box plots after removing duplicates (Amount in log scale)"]),
    ("**Requirement 2.6 - inconsistent entries:** strip spaces and unify the case of text columns, if there are any.", [
        "Find text columns", "Apply strip() and lower() to them and count the changes", "Report what was found and changed",
        "Check that the column names have no extra spaces"]),
    ("**Requirement 2.7 - logical arrangement:** one transaction per row, one feature per column, clear index.", [
        "Order the columns, set numeric types and name the index", "Show the index name, the shape and the data types",
        "Show the first three rows"]),
    ("Split the data into 80 % training and 20 % test, keeping the same fraud rate in both.", [
        "Stratified split with a fixed seed", "Table with the size and the fraud rate of each part", "Save and show the table"]),
    ("**Requirement 2.5 - scaling:** build the unscaled, StandardScaler and MinMaxScaler versions and compare them.", [
        "Create the three versions; the scalers are fitted on the training data only", "Four example columns to compare",
        "Mean, sd, min and max of these columns in each version", "Save and show the comparison",
        "Collect the facts of the preprocessing stage for the report", "Save them as JSON"]),
    ("**Requirement 3 - histograms** of the main numerical features.", ["Create, save and show the histograms"]),
    ("**Requirement 3 - Q-Q plots:** compare key features with a normal distribution.", ["Create, save and show the Q-Q plots"]),
    ("Correlation between all the features and the target.", ["Create, save and show the correlation heatmap"]),
    ("Distribution of the transaction amount for each class.", ["Create, save and show the amount plots"]),
    ("**Requirement 3 - line plot:** transactions and fraud rate over the elapsed hours, with rolling mean and control limits.", [
        "Create, save and show the time plots"]),
    ("**Requirement 3 - scatter plot** of two features, coloured by class.", ["Create, save and show the scatter plot"]),
    ("**Requirement 3 - bubble plot:** two features, coloured by class; the bubble size is the amount.", ["Create, save and show the bubble plot"]),
    ("Compare the features of fraudulent and legitimate transactions.", ["Create, save and show the comparison"]),
    ("**Requirement 4 - outlier detection:** run the Standard Deviation, IQR and Z-Score methods and compare the flagged transactions with the real labels.", [
        "The three statistical methods", "Containers for the result rows and the scores", "Repeat for each method",
        "Learn the statistics from the training features (no labels)", "Set the threshold that flags 1 % of the training data",
        "Outlier score and flag (0/1) of every test transaction", "Keep the scores for the plots",
        "Compare the flags with the real labels (evaluation only)", "Add one row to the results table",
        "Feature that is most extreme in each transaction", "Table of transactions sorted by score",
        "Save only the flagged transactions", "Print how many were flagged and show the top five",
        "Put the three methods in one table", "Show the table"]),
    ("**Requirement 3 - score plot:** histogram of each outlier score with the threshold as a vertical line.", [
        "Repeat for each method", "Threshold used by this method", "Create, save and show the histogram"]),
    ("Try different thresholds for the Standard Deviation method and see how precision and recall change.", [
        "Precision, recall and F1 for eight thresholds", "Save and show the table"]),
    ("Detect anomalies with Isolation Forest and Local Outlier Factor (no labels) and add them to the comparison table.", [
        "Fit the Isolation Forest on the training features", "Fit LOF on a sample of 30,000 training rows (it is slow on big data)",
        "Container for the result rows", "Repeat for the two detectors", "Anomaly score and flag of every test transaction",
        "Keep the scores for the plots", "Compare with the real labels (evaluation only)", "Add one row to the results",
        "Table of transactions sorted by score", "Save only the flagged transactions", "Save the Isolation Forest model",
        "Internal offset of the model, kept for reference", "Score histogram with the threshold line",
        "Join the statistical and the machine-learning methods in one table", "Save and show the comparison table"]),
    ("**Requirement 5 - comparison plots** of the outlier methods: ROC and precision-recall curves on the same axes, and a bar chart.", [
        "ROC and PR curves of all the methods together", "Bar chart of precision, recall, F1 and AUC", "Save the results as JSON for the report and the app"]),
    ("Show the hyper-parameter search (cross-validation on the training data) and the selected settings.", [
        "Read the results of src/regularization.py", "Show every setting that was tried", "Title of the list",
        "Repeat for each model", "Print the settings that are used"]),
    ("**Requirement 4 - classification:** train four models with four ways of handling the class imbalance (16 experiments).", [
        "Containers for the metrics, the probabilities and the trained pipelines", "Repeat for each model",
        "Repeat for each imbalance option", "Train on the training data and evaluate on the test data",
        "Keep the metrics, the probabilities and the pipeline", "Print a one-line summary",
        "Put the 16 experiments in one table", "Save the table"]),
    ("Choose the best imbalance option of each model with 5-fold cross-validation on the training data.", [
        "Cross-validation tools", "Five folds with the same fraud rate, fixed seed", "Container for the results",
        "Repeat for each model", "Repeat for each imbalance option", "Random Forest is slow: use fewer trees here",
        "100 trees instead of 200", "The other models keep their settings", "Weight of a fraud = legitimate / fraud",
        "PR-AUC on each of the five folds", "Keep the mean and the sd of the five folds", "Put the results in a table",
        "Save and show the table", "Option with the best mean PR-AUC for each model", "Show the selected options"]),
    ("**Requirement 5 - comparison table** of the four final models on the test set.", [
        "Container for the final rows", "Repeat for each model", "Imbalance option selected by cross-validation",
        "Test metrics of that experiment", "Add them to the list", "Final table: metrics and confusion-matrix counts",
        "Save and show the table", "The best model has the highest PR-AUC", "Print the best model"]),
    ("Show the split percentages and compare the scores of each model on the training data, in cross-validation and on the test data.", [
        "Total number of transactions", "Size, share and fraud rate of each part", "Save and show the split table",
        "Container for the scores", "Repeat for each model", "Selected option and trained pipeline",
        "Score the training part, then the test part", "Fraud probability of each transaction", "Metrics at threshold 0.5",
        "Add one row to the table", "Cross-validation result of the same model", "Add it as a third row",
        "Convert the list to a table", "Save the table", "PR-AUC of train, CV and test side by side",
        "Difference between training and test", "Show both tables"]),
    ("**Requirement 4.3 and 5:** confusion matrices, ROC and PR curves on the same axes, and the bar chart of all the metrics.", [
        "One plot for each model", "Repeat for each model", "Draw its confusion matrix", "Adjust the spacing, save and show",
        "ROC and PR curves of the four models together", "Bar chart of accuracy, precision, recall, F1, ROC-AUC and PR-AUC"]),
    ("Compare the imbalance options: no handling, class weights, SMOTE and undersampling.", [
        "Table with one row per model and one column per option", "Save and show the table", "Three plots side by side",
        "Repeat for precision, recall and F1", "Values of this metric for each model and option", "Draw the bars",
        "Title and limits of the axis", "Adjust the spacing, save and show"]),
    ("Choose the alert threshold of the best model on the training data and apply it to the test data.", [
        "Tool for out-of-fold predictions", "Imbalance option of the best model", "Weight of a fraud = legitimate / fraud",
        "Training predictions made by models that did not see each row", "Threshold with the best F1 on those predictions",
        "Test probabilities of the best model", "Metrics at different thresholds", "Save and show the table",
        "Metrics at the chosen threshold", "Print the threshold and the metrics", "New figure", "Confusion matrix at the chosen threshold",
        "Save and show the figure", "Save the best model (used by the app)", "Save its predictions"]),
    ("**Requirement 5.4 - effect of scaling:** the same models without scaling, with StandardScaler and with MinMaxScaler.", [
        "Container for the results", "Three models to compare", "Repeat for each scaling option", "Train and evaluate with this scaling",
        "Add one row to the table", "KNN classifier", "Pipeline: preprocessing followed by the model",
        "Stratified sample of 30,000 training rows", "Repeat for each scaling option", "Train KNN with this scaling",
        "Test probabilities and metrics", "Add one row to the table", "Put the results in a table", "Save and show the table",
        "Save all the classification results as JSON"]),
    ("**Requirement 4 - clustering (K-Means):** try k = 2 to 10 and plot the SSE (elbow) and the silhouette.", [
        "Random generator with a fixed seed", "Random sample of 50,000 training transactions",
        "Clustering features; the labels are kept aside", "Standardise the features", "SSE and silhouette for each k",
        "Save and show the table", "Two plots side by side", "Elbow curve", "Silhouette curve", "Save and show the figure"]),
    ("Run K-Means with the selected k and describe each cluster.", [
        "k with the highest silhouette", "Print it", "Fit K-Means", "SSE, silhouette, Davies-Bouldin and cluster sizes",
        "Average values and fraud rate of each cluster", "Save and show the profiles", "Reduce the features to two dimensions",
        "Plot the clusters", "Save the model and the scaler"]),
    ("**Requirement 4 - clustering (hierarchical):** compare the linkage methods and draw the dendrogram.", [
        "Random sample of 5,000 transactions", "Clustering features; the labels are kept aside", "Standardise the features",
        "Containers for the scores and the models", "Repeat for each linkage method", "Fit the hierarchical clustering",
        "Quality scores", "Add one row to the table", "Save and show the comparison", "K-Means on the same sample",
        "Dendrogram function", "New figure", "Draw the last 30 merges", "Title, then save and show",
        "Reduce the features to two dimensions", "Plot the clusters"]),
    ("Compare K-Means and hierarchical clustering on the same sample (SSE and silhouette).", [
        "Scores of both methods", "Comparison table", "Note the size of the sample", "Save and show the table",
        "Profiles of the hierarchical clusters", "Save the results as JSON"]),
    ("**Requirement 4 - association rules (Apriori):** build the one-hot basket table and extract itemsets and rules.", [
        "Limits of the amount groups and the 99th percentile", "One-hot basket: one row per transaction, one column per item",
        "Save a sample of the basket", "Show the shape and the first rows", "Run Apriori and create the rules",
        "Save the itemsets and the rules", "Show the main itemsets and rules (support, confidence, lift)"]),
    ("**Requirement 5 - rules bar chart** ordered by lift, plus the fraud rate of each rule (exploration only).", [
        "Top 15 rules, reversed so that the best is on top", "New figure", "One bar for each rule", "Repeat for each bar",
        "Write lift, confidence and support next to it", "Title and axis, then save and show",
        "Real fraud rate of the transactions that match each rule", "Add it to the table", "Save and show the table",
        "Overall fraud rate, for comparison", "Save the results as JSON"]),
    ("Show the final comparison tables of every technique together.", [
        "Classification results", "Outlier and anomaly results", "Clustering results", "PR-AUC for each scaling option"]),
]


def _parse(src: str) -> ast.Module:
    return ast.parse(src.replace("%matplotlib inline", "matplotlib_inline"))


def _statement_lines(src: str) -> list[int]:
    return sorted({n.lineno for n in ast.walk(_parse(src)) if isinstance(n, ast.stmt)})


def comment_code(src: str, comments: list[str]) -> str:
    """Put one comment above every statement; the code itself must stay identical."""
    lines, starts = src.split("\n"), _statement_lines(src)
    if len(starts) != len(comments):
        listing = "\n".join(f"  {lines[a - 1].strip()[:90]}" for a in starts)
        raise ValueError(f"{len(starts)} statements but {len(comments)} comments:\n{listing}")
    note = dict(zip(starts, comments))
    out = []
    for i, line in enumerate(lines, 1):
        if i in note:
            out.append(line[:len(line) - len(line.lstrip())] + "# " + note[i])
        out.append(line)
    new = "\n".join(out)
    assert ast.dump(_parse(new)) == ast.dump(_parse(src)), "code changed"
    return new


def annotate(nb):
    cells, k, step = [], 0, 0
    for c in nb.cells:
        if c.cell_type == "code":
            intro, comments = NOTES[k]
            k += 1
            c.source = comment_code(c.source, comments)
            cells.append(nbf.v4.new_markdown_cell(f"**Cell {k} - what it does:** {intro}"))
        cells.append(c)
    assert k == len(NOTES), f"{k} code cells but {len(NOTES)} notes"
    nb.cells = cells
    return nb
