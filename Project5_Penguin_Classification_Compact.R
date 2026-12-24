###############################################################################
# Statistical Inference (INF312) - Project 5 GPT last version SOOOOOO44
# Penguin Species Classification
#
# Lab models: Naive Bayes (Lab 7), Decision Tree (Lab 8)
# AI-assisted models: SVM, Random Forest
# Visualizations: Lab 4 style (hist, boxplot, plot, pairs, par(mfrow))
#
# HOW TO RUN:
# 1) Keep this file and penguins.csv in the same folder.
# 2) RStudio: Session > Set Working Directory > To Source File Location
# 3) Click Source.
#
# Main models use ONLY the four body measurements, as required by Project 5.
###############################################################################

# 0. Packages and folders ------------------------------------------------------
packages <- c("e1071", "rpart", "rpart.plot", "randomForest")
for (p in packages) { if (!requireNamespace(p, quietly = TRUE)) install.packages(p) }
library(e1071)
library(rpart)
library(rpart.plot)
library(randomForest)
set.seed(123)
dir.create("results", showWarnings = FALSE)
dir.create("results/figures", showWarnings = FALSE, recursive = TRUE)
dir.create("results/tables", showWarnings = FALSE, recursive = TRUE)
if (!file.exists("penguins.csv")) { stop("Put penguins.csv in the same folder and set the Working Directory there.") }

# 1. Import and inspect data ---------------------------------------------------
penguins_raw <- read.csv("penguins.csv", na.strings = c("", "NA"), stringsAsFactors = FALSE)
cat("\n1. DATA INFORMATION\n")
cat("Dimensions:", dim(penguins_raw), "\n")
print(names(penguins_raw))
print(head(penguins_raw))
str(penguins_raw)
print(summary(penguins_raw))
required_cols <- c("species", "island", "bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g", "sex", "year")
missing_cols <- setdiff(required_cols, names(penguins_raw))
if (length(missing_cols) > 0) { stop("Missing CSV columns: ", paste(missing_cols, collapse = ", ")) }
penguins <- penguins_raw[, required_cols]

# 2. Data cleaning -------------------------------------------------------------
cat("\n2. DATA CLEANING\n")
rows_original <- nrow(penguins)
# Remove duplicates and extra spaces.
penguins <- penguins[!duplicated(penguins), ]
rows_after_duplicates <- nrow(penguins)
for (v in c("species", "island", "sex")) {
  penguins[[v]] <- trimws(penguins[[v]])
  penguins[[v]][penguins[[v]] == ""] <- NA
}
body_features <- c("bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g")
for (v in body_features) penguins[[v]] <- as.numeric(penguins[[v]])
# Save missing-value counts before cleaning.
missing_table <- data.frame(Column = names(penguins_raw), Missing_Count = colSums(is.na(penguins_raw)))
write.csv(missing_table, "results/tables/missing_values.csv", row.names = FALSE)
print(missing_table, row.names = FALSE)
# Remove impossible measurements, then rows missing the target or body measures.
bad_rows <- with(penguins, bill_length_mm <= 0 | bill_depth_mm <= 0 | flipper_length_mm <= 0 | body_mass_g <= 0)
bad_rows[is.na(bad_rows)] <- FALSE
penguins <- penguins[!bad_rows, ]
penguins_model <- penguins[complete.cases(penguins[, c("species", body_features)]), ]
penguins_model$species <- factor(penguins_model$species, levels = c("Adelie", "Chinstrap", "Gentoo"))
penguins_model$island <- factor(penguins_model$island)
penguins_model$sex <- factor(penguins_model$sex)
penguins_model <- penguins_model[!is.na(penguins_model$species), ]
cleaning_table <- data.frame(Step = c("Original rows", "Rows after duplicate removal", "Final rows used in main models"),
  Rows = c(rows_original, rows_after_duplicates, nrow(penguins_model)))
write.csv(cleaning_table, "results/tables/cleaning_summary.csv", row.names = FALSE)
cat("Rows before cleaning:", rows_original, "\n")
cat("Rows after cleaning:", nrow(penguins_model), "\n")
cat("Species counts:\n")
print(table(penguins_model$species))
write.csv(penguins_model, "results/tables/penguins_cleaned.csv", row.names = FALSE)

# 3. Feature engineering -------------------------------------------------------
# These features are tested later; the main models still use the four measures.
penguins_model$bill_ratio <- penguins_model$bill_length_mm / penguins_model$bill_depth_mm
penguins_model$bill_area <- penguins_model$bill_length_mm * penguins_model$bill_depth_mm
penguins_model$mass_per_flipper <- penguins_model$body_mass_g / penguins_model$flipper_length_mm
engineered_features <- c("bill_ratio", "bill_area", "mass_per_flipper")
# Save simple descriptive statistics.
summary_table <- data.frame(Variable = body_features, Mean = sapply(penguins_model[, body_features], mean),
  Median = sapply(penguins_model[, body_features], median), SD = sapply(penguins_model[, body_features], sd),
  Minimum = sapply(penguins_model[, body_features], min), Maximum = sapply(penguins_model[, body_features], max))
write.csv(summary_table, "results/tables/summary_statistics.csv", row.names = FALSE)

# 4. Visualization - Lab 4 ------------------------------------------------------
cat("\n4. VISUALIZATION\n")
species_colors <- c(Adelie = "tomato", Chinstrap = "steelblue", Gentoo = "seagreen")
point_colors <- species_colors[as.character(penguins_model$species)]
# Save every graph as PNG and also show it in RStudio's Plots panel.
save_plot <- function(file_name, plot_code, width = 1200, height = 900) {
  png(file.path("results", "figures", file_name), width = width, height = height, res = 150)
  plot_code()
  dev.off()
  plot_code()
}
# Histogram: distribution of each body measurement.
save_plot("01_histograms.png", function() {
  old <- par(no.readonly = TRUE)
  on.exit(par(old))
  par(mfrow = c(2, 2))
  for (v in body_features) {
    hist(penguins_model[[v]], breaks = 15, col = "lightblue", main = paste("Histogram of", v), xlab = v)
  }
})
# Boxplots: compare measurements between species.
save_plot("02_boxplots_by_species.png", function() {
  old <- par(no.readonly = TRUE)
  on.exit(par(old))
  par(mfrow = c(2, 2))
  for (v in body_features) {
    boxplot(penguins_model[[v]] ~ penguins_model$species,
      col = species_colors, main = paste(v, "by Species"), xlab = "Species", ylab = v)
  }
})
# Scatter plots: relationships between pairs of measurements.
save_plot("03_bill_scatter.png", function() {
  plot(penguins_model$bill_length_mm, penguins_model$bill_depth_mm, col = point_colors, pch = 19,
    xlab = "Bill Length (mm)", ylab = "Bill Depth (mm)", main = "Bill Length vs Bill Depth")
  legend("topright", names(species_colors), col = species_colors, pch = 19, bty = "n")
})
save_plot("04_flipper_mass_scatter.png", function() {
  plot(penguins_model$flipper_length_mm, penguins_model$body_mass_g, col = point_colors, pch = 19,
    xlab = "Flipper Length (mm)", ylab = "Body Mass (g)", main = "Flipper Length vs Body Mass")
  legend("topleft", names(species_colors), col = species_colors, pch = 19, bty = "n")
})
# Pairs plot: all four body measurements together.
save_plot("05_pairs_plot.png", function() {
  pairs(penguins_model[, body_features], col = point_colors, pch = 19, main = "Relationships Between Body Measurements")
}, width = 1200, height = 1200)

# 5. Train/test split ----------------------------------------------------------
cat("\n5. TRAIN / TEST SPLIT\n")
# Stratified split keeps the species proportions similar in both sets.
stratified_split <- function(data, train_prop = 0.70, seed = 123) {
  set.seed(seed)
  train_rows <- unlist(lapply(levels(data$species), function(sp) {
    rows <- which(data$species == sp)
    sample(rows, floor(train_prop * length(rows)))
  }))
  train_rows <- sort(train_rows)
  list(train = data[train_rows, , drop = FALSE], test = data[-train_rows, , drop = FALSE])
}
split_data <- stratified_split(penguins_model, 0.70, 123)
train_data <- split_data$train
test_data <- split_data$test
cat("Training rows:", nrow(train_data), "\n")
cat("Testing rows:", nrow(test_data), "\n")
cat("Training species counts:\n")
print(table(train_data$species))
cat("Testing species counts:\n")
print(table(test_data$species))

# All four main models use only these four body measurements.
main_formula <- species ~ bill_length_mm + bill_depth_mm + flipper_length_mm + body_mass_g

# 6. Model evaluation function ------------------------------------------------
# Calculates Accuracy, Kappa, Precision, Recall and F1-score.
evaluate_model <- function(pred, actual) {
  pred <- factor(pred, levels = levels(actual))
  cm <- table(Actual = actual, Predicted = pred)
  n <- sum(cm)
  accuracy <- sum(diag(cm)) / n
  expected <- sum(rowSums(cm) * colSums(cm)) / n^2
  kappa <- if (expected == 1) NA else (accuracy - expected) / (1 - expected)
  precision <- diag(cm) / pmax(colSums(cm), 1)
  recall <- diag(cm) / pmax(rowSums(cm), 1)
  f1 <- ifelse(precision + recall == 0, 0, 2 * precision * recall / (precision + recall))
  list(confusion = cm, accuracy = accuracy, kappa = kappa,
    macro_f1 = mean(f1, na.rm = TRUE), per_class = data.frame(Species = names(precision),
      Precision = as.numeric(precision), Recall = as.numeric(recall),
      F1_Score = as.numeric(f1)))
}

# 7. Four classification models -----------------------------------------------
cat("\n7. CLASSIFICATION MODELS\n")

# Model 1 - Naive Bayes (Lab 7): uses probabilities.
nb_model <- naiveBayes(main_formula, data = train_data)
nb_pred <- predict(nb_model, newdata = test_data)

# Model 2 - Decision Tree (Lab 8): learns decision rules.
dt_model <- rpart(main_formula, data = train_data, method = "class", parms = list(split = "information"), control = rpart.control(minsplit = 1))
dt_pred <- predict(dt_model, newdata = test_data, type = "class")

# Model 3 - SVM (AI-assisted): finds a separating boundary between species.
svm_model <- svm(main_formula, data = train_data, kernel = "radial", scale = TRUE)
svm_pred <- predict(svm_model, newdata = test_data[, body_features, drop = FALSE])

# Model 4 - Random Forest (AI-assisted): combines many decision trees.
rf_model <- randomForest(main_formula, data = train_data, ntree = 500, importance = TRUE)
rf_pred <- predict(rf_model, newdata = test_data)

# 8. Evaluate and compare models -----------------------------------------------
cat("\n8. MODEL EVALUATION\n")
predictions <- list("Naive Bayes" = nb_pred, "Decision Tree" = dt_pred, "SVM" = svm_pred, "Random Forest" = rf_pred)
model_results <- lapply(predictions, evaluate_model, actual = test_data$species)
model_comparison <- data.frame(Model = names(model_results),
  Accuracy = sapply(model_results, function(x) x$accuracy),
  Kappa = sapply(model_results, function(x) x$kappa),
  Macro_F1 = sapply(model_results, function(x) x$macro_f1),
  Errors = sapply(model_results, function(x) sum(x$confusion) - sum(diag(x$confusion))))
model_comparison <- model_comparison[order(-model_comparison$Accuracy), ]
cat("Model comparison:\n")
print(model_comparison, row.names = FALSE, digits = 4)
write.csv(model_comparison, "results/tables/model_comparison.csv", row.names = FALSE)

# Save each model's confusion matrix and per-species metrics.
for (model_name in names(model_results)) {
  cat("\n", model_name, "confusion matrix:\n")
  print(model_results[[model_name]]$confusion)
}
per_class_table <- do.call(rbind, lapply(names(model_results), function(m) { cbind(Model = m, model_results[[m]]$per_class) }))
write.csv(per_class_table, "results/tables/per_class_metrics.csv", row.names = FALSE)

# 9. Model result visualizations -----------------------------------------------
# Decision Tree diagram.
save_plot("06_decision_tree.png", function() { rpart.plot(dt_model, main = "Decision Tree - Penguin Species") })

# Confusion matrices in one 2 x 2 figure.
draw_cm <- function(cm, title) {
  cm <- as.matrix(cm)
  image(1:ncol(cm), 1:nrow(cm), t(cm),
    col = colorRampPalette(c("white", "steelblue"))(30), axes = FALSE, xlab = "Predicted", ylab = "Actual", main = title)
  axis(1, at = 1:ncol(cm), labels = colnames(cm))
  axis(2, at = 1:nrow(cm), labels = rownames(cm), las = 1)
  for (i in 1:nrow(cm)) { for (j in 1:ncol(cm)) text(j, i, cm[i, j]) }
}
save_plot("07_confusion_matrices.png", function() {
  old <- par(no.readonly = TRUE)
  on.exit(par(old))
  par(mfrow = c(2, 2), mar = c(5, 5, 3, 1))
  for (m in names(model_results)) { draw_cm(model_results[[m]]$confusion, m) }
}, width = 1400, height = 1200)

# Accuracy comparison.
save_plot("08_model_accuracy.png", function() {
  old <- par(no.readonly = TRUE)
  on.exit(par(old))
  par(mar = c(8, 4, 3, 1))
  barplot(model_comparison$Accuracy,
    names.arg = model_comparison$Model, col = c("seagreen", "steelblue", "tomato", "purple"),
    ylim = c(0, 1), las = 2, ylab = "Accuracy", main = "Model Accuracy Comparison")
})

# Random Forest variable importance.
save_plot("09_random_forest_importance.png", function() { varImpPlot(rf_model, main = "Random Forest - Variable Importance") })

# 10. Feature impact experiment ------------------------------------------------
cat("\n10. FEATURE IMPACT\n")

# Use the same rows for every feature set so the comparison is fair.
# Rows with missing sex are removed only for this separate experiment.
feature_data <- penguins_model[!is.na(penguins_model$sex), ]
feature_split <- stratified_split(feature_data, 0.70, 456)
feature_train <- feature_split$train
feature_test <- feature_split$test
feature_sets <- list("Four body measurements" = body_features,
  "Bill measurements only" = c("bill_length_mm", "bill_depth_mm"),
  "Flipper and body mass only" = c("flipper_length_mm", "body_mass_g"),
  "Four measurements + sex" = c(body_features, "sex"),
  "Four measurements + engineered features" = c(body_features, engineered_features),
  "Four measurements + island (diagnostic only)" = c(body_features, "island"))
feature_accuracy <- numeric(length(feature_sets))
for (i in seq_along(feature_sets)) {
  selected <- feature_sets[[i]]
  f <- as.formula(paste("species ~", paste(selected, collapse = " + ")))
  feature_model <- randomForest(f, data = feature_train, ntree = 300)
  feature_pred <- predict(feature_model, newdata = feature_test)
  feature_accuracy[i] <- evaluate_model(feature_pred, feature_test$species)$accuracy
}
feature_impact <- data.frame(Feature_Set = names(feature_sets), Accuracy = feature_accuracy)
cat("Feature impact (Random Forest):\n")
print(feature_impact, row.names = FALSE, digits = 4)
write.csv(feature_impact, "results/tables/feature_impact.csv", row.names = FALSE)
save_plot("10_feature_impact.png", function() {
  old <- par(no.readonly = TRUE)
  on.exit(par(old))
  par(mar = c(5, 15, 3, 1))
  barplot(feature_impact$Accuracy,
    names.arg = feature_impact$Feature_Set, horiz = TRUE, las = 1, xlim = c(0, 1),
    col = "steelblue", xlab = "Accuracy", main = "Impact of Different Feature Sets")
}, width = 1500, height = 1000)

# 11. Final summary ------------------------------------------------------------
cat("\n11. FINAL SUMMARY\n")
cat("Best model:", model_comparison$Model[1], "\n")
cat("Best test accuracy:", round(model_comparison$Accuracy[1] * 100, 2), "%\n")
cat("Random Forest OOB error:", round(tail(rf_model$err.rate[, "OOB"], 1) * 100, 2), "%\n")
cat("\nThe four main models used only:\n")
print(body_features)
cat("\nIsland was tested only in the feature-impact experiment. ", "It was not used in the main models because the project asks for ",
  "species prediction from body measurements. Island is strongly ", "associated with species and can act as a shortcut.\n")
cat("\nGraphs: results/figures\n")
cat("Tables: results/tables\n")
cat("\nPROJECT 5 FINISHED SUCCESSFULLY.\n")
###############################################################################
