                                             # A. DATA COLLECTION


# ---------- SHORT DESCRIPTION ----------
# Dataset: Diabetes Prediction Dataset
# Source: Kaggle (original), accessed via Google Drive for automatic loading
# Link: https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset
# Description:
# This dataset contains demographic and medical features such as age, BMI,
# HbA1c level, blood glucose level, gender, and smoking history
# to predict diabetes status.



# Required packages (for EDA, preprocessing, and modeling)
packages <- c(
  "ggplot2",
  "dplyr",
  "moments",
  "fastDummies",
  "caret",
  "readr",
  "e1071",
  "glmnet",
  "Metrics"
)

# Install any missing packages and load all
for (pkg in packages) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}
cat("All packages for EDA, preprocessing, and modeling are loaded successfully!\n")


# Automatic data import (no local paths)
url <- "https://drive.google.com/uc?export=download&id=19w2jIP6OQAhw5SKr-l9pWPR7wpi_akCX"
data <- read_csv(url, na = c("", "NA", "NaN", "Unknown"))

head(data)






                                        # B. DATA UNDERSTANDING & EXPLORATION 


# Dataset shape
cat("Rows:", nrow(data), "Columns:", ncol(data), "\n")


# Structure and summary
str(data)
summary(data)


# Identify feature types
numerical_features <- names(data)[sapply(data, is.numeric)]
categorical_features <- names(data)[sapply(data, is.character)]

numerical_features
categorical_features


# Summary statistics
summary(data[, numerical_features])
sapply(data[, numerical_features], sd, na.rm = TRUE)
sapply(data[, numerical_features], skewness, na.rm = TRUE)



# ---------- Visualizations ----------

# Histograms
hist(data$age, col="lightblue", main="Age Distribution", xlab="Age")
hist(data$bmi, col="lightgreen", main="BMI Distribution", xlab="BMI")
hist(data$blood_glucose_level, col="lightpink",
     main="Blood Glucose Distribution", xlab="Glucose Level")


# Boxplots
boxplot(data$age, main="Age Boxplot", col="orange")
boxplot(data$bmi, main="BMI Boxplot", col="yellow")
boxplot(data$blood_glucose_level, main="Glucose Boxplot", col="cyan")
boxplot(age ~ diabetes, data=data,
        main="Age vs Diabetes", col=c("lightgreen","red"))


# Bar plots
barplot(table(data$gender), main="Gender Distribution", col="purple")
barplot(table(data$smoking_history), main="Smoking History", col="brown")
barplot(table(data$diabetes), main="Diabetes Count", col="red")


# Scatter plot
plot(data$bmi, data$blood_glucose_level,
     main="BMI vs Blood Glucose Level",
     xlab="BMI", ylab="Blood Glucose Level",
     col="blue", pch=16)


# Correlation heatmap
cor_matrix <- cor(data[, numerical_features], use="complete.obs")
heatmap(cor_matrix, main="Correlation Heatmap")


# Missing values
colSums(is.na(data))






                                                # C. DATA PREPROCESSING

dataset <- data


# Missing Value Handling
mode_value <- function(x) {
  ux <- unique(x[!is.na(x)])
  ux[which.max(tabulate(match(x, ux)))]
}

for (col in names(dataset)) {
  if (is.numeric(dataset[[col]])) {
    dataset[[col]][is.na(dataset[[col]])] <- median(dataset[[col]], na.rm = TRUE)
  } else {
    dataset[[col]][is.na(dataset[[col]])] <- mode_value(dataset[[col]])
  }
}
colSums(is.na(dataset))



# Outlier Handling (IQR Capping) - exclude target variable
num_features_no_target <- setdiff(numerical_features, "diabetes")
for (col in num_features_no_target) {
  Q1 <- quantile(dataset[[col]], 0.25)
  Q3 <- quantile(dataset[[col]], 0.75)
  IQR <- Q3 - Q1
  
  lower <- Q1 - 1.5 * IQR
  upper <- Q3 + 1.5 * IQR
  
  dataset[[col]] <- ifelse(dataset[[col]] < lower, lower, dataset[[col]])
  dataset[[col]] <- ifelse(dataset[[col]] > upper, upper, dataset[[col]])
}



# ---------- Feature Engineering ----------

# Age groups (real-world meaningful)
dataset$age_group <- cut(
  dataset$age,
  breaks = c(0, 18, 35, 55, 100),
  labels = c("Young", "Adult", "Middle", "Senior")
)


# High BMI indicator
dataset$high_bmi <- ifelse(dataset$bmi > median(dataset$bmi), 1, 0)


# Automatic Categorical Encoding
dataset <- fastDummies::dummy_cols(
  dataset,
  select_columns = c(categorical_features, "age_group"),
  remove_first_dummy = TRUE,
  remove_selected_columns = TRUE
)


# Skewness Reduction (exclude target)
for (col in num_features_no_target) {
  skew_val <- skewness(dataset[[col]], na.rm = TRUE)
  if (!is.na(skew_val) && abs(skew_val) > 1) {
    dataset[[col]] <- log(dataset[[col]] + 1)
  }
}


# Normalization (exclude target variable)
preproc <- preProcess(dataset[, num_features_no_target], method = "range")
dataset[, num_features_no_target] <- predict(preproc, dataset[, num_features_no_target])



# ---------- FEATURE SELECTION ----------

# 1. Prepare a copy of raw numeric data for correlation
raw_numeric_features <- names(data)[sapply(data, is.numeric)]
raw_numeric_features <- setdiff(raw_numeric_features, "diabetes")  # exclude target


# Create raw_data copy
raw_data <- data[, c(raw_numeric_features, "diabetes")]


# Convert target to numeric (0/1)
raw_data$diabetes <- as.numeric(factor(raw_data$diabetes)) - 1


# 2. Compute correlations with target safely
correlations <- sapply(
  raw_data[, raw_numeric_features],
  function(x) {
    # Only compute if column has variation
    if (sd(x, na.rm = TRUE) == 0) return(NA)
    cor(x, raw_data$diabetes, use = "complete.obs")
  }
)


# 3. Create a correlation dataframe
cor_df <- data.frame(
  Feature = names(correlations),
  Correlation = as.numeric(correlations)
)


# Sort by absolute correlation
cor_df <- cor_df[order(abs(cor_df$Correlation), decreasing = TRUE), ]
print(cor_df)


# 4. Select features with correlation > 0.05 (ignore NAs)
selected_features <- cor_df$Feature[!is.na(cor_df$Correlation) & abs(cor_df$Correlation) > 0.05]


# 5. Build final dataset for modeling (use fully preprocessed dataset)
# Make sure selected features exist in dataset
available_features <- intersect(selected_features, names(dataset))
final_dataset <- dataset[, c(available_features, "diabetes")]

cat("\nFinal dataset ready for machine learning:\n")
print(dim(final_dataset))
head(final_dataset)






                                                  # D. MODELING

# ---------- Data Preparation ----------

# Separate features and target
X <- final_dataset[, setdiff(names(final_dataset), "diabetes")]
y <- final_dataset$diabetes  # Target is numeric (0/1)


# Check class distribution
cat("\nClass distribution in target variable:\n")
print(table(y))
cat("Proportion of diabetes cases:", mean(y), "\n")


# Split into train/test (70:30) using simple random sampling
set.seed(123)
train_index <- sample(1:nrow(X), size = floor(0.7 * nrow(X)), replace = FALSE)

X_train <- X[train_index, ]
X_test  <- X[-train_index, ]
y_train <- y[train_index]
y_test  <- y[-train_index]


# Check train/test distribution
cat("\nTraining set - Class 0:", sum(y_train == 0), "Class 1:", sum(y_train == 1), 
    "Proportion 1:", round(mean(y_train == 1), 4), "\n")
cat("Test set - Class 0:", sum(y_test == 0), "Class 1:", sum(y_test == 1), 
    "Proportion 1:", round(mean(y_test == 1), 4), "\n")


# Combine X_train and y_train for models
train_data <- data.frame(X_train, diabetes = y_train)


# ---------- MODEL 1: LINEAR REGRESSION ----------
cat("\n--- Training Linear Regression Model ---\n")
lm_model <- lm(diabetes ~ ., data = train_data)
lm_pred <- predict(lm_model, X_test)


# ---------- MODEL 2: LOGISTIC REGRESSION ----------
cat("\n--- Training Logistic Regression Model ---\n")
logit_model <- glm(diabetes ~ ., data = train_data, family = binomial())
logit_pred <- predict(logit_model, X_test, type = "response")






                                        # E. MODEL EVALUATION & INTERPRETATION

# Custom R² function for continuous predictions
R2_Score <- function(pred, actual) {
  ss_res <- sum((actual - pred)^2)
  ss_tot <- sum((actual - mean(actual))^2)
  if (abs(ss_tot) < 1e-10) return(NA)
  1 - ss_res/ss_tot
}


# Clip predictions to [0,1] range for probability interpretation
lm_pred_clipped <- pmax(pmin(lm_pred, 1), 0)



#LINEAR REGRESSION EVALUATION:

cat("\n=== LINEAR REGRESSION EVALUATION ===\n")
rmse_lm <- sqrt(mean((y_test - lm_pred_clipped)^2))
mae_lm  <- mean(abs(y_test - lm_pred_clipped))
r2_lm   <- R2_Score(lm_pred_clipped, y_test)

cat("RMSE:", round(rmse_lm, 4), "\n")
cat("MAE :", round(mae_lm, 4), "\n")
cat("R²  :", round(r2_lm, 4), "\n")



#LOGISTIC REGRESSION EVALUATION:

cat("\n=== LOGISTIC REGRESSION EVALUATION ===\n")
rmse_logit <- sqrt(mean((y_test - logit_pred)^2))
mae_logit  <- mean(abs(y_test - logit_pred))
r2_logit   <- R2_Score(logit_pred, y_test)

cat("RMSE:", round(rmse_logit, 4), "\n")
cat("MAE :", round(mae_logit, 4), "\n")
cat("R²  :", round(r2_logit, 4), "\n")



#MODEL COMPARISON:

cat("\n=== MODEL COMPARISON ===\n")
cat("Linear Regression  RMSE:", round(rmse_lm, 4), " MAE:", round(mae_lm, 4), " R²:", round(r2_lm, 4), "\n")
cat("Logistic Regression RMSE:", round(rmse_logit, 4), " MAE:", round(mae_logit, 4), " R²:", round(r2_logit, 4), "\n")

if (rmse_logit < rmse_lm) {
  cat("Logistic Regression has lower RMSE (better fit).\n")
} else {
  cat("Linear Regression has lower RMSE (better fit).\n")
}



#VISUALIZATIONS:

# Plot 1: Actual vs Predicted (Both Models)
par(mfrow = c(1, 2))


# Linear Regression Plot
plot(y_test, lm_pred_clipped,
     main = "Linear Regression: Actual vs Predicted",
     xlab = "Actual Diabetes (0/1)",
     ylab = "Predicted Probability",
     col = ifelse(y_test == 0, "blue", "red"),
     pch = 16, cex = 0.7)
abline(a = 0, b = 1, col = "black", lwd = 2, lty = 2)
grid()


# Logistic Regression Plot
plot(y_test, logit_pred,
     main = "Logistic Regression: Actual vs Predicted",
     xlab = "Actual Diabetes (0/1)",
     ylab = "Predicted Probability",
     col = ifelse(y_test == 0, "blue", "red"),
     pch = 16, cex = 0.7)
abline(a = 0, b = 1, col = "black", lwd = 2, lty = 2)
grid()

par(mfrow = c(1, 1))


# Plot 2: Model Comparison
pred_comparison <- data.frame(
  Actual = y_test,
  Linear = lm_pred_clipped,
  Logistic = logit_pred
)


# Melt for plotting
library(reshape2)
pred_melted <- melt(pred_comparison, id.vars = "Actual", 
                    variable.name = "Model", value.name = "Prediction")

ggplot(pred_melted, aes(x = Actual, y = Prediction, color = Model)) +
  geom_point(alpha = 0.3, size = 0.5) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "black") +
  facet_wrap(~ Model, ncol = 2) +
  labs(title = "Model Comparison: Actual vs Predicted",
       x = "Actual Diabetes (0/1)",
       y = "Predicted Probability") +
  theme_minimal() +
  theme(legend.position = "bottom")






# ------------------- INTERPRETATION NOTES -------------------
cat("\n=== INTERPRETATION ===\n")
cat("1. Regression Metrics (RMSE, MAE, R²):\n")
cat("   - Lower RMSE/MAE indicates better prediction accuracy\n")
cat("   - Higher R² indicates better variance explanation\n")
cat("   - Both models predict probabilities between 0 and 1\n\n")

cat("2. Model Comparison:\n")
cat("   - Linear Regression: Simple, interpretable coefficients\n")
cat("   - Logistic Regression: More appropriate for binary outcomes\n")
cat("   - Logistic typically better for probability predictions\n\n")
