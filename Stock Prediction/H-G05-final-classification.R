
                                               # A. DATA COLLECTION


# Dataset: Stroke Prediction Dataset
# Domain: Health
# Source: Kaggle
# Link: https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset
# Description:This dataset contains demographic and medical attributes used to predict the occurrence of stroke. 
        #It supports binary classification by identifying individuals at risk based on health indicators.


packages <- c(
  "dplyr",
  "ggplot2",
  "caret",
  "readr",
  "fastDummies",
  "moments",
  "e1071",
  "rpart",
  "rpart.plot"
)

for (p in packages) {
  if (!require(p, character.only = TRUE)) {
    install.packages(p, dependencies = TRUE)
    library(p, character.only = TRUE)
  }
}

cat("All packages loaded successfully\n")

# data import
url <- "https://drive.google.com/uc?export=download&id=1OZ17ZzjTk7AwEeMGvHanUVUrbYawL4z1"
download.file(url, destfile = "stroke.csv", mode = "wb")

data <- read_csv("stroke.csv", na = c("", "NA", "N/A"))

cat("Dataset loaded successfully\n")
cat("Rows:", nrow(data),
    "Columns:", ncol(data), "\n")



                                          # B. DATA UNDERSTANDING & EXPLORATION


# Display data
head(data, 10)
str(data)
summary(data)

# Identify feature types
numeric_cols <- names(data)[sapply(data, is.numeric)]
categorical_cols <- names(data)[sapply(data, is.character)]

cat("Numeric Features:\n")
print(numeric_cols)

cat("Categorical Features:\n")
print(categorical_cols)

# Histograms
hist(data$age, col="lightblue", main="Age Distribution")
hist(data$avg_glucose_level, col="lightgreen", main="Glucose Distribution")
hist(data$bmi, col="pink", main="BMI Distribution")

# Boxplots
boxplot(data$age, main="Age Boxplot")
boxplot(data$avg_glucose_level, main="Glucose Boxplot")
boxplot(data$bmi, main="BMI Boxplot")

# Bar charts
barplot(table(data$gender), main="Gender", col="purple")
barplot(table(data$ever_married), main="Ever Married", col="brown")
barplot(table(data$work_type), main="Work Type", col="blue", las=2)
barplot(table(data$Residence_type), main="Residence Type", col="orange")
barplot(table(data$smoking_status), main="Smoking Status", col="red", las=2)
barplot(table(data$stroke), main="Stroke", col="darkgreen")

# Missing values
missing_count <- colSums(is.na(data))
cat("Missing values per column:\n")
print(missing_count)


# Correlation heatmap
cor_matrix <- cor(data[numeric_cols], use = "complete.obs")
heatmap(cor_matrix, main = "Correlation Heatmap")



                                               
  

                                                  # C. DATA PREPROCESSING



# Update columns
numeric_cols <- names(data)[sapply(data, is.numeric)]
categorical_cols <- names(data)[sapply(data, is.character)]

# Handle missing numeric values
for (col in numeric_cols) {
  data[[col]][is.na(data[[col]])] <- median(data[[col]], na.rm = TRUE)
}

# Handle missing categorical values (mode)
mode_func <- function(x) {
  ux <- unique(x)
  ux[which.max(tabulate(match(x, ux)))]
}

for (col in categorical_cols) {
  data[[col]][is.na(data[[col]])] <- mode_func(data[[col]])
}
head(data)

# Encode categorical variables
data_encoded <- dummy_cols(
  data,
  select_columns = categorical_cols,
  remove_first_dummy = TRUE,
  remove_selected_columns = TRUE
)

# Fix skewness
numeric_cols <- names(data_encoded)[sapply(data_encoded, is.numeric)]
for (col in numeric_cols) {
  if (abs(skewness(data_encoded[[col]])) > 1) {
    data_encoded[[col]] <- log1p(data_encoded[[col]])
  }
}

# Normalize
preproc <- preProcess(data_encoded[, numeric_cols], method = "center")
data_encoded[, numeric_cols] <- predict(preproc, data_encoded[, numeric_cols])
cat("Preprocessing complete\n")

print(data_encoded)


# feature engineering 

data_fe <- data

# Drop ID column
if ("id" %in% names(data_fe)) {
  data_fe$id <- NULL
}

# Age Group
data_fe$Age_Group <- cut(
  data_fe$age,
  breaks = c(0, 30, 50, 70, 120),
  labels = c("Young", "Adult", "Senior", "Elderly"),
  include.lowest = TRUE
)

# High Glucose Indicator
data_fe$High_Glucose <- ifelse(data_fe$avg_glucose_level > 140, 1, 0)

# Obesity Indicator
data_fe$Obese <- ifelse(data_fe$bmi >= 30, 1, 0)

# Health Risk Score
data_fe$Health_Risk_Score <-
  (data_fe$age * 0.3) +
  (data_fe$avg_glucose_level * 0.4) +
  (data_fe$bmi * 0.3)

data_fe$High_Glucose <- as.factor(data_fe$High_Glucose)
data_fe$Obese <- as.factor(data_fe$Obese)

# TARGET VARIABLE FIX
data_fe$stroke <- ifelse(data_fe$stroke == 1, "Yes", "No")
data_fe$stroke <- as.factor(data_fe$stroke)

# REMOVE RAW VARIABLES
drop_cols <- c("age", "bmi", "avg_glucose_level")
data_fe <- data_fe[, !(names(data_fe) %in% drop_cols)]

# SEPARATE TARGET
y <- data_fe$stroke
data_fe$stroke <- NULL


# ENCODE CATEGORICAL FEATURES
categorical_cols <- names(data_fe)[sapply(data_fe, is.character)]

final_data <- dummy_cols(
  data_fe,
  select_columns = categorical_cols,
  remove_first_dummy = TRUE,
  remove_selected_columns = TRUE
)

# Add target back
final_data$stroke <- y





                                    # D. MODELING (DECISION TREE – CLASSIFICATION)



# Combine features and target for caret
final_data <- data_fe
final_data$stroke <- y

# Set seed for reproducibility
set.seed(23)

# Create Training and Testing Sets (80% Train, 20% Test)
trainIndex <- createDataPartition(final_data$stroke, p = 0.8, list = FALSE)
train_set <- final_data[trainIndex, ]
test_set  <- final_data[-trainIndex, ]


# Define training control 
# Note: Using down-sampling to handle the highly imbalanced 'stroke' class
train_control <- trainControl(
  method = "cv",
  number = 5,
  sampling = "down"
)

model_dt <- train(
  stroke ~ .,
  data = train_set,
  method = "rpart",
  trControl = train_control,
  tuneLength = 10
)

# Print Model Summary
cat("Decision Tree model trained successfully\n")
print(model_dt)

# Decision Tree Visualization
rpart.plot(
  model_dt$finalModel,
  main = "Decision Tree for Stroke Prediction",
  type = 2,
  extra = 104,
  fallen.leaves = TRUE
)



# E. MODEL EVALUATION & INTERPRETATION

# Generate Predictions
dt_predictions <- predict(model_dt, newdata = test_set)


# 1. Confusion Matrix
conf_matrix <- confusionMatrix(
  dt_predictions,
  test_set$stroke,
  positive = "Yes"
)

print(conf_matrix)


# 2. Accuracy
accuracy_val  <- conf_matrix$overall["Accuracy"]
precision_val <- conf_matrix$byClass["Precision"]
recall_val    <- conf_matrix$byClass["Recall"]

f1_score_val <- 2 * (precision_val * recall_val) /
  (precision_val + recall_val)

cat("Accuracy:", round(accuracy_val, 4), "\n")
cat("Precision:", round(precision_val, 4), "\n")
cat("Recall:", round(recall_val, 4), "\n")
cat("F1-score:", round(f1_score_val, 4), "\n")



