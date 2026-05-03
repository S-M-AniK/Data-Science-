packages <- c(
  "ggplot2",
  "dplyr",
  "moments",
  "fastDummies",
  "caret",  
  "readr",  
  "e1071"   
)

for (package in packages) {
  if (!require(package, character.only = TRUE)) {
    install.packages(package, dependencies = TRUE)
    library(package, character.only = TRUE)
  }
}
cat("\nAll packages successfully installed and loaded!\n")


# Direct download link to your Google Drive file
url <- "https://drive.google.com/uc?export=download&id=19w2jIP6OQAhw5SKr-l9pWPR7wpi_akCX"

download.file(url, destfile = "diabetes_data.csv", mode = "wb")

# Load into R

data <- read_csv("diabetes_data.csv", na = c("", "NA"))


# Show first rows
head(data)

# number of rows
nrow(data)

# number of columns
ncol(data)

paste("Rows =", nrow(data), "Columns =", ncol(data))

str(data)

summary(data)

#Separate numeric columns
numeric_data <- data[, sapply(data, is.numeric)]
summary(numeric_data)

#Standard deviation
sapply(numeric_data, sd)

#Mode function (simple)
get_mode <- function(x) {
  ux <- unique(x)
  ux[which.max(tabulate(match(x, ux)))]
}

sapply(numeric_data, get_mode)



#Identify categorical vs numerical features
# numerical
numerical_features <- names(data)[sapply(data, is.numeric)]
numerical_features

# categorical
categorical_features <- names(data)[sapply(data, is.character)]
categorical_features



#Histograms (numeric columns)

hist(data$age, main="Age Distribution", xlab="Age", col="lightblue")
hist(data$bmi, main="BMI Distribution", xlab="BMI", col="lightgreen")
hist(data$blood_glucose_level, main="Glucose Distribution", xlab="Glucose", col="lightpink")

#Boxplots (numeric columns)
boxplot(data$age, main="Boxplot of Age", col="orange")
boxplot(data$bmi, main="Boxplot of BMI", col="yellow")
boxplot(data$blood_glucose_level, main="Boxplot of Glucose", col="cyan")
boxplot(age ~ diabetes, data = data,main="Boxplot age by diabetes status ", col="yellow")

#C. Bar Charts (categorical columns)
barplot(table(data$gender), main="Gender Count", col="purple")
barplot(table(data$smoking_history), main="Smoking History", col="brown")
barplot(table(data$diabetes), main="Diabetes Count", col="red")

#Frequency of categorical variables
table(data$gender)
table(data$smoking_history)
table(data$diabetes)


#BIVARIATE ANALYSIS
#A. Correlation Matrix + Heatmap
numeric_cols <- data[, sapply(data, is.numeric)]
cor_matrix <- cor(numeric_cols)

heatmap(cor_matrix, main="Correlation Heatmap")

#C. Boxplots (categorical vs numeric)
boxplot(bmi ~ gender, data=data, main="BMI by Gender", col=c("pink","lightblue"))
boxplot(blood_glucose_level ~ smoking_history, data=data,
        main="Glucose by Smoking History", las=2, col="orange")
boxplot(age ~ diabetes, data=data, main="Age by Diabetes", col=c("lightgreen","red"))

#Identify Patterns, Skewness, Outliers
skewness(data$age)
skewness(data$bmi)
skewness(data$blood_glucose_level)


#Part C: Data Preprocessing 

dataset <- data 

for(col in names(dataset)) {
  if (is.character(dataset[[col]]) || is.factor(dataset[[col]])) {
    dataset[[col]][dataset[[col]] %in% c("NaN", "nan", "NAN", "Unknown")] <- NA
  }
}

cat("\nMissing values in each column (after 'NaN' string conversion):\n")
print(colSums(is.na(dataset)))


# Fix missing values, Mode function
mode_value <- function(x) {
  ux <- unique(x[!is.na(x)])
  if (length(ux) == 0) return(NA)
  ux[which.max(tabulate(match(x, ux)))]
}

# Impute 'smoking_history' missing values 
if (sum(is.na(dataset$smoking_history)) > 0) {
  mode_sh <- mode_value(dataset$smoking_history)
  dataset$smoking_history[is.na(dataset$smoking_history)] <- mode_sh
  cat(paste("Imputed 'smoking_history' missing values with Mode:", mode_sh, "\n"))
}

# Check again
cat("\nMissing values after imputation:\n")
print(colSums(is.na(dataset)))




#  2. Handling Outliers (Capping using IQR method) 

numeric_cols <- c("age", "bmi", "HbA1c_level", "blood_glucose_level")

cat("\nOutlier Handling (Capping):\n")
for (col in numeric_cols) {
  Q1 <- quantile(dataset[[col]], 0.25, na.rm = TRUE)
  Q3 <- quantile(dataset[[col]], 0.75, na.rm = TRUE)
  IQR <- Q3 - Q1
  lower <- Q1 - 1.5 * IQR
  upper <- Q3 + 1.5 * IQR
  
  # Capping outliers
  outliers_removed_count <- sum(dataset[[col]] < lower | dataset[[col]] > upper)
  dataset[[col]] <- ifelse(dataset[[col]] < lower, lower, dataset[[col]])
  dataset[[col]] <- ifelse(dataset[[col]] > upper, upper, dataset[[col]])
  cat(paste("Capped outliers in", col, ":", outliers_removed_count, "\n"))
}



#  3. Data Conversion (Label Encoding)

dataset$gender <- as.numeric(factor(dataset$gender))
dataset$smoking_history <- as.numeric(factor(dataset$smoking_history))
cat("Converted Gender (1-3) and Smoking History (1-5) to numeric factors.\n")
str(dataset)


# 4. Data Transformation 

cat("\nChecking and fixing Skewness:\n")
for (col in numeric_cols) {
  skew_val <- e1071::skewness(dataset[[col]], na.rm = TRUE)
  
  if (abs(skew_val) > 1) {
    dataset[[col]] <- log(dataset[[col]] + 1)
    cat(paste("Applied log transformation to", col, "(Original Skew:", round(skew_val, 4), ")\n"))
  }
}

preproc <- preProcess(dataset[, numeric_cols], method = "range")

dataset[, numeric_cols] <- predict(preproc, dataset[, numeric_cols])

cat("\nNormalized numeric features using Min-Max Scaling (scaled to 0-1).\n")
print(head(dataset[, numeric_cols]))

str(dataset)

#  5. Feature Selection 

correlations <- cor(dataset[, -which(names(dataset) == "diabetes")],
                    dataset$diabetes)

feature_names <- names(dataset[, -which(names(dataset) == "diabetes")])

cor_df <- data.frame(
  Feature = feature_names,
  Correlation = as.numeric(correlations)
)
cor_df <- cor_df[order(abs(cor_df$Correlation), decreasing = TRUE), ]

cat("\nCorrelation with 'diabetes' target variable:\n")
print(cor_df)
selected_features <- cor_df$Feature[abs(cor_df$Correlation) > 0.05]

final_dataset <- dataset[, c(selected_features, "diabetes")]

cat("\nSelected Features (Retained because |Correlation| > 0.05):\n")
print(selected_features)


cat("\nFinal dataset dimensions (Ready for ML):\n")
print(dim(final_dataset))
cat("\nFirst few rows of the final processed dataset:\n")
print(head(final_dataset))