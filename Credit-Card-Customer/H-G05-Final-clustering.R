
# DATASET 2: CREDIT CARD CUSTOMERS
# Domain: Finance
# Source: Kaggle
# Link: https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers
# Description: Contains demographic, account activity, and spending
# behavior details for credit card customers.

# Required Packages
# List of required packages
packages <- c( "ggplot2","dplyr","moments","fastDummies","caret","readr","e1071","cluster","factoextra"
)

installed_packages <- rownames(installed.packages())

for (pkg in packages) {
  if (!(pkg %in% installed_packages)) {
    install.packages(pkg, dependencies = TRUE)
  }
  library(pkg, character.only = TRUE)
}

cat("\nAll packages successfully installed and loaded!\n")


# A. DATA COLLECTION
# Kaggle direct download requires authentication.
# Dataset is re-hosted via Google Drive 

url <- "https://drive.google.com/uc?export=download&id=1i-PpkU-FilHLZGlSQHV_p0iKMqY-QE6r"
download.file(url, destfile = "credit_card_customers.csv", mode = "wb")

# Read dataset
data <- read_csv("credit_card_customers.csv", na = c("", "NA"))
data[data == "Unknown"] <- NA

cat("Data successfully loaded . Rows:", nrow(data), "Columns:", ncol(data), "\n\n")


# B. DATA UNDERSTANDING & EXPLORATION

head(data,10)
cat("\nRows:", nrow(data), "Columns:", ncol(data), "\n")
str(data)
summary(data)

# NUMERICAL & CATEGORICAL FEATURES
numeric_features <- names(data)[sapply(data, is.numeric)]
categorical_features <- names(data)[sapply(data, function(x) is.factor(x) | is.character(x))]

cat("Numerical Features:\n")
print(numeric_features)
cat("Categorical Features:\n")
print(categorical_features)



# HISTOGRAMS (numeric columns)
hist(data$Customer_Age,main="Customer Age Distribution",xlab="Age",col="lightblue")
hist(data$Credit_Limit, main="Credit Limit Distribution", xlab="Credit Limit", col="lightgreen")
hist(data$Avg_Utilization_Ratio, main="Utilization Ratio Distribution",  xlab="Utilization Ratio", col="lightpink")

# BOXPLOTS (numeric columns)
boxplot(data$Customer_Age,main="Boxplot of Customer Age", col="orange")
boxplot(data$Credit_Limit, main="Boxplot of Credit Limit", col="yellow")
boxplot(data$Avg_Utilization_Ratio, main="Boxplot of Utilization Ratio", col="cyan")

# Example: Boxplot Age by Gender (numeric vs categorical)
boxplot(Customer_Age ~ Gender,  data = data, main="Age by Gender", col="lightyellow")

# BAR CHARTS (categorical columns)
barplot(table(data$Gender),  main="Gender Count", col="purple")
barplot(table(data$Education_Level),main="Education Level Count",col="brown")
barplot(table(data$Marital_Status),  main="Marital Status Count", col="red")

# 4. MISSING VALUES REPORT
cat("Missing Values in Each Column:\n")
missing_info <- colSums(is.na(data))
print(missing_info)

# Percentage of missing values
missing_percent <- round((missing_info / nrow(data)) * 100, 2)
cat("Missing Value Percentage:\n")
print(missing_percent)


# OUTLIER DETECTION (IQR METHOD) FOR NUMERICAL FEATURES
cat("OUTLIER DETECTION USING IQR:\n")

numeric_features <- names(data)[sapply(data, is.numeric)]
detect_outliers <- function(x) {
  Q1 <- quantile(x, 0.25, na.rm = TRUE)
  Q3 <- quantile(x, 0.75, na.rm = TRUE)
  IQR_value <- Q3 - Q1
  lower <- Q1 - 1.5 * IQR_value
  upper <- Q3 + 1.5 * IQR_value
  sum(x < lower | x > upper, na.rm = TRUE)
}

outlier_counts <- sapply(data[numeric_features], detect_outliers)

cat("Number of Outliers in Each Numeric Feature:\n")
print(outlier_counts)


# heatmap
numeric_data <- data[sapply(data, is.numeric)]

cor_matrix <- cor(numeric_data, use = "complete.obs")
heatmap(cor_matrix, main = "Correlation Heatmap")
print(cor_matrix)



# C. DATA PREPROCESSING
# Detect numeric and categorical columns
numeric_cols <- names(data)[sapply(data, is.numeric)]
categorical_cols <- names(data)[sapply(data, function(x) is.character(x) | is.factor(x))]

# 1. HANDLE MISSING VALUES
# Numeric missing value replace with median
for (col in numeric_cols) {
  data[[col]][is.na(data[[col]])] <- median(data[[col]], na.rm = TRUE)
}

# Categorical missing value replace with mode
mode_func <- function(x) {
  ux <- na.omit(unique(x))
  ux[which.max(tabulate(match(x, ux)))]
}

for (col in categorical_cols) {
  data[[col]][is.na(data[[col]])] <- mode_func(data[[col]])
}

missing_after_handling <- colSums(is.na(data))
print(missing_after_handling)


# 2. HANDLE OUTLIERS (IQR METHOD)

outlier_count <- c()   # store number of capped outliers per column
for (col in numeric_cols) {
  Q1 <- quantile(data[[col]], 0.25, na.rm = TRUE)
  Q3 <- quantile(data[[col]], 0.75, na.rm = TRUE)
  IQR_value <- Q3 - Q1
  
  lower <- Q1 - 1.5 * IQR_value
  upper <- Q3 + 1.5 * IQR_value
  
  # Count outliers before capping
  outlier_before <- sum(data[[col]] < lower | data[[col]] > upper, na.rm = TRUE)
  outlier_count[col] <- outlier_before
  
  # Cap outliers
  data[[col]][data[[col]] < lower] <- lower
  data[[col]][data[[col]] > upper] <- upper
}

print(outlier_count)

# 3. ENCODE CATEGORICAL VARIABLES (One-Hot Encoding)
data_encoded <- fastDummies::dummy_cols(
  data,
  select_columns = categorical_cols,
  remove_first_dummy = TRUE,
  remove_selected_columns = TRUE
)

print(data_encoded)

numeric_cols <- names(data_encoded)[sapply(data_encoded, is.numeric)]

# 4. FIX SKEWNESS USING LOG TRANSFORMATION
for (col in numeric_cols) {
  skew_val <- skewness(data_encoded[[col]], na.rm = TRUE)
  if (abs(skew_val) > 1) {
    data_encoded[[col]] <- log1p(data_encoded[[col]])
  }
}

cat("Skewness reduced.\n")


# Remove CLIENTNUM from numeric columns(Normalization)
numeric_cols <- names(data_encoded)[sapply(data_encoded, is.numeric)]
numeric_cols <- setdiff(numeric_cols, "CLIENTNUM")  
preproc <- caret::preProcess(data_encoded[, numeric_cols], method = "range")
data_encoded[, numeric_cols] <- predict(preproc, data_encoded[, numeric_cols])
data_final <- data_encoded

cat("Normalization complete.\n")
print(head(data_final))


# D. FEATURE ENGINEERING
# DROP REDUNDANT COLUMNS
cols_to_drop <- c(
  "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1",
  "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2"
)
data_final <- data_final[, !(names(data_final) %in% cols_to_drop)]

# CREATE RATIO-BASED FEATURES
data_final$Avg_Trans_Amt <- data$Total_Trans_Amt / data$Total_Trans_Ct

# Transaction Frequency (Activity relative to tenure)
data_final$Trans_Ct_per_Month <- data$Total_Trans_Ct / data$Months_on_book

# Contact Intensity (Proactive communication vs relationship size)
data_final$Contact_Intensity <- data$Contacts_Count_12_mon / (data$Total_Relationship_Count + 1)

data_final$Revolving_Bal_Ratio <- data$Total_Revolving_Bal / data$Credit_Limit

# BINNING FEATURES(Age Binning)
data_final$Age_Group <- cut(data$Customer_Age, 
                            breaks=c(0, 30, 45, 60, 100), 
                            labels=c("Young", "Adult", "Senior", "Elderly"))

# RE-ENCODE NEW CATEGORICAL FEATURES
data_final <- fastDummies::dummy_cols(
  data_final,
  select_columns = "Age_Group",
  remove_first_dummy = TRUE,
  remove_selected_columns = TRUE
)

cat("Feature engineering complete. New columns added.\n")
print(head(data_final))


# D. MODELING: CLUSTERING (K-Means)
#1Select ONLY Credit & Account Features

credit_features <- c("Credit_Limit", "Total_Revolving_Bal", 
                     "Avg_Open_To_Buy", "Avg_Utilization_Ratio", 
                     "Months_on_book")

# Subset the data
km_credit_data <- data_final[, credit_features]
km_credit_scaled <- scale(km_credit_data)

# 2Find the Elbow
set.seed(123)
fviz_nbclust(km_credit_scaled, kmeans, method = "wss") +
  labs(title = "Elbow Plot for Credit Features")

# 3 Run K-Means Using 3 clusters often works best for Credit data
# a. Casual Users, b. Balance Carriers, c. High-Limit/Premium
k_val <- 3 
credit_km <- kmeans(km_credit_scaled, centers = k_val, nstart = 25)

#4 Assign and Print
data_final$Credit_Segment <- as.factor(credit_km$cluster)

cat("\n--- CREDIT SEGMENT SAMPLES ---\n")
print(head(data_final[, c("CLIENTNUM", "Credit_Limit", "Credit_Segment")], 10))

# 5 Visualize
fviz_cluster(credit_km, data = km_credit_scaled,
             geom = "point", 
             main = "Credit & Account Segments")

# E. MODEL EVALUATION & INTERPRETATION
cat("\n Evaluating Clustering using Silhouette Score...\n")

# distance matrix
dist_matrix <- dist(km_credit_scaled)

#silhouette values
silhouette_vals <- silhouette(credit_km$cluster, dist_matrix)

# Average silhouette score
avg_silhouette <- mean(silhouette_vals[, 3])

cat("Average Silhouette Score:", round(avg_silhouette, 3), "\n")

# Silhouette plot
fviz_silhouette(silhouette_vals) +
  labs(title = "Silhouette Plot for Credit Card Customer Clusters")


cat("\nVisualizing Clusters...\n")

fviz_cluster(
  credit_km,
  data = km_credit_scaled,
  geom = "point",
  ellipse.type = "norm",
  main = "K-Means Clustering of Credit Card Customers"
)
