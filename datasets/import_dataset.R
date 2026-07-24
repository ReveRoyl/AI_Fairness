# Download Heart Disease dataset from CardioDataSets package

# Install packages
#install.packages("CardioDataSets")
library("CardioDataSets")
library(tidyverse)

# Define get data function
getdata <- function(...)
{
  e <- new.env()
  name <- data(..., envir = e)[1]
  e[[name]]
}

# Load heartdisease_tbl_df 
data <- getdata("heartdisease_tbl_df")

# Overview of dataset
summary(data)
dim(data) 
names(data)

# Save a data frame as a CSV file
write_csv(data, "heartdisease_tbl_df.csv")

