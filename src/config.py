# The column we want to predict: 1 = missed next month's payment, 0 = paid
TARGET = "default"

# Six months of history: 1 = most recent month, 6 = oldest
MONTHS = [1, 2, 3, 4, 5, 6]

# Makes 6 names, PAY_STATUS_1 to PAY_STATUS_6: how late each payment was
STATUS = [f"PAY_STATUS_{m}" for m in MONTHS]

# Makes 6 names, BILL_AMT1 to BILL_AMT6: the bill for each month
BILLS = [f"BILL_AMT{m}" for m in MONTHS]

# Makes 6 names, PAY_AMT1 to PAY_AMT6: the amount paid each month
PAYMENTS = [f"PAY_AMT{m}" for m in MONTHS]

# All 23 input columns, in the same order as X1 to X23 in the dataset
# LIMIT_BAL = credit limit. The * unpacks each list into this one
ALL_COLUMNS = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
               *STATUS, *BILLS, *PAYMENTS]

# Personal details: used only to check fairness, never given to the model
SENSITIVE = ["SEX", "MARRIAGE", "AGE"]

# The 20 columns the model learns from: all columns except the sensitive ones
FEATURES = [c for c in ALL_COLUMNS if c not in SENSITIVE]