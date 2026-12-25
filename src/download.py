# Path helps us create folders and work with file locations
from pathlib import Path

# Splits data into a training part and a test part
from sklearn.model_selection import train_test_split
# Downloads datasets from the UCI website
from ucimlrepo import fetch_ucirepo

# The names you wrote in config.py
from src.config import ALL_COLUMNS, TARGET


def main():
    # Download dataset number 350: credit card clients in Taiwan
    raw = fetch_ucirepo(id=350)

    # Take the 23 input columns, as a copy we can safely change
    df = raw.data.features.copy()

    # Safety check: stop with a message if the size is not what we expect
    assert df.shape == (30000, 23), f"Unexpected shape {df.shape}"

    # Replace X1 to X23 with our clear names
    df.columns = ALL_COLUMNS

    # Add the answer column (0 or 1) as whole numbers
    df[TARGET] = raw.data.targets.iloc[:, 0].astype(int)

    # Keep 20% for testing, with the same default rate in both parts
    train, test = train_test_split(
        df, test_size=0.2, stratify=df[TARGET], random_state=42)

    # Create the data folder if it does not exist yet
    Path("data").mkdir(exist_ok=True)

    # Save both parts as CSV files, without row numbers
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)

    # Show the sizes and the share of customers who defaulted
    print("train", train.shape, "test", test.shape)
    print("default rate", round(df[TARGET].mean(), 3))


# Run main() only when we start this file, not when another file imports it
if __name__ == "__main__":
    main()