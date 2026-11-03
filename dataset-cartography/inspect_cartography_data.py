import pandas as pd
import argparse
import os

def inspect_cartography_data(csv_path):
    """
    Inspect the structure of cartography data to understand available columns
    and help identify the correct label column.
    """
    try:
        df = pd.read_csv(csv_path)
        print(f"Successfully loaded cartography CSV: {csv_path}")
        print(f"Dataset shape: {df.shape}")
        
        print("\n--- Column Information ---")
        print("Available columns:")
        for i, col in enumerate(df.columns):
            print(f"  {i+1}. {col}")
        
        print("\n--- Sample Data ---")
        print("First 5 rows:")
        print(df.head())
        
        print("\n--- Column Data Types ---")
        print(df.dtypes)
        
        print("\n--- Missing Values ---")
        missing = df.isnull().sum()
        print(missing[missing > 0] if missing.sum() > 0 else "No missing values found")
        
        # Try to identify potential label columns
        print("\n--- Potential Label Columns ---")
        potential_label_cols = []
        
        for col in df.columns:
            if any(keyword in col.lower() for keyword in ['label', 'class', 'target', 'category']):
                potential_label_cols.append(col)
                unique_count = df[col].nunique()
                print(f"  {col}: {unique_count} unique values")
                if unique_count <= 20:  # Show values if not too many
                    print(f"    Values: {sorted(df[col].unique())}")
                else:
                    print(f"    Sample values: {sorted(df[col].unique())[:10]}...")
        
        if not potential_label_cols:
            print("  No obvious label columns found. Consider examining all columns:")
            for col in df.columns:
                if df[col].dtype in ['int64', 'int32', 'object']:
                    unique_count = df[col].nunique()
                    if 2 <= unique_count <= 1000:  # Reasonable range for class labels
                        print(f"    {col}: {unique_count} unique values (could be labels)")
        
        print("\n--- Recommended Usage ---")
        if potential_label_cols:
            print(f"Based on column names, consider using: --label_column {potential_label_cols[0]}")
        else:
            print("Please manually inspect the columns above and specify the correct --label_column parameter")
            
    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found.")
    except Exception as e:
        print(f"An error occurred while reading the CSV: {e}")

def main():
    parser = argparse.ArgumentParser(description="Inspect cartography CSV data structure.")
    parser.add_argument("cartography_csv", help="Path to the cartography CSV file to inspect.")
    args = parser.parse_args()
    
    inspect_cartography_data(args.cartography_csv)

if __name__ == "__main__":
    main() 