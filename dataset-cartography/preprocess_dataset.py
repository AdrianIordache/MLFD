import sys
import os
import pandas as pd
import json
import argparse
from IPython.display import display 
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def load_embedding_json(json_path):
    """
    Loads a JSON file mapping embedding paths to image paths.
    Assumes format: {"path/to/embedding.npy": "path/to/image.jpg"}
    """
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        df = pd.DataFrame(list(data.items()), columns=['embedding_path', 'image_path'])
        print(f"Successfully loaded {json_path} and converted to a DataFrame with {len(df)} entries.")
        return df
    except Exception as e:
        print(f"An error occurred while loading {json_path}: {e}")
        return None

def main():
    """
    Main function to merge a cartography CSV with an embedding-to-image JSON file.
    """
    script_dir = os.path.dirname(__file__)
    project_root = os.path.abspath(os.path.join(script_dir, '..'))

    # Define default paths
    default_cartography_csv = os.path.join(script_dir, "data", "TinyImageNet-Cartography.csv")
    default_embedding_json = os.path.join(project_root, "embeddings/stage-1/TinyImageNet/train/TinyImageNet_train_embeddings2image.json")
    default_output_csv = os.path.join(script_dir, "data", "TinyImageNet-processed-100%.csv")

    parser = argparse.ArgumentParser(description="Merge cartography CSV with embedding-to-image JSON.")
    parser.add_argument("--cartography_csv", default=default_cartography_csv, help="Path to the input cartography CSV file.")
    parser.add_argument("--embedding_json", default=default_embedding_json, help="Path to the JSON file mapping embedding paths to image paths.")
    parser.add_argument("--output_csv", default=default_output_csv, help="Path for the output merged CSV file.")
    args = parser.parse_args()

    # Load cartography CSV
    try:
        cartography_df = pd.read_csv(args.cartography_csv)
        print(f"Successfully loaded cartography CSV {args.cartography_csv} with {len(cartography_df)} entries.")
    except FileNotFoundError:
        print(f"Error: The file {args.cartography_csv} was not found.")
        return
    except Exception as e:
        print(f"An error occurred while reading the CSV: {e}")
        return
        
    # Load embedding JSON
    embedding_df = load_embedding_json(args.embedding_json)
    if embedding_df is None:
        return

    # Convert all paths to absolute paths
    cartography_df['path'] = cartography_df['path'].apply(lambda p: os.path.join(project_root, p))
    embedding_df['embedding_path'] = embedding_df['embedding_path'].apply(lambda p: os.path.join(project_root, p.lstrip('./')))
    embedding_df['image_path'] = embedding_df['image_path'].apply(lambda p: os.path.join(project_root, p.lstrip('./')))
    
    # Fix the filename format in the embedding DataFrame
    def correct_path_format(path):
        dirname, basename = os.path.split(path)
        # Corrects filenames like 'sample_512x1280_2048_0.npy' to 'sample_512x1280x2048_0.npy'
        prefix, suffix = basename.rsplit('_', 1)
        if '_' in prefix:
            prefix_parts = prefix.rsplit('_', 1)
            new_prefix = 'x'.join(prefix_parts)
            new_basename = f"{new_prefix}_{suffix}"
            return os.path.join(dirname, new_basename)
        return path
    
    embedding_df['embedding_path'] = embedding_df['embedding_path'].apply(correct_path_format)

    # Rename the 'path' column in cartography_df to 'embedding_path' to prepare for the merge
    cartography_df.rename(columns={'path': 'embedding_path'}, inplace=True)

    # --- Debugging Info ---
    print("\n--- Debugging Info ---")
    print(f"Project root: {project_root}")
    
    print("\nCartography DF embedding_path examples (first 5):")
    print(cartography_df['embedding_path'].head().to_list())
    
    print("\nEmbedding DF embedding_path examples (first 5):")
    print(embedding_df['embedding_path'].head().to_list())
    
    set1 = set(cartography_df['embedding_path'])
    set2 = set(embedding_df['embedding_path'])
    intersection = set1.intersection(set2)
    
    print(f"\nNumber of paths in Cartography DF: {len(set1)}")
    print(f"Number of paths in Embedding DF: {len(set2)}")
    print(f"Number of intersecting paths: {len(intersection)}")
    
    if len(intersection) > 0:
        print("\nExample of an intersecting path:") 
        print(list(intersection)[0])
    else:
        print("\nNo intersecting paths found. Showing one example from each set for comparison:")
        if not cartography_df.empty:
            print(f"Cartography DF example: {cartography_df['embedding_path'].iloc[0]}")
        if not embedding_df.empty:
            print(f"Embedding DF example:   {embedding_df['embedding_path'].iloc[0]}")
    
    print("----------------------\n")
    # --- End Debugging Info ---

    # Merge the two DataFrames on the 'embedding_path' column
    print("Merging the DataFrames on the 'embedding_path' column...")
    merged_df = pd.merge(cartography_df, embedding_df, on='embedding_path', how='inner')
    
    # --- Automatic Threshold Calculation ---
    print("\n--- Automatic Threshold Calculation ---")
    if not merged_df.empty:
        target_frac = 1.0 # 4.0 / 5.0

        total_entries = len(merged_df)
        random_indices = np.random.choice(merged_df.index, size=int(total_entries * target_frac), replace=False)
        merged_df['random'] = False
        merged_df.loc[random_indices, 'random'] = True
        
        print("Note: The script now identifies overlapping regions for 'easy_to_learn', 'hard_to_learn', and 'ambiguous' categories.")
        print(f"Each category will contain approximately {target_frac:.0%} of the data.")

        # For 'ambiguous' samples (high variability)
        ambiguous_threshold = merged_df['variability'].quantile(1.0 - target_frac)
        merged_df['ambiguous'] = merged_df['variability'] >= ambiguous_threshold
        
        # For 'easy_to_learn' samples (high confidence, low variability)
        # We create a score that's high for easy samples and take the top `target_frac`.
        easy_score = merged_df['confidence'] - merged_df['variability']
        easy_threshold = easy_score.quantile(1.0 - target_frac)
        merged_df['easy_to_learn'] = easy_score >= easy_threshold

        # For 'hard_to_learn' samples (low confidence, low variability)
        # We create a score that's high for hard samples and take the top `target_frac`.
        hard_score = -merged_df['confidence'] - merged_df['variability']
        hard_threshold = hard_score.quantile(1.0 - target_frac)
        merged_df['hard_to_learn'] = hard_score >= hard_threshold
        
        print("-------------------------------------\n")

    else:
        # Create empty columns if df is empty to avoid errors later
        merged_df["easy_to_learn"]    = False
        merged_df["hard_to_learn"]    = False
        merged_df["ambiguous"]        = False
        merged_df['random']           = False
    # --- End Automatic Threshold Calculation ---

    print(f"The merged DataFrame has {len(merged_df)} entries.")
    if len(merged_df) == 0:
        print("Warning: The merge resulted in an empty DataFrame. Check if 'embedding_path' values match in both files.")
    else:
        print("Merge successful. Head of merged data:")
        print(merged_df.head())

        # --- Statistics for new columns ---
        print("\n--- Column Statistics ---")
        
        stat_columns = [
            "easy_to_learn", "hard_to_learn", "ambiguous", "random"
        ]
        
        for col in stat_columns:
            if col in merged_df.columns:
                count = merged_df[col].sum()
                percentage = (count / total_entries) * 100
                print(f"\nColumn: {col}")
                print(f"  Count of True: {count}")
                print(f"  Percentage of total: {percentage:.2f}%")
            else:
                print(f"\nColumn: {col} not found.")
                
        print("--------------------------\n")
        # --- End Statistics ---

    # Save the merged DataFrame to a new CSV file
    try:
        merged_df.to_csv(args.output_csv, index=False)
        print(f"Successfully saved merged data to {args.output_csv}")
    except Exception as e:
        print(f"An error occurred while saving the CSV: {e}")

if __name__ == "__main__":
    main()
