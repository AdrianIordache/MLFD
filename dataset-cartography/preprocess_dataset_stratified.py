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

def apply_stratified_thresholds(df, target_frac=1.0, include_easy_ambiguous=False, label_column='label'):
    """
    Apply thresholds for easy_to_learn, hard_to_learn, ambiguous, and easy+ambiguous categories
    within each class to ensure all classes are represented.
    
    Args:
        df: DataFrame with confidence, variability, and label columns
        target_frac: Fraction of samples to select for each category within each class
        include_easy_ambiguous: Whether to create easy+ambiguous category using same target_samples as other categories
        label_column: Name of the column containing class labels
    
    Returns:
        DataFrame with added boolean columns for each category
    """
    if df.empty:
        df["easy_to_learn"] = False
        df["hard_to_learn"] = False
        df["ambiguous"] = False
        df['random'] = False
        df['easy_ambiguous'] = False
        return df
    
    # Initialize boolean columns
    df["easy_to_learn"] = False
    df["hard_to_learn"] = False
    df["ambiguous"] = False
    df['random'] = False
    df['easy_ambiguous'] = False
    
    # Get unique classes
    unique_classes = df[label_column].unique()
    print(f"Processing {len(unique_classes)} unique classes...")
    
    # Track statistics
    class_stats = []
    
    for class_label in unique_classes:
        class_mask = df[label_column] == class_label
        class_df = df[class_mask]
        class_size = len(class_df)
        
        if class_size == 0:
            continue
            
        # Calculate target number of samples for this class
        target_samples = max(1, int(class_size * target_frac))
        # print(f"Target samples for class {class_label}: {target_samples}")
        
        # Random selection for this class
        if class_size > 0:
            random_indices = np.random.choice(class_df.index, size=min(target_samples, class_size), replace=False)
            df.loc[random_indices, 'random'] = True
        
        # For 'ambiguous' samples (high variability within this class)
        if class_size > 0:
            # Use exact top-k selection instead of quantile to ensure consistent counts
            top_ambiguous_indices = class_df['variability'].nlargest(min(target_samples, class_size)).index
            df.loc[top_ambiguous_indices, 'ambiguous'] = True
        
        # For 'easy_to_learn' samples (high confidence, low variability within this class)
        easy_score = class_df['confidence'] - class_df['variability']
        if class_size > 0 and len(easy_score) > 0:
            # Use exact top-k selection to ensure consistent counts
            top_easy_indices = easy_score.nlargest(min(target_samples, class_size)).index
            df.loc[top_easy_indices, 'easy_to_learn'] = True
        
        # For 'hard_to_learn' samples (low confidence, low variability within this class)
        hard_score = -class_df['confidence'] - class_df['variability']
        if class_size > 0 and len(hard_score) > 0:
            # Use exact top-k selection to ensure consistent counts
            top_hard_indices = hard_score.nlargest(min(target_samples, class_size)).index
            df.loc[top_hard_indices, 'hard_to_learn'] = True
        
        # For 'easy_ambiguous' category (combination of easy and ambiguous)
        if include_easy_ambiguous and class_size > 0:
            # Use the same target_samples as other categories
            easy_ambiguous_target = target_samples
            
            # Calculate half for each category
            easy_quota = easy_ambiguous_target // 2
            ambiguous_quota = easy_ambiguous_target - easy_quota  # Handle odd numbers
            
            # Get current easy and ambiguous selections for this class
            current_easy_mask = df.loc[class_mask, 'easy_to_learn']
            current_ambiguous_mask = df.loc[class_mask, 'ambiguous']
            
            # Find samples that are both easy and ambiguous (priority samples)
            both_mask = current_easy_mask & current_ambiguous_mask
            priority_indices = class_df[both_mask].index
            priority_count = len(priority_indices)
            
            # Start with priority samples (both easy and ambiguous)
            selected_indices = set(priority_indices)
            
            # Calculate remaining quotas after priority samples
            remaining_easy_quota = max(0, easy_quota - priority_count)
            remaining_ambiguous_quota = max(0, ambiguous_quota - priority_count)
            
            # Fill remaining easy quota with easy-only samples
            if remaining_easy_quota > 0:
                easy_only_mask = current_easy_mask & ~current_ambiguous_mask
                easy_only_indices = class_df[easy_only_mask].index
                if len(easy_only_indices) > 0:
                    # Select up to remaining quota
                    additional_easy = easy_only_indices[:remaining_easy_quota]
                    selected_indices.update(additional_easy)
            
            # Fill remaining ambiguous quota with ambiguous-only samples
            if remaining_ambiguous_quota > 0:
                ambiguous_only_mask = current_ambiguous_mask & ~current_easy_mask
                ambiguous_only_indices = class_df[ambiguous_only_mask].index
                if len(ambiguous_only_indices) > 0:
                    # Select up to remaining quota
                    additional_ambiguous = ambiguous_only_indices[:remaining_ambiguous_quota]
                    selected_indices.update(additional_ambiguous)
            
            # If we still haven't reached the target, fill with remaining samples
            if len(selected_indices) < easy_ambiguous_target:
                remaining_needed = easy_ambiguous_target - len(selected_indices)
                # Get all class samples not yet selected
                unselected_mask = ~class_df.index.isin(selected_indices)
                unselected_indices = class_df[unselected_mask].index
                
                if len(unselected_indices) > 0:
                    # Prioritize by combined easy + ambiguous score (confidence for easy + variability for ambiguous)
                    combined_score = class_df.loc[unselected_indices, 'confidence'] + class_df.loc[unselected_indices, 'variability']
                    additional_indices = combined_score.nlargest(min(remaining_needed, len(unselected_indices))).index
                    selected_indices.update(additional_indices)
            
            # Apply the selection
            df.loc[list(selected_indices), 'easy_ambiguous'] = True
        
        # Collect statistics for this class
        class_easy = df.loc[class_mask, 'easy_to_learn'].sum()
        class_hard = df.loc[class_mask, 'hard_to_learn'].sum()
        class_ambiguous = df.loc[class_mask, 'ambiguous'].sum()
        class_random = df.loc[class_mask, 'random'].sum()
        class_easy_ambiguous = df.loc[class_mask, 'easy_ambiguous'].sum()
        
        class_stats.append({
            'class': class_label,
            'total_samples': class_size,
            'easy_to_learn': class_easy,
            'hard_to_learn': class_hard,
            'ambiguous': class_ambiguous,
            'random': class_random,
            'easy_ambiguous': class_easy_ambiguous
        })
    
    # Print per-class statistics
    print("\n--- Per-Class Statistics ---")
    stats_df = pd.DataFrame(class_stats)
    print(f"Classes with 0 easy_to_learn samples: {(stats_df['easy_to_learn'] == 0).sum()}")
    print(f"Classes with 0 hard_to_learn samples: {(stats_df['hard_to_learn'] == 0).sum()}")
    print(f"Classes with 0 ambiguous samples: {(stats_df['ambiguous'] == 0).sum()}")
    if 'easy_ambiguous' in stats_df.columns:
        print(f"Classes with 0 easy_ambiguous samples: {(stats_df['easy_ambiguous'] == 0).sum()}")
    
    # Show some example classes
    print("\nExample per-class breakdown (first 10 classes):")
    print(stats_df.head(10).to_string(index=False))
    print("--------------------------------\n")
    
    return df

def main():
    """
    Main function to merge a cartography CSV with an embedding-to-image JSON file
    and apply stratified thresholds within each class.
    """
    script_dir = os.path.dirname(__file__)
    project_root = os.path.abspath(os.path.join(script_dir, '..'))

    # Define default paths
    default_cartography_csv = os.path.join(script_dir, "data", "TinyImageNet-Cartography.csv")
    default_embedding_json = os.path.join(project_root, "embeddings/stage-1/TinyImageNet/train/TinyImageNet_train_embeddings2image.json")
    default_output_csv = os.path.join(script_dir, "data", "TinyImageNet-processed-stratified-updated-80%.csv")

    parser = argparse.ArgumentParser(description="Merge cartography CSV with embedding-to-image JSON and apply stratified thresholds.")
    parser.add_argument("--cartography_csv", default=default_cartography_csv, help="Path to the input cartography CSV file.")
    parser.add_argument("--embedding_json", default=default_embedding_json, help="Path to the JSON file mapping embedding paths to image paths.")
    parser.add_argument("--output_csv", default=default_output_csv, help="Path for the output merged CSV file.")
    parser.add_argument("--target_frac", type=float, default=0.80, help="Target fraction of samples to select for each category within each class.")
    parser.add_argument("--include_easy_ambiguous", action="store_true", default=True, help="Include easy+ambiguous category using the same target_frac as other categories.")
    args = parser.parse_args()

    # Load cartography CSV
    try:
        cartography_df = pd.read_csv(args.cartography_csv)
        print(f"Successfully loaded cartography CSV {args.cartography_csv} with {len(cartography_df)} entries.")
        print(f"Columns in cartography CSV: {list(cartography_df.columns)}")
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
    print(embedding_df["image_path"].values[0])
    merged_df = pd.merge(cartography_df, embedding_df, on='embedding_path', how='inner')
    LABEL_SPLIT_INDEX = -2 if "ImageNetSketch" in default_cartography_csv else -3 # -2 for ImageNetSketch, -3 for TinyImageNet
    print(f"Splitting the image path at index {LABEL_SPLIT_INDEX} for: {default_cartography_csv}")
    merged_df["label"] = merged_df["image_path"].apply(lambda p: p.split("/")[LABEL_SPLIT_INDEX])
    
    display(merged_df)

    # display(merged_df["image_path"].values[0])
    print(f"The merged DataFrame has {len(merged_df)} entries.")
    if len(merged_df) == 0:
        print("Warning: The merge resulted in an empty DataFrame. Check if 'embedding_path' values match in both files.")
        return
    
    # --- Stratified Threshold Calculation ---
    print("\n--- Stratified Threshold Calculation ---")
    print(f"Applying thresholds within each class using label column: 'label'")
    print(f"Target fraction per class: {args.target_frac:.2%}")
    if args.include_easy_ambiguous:
        print(f"Easy+Ambiguous category: ENABLED (using same target fraction: {args.target_frac:.2%})")
    
    # Check label distribution
    label_counts = merged_df["label"].value_counts()
    print(f"\nFound {len(label_counts)} unique classes.")
    print(f"Samples per class - Min: {label_counts.min()}, Max: {label_counts.max()}, Mean: {label_counts.mean():.1f}")
    
    # Apply stratified thresholds
    merged_df = apply_stratified_thresholds(merged_df, args.target_frac, args.include_easy_ambiguous, "label")
    
    print("Stratified threshold calculation completed.")
    print("-------------------------------------\n")

    print("Merge and stratification successful. Head of merged data:")
    print(merged_df.head())

    # --- Overall Statistics ---
    print("\n--- Overall Dataset Statistics ---")
    
    total_entries = len(merged_df)
    stat_columns = ["easy_to_learn", "hard_to_learn", "ambiguous", "random", "easy_ambiguous"]
    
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
        print(f"Successfully saved stratified merged data to {args.output_csv}")
    except Exception as e:
        print(f"An error occurred while saving the CSV: {e}")

if __name__ == "__main__":
    main() 