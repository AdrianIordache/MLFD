import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse

def convert_json_to_dataframe(json_file_path):
    with open(json_file_path, 'r') as f:
        path2confidence = json.load(f)
    
    print(f"Successfully loaded {json_file_path}")
    print(f"Number of entries: {len(path2confidence)}")

    data_for_df = []
    for path, confidences in path2confidence.items():
        if confidences:
            mean_confidence = np.mean(confidences)
            variability = np.std(confidences)
            data_for_df.append({
                "path": path,
                "confidence": mean_confidence,
                "variability": variability
            })
    
    df = pd.DataFrame(data_for_df)
    df.dropna(inplace=True)
    return df

def assign_category(row):
    confidence = row['confidence']
    variability = row['variability']
    
    easy_score = confidence - variability
    hard_score = -confidence - variability
    ambiguous_score = variability
    
    easy_score_std = (easy_score - row['easy_mean']) / row['easy_std']
    hard_score_std = (hard_score - row['hard_mean']) / row['hard_std']
    ambiguous_score_std = (ambiguous_score - row['ambiguous_mean']) / row['ambiguous_std']
    
    scores = {
        'easy_to_learn': easy_score_std,
        'hard_to_learn': hard_score_std,
        'ambiguous': ambiguous_score_std
    }
    
    return max(scores, key=scores.get)

def partition_samples(df):
    df['easy_score'] = df['confidence'] - df['variability']
    df['hard_score'] = -df['confidence'] - df['variability']
    df['ambiguous_score'] = df['variability']
    
    df['easy_mean'] = df['easy_score'].mean()
    df['easy_std'] = df['easy_score'].std()
    df['hard_mean'] = df['hard_score'].mean()
    df['hard_std'] = df['hard_score'].std()
    df['ambiguous_mean'] = df['ambiguous_score'].mean()
    df['ambiguous_std'] = df['ambiguous_score'].std()
    
    print(f"\nStandardization parameters:")
    print(f"  Easy - mean: {df['easy_mean'].iloc[0]:.4f}, std: {df['easy_std'].iloc[0]:.4f}")
    print(f"  Hard - mean: {df['hard_mean'].iloc[0]:.4f}, std: {df['hard_std'].iloc[0]:.4f}")
    print(f"  Ambiguous - mean: {df['ambiguous_mean'].iloc[0]:.4f}, std: {df['ambiguous_std'].iloc[0]:.4f}")
    
    df['category'] = df.apply(assign_category, axis=1)
    
    df.drop(['easy_score', 'hard_score', 'ambiguous_score', 
             'easy_mean', 'easy_std', 'hard_mean', 'hard_std', 
             'ambiguous_mean', 'ambiguous_std'], axis=1, inplace=True)
    
    print("\n--- Category Distribution ---")
    print(df['category'].value_counts())
    print(f"Total samples: {len(df)}")
    
    return df

def create_partitioned_datamap(df, output_path, sample_size=10000):
    if df.empty:
        print("\nNot enough data to create a plot.")
        return
    
    if len(df) > sample_size:
        print(f"Subsampling from {len(df)} to {sample_size} points for visualization")
        df_sample = df.sample(n=sample_size, random_state=42)
    else:
        df_sample = df
    
    fig, ax = plt.subplots(figsize=(12, 9))
    
    category_colors = {
        'easy_to_learn': '#2ecc71',
        'hard_to_learn': '#e74c3c',
        'ambiguous': '#f39c12'
    }
    
    category_labels = {
        'easy_to_learn': 'Easy-to-Learn',
        'hard_to_learn': 'Hard-to-Learn',
        'ambiguous': 'Ambiguous'
    }
    
    for category in ['hard_to_learn', 'ambiguous', 'easy_to_learn']:
        mask = df_sample['category'] == category
        if mask.any():
            ax.scatter(df_sample.loc[mask, 'variability'], 
                      df_sample.loc[mask, 'confidence'],
                      c=category_colors[category],
                      label=category_labels[category],
                      alpha=0.6,
                      s=30,
                      edgecolors='none')
    
    ax.set_xlabel('Variability', fontsize=18, fontweight='bold')
    ax.set_ylabel('Confidence', fontsize=18, fontweight='bold')
    ax.set_title('TinyImageNet Data Map - Partitioned by Cartography Category', fontsize=20, fontweight='bold', pad=10)
    
    ax.set_xlim(0, df_sample['variability'].max() * 1.05)
    ax.set_ylim(0, 1.0)
    
    ax.tick_params(axis='both', labelsize=14)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')
    
    ax.grid(True, alpha=0.4, linestyle='-', linewidth=0.8, color='gray')
    
    legend = ax.legend(fontsize=14, loc='lower right', frameon=True, fancybox=True, 
                      shadow=True, framealpha=0.9, edgecolor='black')
    for text in legend.get_texts():
        text.set_fontweight('bold')
    
    easy_x = df_sample['variability'].max() * 0.15
    easy_y = 0.85
    hard_x = df_sample['variability'].max() * 0.15
    hard_y = 0.25
    ambiguous_x = df_sample['variability'].max() * 0.7
    ambiguous_y = 0.55
    
    bbox_props = dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9, 
                     edgecolor="black", linewidth=2)
    
    ax.annotate('easy-to-learn', xy=(easy_x, easy_y), 
                bbox=bbox_props, fontsize=16, ha='center', fontweight='bold')
    
    ax.annotate('hard-to-learn', xy=(hard_x, hard_y), 
                bbox=bbox_props, fontsize=16, ha='center', fontweight='bold')
    
    ax.annotate('ambiguous', xy=(ambiguous_x, ambiguous_y), 
                bbox=bbox_props, fontsize=16, ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', format='pdf')
    plt.show()
    
    print(f"\nPartitioned Data Map saved to {output_path}")

def main():
    script_dir = os.path.dirname(__file__)
    project_root = os.path.abspath(os.path.join(script_dir, '..'))
    default_json_path = os.path.join(project_root, "weights/teachers/stage-1/TinyImageNet/exp-37-teacher-cartography_path2confidence.json")

    parser = argparse.ArgumentParser(description="Create TinyImageNet Data Map with category partitions.")
    parser.add_argument("--json_file", default=default_json_path, help="Path to the input JSON file.")
    parser.add_argument("--sample_size", type=int, default=10000, help="Number of points to subsample for visualization.")
    parser.add_argument("--output_name", default="TinyImageNet-DataMap-Partitioned.pdf", help="Output plot filename.")
    args = parser.parse_args()
    
    plots_dir = os.path.join(script_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    df = convert_json_to_dataframe(args.json_file)
    
    if df.empty:
        print("Failed to load data.")
        return
    
    df = partition_samples(df)
    
    output_path = os.path.join(plots_dir, args.output_name)
    create_partitioned_datamap(df, output_path, args.sample_size)

if __name__ == "__main__":
    main()

