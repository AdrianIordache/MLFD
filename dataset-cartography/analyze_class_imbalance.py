import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
from labels import IMAGENET_LABELS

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
            correct_predictions = sum(c > 0.5 for c in confidences)
            correctness = correct_predictions / len(confidences)
            data_for_df.append({
                "path": path,
                "confidence": mean_confidence,
                "variability": variability,
                "correctness": correctness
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
    
    df['category'] = df.apply(assign_category, axis=1)
    
    df.drop(['easy_score', 'hard_score', 'ambiguous_score', 
             'easy_mean', 'easy_std', 'hard_mean', 'hard_std', 
             'ambiguous_mean', 'ambiguous_std'], axis=1, inplace=True)
    
    print("\n--- Category Distribution ---")
    print(df['category'].value_counts())
    print(f"Total samples: {len(df)}")
    
    return df

def load_embedding_json(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    df = pd.DataFrame(list(data.items()), columns=['embedding_path', 'image_path'])
    print(f"Successfully loaded {json_path} with {len(df)} entries.")
    return df

def calculate_class_imbalance(df, label_column='label', top_n=20):
    category_counts = df.groupby([label_column, 'category']).size().unstack(fill_value=0)
    
    for cat in ['easy_to_learn', 'hard_to_learn', 'ambiguous']:
        if cat not in category_counts.columns:
            category_counts[cat] = 0
    
    category_counts['total'] = category_counts.sum(axis=1)
    
    for cat in ['easy_to_learn', 'hard_to_learn', 'ambiguous']:
        category_counts[f'{cat}_pct'] = (category_counts[cat] / category_counts['total']) * 100
    
    category_counts['max_pct'] = category_counts[['easy_to_learn_pct', 'hard_to_learn_pct', 'ambiguous_pct']].max(axis=1)
    category_counts['dominant_category'] = category_counts[['easy_to_learn_pct', 'hard_to_learn_pct', 'ambiguous_pct']].idxmax(axis=1)
    category_counts['dominant_category'] = category_counts['dominant_category'].str.replace('_pct', '')
    
    most_imbalanced = category_counts.nlargest(top_n, 'max_pct')
    
    return most_imbalanced

def get_readable_label(class_id):
    if class_id in IMAGENET_LABELS:
        label = IMAGENET_LABELS[class_id]
        if ',' in label:
            label = label.split(',')[0]
        if len(label) > 30:
            label = label[:27] + '...'
        return label
    return class_id

def create_imbalance_barplot(imbalanced_df, output_path, top_n=20):
    classes = imbalanced_df.index[:top_n]
    
    readable_labels = [get_readable_label(cls) for cls in classes]
    
    easy = imbalanced_df.loc[classes, 'easy_to_learn_pct'].values
    hard = imbalanced_df.loc[classes, 'hard_to_learn_pct'].values
    ambiguous = imbalanced_df.loc[classes, 'ambiguous_pct'].values
    
    x = np.arange(len(classes))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    ax.bar(x - width, easy, width, label='Easy-to-Learn', color='#2ecc71')
    ax.bar(x, hard, width, label='Hard-to-Learn', color='#e74c3c')
    ax.bar(x + width, ambiguous, width, label='Ambiguous', color='#f39c12')
    
    ax.set_xlabel('Class Label', fontsize=14, fontweight='bold')
    ax.set_ylabel('Percentage (%)', fontsize=14, fontweight='bold')
    ax.set_title(f'Top {top_n} Imbalanced Classes by Cartography Category', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(readable_labels, rotation=45, ha='right', fontsize=14, fontweight='bold')
    ax.tick_params(axis='y', labelsize=14)
    for label in ax.get_yticklabels():
        label.set_fontweight('bold')
    legend = ax.legend(fontsize=12)
    for text in legend.get_texts():
        text.set_fontweight('bold')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nBarplot saved to {output_path}")
    plt.show()

def main():
    script_dir = os.path.dirname(__file__)
    project_root = os.path.abspath(os.path.join(script_dir, '..'))
    default_json_path = os.path.join(project_root, "weights/teachers/stage-1/TinyImageNet/exp-37-teacher-cartography_path2confidence.json")
    default_embedding_json = os.path.join(project_root, "embeddings/stage-1/TinyImageNet/train/TinyImageNet_train_embeddings2image.json")

    parser = argparse.ArgumentParser(description="Analyze class imbalance across cartography categories.")
    parser.add_argument("--json_file", default=default_json_path, help="Path to the input JSON file.")
    parser.add_argument("--embedding_json", default=default_embedding_json, help="Path to the JSON file mapping embedding paths to image paths.")
    parser.add_argument("--top_n", type=int, default=10, help="Number of most imbalanced classes to display.")
    parser.add_argument("--output_name", default="class_imbalance_barplot.pdf", help="Output plot filename.")
    args = parser.parse_args()
    
    plots_dir = os.path.join(script_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    df = convert_json_to_dataframe(args.json_file)
    
    if df.empty:
        print("Failed to load cartography data.")
        return
    
    df = partition_samples(df)
    
    embedding_df = load_embedding_json(args.embedding_json)
    if embedding_df is None:
        return
    
    df['path'] = df['path'].apply(lambda p: os.path.join(project_root, p))
    embedding_df['embedding_path'] = embedding_df['embedding_path'].apply(lambda p: os.path.join(project_root, p.lstrip('./')))
    embedding_df['image_path'] = embedding_df['image_path'].apply(lambda p: os.path.join(project_root, p.lstrip('./')))
    
    def correct_path_format(path):
        dirname, basename = os.path.split(path)
        prefix, suffix = basename.rsplit('_', 1)
        if '_' in prefix:
            prefix_parts = prefix.rsplit('_', 1)
            new_prefix = 'x'.join(prefix_parts)
            new_basename = f"{new_prefix}_{suffix}"
            return os.path.join(dirname, new_basename)
        return path
    
    embedding_df['embedding_path'] = embedding_df['embedding_path'].apply(correct_path_format)
    
    df.rename(columns={'path': 'embedding_path'}, inplace=True)
    
    merged_df = pd.merge(df, embedding_df, on='embedding_path', how='inner')
    
    if merged_df.empty:
        print("Failed to merge data. Check if embedding paths match.")
        return
    
    LABEL_SPLIT_INDEX = -3
    merged_df['label'] = merged_df['image_path'].apply(lambda p: p.split('/')[LABEL_SPLIT_INDEX])
    
    print(f"\nMerged data: {len(merged_df)} samples across {merged_df['label'].nunique()} classes")
    
    imbalanced_df = calculate_class_imbalance(merged_df, 'label', args.top_n)
    
    print(f"\n--- Top {args.top_n} Most Imbalanced Classes ---")
    display_df = imbalanced_df[['easy_to_learn_pct', 'hard_to_learn_pct', 'ambiguous_pct', 'dominant_category', 'total']].copy()
    display_df.index = [get_readable_label(idx) for idx in display_df.index]
    print(display_df.to_string())
    
    output_path = os.path.join(plots_dir, args.output_name)
    create_imbalance_barplot(imbalanced_df, output_path, args.top_n)

if __name__ == "__main__":
    main()

