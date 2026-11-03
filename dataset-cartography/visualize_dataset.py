import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from common import *
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import argparse

def convert_json_to_dataframe(json_file_path):
    """
    Loads a JSON file containing path to confidence mappings and converts it into a pandas DataFrame.
    
    Args:
        json_file_path (str): The path to the JSON file.
        
    Returns:
        pd.DataFrame: A DataFrame with columns for path, confidence, variability, and correctness.
    """
    try:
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
            else:
                print(f"Warning: Empty confidence list for path {path}")
                data_for_df.append({
                    "path": path,
                    "confidence": np.nan,
                    "variability": np.nan,
                    "correctness": np.nan
                })
        
        df = pd.DataFrame(data_for_df)
        df.dropna(inplace=True)
        return df

    except FileNotFoundError:
        print(f"Error: The file {json_file_path} was not found.")
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {json_file_path}. The file might be corrupted.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
    return pd.DataFrame()

def visualize_plot(df, plot_name, plots_dir):
    """
    Visualizes the confidence vs. variability from the DataFrame and saves the plot.
    
    Args:
        df (pd.DataFrame): DataFrame containing the data to plot.
        plot_name (str): The filename for the saved plot.
        plots_dir (str): The directory to save the plot in.
    """
    if df.empty:
        print("\nNot enough data to create a plot.")
        return

    save_path = os.path.join(plots_dir, plot_name)

    bins = np.linspace(0, 1, 11)
    bin_labels = [f'{i/10:.1f}-{(i+1)/10:.1f}' for i in range(10)]
    df['correctness_bin'] = pd.cut(df['correctness'], bins=bins, labels=bin_labels, right=True, include_lowest=True)

    colors = plt.colormaps['tab10'].colors
    markers = ['o', 'v', '^', '<', '>', 's', 'p', '*', 'h', 'D']

    plt.figure(figsize=(12, 8))

    for i, bin_label_val in enumerate(bin_labels):
        binned_data = df[df['correctness_bin'] == bin_label_val]
        if not binned_data.empty:
            plt.scatter(binned_data['variability'], binned_data['confidence'],
                        color=colors[i],
                        marker=markers[i % len(markers)],
                        label=bin_label_val,
                        alpha=0.7, s=50)

    plt.title(f'Confidence vs. Variability (All {len(df)} points, Colored & Marked by Correctness)', fontsize=16)
    plt.xlabel('Variability (Std. Dev. of Confidences)', fontsize=14)
    plt.ylabel('Mean Confidence', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(title="Correctness Bins", loc='best')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\nPlot saved to {save_path}")

def main():
    """
    Main function to run the data processing and visualization pipeline.
    """
    script_dir = os.path.dirname(__file__)
    project_root = os.path.abspath(os.path.join(script_dir, '..'))
    default_json_path = os.path.join(project_root, "weights/teachers/stage-1/TinyImageNet/exp-37-teacher-cartography_path2confidence.json")

    parser = argparse.ArgumentParser(description="Visualize dataset cartography from a JSON file.")
    parser.add_argument("--json_file", default=default_json_path, help="Path to the input JSON file.")
    args = parser.parse_args()
    
    json_path = args.json_file
    path_parts = os.path.dirname(json_path).split(os.sep)
    dataset_name = path_parts[-1]
    base_name = f"{dataset_name}-Cartography"
    plot_name = f"{base_name}.png"

    plots_dir = os.path.join(script_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    data_dir = os.path.join(script_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    df = convert_json_to_dataframe(args.json_file)
    
    if df is not None and not df.empty:
        print("\nDataFrame Head:")
        try:
            display(df.head())
        except NameError:
            print(df.head())
        
        visualize_plot(df, plot_name, plots_dir)

        csv_name = f"{base_name}.csv"
        csv_save_path = os.path.join(data_dir, csv_name)
        df.to_csv(csv_save_path, index=False)
        print(f"\nCartography data saved to {csv_save_path}")

if __name__ == "__main__":
    main()