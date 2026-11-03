import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from common import *
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import LinearSegmentedColormap
import argparse
from sklearn.utils import shuffle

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

def subsample_dataframe(df, sample_size=10000, random_state=42):
    """
    Subsample the dataframe for better visualization performance.
    
    Args:
        df (pd.DataFrame): Input dataframe
        sample_size (int): Number of samples to keep
        random_state (int): Random state for reproducibility
    
    Returns:
        pd.DataFrame: Subsampled dataframe
    """
    if len(df) <= sample_size:
        return df
    
    print(f"Subsampling from {len(df)} to {sample_size} points for visualization")
    return df.sample(n=sample_size, random_state=random_state)

def create_tinyimagenet_datamap(df, plot_name, plots_dir, sample_size=10000):
    """
    Creates a TinyImageNet data map visualization similar to the reference image.
    
    Args:
        df (pd.DataFrame): DataFrame containing the data to plot.
        plot_name (str): The filename for the saved plot.
        plots_dir (str): The directory to save the plot in.
        sample_size (int): Number of points to subsample for visualization.
    """
    if df.empty:
        print("\nNot enough data to create a plot.")
        return

    # Subsample data for better visualization
    df_sample = subsample_dataframe(df, sample_size)
    
    save_path = os.path.join(plots_dir, plot_name)

    # Create a blue to red colormap similar to the reference image
    colors = ['#1f77b4', '#ff7f0e', '#d62728']  # Blue to orange to red
    n_bins = 100
    cmap = LinearSegmentedColormap.from_list('blue_red', colors, N=n_bins)

    # Create the main plot
    plt.figure(figsize=(12, 9))
    
    # Create correctness bins for marker assignment
    bins = np.linspace(0, 1, 8)  # 7 bins for different markers
    bin_labels = [f'{i/7:.1f}-{(i+1)/7:.1f}' for i in range(7)]
    df_sample['correctness_bin'] = pd.cut(df_sample['correctness'], bins=bins, labels=bin_labels, right=True, include_lowest=True)
    
    # Define different markers for different correctness levels
    markers = ['o', 's', '^', 'v', '<', '>', 'D']  # circle, square, triangle up/down, left/right, diamond
    
    # Get the full range of correctness values for consistent color normalization
    vmin, vmax = df_sample['correctness'].min(), df_sample['correctness'].max()
    
    # Plot each correctness bin with different markers but consistent color scaling
    scatter_plots = []
    for i, bin_label_val in enumerate(bin_labels):
        binned_data = df_sample[df_sample['correctness_bin'] == bin_label_val]
        if not binned_data.empty:
            scatter = plt.scatter(binned_data['variability'], binned_data['confidence'], 
                                c=binned_data['correctness'], 
                                cmap=cmap,
                                vmin=vmin, vmax=vmax,  # Ensure consistent color scaling
                                marker=markers[i],
                                alpha=0.7, 
                                s=35,  # Increased marker size for better visibility
                                edgecolors='none',
                                label=f'{bin_label_val}')
            scatter_plots.append(scatter)
    
    # Colorbar removed for cleaner visualization
    
    # Add legend for markers with increased font size - positioned to avoid data density
    # Best location is typically lower right as it avoids the main data clusters
    plt.legend(title="correct.", loc='lower right', bbox_to_anchor=(0.98, 0.02), 
               frameon=True, fancybox=True, shadow=True, fontsize=12, title_fontsize=14,
               framealpha=0.9, edgecolor='black', facecolor='white')
    
    # Alternative legend positions (uncomment to try):
    # Upper right: bbox_to_anchor=(0.98, 0.98), loc='upper right'  
    # Lower left: bbox_to_anchor=(0.02, 0.02), loc='lower left'
    # Outside right: bbox_to_anchor=(1.05, 1), loc='upper left'
    # Center right: bbox_to_anchor=(0.98, 0.5), loc='center right'
    
    # Set labels and title with increased font sizes
    plt.xlabel('Variability', fontsize=18, fontweight='bold')
    plt.ylabel('Confidence', fontsize=18, fontweight='bold')
    plt.title('TinyImageNet Data Map', fontsize=20, fontweight='bold', pad=10)
    
    # Set axis limits to match the reference style
    plt.xlim(0, max(df_sample['variability']) * 1.05)
    plt.ylim(0, 1.0)
    
    # Increase tick label font sizes
    plt.xticks(fontsize=14, fontweight='bold')
    plt.yticks(fontsize=14, fontweight='bold')
    
    # Add grid with better visibility
    plt.grid(True, alpha=0.4, linestyle='-', linewidth=0.8, color='gray')
    
    # Define regions and add annotations
    # Easy-to-learn: high confidence, low variability (top-left)
    easy_x = max(df_sample['variability']) * 0.15
    easy_y = 0.85
    
    # Hard-to-learn: low confidence, low variability (bottom-left)  
    hard_x = max(df_sample['variability']) * 0.15
    hard_y = 0.25
    
    # Ambiguous: medium-high confidence, high variability (middle-right)
    ambiguous_x = max(df_sample['variability']) * 0.7
    ambiguous_y = 0.55
    
    # Add region annotations with improved boxes
    bbox_props = dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9, 
                     edgecolor="black", linewidth=2)
    
    plt.annotate('easy-to-learn', xy=(easy_x, easy_y), 
                bbox=bbox_props, fontsize=16, ha='center', fontweight='bold')
    
    plt.annotate('hard-to-learn', xy=(hard_x, hard_y), 
                bbox=bbox_props, fontsize=16, ha='center', fontweight='bold')
    
    plt.annotate('ambiguous', xy=(ambiguous_x, ambiguous_y), 
                bbox=bbox_props, fontsize=16, ha='center', fontweight='bold')
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', format='pdf')
    plt.show()
    
    print(f"\nTinyImageNet Data Map saved to {save_path}")
    print(f"Visualization contains {len(df_sample)} data points with different markers for correctness levels")
    
    # Print some statistics
    print(f"\nDataset Statistics:")
    print(f"Total samples: {len(df)}")
    print(f"Visualized samples: {len(df_sample)}")
    print(f"Mean confidence: {df_sample['confidence'].mean():.3f}")
    print(f"Mean variability: {df_sample['variability'].mean():.3f}")
    print(f"Mean correctness: {df_sample['correctness'].mean():.3f}")

def main():
    """
    Main function to run the TinyImageNet data map visualization pipeline.
    """
    script_dir = os.path.dirname(__file__)
    project_root = os.path.abspath(os.path.join(script_dir, '..'))
    default_json_path = os.path.join(project_root, "weights/teachers/stage-1/TinyImageNet/exp-37-teacher-cartography_path2confidence.json")

    parser = argparse.ArgumentParser(description="Create TinyImageNet Data Map visualization.")
    parser.add_argument("--json_file", default=default_json_path, help="Path to the input JSON file.")
    parser.add_argument("--sample_size", type=int, default=10000, help="Number of points to subsample for visualization.")
    parser.add_argument("--output_name", default="TinyImageNet-DataMap.pdf", help="Output plot filename.")
    args = parser.parse_args()
    
    # Create output directories
    plots_dir = os.path.join(script_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # Load and process data
    df = convert_json_to_dataframe(args.json_file)
    
    if df is not None and not df.empty:
        print(f"\nDataFrame loaded successfully with {len(df)} entries")
        
        # Create the data map visualization
        create_tinyimagenet_datamap(df, args.output_name, plots_dir, args.sample_size)
    else:
        print("Failed to load or process the data.")

if __name__ == "__main__":
    main()
