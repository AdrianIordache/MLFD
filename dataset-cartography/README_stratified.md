# Stratified Dataset Cartography Preprocessing

This directory contains scripts for preprocessing dataset cartography data with a **stratified approach** that ensures all classes are represented in each difficulty category.

## Problem with Original Approach

The original preprocessing script applies thresholds globally across the entire dataset. This can lead to:
- Some classes having no samples in certain categories (easy_to_learn, hard_to_learn, ambiguous)
- Imbalanced representation when you have many classes with few samples each
- Complete exclusion of certain classes when filtering for specific categories

## Stratified Solution

The new stratified approach applies thresholds **within each class** to ensure:
- Every class contributes samples to each category
- Balanced representation across all classes
- No classes are completely excluded from any category

## Usage

### Step 1: Inspect Your Data

First, understand your cartography data structure:

```bash
python inspect_cartography_data.py path/to/your/cartography.csv
```

This will show you:
- Available columns
- Sample data
- Potential label columns
- Recommended usage

### Step 2: Run Stratified Preprocessing

```bash
python preprocess_dataset_stratified.py \
    --cartography_csv path/to/your/cartography.csv \
    --embedding_json path/to/your/embeddings2image.json \
    --output_csv path/to/output/stratified_processed.csv \
    --label_column "your_label_column_name" \
    --target_frac 0.3
```

**Parameters:**
- `--cartography_csv`: Path to your cartography CSV file
- `--embedding_json`: Path to your embedding-to-image mapping JSON
- `--output_csv`: Output path for processed data
- `--label_column`: Name of column containing class labels (default: "label")
- `--target_frac`: Fraction of samples to select per category per class (default: 1.0)

## Example Scenarios

### Scenario 1: Select 30% of samples per category per class
```bash
python preprocess_dataset_stratified.py \
    --target_frac 0.3 \
    --label_column "class_id"
```

This ensures each class contributes 30% of its samples to each category.

### Scenario 2: Full dataset with stratified categories
```bash
python preprocess_dataset_stratified.py \
    --target_frac 1.0 \
    --label_column "class_label"
```

This keeps all samples but applies stratified categorization.

## Output

The processed CSV will contain all original columns plus:
- `easy_to_learn`: Boolean column for easy samples (per class)
- `hard_to_learn`: Boolean column for hard samples (per class)  
- `ambiguous`: Boolean column for ambiguous samples (per class)
- `random`: Boolean column for random selection (per class)

## Benefits

1. **Class Preservation**: No classes are completely excluded
2. **Balanced Representation**: Each class contributes proportionally
3. **Flexible Filtering**: You can filter by any combination of categories
4. **Statistical Guarantees**: Each class maintains its internal difficulty distribution

## Integration with Existing Code

The output format is compatible with existing dataset loading code. For example, in `dataset.py`:

```python
# This will now work for all classes
self.cartography_df = self.cartography_df[self.cartography_df['easy_to_learn'] == True]

# Or filter for multiple categories
self.cartography_df = self.cartography_df[
    (self.cartography_df['easy_to_learn'] == True) | 
    (self.cartography_df['ambiguous'] == True)
]
```

## Files

- `preprocess_dataset_stratified.py`: Main stratified preprocessing script
- `inspect_cartography_data.py`: Data inspection helper
- `preprocess_dataset.py`: Original global preprocessing script (for comparison)
- `README_stratified.md`: This documentation 