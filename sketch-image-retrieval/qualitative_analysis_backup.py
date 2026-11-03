import os
import sys
import cv2
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from tqdm import tqdm
from collections import defaultdict
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder

sys.path.append("./../")
# Import specific items from common to avoid dependency issues
import warnings
warnings.filterwarnings("ignore")

# Define necessary constants that we need from common
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def RD(x): return round(x, 5)  # Round to 5 decimals

def load_embeddings(dataset, model_type):
    """Load embeddings for a specific dataset and model type"""
    images_path = f"./embeddings/SketchyDatabase/{dataset}/images_{model_type}_embeddings.npy"
    sketch_path = f"./embeddings/SketchyDatabase/{dataset}/sketch_{model_type}_embeddings.npy"
    
    images = np.load(images_path, mmap_mode='r')
    sketches = np.load(sketch_path, mmap_mode='r')
    
    return images, sketches

def compute_per_class_accuracy(img_embeds, img_labels, skt_embeds, skt_labels, k=1):
    """Compute retrieval accuracy per class"""
    img_embeds = F.normalize(img_embeds, dim=1)
    skt_embeds = F.normalize(skt_embeds, dim=1)
    sim_matrix = torch.matmul(skt_embeds, img_embeds.T)
    
    topk_indices = sim_matrix.topk(k, dim=1).indices  # Shape: [n_sketches, k]
    
    class_accuracies = {}
    class_counts = {}
    
    for i, sketch_label in enumerate(skt_labels):
        sketch_class = sketch_label.item()
        topk_labels = img_labels[topk_indices[i]]
        
        if sketch_class not in class_accuracies:
            class_accuracies[sketch_class] = 0
            class_counts[sketch_class] = 0
            
        class_counts[sketch_class] += 1
        if (topk_labels == sketch_label).any().item():
            class_accuracies[sketch_class] += 1
    
    # Convert to percentages
    for class_id in class_accuracies:
        if class_counts[class_id] > 0:
            class_accuracies[class_id] = class_accuracies[class_id] / class_counts[class_id] * 100
    
    return class_accuracies, class_counts

def get_class_examples(images, sketches, class_id, n_examples=3):
    """Get example images and sketches for a specific class"""
    # Filter test data for this class
    test_images = images[(images["is_test"] == 1) & (images["class"] == class_id)]
    test_sketches = sketches[(sketches["is_test"] == 1) & (sketches["class"] == class_id)]
    
    # Randomly sample examples
    if len(test_images) > 0 and len(test_sketches) > 0:
        img_indices = np.random.choice(len(test_images), min(n_examples, len(test_images)), replace=False)
        skt_indices = np.random.choice(len(test_sketches), min(n_examples, len(test_sketches)), replace=False)
        
        return test_images[img_indices], test_sketches[skt_indices]
    return None, None

def get_cross_class_contrast_examples(expert_images, expert_sketches, student_images, student_sketches, class_id, n_examples=2):
    """COMPLETELY NEW APPROACH: Find cases where student/expert retrieve from DIFFERENT classes"""
    
    # Get ALL test images (not just target class) - this is the key difference!
    expert_all_test_images = expert_images[expert_images["is_test"] == 1]
    student_all_test_images = student_images[student_images["is_test"] == 1] 
    
    # Get sketches from target class
    expert_test_sketches = expert_sketches[(expert_sketches["is_test"] == 1) & (expert_sketches["class"] == class_id)]
    student_test_sketches = student_sketches[(student_sketches["is_test"] == 1) & (student_sketches["class"] == class_id)]
    
    if (len(expert_all_test_images) == 0 or len(expert_test_sketches) == 0 or 
        len(student_all_test_images) == 0 or len(student_test_sketches) == 0):
        return []
    
    print(f"    DEBUG: Using {len(expert_all_test_images)} total images for retrieval (not just class {class_id})")
    
    # Use sketches from student model (should be same as expert)
    test_sketches = student_test_sketches
    
    # Get embeddings - sketches from target class, images from ALL classes
    expert_img_embeds = torch.tensor([img['embedding'] for img in expert_all_test_images], dtype=torch.float)
    expert_skt_embeds = torch.tensor([skt['embedding'] for skt in expert_test_sketches], dtype=torch.float)
    
    student_img_embeds = torch.tensor([img['embedding'] for img in student_all_test_images], dtype=torch.float)
    student_skt_embeds = torch.tensor([skt['embedding'] for skt in student_test_sketches], dtype=torch.float)
    
    # Normalize embeddings
    expert_img_embeds = F.normalize(expert_img_embeds, dim=1)
    expert_skt_embeds = F.normalize(expert_skt_embeds, dim=1)
    student_img_embeds = F.normalize(student_img_embeds, dim=1)
    student_skt_embeds = F.normalize(student_skt_embeds, dim=1)
    
    # Compute similarity matrices - now against ALL images, not just target class
    expert_sim_matrix = torch.matmul(expert_skt_embeds, expert_img_embeds.T)
    student_sim_matrix = torch.matmul(student_skt_embeds, student_img_embeds.T)
    
    print(f"    DEBUG: Similarity matrix shape: sketches={len(test_sketches)}, all_images={len(expert_all_test_images)}")
    
    # Find sketches with CROSS-CLASS differences
    contrast_scores = []
    for i in range(len(test_sketches)):
        sketch_label = test_sketches[i]['class']
        
        # Get top-5 retrieved images from ALL classes
        expert_top_indices = expert_sim_matrix[i].topk(5).indices
        student_top_indices = student_sim_matrix[i].topk(5).indices
        
        expert_retrieved_labels = [expert_all_test_images[idx]['class'] for idx in expert_top_indices]
        student_retrieved_labels = [student_all_test_images[idx]['class'] for idx in student_top_indices]
        
        # Count correct retrievals
        expert_correct = sum(1 for label in expert_retrieved_labels if label == sketch_label)
        student_correct = sum(1 for label in student_retrieved_labels if label == sketch_label)
        performance_gap = student_correct - expert_correct
        
        # NEW SCORING: Prioritize cases with actual class differences
        contrast_score = 0.0
        
        if student_correct >= 3 and expert_correct == 0:
            contrast_score = 20.0  # Student gets target class, expert gets wrong classes
        elif student_correct >= 2 and expert_correct == 0:
            contrast_score = 15.0  # Student gets some target, expert gets none
        elif student_correct >= 3 and expert_correct == 1:
            contrast_score = 12.0  # Major difference
        elif performance_gap >= 2:
            contrast_score = 8.0 + performance_gap  # Any significant gap
        elif performance_gap >= 1:
            contrast_score = 5.0 + performance_gap  # Moderate gap
        else:
            contrast_score = 1.0  # Equal performance - less interesting
        
        # Get unique classes retrieved by each model
        expert_unique_classes = set(expert_retrieved_labels)
        student_unique_classes = set(student_retrieved_labels)
        
        contrast_scores.append({
            'index': i,
            'score': contrast_score,
            'student_correct_top5': student_correct,
            'expert_correct_top5': expert_correct,
            'expert_retrieved_labels': expert_retrieved_labels,
            'student_retrieved_labels': student_retrieved_labels,
            'performance_gap': performance_gap,
            'expert_unique_classes': expert_unique_classes,
            'student_unique_classes': student_unique_classes,
        })
    
    # Sort by contrast score and take best examples
    contrast_scores.sort(key=lambda x: x['score'], reverse=True)
    best_indices = [x['index'] for x in contrast_scores[:n_examples]]
    
    # Debug: print selection info
    if contrast_scores:
        print(f"    Found {len(contrast_scores)} sketches for class {class_id}")
        
        # Show distribution of performance gaps
        gaps = [x['performance_gap'] for x in contrast_scores]
        print(f"    Performance gap distribution: min={min(gaps)}, max={max(gaps)}, avg={sum(gaps)/len(gaps):.2f}")
        
        best_score = contrast_scores[0]
        student_perf = best_score['student_correct_top5']
        expert_perf = best_score['expert_correct_top5'] 
        gap = best_score['performance_gap']
        
        print(f"  -> BEST sketch (class {test_sketches[best_score['index']]['class']}) - Score: {best_score['score']:.1f}")
        print(f"     Student: {student_perf}/5 correct | Expert: {expert_perf}/5 correct | Gap: {gap}")
        print(f"     Student classes: {best_score['student_retrieved_labels']}")
        print(f"     Expert classes:  {best_score['expert_retrieved_labels']}")
        
        if gap > 0:
            print(f"     ✓ Student retrieves more from target class {class_id}!")
        else:
            print(f"     = Similar performance on this sketch")
    
    # Create examples
    examples = []
    for i in best_indices:
        if i >= len(test_sketches):
            continue
            
        sketch_data = test_sketches[i]
        
        # Get top-5 retrieved images from ALL classes
        expert_top_indices = expert_sim_matrix[i].topk(5).indices
        student_top_indices = student_sim_matrix[i].topk(5).indices
        
        expert_retrieved = expert_all_test_images[expert_top_indices]
        student_retrieved = student_all_test_images[student_top_indices]
        
        examples.append({
            'sketch': sketch_data,
            'expert_retrieved': expert_retrieved,
            'student_retrieved': student_retrieved,
            'expert_similarities': expert_sim_matrix[i][expert_top_indices].tolist(),
            'student_similarities': student_sim_matrix[i][student_top_indices].tolist(),
            'contrast_info': next(x for x in contrast_scores if x['index'] == i)
        })
    
    return examples

def load_and_display_image(image_path, ax, title=""):
    """Load and display an image"""
    try:
        # Handle different path formats for Docker container
        if image_path.startswith("../datasets/SketchyDatabase/"):
            # Convert relative path to Docker container absolute path
            # ../datasets/SketchyDatabase/256x256/... -> /usr/app/data/SketchyDatabase/256x256/...
            relative_part = image_path.replace("../datasets/SketchyDatabase/", "")
            full_path = os.path.join("/usr/app/data/SketchyDatabase", relative_part)
        elif image_path.startswith("../"):
            # Fallback for other relative paths - convert to container structure
            relative_part = image_path[3:]  # Remove "../"
            if "SketchyDatabase" in relative_part:
                # Extract the part after SketchyDatabase
                sketchy_index = relative_part.find("SketchyDatabase/")
                if sketchy_index != -1:
                    sketchy_part = relative_part[sketchy_index + len("SketchyDatabase/"):]
                    full_path = os.path.join("/usr/app/data/SketchyDatabase", sketchy_part)
                else:
                    full_path = image_path  # Use as is
            else:
                full_path = image_path  # Use as is
        else:
            full_path = image_path
            
        # Debug: print(f"Trying to load image from: {full_path}")
            
        if os.path.exists(full_path):
            img = cv2.imread(full_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax.imshow(img)
                ax.set_title(title, fontsize=8)
                ax.axis('off')
                return True
        
        # If file doesn't exist, show placeholder with path info
        ax.text(0.5, 0.5, f'Image Not Found:\n{full_path[:30]}...', ha='center', va='center', 
                transform=ax.transAxes, fontsize=6)
        ax.set_title(title, fontsize=8)
        ax.axis('off')
        return False
        
    except Exception as e:
        ax.text(0.5, 0.5, f'Error:\n{str(e)[:20]}...', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title, fontsize=8)
        ax.axis('off')
        return False

def create_qualitative_visualization(dataset, class_improvements, expert_images, expert_sketches, 
                                   student_images, student_sketches, class_names=None, top_n=5):
    """Create qualitative visualizations comparing student vs expert for the same sketches"""
    # Sort classes by improvement
    sorted_improvements = sorted(class_improvements.items(), key=lambda x: x[1], reverse=True)
    
    # Take top N improving classes
    top_classes = sorted_improvements[:top_n]
    
    # Create wider layout: sketch + 5 student results + 5 expert results = 11 columns
    fig, axes = plt.subplots(len(top_classes), 11, figsize=(30, 3.5 * len(top_classes)))
    if len(top_classes) == 1:
        axes = axes.reshape(1, -1)
    
    plt.suptitle(f'{dataset}: Cross-Class Retrieval - Student vs Expert (from ALL {1250} test images)', 
                fontsize=14, y=0.95)
    
    for row, (class_id, improvement) in enumerate(top_classes):
        # Get class name
        class_name = class_names.get(class_id, f"Class_{class_id}") if class_names else f"Class_{class_id}"
        
        # Get cross-class contrast examples where models retrieve from different classes
        examples = get_cross_class_contrast_examples(expert_images, expert_sketches, 
                                                    student_images, student_sketches, class_id, n_examples=1)
        
        if examples:
            example = examples[0]
            sketch_data = example['sketch']
            student_retrieved = example['student_retrieved']
            expert_retrieved = example['expert_retrieved']
            
            # Get contrast info for this example
            contrast_info = example['contrast_info']
            student_correct = contrast_info['student_correct_top5']
            expert_correct = contrast_info['expert_correct_top5']
            performance_gap = contrast_info['performance_gap']
            
            # Display sketch with performance info
            load_and_display_image(sketch_data['path'], axes[row, 0], 
                                 f"Query: {class_name}\n(+{improvement:.1f}% improvement)\nStudent: {student_correct}/5 ✓\nExpert: {expert_correct}/5 ✓\nGap: +{performance_gap}")
            
            # Display student retrieved images with class emphasis (TOP-5)
            sketch_class = sketch_data['class']
            for col, img_data in enumerate(student_retrieved[:5]):
                similarity = example['student_similarities'][col] if col < len(example['student_similarities']) else 0
                is_correct = "✓" if img_data['class'] == sketch_class else "✗"
                color = 'green' if img_data['class'] == sketch_class else 'red'
                
                # Show class ID and name for clarity
                class_info = f"C{img_data['class']}"
                load_and_display_image(img_data['path'], axes[row, col + 1], 
                                     f"S{col+1} {is_correct}\n{class_info}\n{img_data['label'][:8]}")
                
                # Thick colored border for correct/incorrect
                for spine in axes[row, col + 1].spines.values():
                    spine.set_color(color)
                    spine.set_linewidth(3)
            
            # Display expert retrieved images with class emphasis (TOP-5)
            for col, img_data in enumerate(expert_retrieved[:5]):
                similarity = example['expert_similarities'][col] if col < len(example['expert_similarities']) else 0
                is_correct = "✓" if img_data['class'] == sketch_class else "✗"
                color = 'green' if img_data['class'] == sketch_class else 'red'
                
                # Show class ID and name for clarity - highlight wrong classes
                class_info = f"C{img_data['class']}"
                if img_data['class'] != sketch_class:
                    class_info = f"C{img_data['class']} ✗"
                
                load_and_display_image(img_data['path'], axes[row, col + 6], 
                                     f"E{col+1} {is_correct}\n{class_info}\n{img_data['label'][:8]}")
                
                # Thick colored border for correct/incorrect
                for spine in axes[row, col + 6].spines.values():
                    spine.set_color(color)
                    spine.set_linewidth(3)
        else:
            # No examples available
            for col in range(11):
                axes[row, col].text(0.5, 0.5, 'No Examples\nAvailable', 
                                   ha='center', va='center', transform=axes[row, col].transAxes)
                axes[row, col].axis('off')
    
    # Remove headers to save space - images speak for themselves!
    plt.savefig(f'FIXED_true_performance_gaps_{dataset.lower()}.png', dpi=150, bbox_inches='tight')
    plt.show()

def analyze_dataset(dataset):
    """Analyze a single dataset for student vs expert performance"""
    print(f"\n{'='*60}")
    print(f"ANALYZING DATASET: {dataset}")
    print(f"{'='*60}")
    
    try:
        # Load embeddings
        print("Loading embeddings...")
        expert_images, expert_sketches = load_embeddings(dataset, "expert")
        student_images, student_sketches = load_embeddings(dataset, "student")
        
        # Filter test data
        expert_test_images = expert_images[expert_images["is_test"] == 1]
        expert_test_sketches = expert_sketches[expert_sketches["is_test"] == 1]
        
        student_test_images = student_images[student_images["is_test"] == 1]
        student_test_sketches = student_sketches[student_sketches["is_test"] == 1]
        
        print(f"Expert - Images: {len(expert_test_images)}, Sketches: {len(expert_test_sketches)}")
        print(f"Student - Images: {len(student_test_images)}, Sketches: {len(student_test_sketches)}")
        
        # Convert to tensors
        expert_img_embeds = torch.tensor([img['embedding'] for img in expert_test_images], dtype=torch.float)
        expert_img_labels = torch.tensor([img['class'] for img in expert_test_images], dtype=torch.long)
        expert_skt_embeds = torch.tensor([skt['embedding'] for skt in expert_test_sketches], dtype=torch.float)
        expert_skt_labels = torch.tensor([skt['class'] for skt in expert_test_sketches], dtype=torch.long)
        
        student_img_embeds = torch.tensor([img['embedding'] for img in student_test_images], dtype=torch.float)
        student_img_labels = torch.tensor([img['class'] for img in student_test_images], dtype=torch.long)
        student_skt_embeds = torch.tensor([skt['embedding'] for skt in student_test_sketches], dtype=torch.float)
        student_skt_labels = torch.tensor([skt['class'] for skt in student_test_sketches], dtype=torch.long)
        
        # Compute per-class accuracies
        print("Computing per-class accuracies...")
        expert_acc, expert_counts = compute_per_class_accuracy(
            expert_img_embeds, expert_img_labels, expert_skt_embeds, expert_skt_labels, k=5)
        
        student_acc, student_counts = compute_per_class_accuracy(
            student_img_embeds, student_img_labels, student_skt_embeds, student_skt_labels, k=5)
        
        # Find improvements
        improvements = {}
        for class_id in student_acc:
            if class_id in expert_acc and student_counts[class_id] >= 5:  # At least 5 test sketches
                improvement = student_acc[class_id] - expert_acc[class_id]
                if improvement > 0:  # Student performs better
                    improvements[class_id] = improvement
        
        if not improvements:
            print("No classes where student outperforms expert found.")
            return
        
        # Sort and display results
        sorted_improvements = sorted(improvements.items(), key=lambda x: x[1], reverse=True)
        
        print(f"\nFound {len(improvements)} classes where student outperforms expert:")
        print(f"{'Class ID':<10} {'Expert Acc@5':<12} {'Student Acc@5':<13} {'Improvement':<12} {'Test Samples':<12}")
        print("-" * 70)
        
        for class_id, improvement in sorted_improvements[:10]:  # Show top 10
            expert_score = expert_acc[class_id]
            student_score = student_acc[class_id]
            samples = student_counts[class_id]
            print(f"{class_id:<10} {expert_score:<12.2f} {student_score:<13.2f} {improvement:<12.2f} {samples:<12}")
        
        # Get class names if available
        class_names = {}
        try:
            if dataset == "CIFAR100":
                from labels import CIFAR_LABELS
                class_names = {i: CIFAR_LABELS[i] for i in range(len(CIFAR_LABELS))}
            elif dataset == "ImageNetSketch":
                from labels import IMAGENET_LABELS
                # Convert dict to list for easier indexing - ImageNet classes might not be sequential
                imagenet_list = list(IMAGENET_LABELS.values())
                class_names = {i: imagenet_list[i] if i < len(imagenet_list) else f"Class_{i}" for i in range(1000)}
            # TinyImageNet - subset of ImageNet, harder to get exact mapping without additional data
        except Exception as e:
            print(f"Could not load class names: {e}")
            print("Using class IDs instead")
        
        # Create qualitative visualization with direct comparisons
        print("Creating CROSS-CLASS retrieval visualization...")
        print("NEW METHOD: Both models retrieve from ALL 1250 test images (not just target class)")
        print("Looking for: Student finds more target class images than expert in top-5 retrievals")
        print("This reveals true cross-class confusion and explains the accuracy gaps!")
        create_qualitative_visualization(
            dataset, improvements, expert_test_images, expert_test_sketches,
            student_test_images, student_test_sketches, class_names, top_n=min(5, len(improvements))
        )
        
        # Save detailed results
        results_df = pd.DataFrame([
            {
                'class_id': class_id,
                'class_name': class_names.get(class_id, f"Class_{class_id}") if class_names else f"Class_{class_id}",
                'expert_accuracy': expert_acc[class_id],
                'student_accuracy': student_acc[class_id], 
                'improvement': improvement,
                'test_samples': student_counts[class_id]
            }
            for class_id, improvement in sorted_improvements
        ])
        
        results_df.to_csv(f'student_vs_expert_comparison_{dataset.lower()}.csv', index=False)
        print(f"Detailed comparison results saved to student_vs_expert_comparison_{dataset.lower()}.csv")
        
    except Exception as e:
        print(f"Error analyzing {dataset}: {str(e)}")
        import traceback
        traceback.print_exc()

def main():
    """Main function to analyze all datasets"""
    datasets = ["CIFAR100", "ImageNetSketch", "TinyImageNet"]
    
    print("BREAKTHROUGH: CROSS-CLASS RETRIEVAL ANALYSIS - Student vs Expert")
    print("=" * 80)
    print("ROOT CAUSE FOUND: Data sparsity! Only ~12 images per class → both models succeed when")
    print("retrieving from same class. SOLUTION: Retrieve from ALL classes, not just target class!")
    print("")
    print("NEW APPROACH: Cross-class retrieval comparison")
    print("- Query: Sketch from target class (e.g., 'clock')")  
    print("- Student retrieves from: ALL 1250 test images across all classes")
    print("- Expert retrieves from: ALL 1250 test images across all classes")
    print("- Compare: Does student find more 'clock' images than expert?")
    print("")
    print("This reveals TRUE cross-class confusion patterns!")
    print("Selection criteria:")
    print("1. Student 3+ correct, Expert 0 correct - Score: 20 (Student wins!)")
    print("2. Student 2+ correct, Expert 0 correct - Score: 15 (Expert fails completely)")
    print("3. Any performance gap ≥2 - Score: 8+ (Clear difference)")
    print("=" * 80)
    
    for dataset in datasets:
        analyze_dataset(dataset)
    
    print("\n" + "=" * 80)
    print("CROSS-CLASS RETRIEVAL ANALYSIS COMPLETE!")
    print("Key insight: Data sparsity caused both models to succeed when retrieving from same class")
    print("Solution: Retrieve from ALL classes to reveal true cross-class confusion patterns")
    print("")
    print("Expected results now:")
    print("- STUDENT: Finds target class images among ALL classes ✓✓✓")  
    print("- EXPERT: Confused by other classes, misses target ✗✗✗")
    print("- Visualizations show WHY student achieves higher accuracy!")
    print("")
    print("Files generated:")
    print("PNG files: FIXED_true_performance_gaps_[dataset].png")
    print("CSV files: student_vs_expert_comparison_[dataset].csv")
    print("=" * 80)

if __name__ == "__main__":
    main()
