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
import shutil

sys.path.append("./../")
import warnings
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def RD(x): return round(x, 5)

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


def get_cross_class_contrast_examples(expert_images, expert_sketches, student_images, student_sketches, class_id, n_examples=2):
    """Find cases where student/expert retrieve from different classes"""
    
    expert_all_test_images = expert_images[expert_images["is_test"] == 1]
    student_all_test_images = student_images[student_images["is_test"] == 1] 
    
    expert_test_sketches = expert_sketches[(expert_sketches["is_test"] == 1) & (expert_sketches["class"] == class_id)]
    student_test_sketches = student_sketches[(student_sketches["is_test"] == 1) & (student_sketches["class"] == class_id)]
    
    if (len(expert_all_test_images) == 0 or len(expert_test_sketches) == 0 or 
        len(student_all_test_images) == 0 or len(student_test_sketches) == 0):
        return []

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
        
        # if student_correct >= 3 and expert_correct == 0:
        #     contrast_score = 20.0  # Student gets target class, expert gets wrong classes
        # elif student_correct >= 2 and expert_correct == 0:
        #     contrast_score = 15.0  # Student gets some target, expert gets none
        # elif student_correct >= 3 and expert_correct == 1:
        #     contrast_score = 12.0  # Major difference
        # elif performance_gap >= 2:
        #     contrast_score = 8.0 + performance_gap  # Any significant gap
        # elif performance_gap >= 1:
        #     contrast_score = 5.0 + performance_gap  # Moderate gap
        if student_correct > expert_correct and expert_correct >= 1:
            contrast_score = 30.0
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

def save_individual_image(image_path, output_path, dataset_name):
    """Save individual image to the specified output path"""
    try:
        # Handle path conversion for both Docker and local environments
        possible_paths = []
        if image_path.startswith("../datasets/SketchyDatabase/"):
            relative_path = image_path.replace("../datasets/SketchyDatabase/", "")
            # Try multiple possible Docker/local paths
            possible_paths.extend([
                f"/usr/app/data/SketchyDatabase/256x256/{relative_path}",
                f"/usr/app/data/SketchyDatabase/{relative_path}",
                f"/home/lbicsi/Desktop/adrian/jedi-image-classification/app/data/SketchyDatabase/256x256/{relative_path}",
                f"/home/lbicsi/Desktop/adrian/jedi-image-classification/app/data/SketchyDatabase/{relative_path}"
            ])
        else:
            possible_paths.append(image_path)
        
        for full_path in possible_paths:
            if os.path.exists(full_path):
                # Create output directory if it doesn't exist
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                
                # Copy the image file
                shutil.copy2(full_path, output_path)
                print(f"Saved: {output_path}")
                return True
        
        print(f"Warning: Could not find image at {image_path}")
        return False
        
    except Exception as e:
        print(f"Error saving image {image_path}: {e}")
        return False

def load_and_display_image(image_path, ax, title=""):
    """Load and display an image with proper path handling"""
    try:
        # Handle path conversion for both Docker and local environments
        possible_paths = []
        if image_path.startswith("../datasets/SketchyDatabase/"):
            # Path format: ../datasets/SketchyDatabase/256x256/photo/...
            # Docker path: /usr/app/data/SketchyDatabase/256x256/
            docker_path = image_path.replace("../datasets/SketchyDatabase/", "/usr/app/data/SketchyDatabase/")
            possible_paths.append(docker_path)
            
            # Local path: /home/lbicsi/Desktop/adrian/jedi-image-classification/app/data/SketchyDatabase/
            local_path = image_path.replace("../datasets/SketchyDatabase/", "/home/lbicsi/Desktop/adrian/jedi-image-classification/app/data/SketchyDatabase/")
            possible_paths.append(local_path)
         
        else:
            # Direct path
            possible_paths.append(image_path)
        
        # Try each possible path
        for full_path in possible_paths:
            if os.path.exists(full_path):
                img = cv2.imread(full_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    ax.imshow(img)
                    ax.set_title(title, fontsize=18, fontweight='bold', wrap=True, pad=3)
                    ax.axis('off')
                    return True
        
        # Show placeholder if no path worked
        ax.text(0.5, 0.5, f'Image Not Found\n{os.path.basename(image_path)}', 
               ha='center', va='center', transform=ax.transAxes, fontsize=16, fontweight='bold')
        ax.set_title(title, fontsize=18, fontweight='bold', wrap=True, pad=3)
        ax.axis('off')
        return False
        
    except Exception as e:
        ax.text(0.5, 0.5, f'Error:\n{str(e)[:15]}', ha='center', va='center', transform=ax.transAxes, fontsize=16, fontweight='bold')
        ax.set_title(title, fontsize=18, fontweight='bold', wrap=True, pad=3)
        ax.axis('off')
        return False

def create_qualitative_visualization(dataset, class_improvements, expert_images, expert_sketches, 
                                   student_images, student_sketches, class_names=None, top_n=5):
    """Create separate qualitative visualizations for student and baseline models"""
    sorted_improvements = sorted(class_improvements.items(), key=lambda x: x[1], reverse=True)
    top_classes = sorted_improvements[:top_n]
    
    # Create two separate visualizations - one for student, one for baseline
    for model_type in ['student', 'baseline']:
        fig, axes = plt.subplots(len(top_classes), 6, figsize=(32, 4.5 * len(top_classes)))
        if len(top_classes) == 1:
            axes = axes.reshape(1, -1)
        
        plt.subplots_adjust(wspace=0.08, hspace=0.2)
        
        for row, (class_id, improvement) in enumerate(top_classes):
            class_name = class_names.get(class_id, f"Class_{class_id}") if class_names else f"Class_{class_id}"
            
            # Get cross-class contrast examples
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
                
                # Choose which model's results to display
                if model_type == 'student':
                    retrieved_images = student_retrieved
                    similarities = example['student_similarities']
                    correct_count = student_correct
                    model_label = "Student"
                else:  # baseline
                    retrieved_images = expert_retrieved
                    similarities = example['expert_similarities']
                    correct_count = expert_correct
                    model_label = "Baseline"
                
                # Create individual image saving directory structure
                example_dir = f"{dataset}/{model_type}/example_{row + 1}"
                os.makedirs(example_dir, exist_ok=True)
                print(f"Creating folder: {example_dir}")
                
                # Clean class name for filename (remove special characters)
                clean_class_name = "".join(c for c in class_name if c.isalnum() or c in (' ', '-', '_')).rstrip()
                clean_class_name = clean_class_name.replace(' ', '_')
                
                # Save query image
                query_filename = f"query_{row + 1}_{clean_class_name}.png"
                query_path = os.path.join(example_dir, query_filename)
                save_individual_image(sketch_data['path'], query_path, dataset)
                
                # Display sketch query
                load_and_display_image(sketch_data['path'], axes[row, 0], 
                                      f"Query: {class_name}\n{model_label}: {correct_count}/5")
                
                # Display retrieved images (TOP-5)
                sketch_class = sketch_data['class']
                for col, img_data in enumerate(retrieved_images[:5]):
                    similarity = similarities[col] if col < len(similarities) else 0
                    is_correct = "✓" if img_data['class'] == sketch_class else "✗"
                    color = 'green' if img_data['class'] == sketch_class else 'red'
                    
                    full_class_name = img_data['label'].decode('utf-8') if isinstance(img_data['label'], bytes) else str(img_data['label'])
                    
                    # Clean retrieved class name for filename
                    clean_retrieved_class = "".join(c for c in full_class_name if c.isalnum() or c in (' ', '-', '_')).rstrip()
                    clean_retrieved_class = clean_retrieved_class.replace(' ', '_')
                    
                    # Save retrieved image
                    retrieved_filename = f"retrieved_{col + 1}_{clean_retrieved_class}_{similarity:.3f}.png"
                    retrieved_path = os.path.join(example_dir, retrieved_filename)
                    save_individual_image(img_data['path'], retrieved_path, dataset)
                    
                    load_and_display_image(img_data['path'], axes[row, col + 1], 
                                          f"{full_class_name} ({similarity:.3f}) {is_correct}")
                    
                    # Thick colored border for correct/incorrect
                    for spine in axes[row, col + 1].spines.values():
                        spine.set_color(color)
                        spine.set_linewidth(3)
            else:
                # No examples available
                for col in range(6):
                    axes[row, col].text(0.5, 0.5, 'No Examples\nAvailable', 
                                       ha='center', va='center', transform=axes[row, col].transAxes, 
                                       fontsize=20, fontweight='bold')
                    axes[row, col].axis('off')
        
        # Save with higher DPI for sharper text and images (temporarily disabled due to permissions)
        plt.savefig(f'{dataset.lower()}_{model_type}_retrievals_v1.png', dpi=300, bbox_inches='tight')
        # print(f"Would save: {dataset.lower()}_{model_type}_retrievals.png")
        # plt.show()  # Disable for now
        plt.close()

def analyze_dataset(dataset):
    """Analyze a single dataset for student vs expert performance"""
    try:
        # Load embeddings
        print("Loading embeddings...")
        expert_images, expert_sketches = load_embeddings(dataset, "expert")
        student_images, student_sketches = load_embeddings(dataset, "student")
        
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
        
        # Get ACTUAL SketchyDatabase class names from the embeddings (not training dataset labels!)
        print("Extracting actual SketchyDatabase class names from embeddings...")
        class_names = {}
        
        # Build class_id -> class_name mapping from the actual SketchyDatabase data
        for img in student_test_images:
            class_id = img['class'] 
            class_name = img['label'].decode('utf-8') if isinstance(img['label'], bytes) else str(img['label'])
            class_names[class_id] = class_name
        

        create_qualitative_visualization(
            dataset, improvements, expert_test_images, expert_test_sketches,
            student_test_images, student_test_sketches, class_names, top_n=min(4, len(improvements))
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
        
        # results_df.to_csv(f'student_vs_expert_comparison_{dataset.lower()}.csv', index=False)
        
    except Exception as e:
        print(f"Error analyzing {dataset}: {str(e)}")
        import traceback
        traceback.print_exc()

def main():
    """Main function to analyze all datasets"""
    datasets = ["CIFAR100", "ImageNetSketch", "TinyImageNet"]
    for dataset in datasets:
        analyze_dataset(dataset)

if __name__ == "__main__":
    main()
