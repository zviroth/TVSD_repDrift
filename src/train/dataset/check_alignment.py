import os
import hdf5storage
from torchvision import datasets

# ==========================================
# 1. SETUP & CONFIGURATION
# ==========================================
MONKEY = "F"
ROI = "IT"

IMG_LOG_PATH = "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/monkeyF/_logs/things_imgs.mat"
THINGS_DIR   = "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/THINGS/object_images/"

def check_alignment():
    print("--- 1. Testing Original Authors' Approach (ImageFolder) ---")
    # The original script uses ImageFolder which relies on OS alphabetical sorting
    dataset = datasets.ImageFolder(THINGS_DIR)
    
    # Extract just the file paths in the exact order PyTorch will load them
    original_order = [os.path.normpath(path) for path, label in dataset.samples]
    print(f"Total images loaded by ImageFolder: {len(original_order)}")
    print(f"First 3 images: \n 1. {original_order[0]}\n 2. {original_order[1]}\n 3. {original_order[2]}\n")

    print("--- 2. Testing Your Approach (Chronological Log) ---")
    # Your script uses the MATLAB log to find the true chronological order
    mat_log = hdf5storage.loadmat(IMG_LOG_PATH, simplify_cells=True)
    
    your_order = []
    # Loop through the true sequence recorded in the experiment
    for index in range(len(mat_log["train_imgs"][0])):
        img_name = mat_log["train_imgs"][0, index][1][0][0]
        full_path = os.path.normpath(os.path.join(THINGS_DIR, img_name))
        your_order.append(full_path)
        
    print(f"Total images listed in experiment log: {len(your_order)}")
    print(f"First 3 images: \n 1. {your_order[0]}\n 2. {your_order[1]}\n 3. {your_order[2]}\n")

    # ==========================================
    # 3. DIRECT COMPARISON
    # ==========================================
    print("--- 3. Alignment Results ---")
    
    # Quick length check
    if len(original_order) != len(your_order):
        print(f"⚠️ WARNING: Length mismatch! ImageFolder found {len(original_order)} images, but log has {len(your_order)}.")
        # We trim the longer one just so we can compare the overlap
        min_len = min(len(original_order), len(your_order))
        original_order = original_order[:min_len]
        your_order = your_order[:min_len]
        
    mismatches = 0
    first_mismatch_idx = -1
    
    for i in range(len(your_order)):
        if original_order[i] != your_order[i]:
            mismatches += 1
            if first_mismatch_idx == -1:
                first_mismatch_idx = i
                
    if mismatches == 0:
        print("✅ SUCCESS: The authors' approach and your approach are PERFECTLY aligned.")
        print("This means the image files in your folders are naturally sorted in the exact chronological order of the experiment (e.g., zero-padded file names).")
    else:
        print(f"❌ FATAL MISMATCH: The two methods produced different sequences!")
        print(f"Out of {len(your_order)} images, {mismatches} are out of order.")
        print(f"\nExample of where it breaks (Index {first_mismatch_idx}):")
        print(f"Original Approach loads: {original_order[first_mismatch_idx]}")
        print(f"Your Approach loads:     {your_order[first_mismatch_idx]}")
        print("\nConclusion: The authors' original script is silently mismatching the MUA brain data to the wrong images. Your script fixes this.")

if __name__ == "__main__":
    check_alignment()