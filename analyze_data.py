import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set paths
base_dir = r"d:/2026_1_plab_ws/pesco-sojung/training-data"
classes = ["normal", "fault1", "fault2", "fault3"]

# Initialize summary
summary_data = []

# Process each class (folder)
for cls in classes:
    class_dir = os.path.join(base_dir, cls)
    if not os.path.exists(class_dir):
        print(f"Warning: Directory {class_dir} not found.")
        continue
        
    files = [f for f in os.listdir(class_dir) if f.endswith('.csv')]
    print(f"Processing {cls}: {len(files)} files found.")
    
    all_data = []
    file_lengths = []
    
    for f in files:
        file_path = os.path.join(class_dir, f)
        try:
            # Read CSV without header, assume 3 columns (X, Y, Z)
            df = pd.read_csv(file_path, header=None)
            if df.shape[1] != 3:
                print(f"Warning: File {f} in {cls} has {df.shape[1]} columns instead of 3.")
            
            # Check length 
            file_lengths.append(len(df))
            
            # Accumulate data for stats
            all_data.append(df.values)
            
        except Exception as e:
            print(f"Error reading {f} in {cls}: {e}")

    # Convert to single array for stats
    if all_data:
        all_data_np = np.vstack(all_data)
        
        # Calculate stats
        mean_vals = np.mean(all_data_np, axis=0)
        std_vals = np.std(all_data_np, axis=0)
        min_vals = np.min(all_data_np, axis=0)
        max_vals = np.max(all_data_np, axis=0)
        
        summary_data.append({
            "Class": cls,
            "File Count": len(files),
            "Avg Rows per File": np.mean(file_lengths),
            "Total Samples": len(all_data_np),
            "X Mean": mean_vals[0], "Y Mean": mean_vals[1], "Z Mean": mean_vals[2],
            "X Std": std_vals[0], "Y Std": std_vals[1], "Z Std": std_vals[2],
            "X Min": min_vals[0], "Y Min": min_vals[1], "Z Min": min_vals[2],
            "X Max": max_vals[0], "Y Max": max_vals[1], "Z Max": max_vals[2]
        })

# Create Summary DataFrame
summary_df = pd.DataFrame(summary_data)
print("\n=== Data Analysis Summary ===")
print(summary_df.to_string())

# Save summary to file
summary_df.to_csv("data_analysis_summary.csv", index=False)
print("\nSummary saved to data_analysis_summary.csv")

# Create a sample plot
try:
    plt.figure(figsize=(15, 10))
    for i, cls in enumerate(classes):
        class_dir = os.path.join(base_dir, cls)
        if not os.path.exists(class_dir): continue
        
        # Pick first file
        files = [f for f in os.listdir(class_dir) if f.endswith('.csv')]
        if not files: continue
        
        sfile = files[0]
        df = pd.read_csv(os.path.join(class_dir, sfile), header=None)
        
        plt.subplot(2, 2, i+1)
        plt.plot(df[0], label='X-axis')
        plt.plot(df[1], label='Y-axis')
        plt.plot(df[2], label='Z-axis')
        plt.title(f"{cls} Sample ({sfile})")
        plt.legend()
        plt.grid(True)

    plt.tight_layout()
    plt.savefig("sample_waveforms.png")
    print("\nSample waveforms plot saved to sample_waveforms.png")
except Exception as e:
    print(f"Error plotting: {e}")
