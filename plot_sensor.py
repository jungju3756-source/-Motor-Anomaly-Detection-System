import pandas as pd
import matplotlib.pyplot as plt
import os

# Define the file path
# Correcting the filename from 0.csv to 0000.csv as observed in directory listing
file_path = os.path.join("training-data", "normal", "0000.csv")

# Check if file exists
if not os.path.exists(file_path):
    print(f"Error: File {file_path} not found.")
    # Try alternate name if user insists on 0.csv but we know it is 0000.csv
    # Just proceed with 0000.csv as the most likely intent.
else:
    print(f"Reading file: {file_path}")
    
    # Read the CSV file (no header)
    try:
        df = pd.read_csv(file_path, header=None)
        
        # Rename columns for clarity
        df.columns = ['X-axis', 'Y-axis', 'Z-axis']
        
        # Create the plot with subplots
        fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
        
        # Plot X-axis
        axes[0].plot(df['X-axis'], color='blue', alpha=0.8)
        axes[0].set_title('X-axis Acceleration')
        axes[0].set_ylabel('Acceleration (g)')
        axes[0].grid(True)
        
        # Plot Y-axis
        axes[1].plot(df['Y-axis'], color='orange', alpha=0.8)
        axes[1].set_title('Y-axis Acceleration')
        axes[1].set_ylabel('Acceleration (g)')
        axes[1].grid(True)
        
        # Plot Z-axis
        axes[2].plot(df['Z-axis'], color='green', alpha=0.8)
        axes[2].set_title('Z-axis Acceleration')
        axes[2].set_ylabel('Acceleration (g)')
        axes[2].grid(True)
        
        # Common X-label
        axes[2].set_xlabel('Sample Index')
        
        plt.suptitle(f'3-Axis Accelerometer Data (Normal Class - 0000.csv)', fontsize=16)
        plt.tight_layout()
        
        # Save the plot
        output_file = "sensor_plot_0000_separate.png"
        plt.savefig(output_file)
        print(f"Plot saved successfully to {output_file}")
        
    except Exception as e:
        print(f"An error occurred: {e}")
