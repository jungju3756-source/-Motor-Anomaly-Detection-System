import os
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Configuration
base_dir = "training-data"
classes = ["normal"] # User requested only normal class
sampling_rate = 200 # Hz (Updated to 200)

def get_sample(class_name):
    class_dir = os.path.join(base_dir, class_name)
    target_file = "0000.csv"
    file_path = os.path.join(class_dir, target_file)
    
    if not os.path.exists(file_path):
        print(f"Warning: {target_file} not found in {class_name}")
        return None, None
        
    df = pd.read_csv(file_path, header=None)
    return df.values, target_file

def plot_time_domain():
    n_classes = len(classes)
    fig, axes = plt.subplots(n_classes, 1, figsize=(12, 3 * n_classes), sharex=True)
    
    # Ensure axes is iterable even if single plot
    if n_classes == 1:
        axes = [axes]
    
    for i, cls in enumerate(classes):
        data, filename = get_sample(cls)
        if data is None: continue
        
        ax = axes[i]
        # X-axis is time (seconds)
        time_axis = np.arange(len(data)) / sampling_rate
        
        ax.plot(time_axis, data[:, 0], label='X', alpha=0.7)
        ax.plot(time_axis, data[:, 1], label='Y', alpha=0.7)
        ax.plot(time_axis, data[:, 2], label='Z', alpha=0.7)
        ax.set_title(f"Class: {cls} (File: {filename}) - Time Domain")
        ax.set_ylabel("Accel (g)")
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
    
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig("comparison_time_domain.png")
    print("Saved comparison_time_domain.png")

def plot_frequency_domain():
    n_classes = len(classes)
    fig, axes = plt.subplots(n_classes, 1, figsize=(12, 3 * n_classes), sharex=True)
    
    if n_classes == 1:
        axes = [axes]
    
    for i, cls in enumerate(classes):
        data, filename = get_sample(cls)
        if data is None: continue
        
        # Calculate FFT for X-axis
        signal = data[:, 0]
        
        # Remove DC Bias
        signal = signal - np.mean(signal)
        
        n = len(signal)
        freq = np.fft.rfftfreq(n, d=1/sampling_rate)
        fft_val = np.fft.rfft(signal)
        
        fft_mag = np.abs(fft_val) / n
        fft_mag[1:] = fft_mag[1:] * 2 # Scale for single-sided
        
        ax = axes[i]
        ax.plot(freq, fft_mag, color='purple')
        ax.set_title(f"Class: {cls} (File: {filename}) - Frequency Domain (X-axis, DC Removed)")
        ax.set_ylabel("Magnitude")
        ax.grid(True, alpha=0.3)
    
    axes[-1].set_xlabel("Frequency (Hz)")
    plt.tight_layout()
    plt.savefig("comparison_frequency_domain.png")
    print("Saved comparison_frequency_domain.png")

if __name__ == "__main__":
    print("Generating Time Domain comparison...")
    plot_time_domain()
    
    print("Generating Frequency Domain (FFT) comparison...")
    plot_frequency_domain()
