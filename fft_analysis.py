import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Configuration
file_path = os.path.join("training-data", "normal", "0000.csv")
sampling_rate = 200  # Hz (User specified 200 samples = 1 sec)
N = 128  # Number of samples to use

if not os.path.exists(file_path):
    print(f"Error: File {file_path} not found.")
else:
    # 1. Read data
    df = pd.read_csv(file_path, header=None)
    df.columns = ['X', 'Y', 'Z']
    
    # 2. Slice first 128 samples
    if len(df) < N:
        print(f"Warning: File has only {len(df)} samples, using all.")
        data_subset = df
        N = len(df)
    else:
        data_subset = df.iloc[:N]
    
    print(f"Using {N} samples from {file_path} (Sampling Rate: {sampling_rate} Hz)")

    # 3. Time vector
    t = np.arange(N) / sampling_rate

    # 4. Remove DC Bias (Subtract Mean)
    x_data = data_subset['X'].values - np.mean(data_subset['X'].values)
    y_data = data_subset['Y'].values - np.mean(data_subset['Y'].values)
    z_data = data_subset['Z'].values - np.mean(data_subset['Z'].values)

    # 5. Perform FFT
    # Frequency axis
    freqs = np.fft.rfftfreq(N, d=1/sampling_rate)
    
    # FFT for each axis
    fft_x = np.fft.rfft(x_data)
    fft_y = np.fft.rfft(y_data)
    fft_z = np.fft.rfft(z_data)
    
    # Calculate Magnitude (Amplitude) and normalize by N
    mag_x = np.abs(fft_x) / N
    mag_y = np.abs(fft_y) / N
    mag_z = np.abs(fft_z) / N
    
    # Should multiply by 2 for non-DC components to get correct amplitude for single-sided spectrum
    # Since we removed DC, the 0-th component should be near zero anyway.
    mag_x[1:] = mag_x[1:] * 2
    mag_y[1:] = mag_y[1:] * 2
    mag_z[1:] = mag_z[1:] * 2

    # 5. Plotting
    plt.figure(figsize=(10, 12))
    
    # 3 Subplots, one for each axis
    # X-Axis FFT
    plt.subplot(3, 1, 1)
    plt.plot(freqs, mag_x, color='blue', alpha=0.8)
    plt.title(f'X-Axis FFT (Magnitude)', fontsize=12)
    plt.ylabel('Magnitude (g)')
    plt.grid(True)
    
    # Y-Axis FFT
    plt.subplot(3, 1, 2)
    plt.plot(freqs, mag_y, color='orange', alpha=0.8)
    plt.title(f'Y-Axis FFT (Magnitude)', fontsize=12)
    plt.ylabel('Magnitude (g)')
    plt.grid(True)
    
    # Z-Axis FFT
    plt.subplot(3, 1, 3)
    plt.plot(freqs, mag_z, color='green', alpha=0.8)
    plt.title(f'Z-Axis FFT (Magnitude)', fontsize=12)
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude (g)')
    plt.grid(True)
    
    plt.suptitle(f'Frequency Domain Analysis (N={N})', fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust for suptitle
    
    # Save the plot
    output_file = "fft_analysis_0000_separate.png"
    plt.savefig(output_file)
    print(f"FFT plot saved to {output_file}")

    # Print dominant frequencies (excluding DC)
    def print_top_freqs(name, mags):
        # Ignore DC component (index 0)
        idx = np.argmax(mags[1:]) + 1 
        peak_freq = freqs[idx]
        peak_mag = mags[idx]
        print(f"  {name}-axis Peak: {peak_freq:.1f} Hz (Mag: {peak_mag:.4f} g)")

    print("\nDominant Frequencies (excluding DC/0Hz):")
    print_top_freqs("X", mag_x)
    print_top_freqs("Y", mag_y)
    print_top_freqs("Z", mag_z)
