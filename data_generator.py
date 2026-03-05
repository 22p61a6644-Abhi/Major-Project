import numpy as np
import pandas as pd
import os

def generate_data(days=7):
    """
    Generates synthetic CPU utilization data.
    To keep it lightweight, we generate data for `days` instead of 30.
    1 data point per minute -> 60 * 24 * days = timesteps
    """
    print(f"Generating synthetic CPU data for {days} days...")
    np.random.seed(42)
    timesteps = days * 24 * 60
    
    # 1-minute intervals
    timestamps = pd.date_range(start="2025-01-01", periods=timesteps, freq="min")
    
    # Base diurnal pattern (sine wave behavior)
    # Using a 24-hour cycle: 2 * pi corresponds to 1 day
    # So the frequency over `timesteps` should complete `days` cycles
    base_utilization = np.sin(np.linspace(0, days * 2 * np.pi, timesteps)) * 0.3 + 0.5
    
    # Add some random noise
    noise = np.random.normal(0, 0.05, timesteps)
    
    # Clip values between 0 and 1
    cpu_utilization = np.clip(base_utilization + noise, 0, 1)
    
    df = pd.DataFrame({
        "timestamp": timestamps,
        "cpu_utilization": cpu_utilization
    })
    
    output_file = "synthetic_cpu_data.csv"
    df.to_csv(output_file, index=False)
    print(f"Successfully generated {len(df)} records and saved to {output_file}.")

if __name__ == "__main__":
    generate_data()
