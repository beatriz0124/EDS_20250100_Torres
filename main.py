"""
Final Project: Engineering Data Systems Pipeline
Course: Computer Programming 1
Academic Year: 2026
Student: Ma. Beatriz F. Torres (ID: 20250100)
Topic: GRD-04 - Peak-Shaving Discharge (Inverter: 1BY6WEcLGh8j5v7)
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import seaborn as sns

class SolarGridPipeline:
    def __init__(self, raw_path, cleaned_dir):
        self.raw_path = raw_path
        self.cleaned_dir = cleaned_dir
        self.df = None
        # Specific inverter chosen as the unique programmatic filter
        self.target_inverter = "1BY6WEcLGh8j5v7"
        
    def load_and_ingest_data(self):
        """Task 1: Secure Data Ingestion with Error Handling"""
        print("[1/4] Ingesting raw solar power generation data...")
        try:
            if not os.path.exists(self.raw_path):
                raise FileNotFoundError(f"Raw file missing at: {self.raw_path}")
            self.df = pd.read_csv(self.raw_path)
            print(f"Successfully loaded {len(self.df)} initial telemetry records.")
        except Exception as e:
            print(f"CRITICAL ERROR during ingestion: {e}")
            raise

    def clean_and_filter_data(self):
        """Task 2: Automated Data Cleaning & Inverter-Specific Filtering"""
        print("[2/4] Executing automated data cleaning pipeline...")
        try:
            # 1. Handle missing/null values
            null_count = self.df.isnull().sum().sum()
            if null_count > 0:
                self.df = self.df.dropna()
                print(f"Dropped {null_count} rows containing missing/null metrics.")
            
            # 2. Eliminate duplicate records
            initial_len = len(self.df)
            self.df = self.df.drop_duplicates()
            print(f"Removed {initial_len - len(self.df)} duplicate records.")
            
            # 3. Correct data type formatting
            if 'DATE_TIME' in self.df.columns:
                self.df['DATE_TIME'] = pd.to_datetime(self.df['DATE_TIME'])
            
            # 4. Mandatory Unique Filter: Lock onto the specific assigned inverter
            if 'SOURCE_KEY' in self.df.columns:
                self.df = self.df[self.df['SOURCE_KEY'] == self.target_inverter]
                print(f"Unique Filter Successfully Applied! Isolated Inverter: {self.target_inverter}")
                print(f"Unique slice contains {len(self.df)} clean rows for analysis.")
            else:
                raise KeyError("The column 'SOURCE_KEY' was not found in the dataset.")
            
            # Export mathematically unique data slice
            os.makedirs(self.cleaned_dir, exist_ok=True)
            export_path = os.path.join(self.cleaned_dir, "dataset_cleaned.csv")
            self.df.to_csv(export_path, index=False)
            print(f"Cleaned unique data slice exported to: {export_path}")
            
        except Exception as e:
            print(f"ERROR during data pipeline execution: {e}")
            raise

    def perform_numpy_analytics(self):
        """Task 3: Engineering Data Analytics via Strict NumPy Integration"""
        print("[3/4] Computing engineering metrics from isolated inverter...")
        try:
            # Converting target metrics directly to NumPy arrays
            ac_power = self.df['AC_POWER'].to_numpy()
            dc_power = self.df['DC_POWER'].to_numpy()
            
            if len(ac_power) == 0:
                print("Warning: No data available for statistics. Check your filter.")
                return None
                
            metrics = {
                "Mean Output (kW)": np.mean(ac_power),
                "Median Output (kW)": np.median(ac_power),
                "Standard Deviation": np.std(ac_power),
                "Variance": np.var(ac_power),
                "Peak AC Power (kW)": np.max(ac_power)
            }
            
            print(f"\n================ SYSTEM METRICS: INVERTER {self.target_inverter} ================")
            for metric, value in metrics.items():
                print(f"{metric:<25}: {value:.4f}")
            
            # Statistical Distribution Analysis: Skewness
            n = len(ac_power)
            mean_val = metrics["Mean Output (kW)"]
            std_val = metrics["Standard Deviation"]
            skewness = (np.sum((ac_power - mean_val) ** 3) / n) / (std_val ** 3)
            print(f"{'Calculated Data Skewness':<25}: {skewness:.4f}")
            
            # Correlation Analysis: AC vs DC Inversion Efficiency
            correlation = np.corrcoef(ac_power, dc_power)[0, 1]
            print(f"{'Inversion Correlation':<25}: {correlation:.4f}")
            print("========================================================================\n")
            return metrics
            
        except Exception as e:
            print(f"ERROR computing high-level statistics: {e}")
            return None

    def generate_visualizations(self, output_dir):
        """Task 4: Generating Static Plots and Animated Telemetry Feeds"""
        print("[4/4] Rendering engineering graphics and animations...")
        os.makedirs(output_dir, exist_ok=True)
        
        # --- STATIC GRAPH 1: HISTOGRAM (Data Spread) ---
        plt.figure(figsize=(6, 4))
        sns.histplot(self.df['AC_POWER'], bins=30, kde=True, color='midnightblue')
        plt.title(f'AC Power Output Distribution Profile\nInverter: {self.target_inverter}')
        plt.xlabel('AC Power Output (kW)')
        plt.ylabel('Observation Frequency')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'static_histogram.png'))
        plt.close()

        # --- STATIC GRAPH 2: BOXPLOT (Outlier Profiles) ---
        plt.figure(figsize=(6, 4))
        sns.boxplot(x=self.df['AC_POWER'], color='darkorange')
        plt.title(f'Telemetry Outlier Profile & Interquartile Spread\nInverter: {self.target_inverter}')
        plt.xlabel('AC Power Output (kW)')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'static_boxplot.png'))
        plt.close()

        # --- STATIC GRAPH 3: HEATMAP (Subsystem Correlation) ---
        plt.figure(figsize=(6, 4))
        numeric_df = self.df.select_dtypes(include=[np.number]).drop(columns=['PLANT_ID'], errors='ignore')
        sns.heatmap(numeric_df.corr(), annot=True, cmap='viridis', fmt=".2f")
        plt.title('Sensor Parametric Correlation Matrix')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'static_heatmap.png'))
        plt.close()

        # --- ANIMATED GRAPH 1: TIME-SERIES TELEMETRY STREAM ---
        # Sorting chronologically and tracking a 200-datapoint sample sequence
        anim_df = self.df.sort_values(by='DATE_TIME').head(200).reset_index()
        
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.set_xlim(0, 200)
        ax.set_ylim(float(anim_df['AC_POWER'].min()), float(anim_df['AC_POWER'].max() * 1.1))
        line, = ax.plot([], [], 'b-', lw=2, label=f'Inverter {self.target_inverter}')
        ax.set_title("Real-Time Sequential AC Power Stream")
        ax.set_xlabel("Time-Sequenced Data Index")
        ax.set_ylabel("Power Output (kW)")
        ax.grid(True)
        ax.legend()

        def init():
            line.set_data([], [])
            return line,

        def update(frame):
            x = range(frame)
            y = anim_df['AC_POWER'].iloc[:frame]
            line.set_data(x, y)
            return line,

        ani = animation.FuncAnimation(fig, update, frames=len(anim_df), init_func=init, blit=True, interval=40)
        
        anim_path = os.path.join(output_dir, 'animation_trends.gif')
        try:
            ani.save(anim_path, writer='pillow')
            print(f"Dynamic trend animation saved to: {anim_path}")
        except Exception as e:
            print(f"Animation render paused: Ensure 'pillow' library is installed. Error: {e}")
        plt.close()

if __name__ == "__main__":
   # Standardized File System Paths
    RAW_INPUT = "data/dataset_original.csv" 
    CLEANED_DIR = "data"
    OUTPUT_DIR = "outputs"
    
    if not os.path.exists(RAW_INPUT):
        os.makedirs("data", exist_ok=True)
        print(f"System Notice: Please place your raw Kaggle CSV file directly into '{RAW_INPUT}' before running the script.")
    else:
        pipeline = SolarGridPipeline(RAW_INPUT, CLEANED_DIR)
        pipeline.load_and_ingest_data()
        pipeline.clean_and_filter_data()
        pipeline.perform_numpy_analytics()
        pipeline.generate_visualizations(OUTPUT_DIR)