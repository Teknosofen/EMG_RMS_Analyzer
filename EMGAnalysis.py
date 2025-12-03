import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from scipy import signal
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import sys

# Enable interactive mode for better pan/zoom experience
plt.ion()

class RMSAnalyzer:
    """Analyze signal with different RMS window strategies and compare FFT results"""
    
    def __init__(self, filepath, sampling_rate=2000, window_size=32):
        """
        Initialize the analyzer
        
        Args:
            filepath: Path to tab-separated data file
            sampling_rate: Sampling frequency in Hz (default: 2000 Hz)
            window_size: Window size for RMS calculation (default: 32 samples)
        """
        self.fs = sampling_rate
        self.window_size = window_size
        self.data = self.load_data(filepath)
        self.time = np.arange(len(self.data)) / self.fs
        self.stop_requested = False
        
    def load_data(self, filepath):
        """Load tab-separated data file"""
        try:
            # Try to load as single column
            data = np.loadtxt(filepath, delimiter='\t')
            
            # If multiple columns, use the first one
            if data.ndim > 1:
                print(f"Multiple columns detected ({data.shape[1]}), using first column")
                data = data[:, 0]
                
            print(f"Loaded {len(data)} samples")
            return data
        except Exception as e:
            print(f"Error loading file: {e}")
            raise
    
    def calculate_rms_sliding(self, overlap_ratio):
        """
        Calculate RMS with sliding window
        
        Args:
            overlap_ratio: Overlap ratio (0.0 = no overlap/head-to-tail, 
                          0.5 = 50% overlap, 0.9 = 90% overlap, etc.)
        
        Returns:
            rms_values: RMS values
            time_rms: Time points for RMS values
            effective_rate: Effective output data rate in Hz
        """
        step_size = max(1, int(self.window_size * (1 - overlap_ratio)))
        n_windows = (len(self.data) - self.window_size) // step_size + 1
        
        rms_values = np.zeros(n_windows)
        time_rms = np.zeros(n_windows)
        
        for i in range(n_windows):
            start_idx = i * step_size
            end_idx = start_idx + self.window_size
            
            if end_idx > len(self.data):
                break
                
            window_data = self.data[start_idx:end_idx]
            rms_values[i] = np.sqrt(np.mean(window_data**2))
            time_rms[i] = (start_idx + self.window_size // 2) / self.fs
        
        # Trim to actual data
        rms_values = rms_values[:i]
        time_rms = time_rms[:i]
        
        effective_rate = len(rms_values) / (len(self.data) / self.fs)
        
        return rms_values, time_rms, effective_rate
    
    def apply_recursive_filter(self, data, alpha):
        """
        Apply first-order recursive (exponential) filter
        
        y[n] = alpha * x[n] + (1 - alpha) * y[n-1]
        
        Args:
            data: Input signal
            alpha: Filter constant (0 < alpha <= 1)
                  alpha = 1: no filtering (output = input)
                  alpha -> 0: more filtering (slower response)
        
        Returns:
            filtered_data: Filtered signal
        """
        filtered = np.zeros_like(data)
        filtered[0] = data[0]  # Initialize with first value
        
        for i in range(1, len(data)):
            filtered[i] = alpha * data[i] + (1 - alpha) * filtered[i-1]
        
        return filtered
    
    def calculate_fft(self, data, sampling_rate=None):
        """
        Calculate FFT magnitude spectrum
        
        Args:
            data: Input signal
            sampling_rate: Sampling rate of the data (uses self.fs if None)
        """
        if sampling_rate is None:
            sampling_rate = self.fs
            
        n = len(data)
        fft_vals = np.fft.rfft(data)
        fft_mag = np.abs(fft_vals) * 2 / n  # Normalize
        fft_freq = np.fft.rfftfreq(n, 1/sampling_rate)
        return fft_freq, fft_mag
    
    def analyze_all_overlaps(self, filter_alpha=None):
        """
        Analyze with different overlap ratios
        
        Args:
            filter_alpha: Recursive filter constant (None = no filtering)
        """
        # Define overlap scenarios
        overlaps = [
            (0.0, "Head-to-tail (0% overlap)"),
            (0.5, "50% overlap"),
            (0.75, "75% overlap"),
            (0.90, "90% overlap"),
            (0.95, "95% overlap (near sliding)")
        ]
        
        results = {}
        
        for overlap_ratio, label in overlaps:
            rms_vals, time_rms, eff_rate = self.calculate_rms_sliding(overlap_ratio)
            
            # Apply filtering if requested
            if filter_alpha is not None:
                rms_filtered = self.apply_recursive_filter(rms_vals, filter_alpha)
            else:
                rms_filtered = None
            
            # Calculate FFT for both unfiltered and filtered
            fft_freq, fft_mag = self.calculate_fft(rms_vals, sampling_rate=eff_rate)
            
            if rms_filtered is not None:
                fft_freq_filt, fft_mag_filt = self.calculate_fft(rms_filtered, sampling_rate=eff_rate)
            else:
                fft_freq_filt, fft_mag_filt = None, None
            
            results[label] = {
                'overlap_ratio': overlap_ratio,
                'rms_values': rms_vals,
                'rms_filtered': rms_filtered,
                'time_rms': time_rms,
                'effective_rate': eff_rate,
                'fft_freq': fft_freq,
                'fft_mag': fft_mag,
                'fft_freq_filtered': fft_freq_filt,
                'fft_mag_filtered': fft_mag_filt,
                'output_samples': len(rms_vals),
                'filter_alpha': filter_alpha
            }
            
            print(f"{label}:")
            print(f"  Output samples: {len(rms_vals)}")
            print(f"  Effective rate: {eff_rate:.1f} Hz")
            print(f"  Decimation factor: {self.fs/eff_rate:.1f}x")
            if filter_alpha is not None:
                print(f"  Filter alpha: {filter_alpha}")
            print()
        
        return results
    
    def plot_comprehensive_analysis(self, results, selected_overlaps=None):
        """Create comprehensive visualization with interactive features"""
        if selected_overlaps is None:
            selected_overlaps = list(results.keys())
        
        fig = plt.figure(figsize=(16, 10))
        fig.canvas.manager.set_window_title('Figure 1 - Raw Data Overview')
        
        # Setup key handler
        def on_key(event):
            if event.key == 'escape':
                print("\nESC pressed - closing plots...")
                self.stop_requested = True
                plt.close('all')
            elif event.key == 'h':
                print("\n=== Keyboard Shortcuts ===")
                print("ESC: Close all plots")
                print("H: Show this help")
                print("Home/R: Reset view to original")
        
        fig.canvas.mpl_connect('key_press_event', on_key)
        
        # Create grid
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        # 1. Raw signal
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(self.time, self.data, 'b-', linewidth=0.5, alpha=0.7)
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Amplitude')
        ax1.set_title(f'Raw Signal ({self.fs} Hz, {len(self.data)} samples)')
        ax1.grid(True, alpha=0.3)
        
        # 2. Raw signal FFT
        ax2 = fig.add_subplot(gs[1, :])
        fft_freq_raw, fft_mag_raw = self.calculate_fft(self.data)
        ax2.semilogy(fft_freq_raw, fft_mag_raw, 'b-', linewidth=1, alpha=0.7)
        ax2.set_xlabel('Frequency (Hz)')
        ax2.set_ylabel('Magnitude')
        ax2.set_title('Raw Signal FFT Spectrum')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim([0, self.fs/2])
        
        # 3. Output sample counts
        ax4 = fig.add_subplot(gs[2, 0])
        colors = ['red', 'orange', 'green', 'blue', 'purple']
        color_map = {label: color for label, color in zip(results.keys(), colors)}
        
        selected_results = {k: v for k, v in results.items() if k in selected_overlaps}
        labels_short = [k.split('(')[0].strip() for k in selected_results.keys()]
        sample_counts = [selected_results[k]['output_samples'] for k in selected_results.keys()]
        plot_colors = [color_map[k] for k in selected_results.keys()]
        
        bars = ax4.bar(range(len(labels_short)), sample_counts, color=plot_colors, alpha=0.7)
        ax4.set_xticks(range(len(labels_short)))
        ax4.set_xticklabels(labels_short, rotation=45, ha='right', fontsize=8)
        ax4.set_ylabel('Output Samples')
        ax4.set_title('Number of Output Samples vs Overlap')
        ax4.grid(True, alpha=0.3, axis='y')
        
        for bar, count in zip(bars, sample_counts):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height, f'{int(count)}',
                    ha='center', va='bottom', fontsize=8)
        
        # 4. Effective rates
        ax_rate = fig.add_subplot(gs[2, 1])
        effective_rates = [selected_results[k]['effective_rate'] for k in selected_results.keys()]
        bars_rate = ax_rate.bar(range(len(labels_short)), effective_rates, color=plot_colors, alpha=0.7)
        ax_rate.set_xticks(range(len(labels_short)))
        ax_rate.set_xticklabels(labels_short, rotation=45, ha='right', fontsize=8)
        ax_rate.set_ylabel('Effective Rate (Hz)')
        ax_rate.set_title('Effective Output Data Rate vs Overlap')
        ax_rate.grid(True, alpha=0.3, axis='y')
        
        for bar, rate in zip(bars_rate, effective_rates):
            height = bar.get_height()
            ax_rate.text(bar.get_x() + bar.get_width()/2., height, f'{rate:.1f}',
                    ha='center', va='bottom', fontsize=8)
        
        plt.suptitle(f'RMS Sliding Window Analysis - Window Size: {self.window_size} samples ({self.window_size/self.fs*1000:.1f} ms)', 
                     fontsize=14, fontweight='bold')
        
        return fig
    
    def plot_rms_comparison(self, results, selected_overlaps=None):
        """Create RMS time series comparison plot"""
        if selected_overlaps is None:
            selected_overlaps = list(results.keys())
        
        fig = plt.figure(figsize=(16, 10))
        fig.canvas.manager.set_window_title('Figure 2 - RMS Time Series Comparison')
        
        def on_key(event):
            if event.key == 'escape':
                self.stop_requested = True
                plt.close('all')
            elif event.key == 'h':
                print("\n=== Keyboard Shortcuts ===")
                print("Click legend: Toggle trace visibility")
        
        fig.canvas.mpl_connect('key_press_event', on_key)
        
        colors = ['red', 'orange', 'green', 'blue', 'purple']
        color_map = {label: color for label, color in zip(results.keys(), colors)}
        
        has_filtered = any(results[k].get('rms_filtered') is not None for k in selected_overlaps if k in results)
        
        ax = fig.add_subplot(111)
        lines_rms = []
        
        for label in selected_overlaps:
            if label in results:
                data = results[label]
                color = color_map[label]
                
                line, = ax.plot(data['time_rms'], data['rms_values'], 
                        label=f"{label} ({data['effective_rate']:.0f} Hz)",
                        linewidth=1.5, alpha=0.7, color=color)
                lines_rms.append(line)
                
                if data.get('rms_filtered') is not None:
                    line, = ax.plot(data['time_rms'], data['rms_filtered'],
                            linestyle='--', linewidth=2, alpha=0.9, color=color,
                            label=f"{label} - filtered")
                    lines_rms.append(line)
        
        ax.set_xlabel('Time (s)', fontsize=12)
        ax.set_ylabel('RMS Value', fontsize=12)
        title_suffix = f" (α={results[selected_overlaps[0]]['filter_alpha']})" if has_filtered else ""
        ax.set_title(f'RMS with Different Window Overlaps (Window={self.window_size}){title_suffix}\n' +
                    'Click legend to show/hide traces', fontsize=14, fontweight='bold')
        leg = ax.legend(fontsize=10, ncol=2, loc='best')
        ax.grid(True, alpha=0.3)
        
        # Interactive legend
        lined = {legline: origline for legline, origline in zip(leg.get_lines(), lines_rms)}
        for legline in leg.get_lines():
            legline.set_picker(5)
        
        def on_pick(event):
            legline = event.artist
            if legline in lined:
                origline = lined[legline]
                visible = not origline.get_visible()
                origline.set_visible(visible)
                legline.set_alpha(1.0 if visible else 0.2)
                fig.canvas.draw()
        
        fig.canvas.mpl_connect('pick_event', on_pick)
        return fig
    
    def plot_fft_comparison(self, results, selected_overlaps=None):
        """Create FFT comparison plot (log scale)"""
        if selected_overlaps is None:
            selected_overlaps = list(results.keys())
        
        fig = plt.figure(figsize=(16, 8))
        fig.canvas.manager.set_window_title('Figure 3 - FFT Spectrum Comparison')
        
        def on_key(event):
            if event.key == 'escape':
                self.stop_requested = True
                plt.close('all')
        
        fig.canvas.mpl_connect('key_press_event', on_key)
        
        colors = ['red', 'orange', 'green', 'blue', 'purple']
        color_map = {label: color for label, color in zip(results.keys(), colors)}
        
        ax = fig.add_subplot(111)
        lines_fft = []
        
        for label in selected_overlaps:
            if label in results:
                data = results[label]
                color = color_map[label]
                
                line, = ax.semilogy(data['fft_freq'], data['fft_mag'], 
                            label=f"{label.split('(')[0].strip()}", 
                            linewidth=1.5, alpha=0.7, color=color)
                lines_fft.append(line)
                
                if data.get('fft_mag_filtered') is not None:
                    line, = ax.semilogy(data['fft_freq_filtered'], data['fft_mag_filtered'],
                                linestyle='--', linewidth=2, alpha=0.9, color=color,
                                label=f"{label.split('(')[0].strip()} - filtered")
                    lines_fft.append(line)
        
        ax.set_xlabel('Frequency (Hz)', fontsize=12)
        ax.set_ylabel('Magnitude (log)', fontsize=12)
        ax.set_title('FFT Spectrum Comparison - Click legend to toggle', fontsize=14, fontweight='bold')
        leg = ax.legend(fontsize=10, ncol=2, loc='best')
        ax.grid(True, alpha=0.3)
        
        # Interactive legend
        lined = {legline: origline for legline, origline in zip(leg.get_lines(), lines_fft)}
        for legline in leg.get_lines():
            legline.set_picker(5)
        
        def on_pick(event):
            legline = event.artist
            if legline in lined:
                origline = lined[legline]
                visible = not origline.get_visible()
                origline.set_visible(visible)
                legline.set_alpha(1.0 if visible else 0.2)
                fig.canvas.draw()
        
        fig.canvas.mpl_connect('pick_event', on_pick)
        return fig
    
    def plot_detailed_comparison(self, results):
        """Create detailed side-by-side comparison"""
        n_results = len(results)
        fig, axes = plt.subplots(n_results, 2, figsize=(14, 3*n_results))
        fig.canvas.manager.set_window_title('Figure 4 - Detailed Per-Overlap Analysis')
        
        def on_key(event):
            if event.key == 'escape':
                self.stop_requested = True
                plt.close('all')
        
        fig.canvas.mpl_connect('key_press_event', on_key)
        
        if n_results == 1:
            axes = axes.reshape(1, -1)
        
        colors = ['red', 'orange', 'green', 'blue', 'purple']
        
        for idx, ((label, data), color) in enumerate(zip(results.items(), colors)):
            # Time domain
            ax_time = axes[idx, 0]
            ax_time.plot(data['time_rms'], data['rms_values'], 
                        color=color, linewidth=1, alpha=0.7, label='Unfiltered')
            
            if data.get('rms_filtered') is not None:
                ax_time.plot(data['time_rms'], data['rms_filtered'],
                           color=color, linewidth=1.5, linestyle='--', alpha=0.9, label='Filtered')
            
            ax_time.set_xlabel('Time (s)')
            ax_time.set_ylabel('RMS Value')
            title = f'{label}\n{data["output_samples"]} samples @ {data["effective_rate"]:.1f} Hz'
            if data.get('filter_alpha') is not None:
                title += f', α={data["filter_alpha"]}'
            ax_time.set_title(title)
            ax_time.legend(fontsize=8)
            ax_time.grid(True, alpha=0.3)
            
            # Frequency domain
            ax_freq = axes[idx, 1]
            ax_freq.semilogy(data['fft_freq'], data['fft_mag'], 
                           color=color, linewidth=1, alpha=0.7, label='Unfiltered')
            
            if data.get('fft_mag_filtered') is not None:
                ax_freq.semilogy(data['fft_freq_filtered'], data['fft_mag_filtered'],
                               color=color, linewidth=1.5, linestyle='--', alpha=0.9, label='Filtered')
            
            ax_freq.set_xlabel('Frequency (Hz)')
            ax_freq.set_ylabel('Magnitude (log)')
            nyquist = data['effective_rate'] / 2
            ax_freq.set_title(f'FFT Spectrum (Nyquist: {nyquist:.1f} Hz)')
            ax_freq.grid(True, alpha=0.3)
            ax_freq.axvline(nyquist, color='red', linestyle=':', alpha=0.5, linewidth=1)
            ax_freq.legend(fontsize=8)
        
        plt.tight_layout()
        return fig


def get_filter_alpha():
    """Dialog to get recursive filter alpha value"""
    root = tk.Tk()
    root.title("Recursive Filter Settings")
    root.geometry("400x250")
    
    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - (root.winfo_width() // 2)
    y = (root.winfo_screenheight() // 2) - (root.winfo_height() // 2)
    root.geometry(f'+{x}+{y}')
    
    result = [None]
    
    main_frame = tk.Frame(root, padx=20, pady=20)
    main_frame.pack(fill=tk.BOTH, expand=True)
    
    info_label = tk.Label(main_frame, 
                         text="Recursive Filter: y[n] = α·x[n] + (1-α)·y[n-1]\n\n"
                              "α = 1.0: No filtering (output = input)\n"
                              "α → 0: More filtering (slower response)",
                         justify=tk.LEFT, font=('Arial', 9))
    info_label.pack(pady=10)
    
    enable_var = tk.BooleanVar(value=False)
    enable_check = tk.Checkbutton(main_frame, text="Enable recursive filtering", 
                                 variable=enable_var, font=('Arial', 10, 'bold'))
    enable_check.pack(pady=5)
    
    alpha_frame = tk.Frame(main_frame)
    alpha_frame.pack(pady=10)
    
    alpha_label = tk.Label(alpha_frame, text="Filter constant α:", font=('Arial', 9))
    alpha_label.pack(side=tk.LEFT, padx=5)
    
    alpha_entry = tk.Entry(alpha_frame, width=10, font=('Arial', 10))
    alpha_entry.insert(0, "0.1")
    alpha_entry.pack(side=tk.LEFT, padx=5)
    
    hint_label = tk.Label(alpha_frame, text="(0 < α ≤ 1)", font=('Arial', 8), fg='gray')
    hint_label.pack(side=tk.LEFT, padx=5)
    
    def on_ok(event=None):
        if enable_var.get():
            try:
                alpha = float(alpha_entry.get())
                if 0 < alpha <= 1:
                    result[0] = alpha
                    root.destroy()
                else:
                    messagebox.showerror("Invalid Value", 
                                          "Alpha must be between 0 and 1 (exclusive of 0)",
                                          parent=root)
            except ValueError:
                messagebox.showerror("Invalid Value", 
                                      "Please enter a valid number",
                                      parent=root)
        else:
            result[0] = None
            root.destroy()
    
    def on_cancel(event=None):
        result[0] = None
        root.destroy()
    
    button_frame = tk.Frame(main_frame)
    button_frame.pack(pady=15)
    
    ok_btn = tk.Button(button_frame, text="OK", command=on_ok, width=10, 
                       bg='lightblue', font=('Arial', 10, 'bold'))
    ok_btn.pack(side=tk.LEFT, padx=5)
    
    cancel_btn = tk.Button(button_frame, text="Cancel", command=on_cancel, width=10,
                           font=('Arial', 10))
    cancel_btn.pack(side=tk.LEFT, padx=5)
    
    root.bind('<Return>', on_ok)
    root.bind('<Escape>', on_cancel)
    
    root.lift()
    root.attributes('-topmost', True)
    root.after_idle(root.attributes, '-topmost', False)
    root.focus_force()
    
    root.protocol("WM_DELETE_WINDOW", on_cancel)
    
    root.mainloop()
    
    return result[0]


def select_file():
    """Open a file dialog to select the data file"""
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    
    filepath = filedialog.askopenfilename(
        title="Select Data File",
        filetypes=[
            ("Text files", "*.txt"),
            ("Tab-separated", "*.tsv"),
            ("CSV files", "*.csv"),
            ("All files", "*.*")
        ]
    )
    
    root.destroy()
    return filepath


def main():
    """Main execution function"""
    print("Please select your data file...")
    filepath = select_file()
    
    if not filepath:
        print("No file selected. Exiting.")
        return
    
    print(f"Selected file: {filepath}")
    print("=" * 60)
    
    # Create analyzer
    analyzer = RMSAnalyzer(filepath, sampling_rate=2000, window_size=32)
    
    # Get filter settings
    print("\nOpening filter settings dialog...")
    filter_alpha = get_filter_alpha()
    
    if filter_alpha is not None:
        print(f"Recursive filter enabled with α = {filter_alpha}")
    else:
        print("No filtering will be applied")
    
    # Perform analysis
    print("\nAnalyzing with different overlap ratios...")
    print("=" * 60)
    results = analyzer.analyze_all_overlaps(filter_alpha=filter_alpha)
    
    if analyzer.stop_requested:
        print("Analysis stopped by user.")
        return
    
    print(f"\nAll {len(results)} overlap ratios will be displayed")
    print("Use interactive legends to show/hide specific traces")
    
    # Create visualizations
    print("\nCreating comprehensive analysis plot...")
    print("=" * 60)
    print("INTERACTIVE CONTROLS:")
    print("  Toolbar: Use pan/zoom buttons in figure toolbar")
    print("  ESC: Close all plots")
    print("  H: Show help")
    print("  Home/R: Reset view")
    print("  Mouse wheel: Zoom in/out")
    print("  Click legend: Toggle trace visibility (Figures 2-3)")
    print("=" * 60)
    fig1 = analyzer.plot_comprehensive_analysis(results)
    
    if analyzer.stop_requested:
        return
    
    print("Creating RMS comparison plot...")
    fig2 = analyzer.plot_rms_comparison(results)
    
    if analyzer.stop_requested:
        return
    
    print("Creating FFT comparison plot...")
    fig3 = analyzer.plot_fft_comparison(results)
    
    if analyzer.stop_requested:
        return
    
    print("Creating detailed comparison plot...")
    fig4 = analyzer.plot_detailed_comparison(results)
    
    if analyzer.stop_requested:
        return
    
    plt.show(block=True)  # Keep windows open until user closes them
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()