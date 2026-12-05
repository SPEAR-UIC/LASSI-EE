import numpy as np
from math import comb
import pandas as pd
from pathlib import Path
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns

# Configuration
SUBFOLDER = "o4-mini"  # set to "" or None to use just 'data' without a subfolder
FILENAME_FILTER = "jacobi"  # e.g., "jacobi" to only process files containing "jacobi"

# App and device filters for the multiapplication plot
MULTIAPP_FILTERS = []  #, "layout", "entropy", "all-pairs-distance"]  #["randomAccess", "chacha20", "colorwheel", "bsearch"]  #, "jacobi", "layout", "entropy", "all-pairs-distance"]  # List of app filters for multi-app plots
MULTIAPP_GPU_FILTER = "A100"  # Set to "MI100", "A100", or None for all GPUs

# Toggle what to compute
COMPUTE_PASS_AT_K = True
COMPUTE_ENERGY_REDUCTION = True
COMPUTE_EXPECTED_ENERGY_REDUCTION = True

# Add plotting configuration
PLOT_RESULTS = True
PLOT_CROSSDEVICE = False  # Not needed for single device
PLOT_SINGLEDEVICE = True
PLOT_EXPECTED_ENERGY_REDUCTION = True
PLOT_HEATMAP = False
PLOT_SCATTER = False

# ============================================================================
# COLOR CONFIGURATION (Colorblind-safe Wong palette)
# ============================================================================
# Base colors (optimized for k=3, middle intensity)
COLOR_VANILLA_BASE = '#0173B2'    # Blue - for Vanilla LLM (base_v1)
COLOR_LASSI_BASE = '#DE8F05'      # Orange - for LASSI-EE (lassiee)

# Color intensity adjustments for different k values
# k=1: darkest (1.0 = full intensity)
# k=3: middle (0.7 = base color)
# k=5: lightest (0.5 = most blended with white)
K_COLOR_INTENSITIES = {
    1: 1.0,    # Darkest - full intensity
    3: 0.7,    # Middle - base color intensity
    5: 0.5     # Lightest - most blended
}

# Zero-case colors (very light versions)
ZERO_CASE_ALPHA = 0.4  # Multiplier for zero-reduction cases

# Pass@k configuration
PASS_COLUMNS = ["base_v1_valid", "lassiee_valid"]

# Energy reduction configuration
SOURCE_ENERGY_COL = "source_v0_energy_J"
BASELINE_ENERGY_COL = "base_v1_energy_J"
LASSI_ENERGY_COL = "lassiee_energy_J"
ENERGY_COLUMNS = [BASELINE_ENERGY_COL, LASSI_ENERGY_COL]

# Device information column
GPU_VENDOR_COL = "gpu_vendor"

# Common configuration
K_VALUES = (1, 3, 5)
BOOTSTRAP_SAMPLES = 5000
RANDOM_SEED = 42


def pass_at_k(n, c, k):
    k = min(k, n)
    if n == 0 or c == 0: 
        return 0.0
    return 1.0 - comb(n - c, k) / comb(n, k)



def passatk_point_and_ci(y, ks=K_VALUES, B=BOOTSTRAP_SAMPLES, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    n = len(y); c = int(y.sum())
    out = {}
    for k in ks:
        est = pass_at_k(n, c, k)
        boots = np.empty(B, dtype=float)
        for b in range(B):
            sample = rng.choice(y, size=n, replace=True)
            cb = int(sample.sum())
            boots[b] = pass_at_k(n, cb, k)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[k] = (est, lo, hi)
    return out


def get_stage_colors_for_k(k_values):
    """
    Generate color palettes for each stage at different k values.
    Returns nested dict: colors[k][stage] = RGB tuple
    """
    import matplotlib.colors as mcolors
    
    colors = {}
    zero_colors = {}
    
    for k in k_values:
        colors[k] = {}
        zero_colors[k] = {}
        
        # Get intensity for this k value
        alpha = K_COLOR_INTENSITIES.get(k, 0.7)
        
        for stage, base_color in [('base_v1', COLOR_VANILLA_BASE), 
                                   ('lassiee', COLOR_LASSI_BASE)]:
            # Convert hex to RGB
            rgb = mcolors.hex2color(base_color)
            
            # Blend with white: new_color = alpha * original + (1-alpha) * white
            lighter_rgb = tuple(alpha * c + (1 - alpha) * 1.0 for c in rgb)
            colors[k][stage] = lighter_rgb
            
            # Even lighter version for zero cases
            zero_alpha = alpha * ZERO_CASE_ALPHA
            zero_rgb = tuple(zero_alpha * c + (1 - zero_alpha) * 1.0 for c in rgb)
            zero_colors[k][stage] = zero_rgb
    
    return colors, zero_colors


def get_gpu_stage_colors_for_k(k_values, gpu_vendors):
    """
    Generate color palettes for GPU+stage combinations at different k values.
    Returns nested dict: colors[k][stage][gpu] = RGB tuple
    
    Used for plots that compare both GPU vendors.
    """
    import matplotlib.colors as mcolors
    
    # Base colors for each stage
    base_colors_by_stage = {
        'base_v1': COLOR_VANILLA_BASE,
        'lassiee': COLOR_LASSI_BASE
    }
    
    # Create variations for different GPUs (slightly different hues)
    # AMD: use base color
    # NVIDIA: lighten the base color slightly to differentiate
    gpu_color_shifts = {
        'AMD': 0.0,      # No shift - use base color
        'NVIDIA': 0.15   # Lighten by 15% to differentiate from AMD
    }
    
    colors = {}
    zero_colors = {}
    
    for k in k_values:
        colors[k] = {}
        zero_colors[k] = {}
        
        alpha = K_COLOR_INTENSITIES.get(k, 0.7)
        
        for stage, base_color_hex in base_colors_by_stage.items():
            colors[k][stage] = {}
            zero_colors[k][stage] = {}
            
            rgb_base = mcolors.hex2color(base_color_hex)
            
            for gpu in gpu_vendors:
                shift = gpu_color_shifts.get(gpu, 0.0)
                
                # Apply GPU-specific shift (blend more with white for NVIDIA)
                gpu_alpha = alpha * (1.0 - shift)
                lighter_rgb = tuple(gpu_alpha * c + (1 - gpu_alpha) * 1.0 for c in rgb_base)
                colors[k][stage][gpu] = lighter_rgb
                
                # Zero case colors
                zero_alpha = gpu_alpha * ZERO_CASE_ALPHA
                zero_rgb = tuple(zero_alpha * c + (1 - zero_alpha) * 1.0 for c in rgb_base)
                zero_colors[k][stage][gpu] = zero_rgb
    
    return colors, zero_colors


def energy_reduction_at_k(avg_source_energy, candidate_energies, k, len_df, n_simulations=1000):
    """
    Calculate expected maximum energy reduction when selecting best from k candidates.
    """
    if avg_source_energy <= 0:
        return 0.0
    
    if len(candidate_energies) == 0 or k <= 0:
        return 0.0
    
    # Remove NaN values
    valid_candidates = candidate_energies[~np.isnan(candidate_energies)]
    
    if len(valid_candidates) == 0:
        return 0.0
    
    # Calculate relative reductions for all valid candidates
    reductions = (avg_source_energy - valid_candidates) / avg_source_energy
    reductions = np.maximum(reductions, 0.0)  # Clip negative values to 0
    
    if len(reductions) == 0:
        return 0.0

    # Short-circuit: if all reductions are zero, return 0 immediately
    if np.all(reductions == 0.0):
        return 0.0
    
    # Special case: if k=1, return the expected value (mean)
    if k == 1:
        return np.mean(reductions)
    
    # For k > 1: Monte Carlo simulation of expected maximum
    # Use vectorized operations for speed
    # Sample k reduction values (with replacement) from the empirical distribution
    # of valid candidate reductions, then take max. Repeat to estimate expectation.
    sampled_reductions = np.random.choice(reductions, size=(n_simulations, k), replace=True)
    max_reductions = np.max(sampled_reductions, axis=1)
    
    print(f"    FILTERING: {len_df} total runs → {len(candidate_energies)} valid candidates")
    print(f"    SAMPLING: All Monte Carlo samples drawn from these {len(candidate_energies)} valid candidates only")

    return np.mean(max_reductions)


def energy_reduction_point_and_ci(df, source_col, candidate_col, valid_col, ks=K_VALUES, B=BOOTSTRAP_SAMPLES, seed=RANDOM_SEED):
    """
    Calculate energy_reduction@k using expected maximum approach with confidence intervals.
    
    Mathematical definition:
    energy_reduction@k = E[max{max(0, (E_source - E_i) / E_source) | E_i ∈ c_k}]
    
    Where:
    - c_k represents k candidates sampled from VALID solutions only
    - E_source is the average source energy across all runs
    - E_i are candidate energies from functionally valid codes only
    """
    
    rng = np.random.default_rng(seed)
    
    # Calculate average source energy across all runs
    # Step 1: Calculate robust baseline from all source energy measurement
    source_energies = df[source_col].dropna()
    if len(source_energies) == 0:
        return {k: (0.0, 0.0, 0.0) for k in ks}, 0, 0
    
    avg_source_energy = source_energies.mean()
    
    # Get all valid candidate energies
    # Step 2: Filter to ONLY functionally valid candidates with energy data
    # This implements the constraint: E_i ∈ c_k where c_k ⊆ {valid solutions}
    valid_mask = (df[valid_col] == "VALID") & df[candidate_col].notna()
    candidate_energies = df.loc[valid_mask, candidate_col].to_numpy()
    
    if len(candidate_energies) == 0:
        return {k: (0.0, 0.0, 0.0) for k in ks}, 0, len(source_energies)
    
    # Pre-calculate reductions once: happens only on the filtered subset of valid codes
    # Step 3: Pre-compute energy reduction ratios for ALL valid candidates
    # This is an optimization: instead of recomputing (E_source - E_i)/E_source 
    # during each Monte Carlo sample, we compute once and sample from results
    reductions = (avg_source_energy - candidate_energies) / avg_source_energy
    reductions = np.maximum(reductions, 0.0)
    sorted_reductions = np.sort(reductions)[::-1]
    
    print(f"    DEBUG SUMMARY: n_valid_candidates={len(candidate_energies)}")
    print(f"    DEBUG SUMMARY: avg_source_energy={avg_source_energy:.3f}")
    print(f"    DEBUG SUMMARY: candidates_with_reduction={np.sum(reductions > 0)}")
    print(f"    DEBUG SUMMARY: top_5_reductions={sorted_reductions[:5]}")
    print(f"    DEBUG SUMMARY: mean_reduction={np.mean(reductions):.3f}")
    
    out = {}
    
    # Short-circuit if all reductions are zero
    if np.all(reductions == 0.0):
        return {k: (0.0, 0.0, 0.0) for k in ks}, len(candidate_energies), len(source_energies)
    
    for k in ks:
        # Calculate point estimate using expected maximum
        est = energy_reduction_at_k(avg_source_energy, candidate_energies, k, len(df), n_simulations=500)  # Reduced simulations
        
        # MUCH faster bootstrap: bootstrap the reductions, not the full simulation
        if k == 1:
            # For k=1, just bootstrap the mean
            boots = np.empty(B, dtype=float)
            for b in range(B):
                boot_reductions = rng.choice(reductions, size=len(reductions), replace=True)
                boots[b] = np.mean(boot_reductions)
        else:
            # For k>1, pre-compute many max samples, then bootstrap those
            n_max_samples = 2000  # Pre-compute this many max values
            sampled_reductions = rng.choice(reductions, size=(n_max_samples, k), replace=True)
            max_samples = np.max(sampled_reductions, axis=1)
            
            # Bootstrap from the pre-computed max samples
            boots = np.empty(B, dtype=float)
            for b in range(B):
                boot_max_samples = rng.choice(max_samples, size=len(max_samples), replace=True)
                boots[b] = np.mean(boot_max_samples)
        
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[k] = (est, lo, hi)
    
    return out, len(candidate_energies), len(source_energies)


def load_multiapp_results(app_filters, subfolder, gpu_filter=None):
    """
    Load and combine results from multiple applications (each with their own spreadsheets).
    This function is specifically for multi-app comparisons.
    
    Args:
        app_filters: List of filename filters for different applications
        subfolder: Data subfolder to search in
    
    Returns:
        Combined DataFrame with results from all applications
    """
    all_results = []
    
    for app_filter in app_filters:
        print(f"  Loading data for application: '{app_filter}'")
        
        # Build data directory path
        data_dir = Path("data") / subfolder if subfolder else Path("data")
        
        if not data_dir.exists():
            print(f"    Warning: data directory '{data_dir.resolve()}' does not exist.")
            continue
        
        files = sorted(data_dir.glob("*.xlsx"))
        
        # Apply filename filter for this app
        app_files = [f for f in files if app_filter in f.name]
        # Apply GPU filter if specified
        if gpu_filter:
            app_files = [f for f in app_files if gpu_filter in f.name]
            print(f"    Applied GPU filter '{gpu_filter}': {len(app_files)} files remain")
        
        if not app_files:
            print(f"    No files found for '{app_filter}'")
            continue
        
        # Process files for this app
        for xlsx_path in app_files:
            try:
                df = pd.read_excel(xlsx_path)
            except Exception as e:
                print(f"    Warning: failed to read '{xlsx_path.name}': {e}")
                continue
            
            # Extract GPU vendor information
            gpu_vendor = "Unknown"
            if GPU_VENDOR_COL in df.columns:
                gpu_vendors = df[GPU_VENDOR_COL].dropna().unique()
                if len(gpu_vendors) == 1:
                    gpu_vendor = gpu_vendors[0]
                elif len(gpu_vendors) > 1:
                    gpu_vendor = gpu_vendors[0]
            
            # Process pass@k metrics
            if COMPUTE_PASS_AT_K:
                for col in PASS_COLUMNS:
                    if col not in df.columns:
                        print(f"    Column '{col}' not found in {xlsx_path.name}")
                        continue

                    labels = df[col]
                    y = (labels == "VALID").astype(int).to_numpy()
                    print(f"    Processing {col}: {len(y)} samples, {y.sum()} valid")

                    if len(y) == 0:
                        print(f"    Warning: No data for column '{col}' in {xlsx_path.name}")
                        continue
                    
                    try:
                        res = passatk_point_and_ci(y)
                        print(f"    passatk_point_and_ci returned: {type(res)}")
                        
                        if not isinstance(res, dict):
                            print(f"    Error: Expected dict, got {type(res)}: {res}")
                            continue
                            
                    except Exception as e:
                        print(f"    Error in passatk_point_and_ci: {e}")
                        continue
                    
                    for k, (est, lo, hi) in sorted(res.items()):
                        all_results.append({
                            'file': xlsx_path.name,
                            'app_name': app_filter,  # Clean app identifier
                            'metric_type': 'pass_at_k',
                            'stage': col.replace('_valid', ''),
                            'gpu_vendor': gpu_vendor,
                            'k': k,
                            'estimate': est,
                            'ci_lower': lo,
                            'ci_upper': hi,
                            'n_samples': len(y),
                            'n_valid': int(y.sum())
                        })
            
            # Process energy reduction@k metrics
            if COMPUTE_ENERGY_REDUCTION:
                if SOURCE_ENERGY_COL not in df.columns:
                    print(f"    Source energy column '{SOURCE_ENERGY_COL}' not found in {xlsx_path.name}")
                    continue
                
                for col in ENERGY_COLUMNS:
                    if col not in df.columns:
                        print(f"    Energy column '{col}' not found in {xlsx_path.name}")
                        continue
                    
                    stage_name = col.replace('_energy_J', '')
                    valid_col = f"{stage_name}_valid"
                    
                    if valid_col not in df.columns:
                        print(f"    Valid column '{valid_col}' not found in {xlsx_path.name}")
                        continue
                    
                    try:
                        res, len_candidate_energies, len_source_energies = energy_reduction_point_and_ci(df, SOURCE_ENERGY_COL, col, valid_col)
                        
                        if not isinstance(res, dict):
                            print(f"    Error: Expected dict from energy_reduction_point_and_ci, got {type(res)}: {res}")
                            continue
                            
                    except Exception as e:
                        print(f"    Error in energy_reduction_point_and_ci: {e}")
                        continue
                    
                    valid_mask = (df[valid_col] == "VALID") & df[col].notna() & df[SOURCE_ENERGY_COL].notna()
                    n_valid_for_energy = valid_mask.sum()
                    
                    if n_valid_for_energy == 0:
                        continue
                    
                    for k, (est, lo, hi) in sorted(res.items()):
                        all_results.append({
                            'file': xlsx_path.name,
                            'app_name': app_filter,  # Clean app identifier
                            'metric_type': 'energy_reduction_at_k',
                            'stage': stage_name,
                            'gpu_vendor': gpu_vendor,
                            'k': k,
                            'estimate': est,
                            'ci_lower': lo,
                            'ci_upper': hi,
                            'n_samples': n_valid_for_energy,
                            'n_valid_energy': n_valid_for_energy,
                            'source_energy_mean': df[SOURCE_ENERGY_COL].mean(),
                            'source_energy_std': df[SOURCE_ENERGY_COL].std()
                        })
    
    print(f"  Total results collected: {len(all_results)}")
    return pd.DataFrame(all_results) if all_results else pd.DataFrame()


def create_comparison_plot(results_df, k_value=1, save_path=None):
    """
    Create a grouped bar plot comparing pass@k and energy_reduction@k metrics
    across GPU vendors and stages.
    """
    # Filter for the specific k value
    plot_data = results_df[results_df['k'] == k_value].copy()
    
    if plot_data.empty:
        print(f"No data found for k={k_value}")
        return
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Define colors for each stage
    colors = {
        'base_v1': '#2E86AB',      # Blue
        'lassiee': '#A23B72'       # Purple/Pink
    }
    
    # Define x-axis positions
    group_width = 0.8
    bar_width = 0.18
    
    # Group positions: pass@k AMD, pass@k NVIDIA, energy_reduction AMD, energy_reduction NVIDIA
    group_positions = [0, 1, 2.5, 3.5]
    group_labels = ['pass@k\n(AMD)', 'pass@k\n(NVIDIA)', 'energy_reduction@k\n(AMD)', 'energy_reduction@k\n(NVIDIA)']
    
    # Process each group
    bars = []
    labels = []
    
    for i, (group_pos, group_label) in enumerate(zip(group_positions, group_labels)):
        # Determine metric type and GPU vendor for this group
        if 'pass@k' in group_label:
            metric_type = 'pass_at_k'
            gpu_vendor = 'AMD' if 'AMD' in group_label else 'NVIDIA'
        else:
            metric_type = 'energy_reduction_at_k'
            gpu_vendor = 'AMD' if 'AMD' in group_label else 'NVIDIA'
        
        # Filter data for this group
        group_data = plot_data[
            (plot_data['metric_type'] == metric_type) & 
            (plot_data['gpu_vendor'] == gpu_vendor)
        ]
        
        # Plot bars for each stage
        for j, stage in enumerate(['base_v1', 'lassiee']):
            stage_data = group_data[group_data['stage'] == stage]
            
            if not stage_data.empty:
                x_pos = group_pos + (j - 0.5) * bar_width
                estimate = stage_data['estimate'].iloc[0]
                ci_lower = stage_data['ci_lower'].iloc[0]
                ci_upper = stage_data['ci_upper'].iloc[0]
                
                # Calculate error bar
                error = [[estimate - ci_lower], [ci_upper - estimate]]
                
                bar = ax.bar(x_pos, estimate, bar_width, 
                           color=colors[stage], alpha=0.8, 
                           label=stage if i == 0 else "")
                
                # Add error bars
                ax.errorbar(x_pos, estimate, yerr=error, 
                          fmt='none', color='black', capsize=3, capthick=1)
                
                # Store for legend (only first group)
                if i == 0:
                    bars.append(bar)
                    labels.append(stage)
    
    # Customize plot
    ax.set_xlabel('Metric Type and GPU Vendor', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'Metric Value (k={k_value})', fontsize=12, fontweight='bold')
    ax.set_title(f'Comparison of pass@{k_value} and energy_reduction@{k_value} Across GPU Vendors and Stages', 
                fontsize=14, fontweight='bold', pad=20)
    
    # Set x-axis
    ax.set_xticks(group_positions)
    ax.set_xticklabels(group_labels, fontsize=11)
    
    # Add legend
    ax.legend(bars, labels, title='Stage', loc='upper right', fontsize=11)
    
    # Add grid for better readability
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_axisbelow(True)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save plot if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()
    return fig


def create_crossdevice_comparison_plot(results_df, save_path=None, min_bar_height=0.01):
    """
    Create a grouped bar plot with k values grouped together, then stages within each k group.
    Added min_bar_height parameter to show zero-reduction cases.
    For comparing results of ONE APP on MULTIPLE DEVICE TYPES
    """
    # Get all k values
    k_values = sorted(results_df['k'].unique())
    
    if results_df.empty:
        print("No data found for plotting")
        return
    
    # Create figure with adjusted size
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Define colors for each stage with different intensities for each k value
    # base_colors = {
    #     'base_v1': '#1B5A7A',      # Darker blue
    #     'lassiee': '#7A2951'       # Darker purple/pink
    # }

    # Create color variations for different k values (darker to lighter)
    # colors = {}
    # zero_colors = {}

    # Generate colors using the Wong colorblind-safe configurable system
    colors, zero_colors = get_stage_colors_for_k(k_values)

    # Color intensities for k=1, k=3, k=5 (darkest to lightest)
    k_alphas = {1: 1.0, 3: 0.7, 5: 0.5}  # Full intensity, 70%, 50%

    import matplotlib.colors as mcolors
    for k in k_values:
        colors[k] = {}
        zero_colors[k] = {}
        for stage in ['base_v1', 'lassiee']:
            # Create lighter versions by blending with white
            base_color = base_colors[stage]
            alpha = k_alphas.get(k, 0.5)
            
            # Convert hex to RGB, blend with white, convert back
            rgb = mcolors.hex2color(base_color)
            # Blend with white: new_color = alpha * original + (1-alpha) * white
            lighter_rgb = tuple(alpha * c + (1 - alpha) * 1.0 for c in rgb)
            colors[k][stage] = lighter_rgb
            
            # Even lighter version for zero cases
            zero_alpha = alpha * 0.4  # Make zero cases much lighter
            zero_rgb = tuple(zero_alpha * c + (1 - zero_alpha) * 1.0 for c in rgb)
            zero_colors[k][stage] = zero_rgb
    
    # ... existing spacing configuration ...
    main_group_spacing = 2.0
    k_group_spacing = 0.05
    stage_spacing = 0
    bar_width = 0.12
    
    # Main groups
    main_groups = [
        ('pass_at_k', 'AMD', 'pass@k\n(AMD MI100)'),
        ('pass_at_k', 'NVIDIA', 'pass@k\n(NVIDIA A100)'),
        ('energy_reduction_at_k', 'AMD', 'energy_reduction@k\n(AMD MI100)'),
        ('energy_reduction_at_k', 'NVIDIA', 'energy_reduction@k\n(NVIDIA A100)')
    ]
    
    # Calculate positions
    main_group_centers = []
    
    # Track zero-reduction cases for annotation
    zero_cases = []
    
    # Track maximum y value including error bars for proper axis scaling
    max_y_with_error = 0
    
    # Process each main group
    for group_idx, (metric_type, gpu_vendor, group_label) in enumerate(main_groups):
        
        # Filter data for this main group
        group_data = results_df[
            (results_df['metric_type'] == metric_type) & 
            (results_df['gpu_vendor'] == gpu_vendor)
        ]
        
        # Calculate the total width needed for this main group
        k_group_width = 2 * bar_width
        total_width_for_k_groups = len(k_values) * k_group_width + (len(k_values) - 1) * k_group_spacing
        
        # Calculate main group center position
        if group_idx == 0:
            main_group_center = total_width_for_k_groups / 2
        else:
            main_group_center = main_group_centers[-1] + main_group_spacing
        
        main_group_centers.append(main_group_center)
        
        # Calculate starting position for k groups within this main group
        k_groups_start = main_group_center - total_width_for_k_groups / 2
        
        # Plot bars for each k value, then each stage
        for k_idx, k in enumerate(k_values):
            k_group_start = k_groups_start + k_idx * (k_group_width + k_group_spacing)
            
            # Plot bars for each stage within this k group
            for stage_idx, stage in enumerate(['base_v1', 'lassiee']):
                stage_k_data = group_data[
                    (group_data['stage'] == stage) & 
                    (group_data['k'] == k)
                ]
                
                if not stage_k_data.empty:
                    x_pos = k_group_start + stage_idx * bar_width
                    estimate = stage_k_data['estimate'].iloc[0]
                    ci_lower = stage_k_data['ci_lower'].iloc[0]
                    ci_upper = stage_k_data['ci_upper'].iloc[0]
                    
                    # Track maximum y value including error bars
                    max_y_with_error = max(max_y_with_error, ci_upper)
                    
                    # Check if this is a zero-reduction case
                    is_zero_reduction = (estimate == 0.0 and ci_lower == 0.0 and ci_upper == 0.0)
                    
                    if is_zero_reduction:
                        # Use minimum bar height and special styling for zero cases
                        display_height = min_bar_height
                        bar_color = zero_colors[k][stage]  # NEW - use k-specific color
                        bar_alpha = 0.8
                        hatch_pattern = '///'
                        
                        # Store info for annotation
                        n_valid = stage_k_data.get('n_valid_energy', stage_k_data.get('n_samples', 0)).iloc[0]
                        zero_cases.append({
                            'x_pos': x_pos,
                            'stage': stage,
                            'k': k,
                            'metric_type': metric_type,
                            'gpu_vendor': gpu_vendor,
                            'n_valid': n_valid
                        })
                    else:
                        display_height = estimate
                        bar_color = colors[k][stage]  # NEW - use k-specific color
                        bar_alpha = 0.9
                        hatch_pattern = None
                    
                    # Create bar
                    bar = ax.bar(x_pos, display_height, bar_width, 
                               color=bar_color, alpha=bar_alpha,
                               hatch=hatch_pattern,
                               edgecolor='black', linewidth=0.5)
                    
                    # Add error bars (only for non-zero cases)
                    if not is_zero_reduction:
                        # Ensure error bars are non-negative
                        error_lower = max(0, estimate - ci_lower)
                        error_upper = max(0, ci_upper - estimate)
                        error = [[error_lower], [error_upper]]
                        
                        errorbar_obj = ax.errorbar(x_pos, estimate, yerr=error, 
                                  fmt='none', color='black', capsize=2, capthick=0.8,
                                  clip_on=False)
                        # Also disable clipping for the error bar components
                        for line in errorbar_obj[1]:  # yerr lines
                            line.set_clip_on(False)
                        for line in errorbar_obj[2]:  # cap lines
                            line.set_clip_on(False)
            
            # Add k value label below each k group
            k_group_center = k_group_start + k_group_width / 2
            ax.text(k_group_center, -0.05, f'k={k}', ha='center', va='top', 
                   fontsize=9, fontweight='bold', 
                   transform=ax.get_xaxis_transform())
        
        # Add main group label below k labels
        ax.text(main_group_center, -0.12, group_label, ha='center', va='top', 
               fontsize=11, fontweight='bold',
               transform=ax.get_xaxis_transform())
        
        # Add vertical separator between main groups (except after last group)
        if group_idx < len(main_groups) - 1:
            separator_x = main_group_center + main_group_spacing / 2
            ax.axvline(x=separator_x, color='gray', linestyle='--', alpha=0.5)
    
    # Create enhanced legend
    from matplotlib.patches import Patch
    
    legend_elements = [
        Patch(facecolor=colors[1]['base_v1'], label='Vanilla LLM'),
        Patch(facecolor=colors[1]['lassiee'], label='LASSI-EE'),
        Patch(facecolor='white', hatch='///', edgecolor='gray', label='no energy reduction')
    ]
    
    ax.legend(handles=legend_elements, title='LASSI Stage', 
             loc='upper right', fontsize=10)
    
    # Add text annotations for zero cases with vertical text and narrow boxes
    for case in zero_cases:
        # Create vertical text annotation
        ax.annotate(f"n={case['n_valid']}\nno reduction", 
                   xy=(case['x_pos'], min_bar_height), 
                   xytext=(case['x_pos'], min_bar_height + 0.08),
                   ha='center', va='bottom', fontsize=7,
                   rotation=90,  # Rotate text vertically
                   bbox=dict(boxstyle="round,pad=0.20", facecolor='yellow', alpha=0.8),  # Increased padding
                   arrowprops=dict(arrowstyle='->', color='black', lw=0.5),
                   clip_on=False)
    
    # Customize plot
    ax.set_xlabel('Metric @k and GPU Device', fontsize=14, fontweight='bold')
    ax.set_ylabel('Metric @k Value', fontsize=14, fontweight='bold')
    ax.set_title(f'Cross-device comparison: pass@k and energy_reduction@k\nApp: {FILENAME_FILTER} | Grouped by k Values', 
                fontsize=16, fontweight='bold', pad=30)
    
    # Remove x-axis ticks since we have custom labels
    ax.set_xticks([])
    
    # Add grid for better readability
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_axisbelow(True)
    
    # Fix y-axis limits to accommodate all data including error bars
    annotation_space = 0.2 if zero_cases else 0.05  # Extra space for annotations
    # Add more generous margin for error bars
    y_max_needed = max_y_with_error * 1.2 + annotation_space  # Increased from 1.05 to 1.15
    # Ensure minimum space even for small values
    y_max_final = max(y_max_needed, min_bar_height * 3, 0.5)  # Minimum y-axis of 0.3
    # Set a fixed y-axis range that goes slightly above 1.0
    ax.set_ylim(0, 1.1)

    # Customize y-axis ticks to not show 1.1
    y_ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f'{tick:.1f}' for tick in y_ticks])
    
    # Force matplotlib to not auto-adjust limits
    ax.autoscale(enable=False)

    # Adjust x-axis limits to fit content tightly
    total_plot_width = main_group_centers[-1] + total_width_for_k_groups / 2
    ax.set_xlim(-0.2, total_plot_width + 0.2)
    
    # Add explanatory text
    if zero_cases:
        ax.text(0.02, 0.98, 
               "Note: Hatched bars indicate cases with valid codes generated but no energy reduction.",
               transform=ax.transAxes, fontsize=10, 
               bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.8),
               verticalalignment='top')
    
    # Adjust layout
    plt.tight_layout()
    
    # Save plot if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comprehensive plot saved to: {save_path}")
    
    plt.show()
    return fig


def create_multiapp_device_comparison_plot(results_df, metric_type, gpu_vendor, save_path=None, min_bar_height=0.01, gpu_device=None):
    """
    Create a grouped bar plot comparing multiple applications on a single GPU type for one metric.
    Each application is a main group with k values, then stages within each k group.
    
    Args:
        results_df: DataFrame with results
        metric_type: 'pass_at_k' or 'energy_reduction_at_k'
        gpu_vendor: 'AMD' or 'NVIDIA'
        save_path: Optional path to save the plot
        min_bar_height: Minimum height for zero-value bars
    """
    # Filter data for the specific metric and GPU vendor
    plot_data = results_df[
        (results_df['metric_type'] == metric_type) & 
        (results_df['gpu_vendor'] == gpu_vendor)
    ].copy()
    
    if plot_data.empty:
        print(f"No data found for {metric_type} on {gpu_vendor}")
        return
    
    # Get unique applications (files) and k values
    # Use the order from MULTIAPP_FILTERS, but only include apps that have data
    available_apps = set(plot_data['app_name'].unique())
    applications = [app for app in MULTIAPP_FILTERS if app in available_apps]
    k_values = sorted(plot_data['k'].unique())

    if len(applications) < 2:
        print(f"Warning: Only {len(applications)} application(s) found. Multi-app plot requires at least 2 applications.")
        return
    
    # Create figure with adjusted size based on number of applications
    fig_width = max(14, len(applications) * 3)
    fig, ax = plt.subplots(figsize=(fig_width, 8))
    
    # Define colors for each stage with different intensities for each k value
    # base_colors = {
    #     'base_v1': '#1B5A7A',      # Darker blue
    #     'lassiee': '#7A2951'       # Darker purple/pink
    # }

    # Create color variations for different k values (darker to lighter)
    # colors = {}
    # zero_colors = {}

    # Generate colors using the new configurable system
    colors, zero_colors = get_stage_colors_for_k(k_values)

    # Color intensities for k=1, k=3, k=5 (darkest to lightest)
    k_alphas = {1: 1.0, 3: 0.7, 5: 0.5}  # Full intensity, 70%, 50%

    import matplotlib.colors as mcolors
    for k in k_values:
        colors[k] = {}
        zero_colors[k] = {}
        for stage in ['base_v1', 'lassiee']:
            # Create lighter versions by blending with white
            base_color = base_colors[stage]
            alpha = k_alphas.get(k, 0.5)
            
            # Convert hex to RGB, blend with white, convert back
            rgb = mcolors.hex2color(base_color)
            # Blend with white: new_color = alpha * original + (1-alpha) * white
            lighter_rgb = tuple(alpha * c + (1 - alpha) * 1.0 for c in rgb)
            colors[k][stage] = lighter_rgb
            
            # Even lighter version for zero cases
            zero_alpha = alpha * 0.4  # Make zero cases much lighter
            zero_rgb = tuple(zero_alpha * c + (1 - zero_alpha) * 1.0 for c in rgb)
            zero_colors[k][stage] = zero_rgb
    
    # Spacing configuration
    main_group_spacing = 1.5
    k_group_spacing = 0.05
    stage_spacing = 0
    bar_width = 0.12
    
    # Calculate positions
    main_group_centers = []
    
    # Track zero-reduction cases for annotation
    zero_cases = []
    
    # Track maximum y value including error bars for proper axis scaling
    max_y_with_error = 0
    
    # Process each application
    for app_idx, app_name in enumerate(applications):
        
        # Filter data for this application
        app_data = plot_data[plot_data['app_name'] == app_name]
        
        # Calculate the total width needed for this application group
        k_group_width = 2 * bar_width
        total_width_for_k_groups = len(k_values) * k_group_width + (len(k_values) - 1) * k_group_spacing
        
        # Calculate main group center position
        if app_idx == 0:
            main_group_center = total_width_for_k_groups / 2
        else:
            main_group_center = main_group_centers[-1] + main_group_spacing
        
        main_group_centers.append(main_group_center)
        
        # Calculate starting position for k groups within this main group
        k_groups_start = main_group_center - total_width_for_k_groups / 2
        
        # Plot bars for each k value, then each stage
        for k_idx, k in enumerate(k_values):
            k_group_start = k_groups_start + k_idx * (k_group_width + k_group_spacing)
            
            # Plot bars for each stage within this k group
            for stage_idx, stage in enumerate(['base_v1', 'lassiee']):
                stage_k_data = app_data[
                    (app_data['stage'] == stage) & 
                    (app_data['k'] == k)
                ]
                
                if not stage_k_data.empty:
                    x_pos = k_group_start + stage_idx * bar_width
                    estimate = stage_k_data['estimate'].iloc[0]
                    ci_lower = stage_k_data['ci_lower'].iloc[0]
                    ci_upper = stage_k_data['ci_upper'].iloc[0]
                    
                    # Track maximum y value including error bars
                    max_y_with_error = max(max_y_with_error, ci_upper)
                    
                    # Check if this is a zero-reduction case (allow for small floating point errors)
                    is_zero_case = (abs(estimate) < 1e-10 and abs(ci_lower) < 1e-10 and abs(ci_upper) < 1e-10)
                    if metric_type == 'energy_reduction_at_k':
                        print(f"    DEBUG: {app_name} {stage} k={k}: est={estimate:.6f}, ci_lower={ci_lower:.6f}, ci_upper={ci_upper:.6f}, is_zero={is_zero_case}")

                    if is_zero_case:
                        # Use minimum bar height and special styling for zero cases
                        display_height = min_bar_height
                        bar_color = zero_colors[k][stage]
                        bar_alpha = 0.8
                        hatch_pattern = '///'
                        
                        # Store info for annotation
                        n_valid = stage_k_data.get('n_valid_energy', stage_k_data.get('n_samples', 0)).iloc[0]
                        zero_cases.append({
                            'x_pos': x_pos,
                            'stage': stage,
                            'k': k,
                            'app_name': app_name,
                            'n_valid': n_valid
                        })
                    else:
                        display_height = estimate
                        bar_color = colors[k][stage]
                        bar_alpha = 0.9
                        hatch_pattern = None
                    
                    # Create bar
                    bar = ax.bar(x_pos, display_height, bar_width, 
                               color=bar_color, alpha=bar_alpha,
                               hatch=hatch_pattern,
                               edgecolor='black', linewidth=0.5)
                    
                    # Add error bars (only for non-zero cases)
                    if not is_zero_case:
                        # Ensure error bars are non-negative
                        error_lower = max(0, estimate - ci_lower)
                        error_upper = max(0, ci_upper - estimate)
                        error = [[error_lower], [error_upper]]
                        
                        errorbar_obj = ax.errorbar(x_pos, estimate, yerr=error, 
                                  fmt='none', color='black', capsize=2, capthick=0.8,
                                  clip_on=False)
                        # Also disable clipping for the error bar components
                        for line in errorbar_obj[1]:  # yerr lines
                            line.set_clip_on(False)
                        for line in errorbar_obj[2]:  # cap lines
                            line.set_clip_on(False)
            
            # Add k value label below each k group
            k_group_center = k_group_start + k_group_width / 2
            ax.text(k_group_center, -0.05, f'k={k}', ha='center', va='top', 
                   fontsize=9, fontweight='bold', 
                   transform=ax.get_xaxis_transform())
        
        # Add application label below k labels (clean up filename for display)
        # app_display_name = app_file.replace('.xlsx', '').replace(f'{FILENAME_FILTER}-', '').replace('-', ' ')
        app_display_name = app_name.replace('-', ' ').title()
        ax.text(main_group_center, -0.12, app_display_name, ha='center', va='top', 
               fontsize=11, fontweight='bold',
               transform=ax.get_xaxis_transform())
        
        # Add vertical separator between applications (except after last one)
        if app_idx < len(applications) - 1:
            separator_x = main_group_center + main_group_spacing / 2
            ax.axvline(x=separator_x, color='gray', linestyle='--', alpha=0.5)
    
    # Create enhanced legend
    from matplotlib.patches import Patch
    
    legend_elements = [
        Patch(facecolor=colors[1]['base_v1'], label='Vanilla LLM'),
        Patch(facecolor=colors[1]['lassiee'], label='LASSI-EE')
    ]
    
    # Add zero case legend element if applicable
    if zero_cases:
        legend_elements.append(
            Patch(facecolor='white', hatch='///', edgecolor='gray', 
                  label='no energy reduction' if metric_type == 'energy_reduction_at_k' else 'no valid solutions')
        )
    
    ax.legend(handles=legend_elements, title='LASSI Stage', 
             loc='upper right', fontsize=10)
    
    # Add text annotations for zero cases with vertical text
    for case in zero_cases:
        annotation_text = f"n={case['n_valid']}\nno reduction" if metric_type == 'energy_reduction_at_k' else f"n={case['n_valid']}\nno valid"
        ax.annotate(annotation_text, 
                   xy=(case['x_pos'], min_bar_height), 
                   xytext=(case['x_pos'], min_bar_height + 0.08),
                   ha='center', va='bottom', fontsize=7,
                   rotation=90,  # Rotate text vertically
                   bbox=dict(boxstyle="round,pad=0.20", facecolor='yellow', alpha=0.8),
                   arrowprops=dict(arrowstyle='->', color='black', lw=0.5),
                   clip_on=False)
    
    # Customize plot
    metric_display = metric_type.replace('_at_', '@').replace('_', '-')
    # Conditionally add percentage indicator for energy reduction
    y_label = f'{metric_display}'
    if metric_type == 'energy_reduction_at_k':
        y_label += ' (%)'
    # ax.set_xlabel('Application across k Values', fontsize=14, fontweight='bold')
    ax.set_ylabel(y_label, fontsize=14, fontweight='bold')
    if gpu_device:
        title = f'Multi-application comparison: {metric_display} on {gpu_vendor} {gpu_device}\nGrouped by Applications and k Values'
    else:
        title = f'Multi-application comparison: {metric_display} on {gpu_vendor}\nGrouped by Applications and k Values'
    ax.set_title(title, fontsize=16, fontweight='bold', pad=30)
    
    # Remove x-axis ticks since we have custom labels
    ax.set_xticks([])
    
    # Add grid for better readability
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_axisbelow(True)
    
    # Fix y-axis limits to accommodate all data including error bars
    annotation_space = 0.2 if zero_cases else 0.05
    # Set a fixed y-axis range that goes slightly above 1.0
    ax.set_ylim(0, 1.1)

    # Customize y-axis ticks to not show 1.1
    y_ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f'{tick:.1f}' for tick in y_ticks])
    
    # Force matplotlib to not auto-adjust limits
    ax.autoscale(enable=False)

    # Adjust x-axis limits to fit content tightly
    if main_group_centers:
        total_plot_width = main_group_centers[-1] + total_width_for_k_groups / 2
        ax.set_xlim(-0.2, total_plot_width + 0.2)
    
    # Add explanatory text
    if zero_cases:
        explanation = ("Note: Hatched bars indicate cases with valid codes generated but no energy reduction." 
                      if metric_type == 'energy_reduction_at_k' 
                      else "Note: Hatched bars indicate cases with no valid solutions generated.")
        ax.text(0.02, 0.98, explanation,
               transform=ax.transAxes, fontsize=10, 
               bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.8),
               verticalalignment='top')
    
    # Adjust layout
    plt.tight_layout()
    
    # Save plot if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Multi-application {metric_type} plot saved to: {save_path}")
    
    plt.show()
    return fig


def create_combined_gpu_comparison_plot(results_df, metric_type, app_name, save_path=None, min_bar_height=0.01):
    """
    Create a grouped bar plot comparing AMD and NVIDIA for a single metric and application.
    Groups: k values, then GPU vendors within each k, then stages within each GPU vendor.
    
    Args:
        results_df: DataFrame with results
        metric_type: 'pass_at_k' or 'energy_reduction_at_k'
        app_name: Application name to filter for
        save_path: Optional path to save the plot
        min_bar_height: Minimum height for zero-value bars
    """
    # Filter data for the specific metric and application
    plot_data = results_df[
        (results_df['metric_type'] == metric_type) & 
        (results_df['app_name'] == app_name)
    ].copy()
    
    if plot_data.empty:
        print(f"No data found for {metric_type} for app '{app_name}'")
        return
    
    # Check if we have both GPU vendors
    gpu_vendors = sorted(plot_data['gpu_vendor'].unique())
    if len(gpu_vendors) < 2:
        print(f"Warning: Only found data for {gpu_vendors}. Need both AMD and NVIDIA for comparison.")
        return
    
    # Get k values
    k_values = sorted(plot_data['k'].unique())
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Define colors for each stage and GPU combination
    # base_colors = {
    #     'base_v1': {'AMD': '#1B5A7A', 'NVIDIA': '#4A9FBE'},      # Dark blue -> Light blue
    #     'lassiee': {'AMD': '#7A2951', 'NVIDIA': '#B55A8A'}       # Dark purple -> Light purple
    # }
    
    # Create color variations for different k values
    # colors = {}
    # zero_colors = {}

    # Generate colors using the new configurable system for GPU comparisons
    colors, zero_colors = get_gpu_stage_colors_for_k(k_values, gpu_vendors)

    k_alphas = {1: 1.0, 3: 0.7, 5: 0.5}

    import matplotlib.colors as mcolors
    for k in k_values:
        colors[k] = {}
        zero_colors[k] = {}
        for stage in ['base_v1', 'lassiee']:
            colors[k][stage] = {}
            zero_colors[k][stage] = {}
            for gpu in gpu_vendors:
                base_color = base_colors[stage][gpu]
                alpha = k_alphas.get(k, 0.5)
                
                rgb = mcolors.hex2color(base_color)
                lighter_rgb = tuple(alpha * c + (1 - alpha) * 1.0 for c in rgb)
                colors[k][stage][gpu] = lighter_rgb
                
                zero_alpha = alpha * 0.4
                zero_rgb = tuple(zero_alpha * c + (1 - zero_alpha) * 1.0 for c in rgb)
                zero_colors[k][stage][gpu] = zero_rgb
    
    # Spacing configuration
    k_group_spacing = 0.4  # Space between k groups
    gpu_group_spacing = 0.1  # Space between GPU vendor groups within a k group
    bar_width = 0.15
    left_margin = 0.5
    
    # Track zero cases and max y value
    zero_cases = []
    max_y_with_error = 0
    
    # Calculate positions
    # Each k group contains: 2 GPU vendors × 2 stages = 4 bars (with spacing between GPU groups)
    gpu_group_width = 2 * bar_width  # 2 stages per GPU vendor
    k_group_width = 2 * gpu_group_width + gpu_group_spacing  # 2 GPU vendors with spacing
    
    k_group_centers = []
    
    for k_idx, k in enumerate(k_values):
        # Calculate k group starting position
        k_group_start = left_margin + k_idx * (k_group_width + k_group_spacing)
        k_group_center = k_group_start + k_group_width / 2
        k_group_centers.append(k_group_center)
        
        # Plot bars for each GPU vendor, then each stage
        for gpu_idx, gpu_vendor in enumerate(gpu_vendors):
            gpu_group_start = k_group_start + gpu_idx * (gpu_group_width + gpu_group_spacing)
            
            for stage_idx, stage in enumerate(['base_v1', 'lassiee']):
                stage_gpu_data = plot_data[
                    (plot_data['stage'] == stage) & 
                    (plot_data['k'] == k) &
                    (plot_data['gpu_vendor'] == gpu_vendor)
                ]
                
                if not stage_gpu_data.empty:
                    x_pos = gpu_group_start + stage_idx * bar_width
                    estimate = stage_gpu_data['estimate'].iloc[0]
                    ci_lower = stage_gpu_data['ci_lower'].iloc[0]
                    ci_upper = stage_gpu_data['ci_upper'].iloc[0]
                    
                    max_y_with_error = max(max_y_with_error, ci_upper)
                    
                    # Check for zero case
                    is_zero_case = (abs(estimate) < 1e-10 and abs(ci_lower) < 1e-10 and abs(ci_upper) < 1e-10)
                    
                    if is_zero_case:
                        display_height = min_bar_height
                        bar_color = zero_colors[k][stage][gpu_vendor]
                        bar_alpha = 0.8
                        hatch_pattern = '///'
                        
                        n_valid = stage_gpu_data.get('n_valid_energy', stage_gpu_data.get('n_samples', 0)).iloc[0]
                        zero_cases.append({
                            'x_pos': x_pos,
                            'stage': stage,
                            'k': k,
                            'gpu_vendor': gpu_vendor,
                            'n_valid': n_valid
                        })
                    else:
                        display_height = estimate
                        bar_color = colors[k][stage][gpu_vendor]
                        bar_alpha = 0.9
                        hatch_pattern = None
                    
                    # Create bar
                    bar = ax.bar(x_pos, display_height, bar_width, 
                               color=bar_color, alpha=bar_alpha,
                               hatch=hatch_pattern,
                               edgecolor='black', linewidth=0.5)
                    
                    # Add error bars for non-zero cases
                    if not is_zero_case:
                        error_lower = max(0, estimate - ci_lower)
                        error_upper = max(0, ci_upper - estimate)
                        error = [[error_lower], [error_upper]]
                        
                        errorbar_obj = ax.errorbar(x_pos, estimate, yerr=error, 
                                  fmt='none', color='black', capsize=2, capthick=0.8,
                                  clip_on=False)
                        for line in errorbar_obj[1]:
                            line.set_clip_on(False)
                        for line in errorbar_obj[2]:
                            line.set_clip_on(False)
            
            # Add GPU vendor label below each GPU group
            gpu_group_center = gpu_group_start + gpu_group_width / 2
            gpu_label = "MI100" if gpu_vendor == "AMD" else "A100"
            ax.text(gpu_group_center, -0.05, gpu_label, ha='center', va='top', 
                   fontsize=11, fontweight='bold', 
                   transform=ax.get_xaxis_transform())
        
        # Add k value label below GPU labels
        ax.text(k_group_center, -0.12, f'k={k}', ha='center', va='top', 
               fontsize=14, fontweight='bold',
               transform=ax.get_xaxis_transform())
        
        # Add vertical separator between k groups (except after last one)
        if k_idx < len(k_values) - 1:
            separator_x = k_group_start + k_group_width + k_group_spacing / 2
            ax.axvline(x=separator_x, color='gray', linestyle='--', alpha=0.5)
    
    # Create legend
    from matplotlib.patches import Patch
    
    legend_elements = [
        Patch(facecolor=colors[k_values[0]]['base_v1']['AMD'], label='Vanilla LLM'),
        Patch(facecolor=colors[k_values[0]]['lassiee']['AMD'], label='LASSI-EE')
    ]
    
    # for stage in ['base_v1', 'lassiee']:
    #     stage_label = 'Base LLM' if stage == 'base_v1' else 'LASSI-EE'
    #     for gpu in gpu_vendors:
    #         legend_elements.append(
    #             Patch(facecolor=colors[k_values[0]][stage][gpu], 
    #                   label=f'{stage_label} ({gpu})')
    #        )
    
    if zero_cases:
        legend_elements.append(
            Patch(facecolor='white', hatch='///', edgecolor='gray', 
                  label='no energy reduction' if metric_type == 'energy_reduction_at_k' else 'no valid solutions')
        )
    
    ax.legend(handles=legend_elements, title='', 
             loc='upper right', fontsize=11)
    
    # Add annotations for zero cases
    for case in zero_cases:
        annotation_text = f"{case['gpu_vendor'][:3]}\nn={case['n_valid']}"
        ax.annotate(annotation_text, 
                   xy=(case['x_pos'], min_bar_height), 
                   xytext=(case['x_pos'], min_bar_height + 0.08),
                   ha='center', va='bottom', fontsize=7,
                   rotation=90,
                   bbox=dict(boxstyle="round,pad=0.15", facecolor='yellow', alpha=0.8),
                   arrowprops=dict(arrowstyle='->', color='black', lw=0.5),
                   clip_on=False)
    
    # Customize plot
    metric_display = metric_type.replace('_at_', '@').replace('_', '-')
    y_label = f'{metric_display}'
    if metric_type == 'energy_reduction_at_k':
        y_label += ' (%)'
    
    ax.set_ylabel(y_label, fontsize=14, fontweight='bold')
    
    app_display_name = app_name.replace('-', ' ').title()
    title = f'{metric_display} for {app_display_name}\nAMD vs NVIDIA Comparison (Grouped by k)'
    ax.set_title(title, fontsize=16, fontweight='bold', pad=30)
    
    ax.set_xticks([])
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_axisbelow(True)
    
    # Set y-axis limits
    ax.set_ylim(0, 1.1)
    y_ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f'{tick:.1f}' for tick in y_ticks])
    ax.autoscale(enable=False)
    
    # Set x-axis limits
    total_width = k_group_centers[-1] + k_group_width / 2
    ax.set_xlim(-0.2, total_width + 0.5)
    
    # Add explanatory text for zero cases
    if zero_cases:
        explanation = ("Note: Hatched bars indicate valid codes with no energy reduction." 
                      if metric_type == 'energy_reduction_at_k' 
                      else "Note: Hatched bars indicate no valid solutions.")
        ax.text(0.02, 0.98, explanation,
               transform=ax.transAxes, fontsize=10, 
               bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.8),
               verticalalignment='top')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Combined GPU comparison plot saved to: {save_path}")
    
    plt.show()
    return fig


def create_singleapp_device_plot(results_df, metric_type, gpu_vendor, app_name, save_path=None, min_bar_height=0.01, gpu_device=None):
    """
    Create a grouped bar plot for a single application on a single GPU type for one metric.
    K values grouped together with stages within each k group.
    
    Args:
        results_df: DataFrame with results
        metric_type: 'pass_at_k' or 'energy_reduction_at_k'
        gpu_vendor: 'AMD' or 'NVIDIA'
        app_name: Application name to filter for
        save_path: Optional path to save the plot
        min_bar_height: Minimum height for zero-value bars
        gpu_device: Optional device model name (e.g., "A100", "MI100")
    """
    # Filter data for the specific metric, GPU vendor, and application
    plot_data = results_df[
        (results_df['metric_type'] == metric_type) & 
        (results_df['gpu_vendor'] == gpu_vendor) &
        (results_df['app_name'] == app_name)
    ].copy()
    
    print(f"\n  DEBUG create_singleapp_device_plot:")
    print(f"    Requested gpu_vendor: {gpu_vendor}")
    print(f"    Requested gpu_device: {gpu_device}")
    print(f"    Actual gpu_vendors in filtered data: {plot_data['gpu_vendor'].unique()}")
    print(f"    Number of records: {len(plot_data)}")

    if plot_data.empty:
        print(f"No data found for {metric_type} on {gpu_vendor} for app '{app_name}'")
        return
    
    # Get k values
    k_values = sorted(plot_data['k'].unique())
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    
    # Define colors for each stage with different intensities for each k value
    # base_colors = {
    #     'base_v1': '#1B5A7A',      # Darker blue
    #     'lassiee': '#7A2951'       # Darker purple/pink
    # }

    # Create color variations for different k values
    # colors = {}
    # zero_colors = {}

    # Generate colors using the new configurable system
    colors, zero_colors = get_stage_colors_for_k(k_values)

    k_alphas = {1: 1.0, 3: 0.7, 5: 0.5}

    # import matplotlib.colors as mcolors
    # for k in k_values:
    #     colors[k] = {}
    #     zero_colors[k] = {}
    #     for stage in ['base_v1', 'lassiee']:
    #         base_color = base_colors[stage]
    #         alpha = k_alphas.get(k, 0.5)
    #         
    #         rgb = mcolors.hex2color(base_color)
    #         lighter_rgb = tuple(alpha * c + (1 - alpha) * 1.0 for c in rgb)
    #         colors[k][stage] = lighter_rgb
    #         
    #         zero_alpha = alpha * 0.4
    #         zero_rgb = tuple(zero_alpha * c + (1 - zero_alpha) * 1.0 for c in rgb)
    #         zero_colors[k][stage] = zero_rgb
    
    # Spacing configuration
    k_group_spacing = 0.3
    bar_width = 0.25
    left_margin = 0.5
    
    # Track zero cases and max y value
    zero_cases = []
    max_y_with_error = 0
    
    # Calculate positions for k groups
    k_group_centers = []
    
    for k_idx, k in enumerate(k_values):
        k_group_center = left_margin + k_idx * (2 * bar_width + k_group_spacing)
        k_group_centers.append(k_group_center)
        k_group_start = k_group_center - bar_width
        
        # Plot bars for each stage
        for stage_idx, stage in enumerate(['base_v1', 'lassiee']):
            stage_k_data = plot_data[
                (plot_data['stage'] == stage) & 
                (plot_data['k'] == k)
            ]
            
            if not stage_k_data.empty:
                x_pos = k_group_start + stage_idx * bar_width
                estimate = stage_k_data['estimate'].iloc[0]
                ci_lower = stage_k_data['ci_lower'].iloc[0]
                ci_upper = stage_k_data['ci_upper'].iloc[0]
                
                max_y_with_error = max(max_y_with_error, ci_upper)
                
                # Check for zero case
                is_zero_case = (abs(estimate) < 1e-10 and abs(ci_lower) < 1e-10 and abs(ci_upper) < 1e-10)
                
                if is_zero_case:
                    display_height = min_bar_height
                    bar_color = zero_colors[k][stage]
                    bar_alpha = 0.8
                    hatch_pattern = '///'
                    
                    n_valid = stage_k_data.get('n_valid_energy', stage_k_data.get('n_samples', 0)).iloc[0]
                    zero_cases.append({
                        'x_pos': x_pos,
                        'stage': stage,
                        'k': k,
                        'n_valid': n_valid
                    })
                else:
                    display_height = estimate
                    bar_color = colors[k][stage]
                    bar_alpha = 0.9
                    hatch_pattern = None
                
                # Create bar
                bar = ax.bar(x_pos, display_height, bar_width, 
                           color=bar_color, alpha=bar_alpha,
                           hatch=hatch_pattern,
                           edgecolor='black', linewidth=0.5)
                
                # Add error bars for non-zero cases
                if not is_zero_case:
                    error_lower = max(0, estimate - ci_lower)
                    error_upper = max(0, ci_upper - estimate)
                    error = [[error_lower], [error_upper]]
                    
                    errorbar_obj = ax.errorbar(x_pos, estimate, yerr=error, 
                              fmt='none', color='black', capsize=3, capthick=1,
                              clip_on=False)
                    for line in errorbar_obj[1]:
                        line.set_clip_on(False)
                    for line in errorbar_obj[2]:
                        line.set_clip_on(False)
        
        # Add k value label
        ax.text(k_group_center, -0.05, f'k={k}', ha='center', va='top', 
               fontsize=18, fontweight='bold', 
               transform=ax.get_xaxis_transform())
    
    # Create legend
    from matplotlib.patches import Patch
    
    legend_elements = [
        Patch(facecolor=colors[k_values[0]]['base_v1'], label='Vanilla LLM'),
        Patch(facecolor=colors[k_values[0]]['lassiee'], label='LASSI-EE')
    ]
    
    if zero_cases:
        legend_elements.append(
            Patch(facecolor='white', hatch='///', edgecolor='gray', 
                  label='no energy reduction' if metric_type == 'energy_reduction_at_k' else 'no valid solutions')
        )
    
    # Position legend based on metric type
    if metric_type == 'expected_energy_reduction_at_k':
        # Place inside plot area at top right
        ax.legend(handles=legend_elements, title='LASSI Stage', 
                 loc='upper right', fontsize=9)
    else:
        # Place above plot area (original position)
        ax.legend(handles=legend_elements, title='LASSI Stage', 
                 loc='upper right',
                 fontsize=9,
                 bbox_to_anchor=(1.0, 1.10),
                 ncol=len(legend_elements)
        )
    
    # Add annotations for zero cases
    for case in zero_cases:
        annotation_text = f"n={case['n_valid']}\nno reduction" if metric_type == 'energy_reduction_at_k' else f"n={case['n_valid']}\nno valid"
        ax.annotate(annotation_text, 
                   xy=(case['x_pos'], min_bar_height), 
                   xytext=(case['x_pos'], min_bar_height + 0.08),
                   ha='center', va='bottom', fontsize=8,
                   rotation=90,
                   bbox=dict(boxstyle="round,pad=0.20", facecolor='yellow', alpha=0.8),
                   arrowprops=dict(arrowstyle='->', color='black', lw=0.5),
                   clip_on=False)
    
    # Customize plot
    metric_display = metric_type.replace('_at_', '@').replace('_', '-')
    y_label = f'{metric_display}'
    if metric_type == 'energy_reduction_at_k':
        y_label += ' (%)'
    
    ax.set_ylabel(y_label, fontsize=14, fontweight='bold')
    
    app_display_name = app_name.replace('-', ' ').title()
    device_str = f" {gpu_device}" if gpu_device else gpu_vendor
    title = f'{metric_display} for {app_display_name} on {device_str}'
    ax.set_title(title, fontsize=16, fontweight='bold', pad=15, loc='left')
    
    ax.set_xticks([])
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_axisbelow(True)
    
    # Set y-axis limits
    ax.set_ylim(0, 1.1)
    y_ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f'{tick:.1f}' for tick in y_ticks])
    ax.autoscale(enable=False)
    
    # Set x-axis limits
    if k_group_centers:
        total_width = k_group_centers[-1] + bar_width
        ax.set_xlim(-0.1, total_width + 0.3)
    
    # Add explanatory text for zero cases
    if zero_cases:
        explanation = ("Note: Hatched bars indicate valid codes with no energy reduction." 
                      if metric_type == 'energy_reduction_at_k' 
                      else "Note: Hatched bars indicate no valid solutions.")
        ax.text(0.02, 0.98, explanation,
               transform=ax.transAxes, fontsize=10, 
               bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.8),
               verticalalignment='top')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Single-app {metric_type} plot saved to: {save_path}")
    
    plt.show()
    return fig


def create_alternative_subplot_layout(results_df, save_path=None):
    """
    Alternative layout: 2x2 subplots for cleaner visualization
    """
    k_values = sorted(results_df['k'].unique())
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Comparison of pass@k and energy_reduction@k Metrics', 
                fontsize=16, fontweight='bold')
    
    # Define subplot configurations
    subplot_configs = [
        (0, 0, 'pass_at_k', 'AMD', 'pass@k (AMD)'),
        (0, 1, 'pass_at_k', 'NVIDIA', 'pass@k (NVIDIA)'),
        (1, 0, 'energy_reduction_at_k', 'AMD', 'energy_reduction@k (AMD)'),
        (1, 1, 'energy_reduction_at_k', 'NVIDIA', 'energy_reduction@k (NVIDIA)')
    ]
    
    colors = {'base_v1': '#2E86AB', 'lassiee': '#A23B72'}
    
    for row, col, metric_type, gpu_vendor, title in subplot_configs:
        ax = axes[row, col]
        
        # Filter data
        subplot_data = results_df[
            (results_df['metric_type'] == metric_type) & 
            (results_df['gpu_vendor'] == gpu_vendor)
        ]
        
        # Create grouped bars for each k value
        x_positions = np.arange(len(k_values))
        bar_width = 0.35
        
        for i, stage in enumerate(['base_v1', 'lassiee']):
            stage_data = subplot_data[subplot_data['stage'] == stage]
            
            estimates = []
            errors_lower = []
            errors_upper = []
            
            for k in k_values:
                k_data = stage_data[stage_data['k'] == k]
                if not k_data.empty:
                    est = k_data['estimate'].iloc[0]
                    ci_low = k_data['ci_lower'].iloc[0]
                    ci_high = k_data['ci_upper'].iloc[0]
                    estimates.append(est)
                    errors_lower.append(est - ci_low)
                    errors_upper.append(ci_high - est)
                else:
                    estimates.append(0)
                    errors_lower.append(0)
                    errors_upper.append(0)
            
            x_pos = x_positions + (i - 0.5) * bar_width
            bars = ax.bar(x_pos, estimates, bar_width, 
                         color=colors[stage], alpha=0.8, label=stage)
            
            # Add error bars
            ax.errorbar(x_pos, estimates, 
                       yerr=[errors_lower, errors_upper],
                       fmt='none', color='black', capsize=3)
        
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('K Value')
        ax.set_ylabel('Metric Value')
        ax.set_xticks(x_positions)
        ax.set_xticklabels([f'k={k}' for k in k_values])
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        # Modify save path for alternative layout
        save_path = Path(save_path)
        alt_save_path = save_path.parent / f"{save_path.stem}_subplot_layout{save_path.suffix}"
        plt.savefig(alt_save_path, dpi=300, bbox_inches='tight')
        print(f"Alternative subplot layout saved to: {alt_save_path}")
    
    plt.show()
    return fig


def plot_all_k_values(results_df, save_dir=None):
    """
    Create comparison plots for all k values.
    """
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True)
    
    k_values = sorted(results_df['k'].unique())
    
    for k in k_values:
        print(f"\nCreating plot for k={k}...")
        save_path = save_dir / f"comparison_k{k}.png" if save_dir else None
        create_comparison_plot(results_df, k_value=k, save_path=save_path)


def create_heatmap_summary(results_df, save_path=None):
    """
    Create a heatmap showing improvement of LASSI-EE over Base LLM.
    Rows: Applications
    Columns: Metric@k combinations (pass@1, pass@3, pass@5, energy@1, energy@3, energy@5)
    Values: LASSI-EE - Base LLM (positive = improvement, negative = regression)
    Separate heatmaps for AMD and NVIDIA side-by-side.
    """
    # Filter to only the metrics we want to visualize
    plot_data = results_df[
        results_df['metric_type'].isin(['pass_at_k', 'energy_reduction_at_k'])
    ].copy()
    
    if plot_data.empty:
        print("No data found for heatmap")
        return
    
    # Get unique apps and sort them
    apps = sorted(plot_data['app_name'].unique())
    gpu_vendors = sorted(plot_data['gpu_vendor'].unique())
    
    # Create figure with subplots for each GPU vendor
    fig, axes = plt.subplots(1, len(gpu_vendors), figsize=(16, max(8, len(apps) * 0.4)))
    
    # Handle single GPU case
    if len(gpu_vendors) == 1:
        axes = [axes]
    
    # Define column order for metrics
    k_values = sorted(plot_data['k'].unique())
    metric_cols = []
    for metric in ['pass_at_k', 'energy_reduction_at_k']:
        for k in k_values:
            metric_label = f"{'pass' if metric == 'pass_at_k' else 'energy'}@{k}"
            metric_cols.append((metric, k, metric_label))
    
    # Track min/max for consistent color scale across both GPU vendors
    all_improvements = []
    
    # Create heatmap for each GPU vendor
    for gpu_idx, gpu_vendor in enumerate(gpu_vendors):
        ax = axes[gpu_idx]
        
        # Filter data for this GPU
        gpu_data = plot_data[plot_data['gpu_vendor'] == gpu_vendor]
        
        # Build matrix: rows = apps, cols = metric@k combinations
        # Values = LASSI-EE - Base LLM
        matrix = np.zeros((len(apps), len(metric_cols)))
        matrix[:] = np.nan  # Start with NaN for missing data
        
        for app_idx, app in enumerate(apps):
            for col_idx, (metric, k, _) in enumerate(metric_cols):
                # Find base_v1 data
                base_match = gpu_data[
                    (gpu_data['app_name'] == app) &
                    (gpu_data['metric_type'] == metric) &
                    (gpu_data['k'] == k) &
                    (gpu_data['stage'] == 'base_v1')
                ]
                
                # Find lassiee data
                lassiee_match = gpu_data[
                    (gpu_data['app_name'] == app) &
                    (gpu_data['metric_type'] == metric) &
                    (gpu_data['k'] == k) &
                    (gpu_data['stage'] == 'lassiee')
                ]
                
                # Calculate improvement if both exist
                if not base_match.empty and not lassiee_match.empty:
                    base_val = base_match['estimate'].iloc[0]
                    lassiee_val = lassiee_match['estimate'].iloc[0]
                    improvement = lassiee_val - base_val
                    matrix[app_idx, col_idx] = improvement
                    all_improvements.append(improvement)
        
        # Determine color scale limits (symmetric around 0)
        if all_improvements:
            vmax = max(abs(min(all_improvements)), abs(max(all_improvements)))
            vmin = -vmax
        else:
            vmin, vmax = -0.1, 0.1
        
        # Create heatmap with diverging colormap (red=worse, white=no change, green=better)
        im = ax.imshow(matrix, aspect='auto', cmap='RdYlGn', vmin=vmin, vmax=vmax)
        
        # Set ticks and labels
        ax.set_xticks(np.arange(len(metric_cols)))
        ax.set_yticks(np.arange(len(apps)))
        
        # Format x-axis labels
        col_labels = [label for _, _, label in metric_cols]
        ax.set_xticklabels(col_labels, rotation=45, ha='right', fontsize=10)
        
        # Format y-axis labels (clean up app names)
        app_labels = [app.replace('-', ' ').title() for app in apps]
        ax.set_yticklabels(app_labels, fontsize=10)
        
        # Add values in cells with appropriate formatting
        for i in range(len(apps)):
            for j in range(len(metric_cols)):
                if not np.isnan(matrix[i, j]):
                    value = matrix[i, j]
                    
                    # Choose text color for readability
                    if abs(value) < vmax * 0.3:  # Near white/zero
                        text_color = 'black'
                    elif value > 0:  # Green region
                        text_color = 'darkgreen'
                    else:  # Red region
                        text_color = 'darkred'
                    
                    # Format: show sign explicitly, 2 decimal places
                    sign = '+' if value > 0 else ''
                    ax.text(j, i, f'{sign}{value:.2f}',
                           ha='center', va='center', 
                           color=text_color, fontsize=8, fontweight='bold')
        
        # Set title
        device_name = "MI100" if gpu_vendor == "AMD" else "A100"
        ax.set_title(f'{gpu_vendor} {device_name}', fontsize=14, fontweight='bold', pad=10)
        
        # Grid
        ax.set_xticks(np.arange(len(metric_cols)) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(apps)) - 0.5, minor=True)
        ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5)
    
    # Add colorbar
    cbar = fig.colorbar(im, ax=axes, orientation='horizontal', 
                        pad=0.05, aspect=40, label='Improvement (LASSI-EE - Vanilla LLM)')
    
    # Add reference lines to colorbar
    cbar.ax.axvline(0, color='black', linewidth=2, linestyle='--', alpha=0.7)
    
    # Main title
    fig.suptitle('LASSI-EE Improvement Over Vanilla LLM\n(Positive = Better, Negative = Worse)', 
                fontsize=16, fontweight='bold', y=0.98)
    
    # Add explanatory text
    fig.text(0.5, 0.02, 
             'Green cells show improvement, red cells show regression. '
             'Darker colors indicate larger changes.',
             ha='center', fontsize=10, style='italic')
    
    # Adjust layout
    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    
    # Save if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Heatmap saved to: {save_path}")
    
    plt.show()
    return fig



def create_scatter_passatk_vs_energy(results_df, save_path=None):
    """
    Create scatter plot showing relationship between pass@k and energy_reduction@k.
    
    X-axis: pass@k (correctness)
    Y-axis: energy_reduction@k (efficiency)
    Each point: one app at one k-value
    """
    # Need both metrics for the same apps
    pass_data = results_df[results_df['metric_type'] == 'pass_at_k'].copy()
    energy_data = results_df[results_df['metric_type'] == 'energy_reduction_at_k'].copy()
    
    if pass_data.empty or energy_data.empty:
        print("Need both pass@k and energy_reduction@k data for scatter plot")
        return
    
    # Merge the two metrics on matching keys
    merged = pd.merge(
        pass_data,
        energy_data,
        on=['app_name', 'stage', 'gpu_vendor', 'k'],
        suffixes=('_pass', '_energy')
    )
    
    if merged.empty:
        print("No matching data found between pass@k and energy_reduction@k")
        return
    
    # Get unique k values
    k_values = sorted(merged['k'].unique())
    
    # Create subplots - one for each k value
    fig, axes = plt.subplots(1, len(k_values), figsize=(6 * len(k_values), 6))
    
    # Handle single k case
    if len(k_values) == 1:
        axes = [axes]
    
    # Color and marker configuration
    gpu_colors = {'AMD': '#2E86AB', 'NVIDIA': '#F26419'}
    stage_markers = {'base_v1': 'o', 'lassiee': '^'}
    stage_labels = {'base_v1': 'Vanilla LLM', 'lassiee': 'LASSI-EE'}
    
    # Plot for each k value
    for k_idx, k in enumerate(k_values):
        ax = axes[k_idx]
        
        # Filter to this k value
        k_data = merged[merged['k'] == k]
        
        # Plot each combination of GPU and stage
        for gpu_vendor in sorted(k_data['gpu_vendor'].unique()):
            for stage in sorted(k_data['stage'].unique()):
                subset = k_data[
                    (k_data['gpu_vendor'] == gpu_vendor) &
                    (k_data['stage'] == stage)
                ]
                
                if subset.empty:
                    continue
                
                # Extract values
                x = subset['estimate_pass'].values
                y = subset['estimate_energy'].values
                
                # Extract error bars - clamp to non-negative
                x_err_lower = np.maximum(0, subset['estimate_pass'].values - subset['ci_lower_pass'].values)
                x_err_upper = np.maximum(0, subset['ci_upper_pass'].values - subset['estimate_pass'].values)
                y_err_lower = np.maximum(0, subset['estimate_energy'].values - subset['ci_lower_energy'].values)
                y_err_upper = np.maximum(0, subset['ci_upper_energy'].values - subset['estimate_energy'].values)
                
                # Plot with error bars
                ax.errorbar(
                    x, y,
                    xerr=[x_err_lower, x_err_upper],
                    yerr=[y_err_lower, y_err_upper],
                    fmt=stage_markers[stage],
                    color=gpu_colors[gpu_vendor],
                    markersize=10,
                    alpha=0.7,
                    capsize=3,
                    capthick=1,
                    elinewidth=1,
                    label=f"{gpu_vendor} - {stage_labels[stage]}"
                )
                
                # Optionally add app name labels for interesting points
                for idx, row in subset.iterrows():
                    # Label points in top-right quadrant (high pass, high energy)
                    if row['estimate_pass'] > 0.7 and row['estimate_energy'] > 0.5:
                        app_label = row['app_name'].replace('-', ' ')
                        ax.annotate(
                            app_label,
                            xy=(row['estimate_pass'], row['estimate_energy']),
                            xytext=(5, 5),
                            textcoords='offset points',
                            fontsize=8,
                            alpha=0.7
                        )
        
        # Add diagonal reference line (pass@k = energy_reduction@k)
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=1, label='Equal performance')
        
        # Add quadrant reference lines
        ax.axhline(0.5, color='gray', linestyle=':', alpha=0.3)
        ax.axvline(0.5, color='gray', linestyle=':', alpha=0.3)
        
        # Formatting
        ax.set_xlabel('pass@k (Correctness)', fontsize=12, fontweight='bold')
        ax.set_ylabel('energy_reduction@k (Efficiency)', fontsize=12, fontweight='bold')
        ax.set_title(f'k={k}', fontsize=14, fontweight='bold')
        
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        
        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower right', fontsize=9)
        
        # Add quadrant labels
        ax.text(0.25, 0.95, 'Low Correct\nHigh Efficient', 
                ha='center', va='top', fontsize=9, alpha=0.5, style='italic')
        ax.text(0.75, 0.95, 'High Correct\nHigh Efficient', 
                ha='center', va='top', fontsize=9, alpha=0.5, style='italic',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.3))
        ax.text(0.25, 0.05, 'Low Correct\nLow Efficient', 
                ha='center', va='bottom', fontsize=9, alpha=0.5, style='italic',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', alpha=0.3))
        ax.text(0.75, 0.05, 'High Correct\nLow Efficient', 
                ha='center', va='bottom', fontsize=9, alpha=0.5, style='italic')
    
    # Main title
    fig.suptitle('Correctness vs. Efficiency: pass@k vs. energy_reduction@k', 
                fontsize=16, fontweight='bold', y=1.00)
    
    plt.tight_layout()
    
    # Save if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Scatter plot saved to: {save_path}")
    
    plt.show()
    return fig


def calculate_expected_energy_reduction(results_df):
    """
    Calculate expected_energy_reduction@k = pass@k × energy_reduction@k
    
    This represents the practical expected energy reduction per generation attempt,
    accounting for the probability of generating invalid code.
    
    Returns a DataFrame with the combined metric including error-propagated CIs.
    """
    if results_df.empty:
        return pd.DataFrame()
    
    # Group by file, stage, gpu_vendor, and k to match pass@k with energy_reduction@k
    expected_results = []
    
    # Get unique combinations
    for (file, app_name, stage, gpu_vendor, k), group in results_df.groupby(
        ['file', 'app_name', 'stage', 'gpu_vendor', 'k']
    ):
        # Find pass@k metric
        pass_data = group[group['metric_type'] == 'pass_at_k']
        # Find energy_reduction@k metric
        energy_data = group[group['metric_type'] == 'energy_reduction_at_k']
        
        if pass_data.empty or energy_data.empty:
            continue
        
        # Extract values
        pass_est = pass_data['estimate'].iloc[0]
        pass_lo = pass_data['ci_lower'].iloc[0]
        pass_hi = pass_data['ci_upper'].iloc[0]
        
        energy_est = energy_data['estimate'].iloc[0]
        energy_lo = energy_data['ci_lower'].iloc[0]
        energy_hi = energy_data['ci_upper'].iloc[0]
        
        # Calculate combined metric (point estimate)
        expected_est = pass_est * energy_est
        
        # Error propagation for CI (conservative approach)
        # For product of two independent variables with CIs:
        # Lower bound: use lower bounds of both factors
        # Upper bound: use upper bounds of both factors
        expected_lo = pass_lo * energy_lo
        expected_hi = pass_hi * energy_hi
        
        # Get sample counts from pass@k data
        n_samples = pass_data['n_samples'].iloc[0]
        n_valid = pass_data['n_valid'].iloc[0]
        
        expected_results.append({
            'file': file,
            'app_name': app_name,
            'metric_type': 'expected_energy_reduction_at_k',
            'stage': stage,
            'gpu_vendor': gpu_vendor,
            'k': k,
            'estimate': expected_est,
            'ci_lower': expected_lo,
            'ci_upper': expected_hi,
            'n_samples': n_samples,
            'n_valid': n_valid,
            'pass_at_k': pass_est,
            'energy_reduction_at_k': energy_est
        })
    
    return pd.DataFrame(expected_results)


def debug_unknown_gpu_vendors(results_df):
    """
    Find and report all data with 'Unknown' GPU vendor to help track down the source.
    """
    unknown_data = results_df[results_df['gpu_vendor'] == 'Unknown']
    
    if unknown_data.empty:
        print("✓ No 'Unknown' GPU vendor data found")
        return
    
    print(f"\n⚠️  WARNING: Found {len(unknown_data)} records with 'Unknown' GPU vendor:")
    print("=" * 80)
    
    # Group by file to see which files are problematic
    for file in unknown_data['file'].unique():
        file_data = unknown_data[unknown_data['file'] == file]
        print(f"\nFile: {file}")
        print(f"  Number of records: {len(file_data)}")
        print(f"  Apps: {file_data['app_name'].unique()}")
        print(f"  Metrics: {file_data['metric_type'].unique()}")
        print(f"  Stages: {file_data['stage'].unique()}")
        
        # Show a sample row for inspection
        print(f"  Sample record:")
        sample = file_data.iloc[0]
        print(f"    file: {sample['file']}")
        print(f"    app_name: {sample['app_name']}")
        print(f"    metric_type: {sample['metric_type']}")
        print(f"    stage: {sample['stage']}")
        print(f"    gpu_vendor: {sample['gpu_vendor']}")
        print(f"    k: {sample['k']}")
    
    print("\n" + "=" * 80)
    print("ACTION REQUIRED: Check these Excel files for missing GPU vendor data")
    print("=" * 80 + "\n")


def main():
    # Build data directory path
    data_dir = Path("data") / SUBFOLDER if SUBFOLDER else Path("data")
    
    if not data_dir.exists():
        print(f"Warning: data directory '{data_dir.resolve()}' does not exist.")
        return
    
    files = sorted(data_dir.glob("*.xlsx"))
    
    # Apply filename filter if specified
    if FILENAME_FILTER:
        files = [f for f in files if FILENAME_FILTER in f.name]
        print(f"Applied filename filter '{FILENAME_FILTER}': {len(files)} files match")
    
    if not files:
        filter_msg = f" matching filter '{FILENAME_FILTER}'" if FILENAME_FILTER else ""
        print(f"Warning: no .xlsx files{filter_msg} found in '{data_dir.resolve()}'")
        return
    
    # Collect all results
    results = []
    
    for xlsx_path in files:
        try:
            df = pd.read_excel(xlsx_path)
            print(f"    Processing file: '{xlsx_path.name}' with {len(df)} rows")
        except Exception as e:
            print(f"Warning: failed to read '{xlsx_path.name}': {e}")
            continue
        
        print(f"\nProcessing file: '{xlsx_path.name}'")
        
        # Extract GPU vendor information
        gpu_vendor = "Unknown"
        if GPU_VENDOR_COL in df.columns:
            gpu_vendors = df[GPU_VENDOR_COL].dropna().unique()
            print(f"  DEBUG: Found GPU vendors in column: {gpu_vendors}")
            if len(gpu_vendors) == 1:
                gpu_vendor = gpu_vendors[0]
            elif len(gpu_vendors) > 1:
                print(f"Warning: Multiple GPU vendors found in '{xlsx_path.name}': {gpu_vendors}. Using first one.")
                gpu_vendor = gpu_vendors[0]
            else:
                print(f"Warning: No valid GPU vendor data in '{xlsx_path.name}'")
        else:
            print(f"Warning: GPU vendor column '{GPU_VENDOR_COL}' not found in '{xlsx_path.name}'")
        
        print(f"  GPU Vendor: {gpu_vendor}")
        
        # Process pass@k metrics
        if COMPUTE_PASS_AT_K:
            for col in PASS_COLUMNS:
                if col not in df.columns:
                    print(f"Warning: file '{xlsx_path.name}' missing column '{col}'. Skipping pass@k for this column.")
                    continue
                
                labels = df[col]
                y = (labels == "VALID").astype(int).to_numpy()
                
                res = passatk_point_and_ci(y)
                print(f"  pass@k results for column '{col}':")
                
                for k, (est, lo, hi) in sorted(res.items()):
                    print(f"    pass@{k} = {est:.3f} ({lo:.3f}, {hi:.3f})")
                    
                    results.append({
                        'file': xlsx_path.name,
                        'app_name': FILENAME_FILTER,
                        'metric_type': 'pass_at_k',
                        'stage': col.replace('_valid', ''),  # base_v1 or lassiee
                        'gpu_vendor': gpu_vendor,
                        'k': k,
                        'estimate': est,
                        'ci_lower': lo,
                        'ci_upper': hi,
                        'n_samples': len(y),
                        'n_valid': int(y.sum())
                    })
        
        # Process energy reduction@k metrics
        if COMPUTE_ENERGY_REDUCTION:
            if SOURCE_ENERGY_COL not in df.columns:
                print(f"Warning: file '{xlsx_path.name}' missing source energy column '{SOURCE_ENERGY_COL}'. Skipping energy metrics.")
                continue
            
            for col in ENERGY_COLUMNS:
                if col not in df.columns:
                    print(f"Warning: file '{xlsx_path.name}' missing column '{col}'. Skipping energy reduction for this column.")
                    continue
                
                stage_name = col.replace('_energy_J', '')  # base_v1 or lassiee
                valid_col = f"{stage_name}_valid"

                # Check if we have the corresponding validity column
                if valid_col not in df.columns:
                    print(f"Warning: file '{xlsx_path.name}' missing validity column '{valid_col}'. Skipping energy reduction for this column.")
                    continue
                
                # Use the corrected calculation
                res, len_candidate_energies, len_source_energies = energy_reduction_point_and_ci(df, SOURCE_ENERGY_COL, col, valid_col)
                
                # Count valid examples for reporting
                valid_mask = (df[valid_col] == "VALID") & df[col].notna() & df[SOURCE_ENERGY_COL].notna()
                n_valid_for_energy = valid_mask.sum()
                
                print(f"  {stage_name}: {n_valid_for_energy} VALID records with energy data out of {len(df)} total records")
                
                if n_valid_for_energy == 0:
                    print(f"Warning: no valid energy data for '{col}' in '{xlsx_path.name}'")
                    continue
                
                # Check if we have enough samples for reliable statistics
                if n_valid_for_energy < 10:
                    print(f"Warning: Only {n_valid_for_energy} valid samples for '{col}'. Results may be unreliable.")
                elif n_valid_for_energy < 30:
                    print(f"Note: {n_valid_for_energy} valid samples for '{col}'. Bootstrap CI may be less reliable than with n≥30.")
                
                print(f"  energy_reduction@k results for column '{col}' (n_valid={n_valid_for_energy}):")
                
                for k, (est, lo, hi) in sorted(res.items()):
                    print(f"    energy_reduction@{k} = {est:.3f} ({lo:.3f}, {hi:.3f})")
                    
                    results.append({
                        'file': xlsx_path.name,
                        'app_name': FILENAME_FILTER,
                        'metric_type': 'energy_reduction_at_k',
                        'stage': stage_name,
                        'gpu_vendor': gpu_vendor,
                        'k': k,
                        'estimate': est,
                        'ci_lower': lo,
                        'ci_upper': hi,
                        'n_samples': n_valid_for_energy,
                        'n_valid_energy': n_valid_for_energy,
                        'source_energy_mean': df[SOURCE_ENERGY_COL].mean(),
                        'source_energy_std': df[SOURCE_ENERGY_COL].std()
                    })

                # VERIFICATION: Confirm we're implementing the mathematical definition correctly
                print(f"\n    MATHEMATICAL VERIFICATION:")
                print(f"    ✓ c_k constraint: Only {len_candidate_energies} valid candidates used")
                print(f"    ✓ E_source baseline: Average of {len_source_energies} source measurements")
                print(f"    ✓ Sampling: All Monte Carlo draws from valid candidates only")
                print(f"    ✓ Expected maximum: Proper E[max{{k samples}}] estimation")
                print(f"    ✓ Bootstrap CI: Non-parametric uncertainty quantification")
    
    # Save results to CSV in results subfolder
    if results:
        results_df = pd.DataFrame(results)
        
        # Debug unknown GPU vendors
        debug_unknown_gpu_vendors(results_df)

        # Calculate expected energy reduction if enabled
        if COMPUTE_EXPECTED_ENERGY_REDUCTION:
            # Validate that both required metrics were computed
            has_pass_at_k = 'pass_at_k' in results_df['metric_type'].values
            has_energy_reduction = 'energy_reduction_at_k' in results_df['metric_type'].values
            
            if has_pass_at_k and has_energy_reduction:
                print(f"\nCalculating expected_energy_reduction@k...")
                expected_results_df = calculate_expected_energy_reduction(results_df)
                
                if not expected_results_df.empty:
                    # Append to main results
                    results_df = pd.concat([results_df, expected_results_df], ignore_index=True)
                    print(f"✓ Added {len(expected_results_df)} expected_energy_reduction@k records")
                    
                    # Show preview
                    print(f"\nPreview of expected_energy_reduction@k results:")
                    preview = expected_results_df[['file', 'stage', 'gpu_vendor', 'k', 'estimate', 'ci_lower', 'ci_upper']]
                    print(preview.head(10).to_string(index=False))
                else:
                    print(f"Warning: Could not calculate expected_energy_reduction@k (no matching data)")
            else:
                missing = []
                if not has_pass_at_k:
                    missing.append("pass@k")
                if not has_energy_reduction:
                    missing.append("energy_reduction@k")
                print(f"\nWarning: Cannot calculate expected_energy_reduction@k - missing required metrics: {', '.join(missing)}")
                print(f"         Set COMPUTE_PASS_AT_K=True and COMPUTE_ENERGY_REDUCTION=True to enable.")        
        
        # Create results directory if it doesn't exist
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        
        # Create output filename based on configuration
        output_parts = []
        if COMPUTE_PASS_AT_K:
            output_parts.append("pass_at_k")
        if COMPUTE_ENERGY_REDUCTION:
            output_parts.append("energy_reduction")
        if COMPUTE_EXPECTED_ENERGY_REDUCTION:
            output_parts.append("expected_er")
        
        filter_part = f"_{FILENAME_FILTER}" if FILENAME_FILTER else ""
        subfolder_part = f"_{SUBFOLDER}" if SUBFOLDER else ""
        
        output_filename = f"{'_'.join(output_parts)}_results{filter_part}{subfolder_part}.csv"
        output_path = results_dir / output_filename
        results_df.to_csv(output_path, index=False)
        
        print(f"\n✓ Results saved to '{output_path}'")
        print(f"✓ Total records: {len(results_df)}")
        print(f"✓ Files processed: {results_df['file'].nunique()}")
        print(f"✓ Metrics computed: {', '.join(results_df['metric_type'].unique())}")
        print(f"✓ Stages analyzed: {', '.join(results_df['stage'].unique())}")
        print(f"✓ GPU vendors: {', '.join(results_df['gpu_vendor'].unique())}")
        
        # Show preview of results
        # print(f"\nPreview of results:")
        # print(results_df.head(10).to_string(index=False))

        # Create plots if enabled
        if PLOT_RESULTS:
            print(f"\nGenerating plots...")
            plots_dir = results_dir / "plots"
            plots_dir.mkdir(exist_ok=True)
            
            # Create comprehensive plot with all k values
            if PLOT_CROSSDEVICE:
                print(f"...Crossdevice comparisonplots")
                # comprehensive_save_path = plots_dir / f"crossdevice_comparison_{FILENAME_FILTER}.png"
                # create_crossdevice_comparison_plot(results_df, save_path=comprehensive_save_path)
                
                # Check if we should create combined GPU comparison (AMD vs NVIDIA on same plot)
                if MULTIAPP_GPU_FILTER is None:
                    print(f"  Creating combined AMD vs NVIDIA comparison plots for {FILENAME_FILTER}...")
                    
                    # Check if we have both AMD and NVIDIA data
                    gpu_vendors = results_df['gpu_vendor'].unique()
                    if len(gpu_vendors) >= 2:
                        metrics = results_df['metric_type'].unique()
                        
                        for metric_type in metrics:
                            subset = results_df[results_df['metric_type'] == metric_type]
                            
                            # Verify both vendors have data for this metric
                            metric_gpu_vendors = subset['gpu_vendor'].unique()
                            if len(metric_gpu_vendors) >= 2:
                                print(f"    Creating combined {metric_type} plot")
                                
                                save_path = plots_dir / f"combined_gpu_{FILENAME_FILTER}_{metric_type}.png"
                                create_combined_gpu_comparison_plot(
                                    results_df, 
                                    metric_type=metric_type, 
                                    app_name=FILENAME_FILTER,
                                    save_path=save_path
                                )
                            else:
                                print(f"    Skipping {metric_type} - only found data for {metric_gpu_vendors}")
                    else:
                        print(f"  Warning: Only found data for {gpu_vendors}. Need both AMD and NVIDIA.")
                else:
                    # Original single-device cross-device comparison
                    print(f"  Creating single-GPU cross-device comparison for {MULTIAPP_GPU_FILTER}")
                    comprehensive_save_path = plots_dir / f"crossdevice_comparison_{FILENAME_FILTER}.png"
                    create_crossdevice_comparison_plot(results_df, save_path=comprehensive_save_path)
            
            
            
            # Also create alternative subplot layout
            # NEEDS DEBUGGING
            # subplot_save_path = plots_dir / "subplot_comparison.png"
            # create_alternative_subplot_layout(results_df, save_path=subplot_save_path)

            # Create multi-application plots for each GPU vendor and metric
            if PLOT_SINGLEDEVICE:
                print(f"...Single device comparison plots")
                
                # Check if we should create multi-app plots
                if len(MULTIAPP_FILTERS) > 1:
                    print(f"  Creating multi-app comparison plots for: {MULTIAPP_FILTERS}")
                    multiapp_results_df = load_multiapp_results(MULTIAPP_FILTERS, SUBFOLDER, MULTIAPP_GPU_FILTER)
                    
                    if not multiapp_results_df.empty:
                        gpu_vendors = multiapp_results_df['gpu_vendor'].unique()
                        metrics = multiapp_results_df['metric_type'].unique()
                        
                        for gpu_vendor in gpu_vendors:
                            for metric_type in metrics:
                                subset = multiapp_results_df[
                                    (multiapp_results_df['gpu_vendor'] == gpu_vendor) & 
                                    (multiapp_results_df['metric_type'] == metric_type)
                                ]
                                
                                if not subset.empty:
                                    # print(f"\n  DEBUG before calling create_singleapp_device_plot:")
                                    # print(f"    gpu_vendor parameter: {gpu_vendor}")
                                    # print(f"    MULTIAPP_GPU_FILTER: {MULTIAPP_GPU_FILTER}")
                                    #print(f"    Sample of data being passed:")
                                    # print(subset[['file', 'gpu_vendor', 'stage', 'k']].head())

                                    n_apps = subset['app_name'].nunique()
                                    print(f"    Creating {metric_type} plot for {n_apps} apps on {gpu_vendor}")
                                    
                                    save_path = plots_dir / f"multiapp_{metric_type}_{gpu_vendor.lower()}_comparison.png"
                                    create_multiapp_device_comparison_plot(
                                        multiapp_results_df, 
                                        metric_type=metric_type, 
                                        gpu_vendor=gpu_vendor, 
                                        save_path=save_path,
                                        gpu_device=MULTIAPP_GPU_FILTER
                                    )
                    else:
                        print("  No multi-app data found")
                else:
                    print(f"  Single-app mode: Creating plots for {FILENAME_FILTER}")
                    # Create single-app plots for each GPU vendor and metric
                    gpu_vendors = results_df['gpu_vendor'].unique()
                    metrics = results_df['metric_type'].unique()
                    
                    for gpu_vendor in gpu_vendors:
                        for metric_type in metrics:
                            subset = results_df[
                                (results_df['gpu_vendor'] == gpu_vendor) & 
                                (results_df['metric_type'] == metric_type)
                            ]
                            
                            if not subset.empty:
                                print(f"    Creating {metric_type} plot for {FILENAME_FILTER} on {gpu_vendor}")
                                
                                sample_file = subset['file'].iloc[0]
                                gpu_device = None
                                if 'A100' in sample_file:
                                    gpu_device = 'A100'
                                elif 'MI100' in sample_file:
                                    gpu_device = 'MI100'
                                print(f"    Detected GPU device from filename: {gpu_device}")

                                save_path = plots_dir / f"singleapp_{FILENAME_FILTER}_{metric_type}_{gpu_vendor.lower()}.png"
                                create_singleapp_device_plot(
                                    subset, 
                                    metric_type=metric_type, 
                                    gpu_vendor=gpu_vendor,
                                    app_name=FILENAME_FILTER,
                                    save_path=save_path,
                                    gpu_device=gpu_device
                                )
            

            if PLOT_HEATMAP:
                print(f"  Creating heatmap summary...")
                if len(MULTIAPP_FILTERS) > 1:
                    # Multi-app heatmap
                    multiapp_results_df = load_multiapp_results(MULTIAPP_FILTERS, SUBFOLDER, MULTIAPP_GPU_FILTER)
                    if not multiapp_results_df.empty:
                        heatmap_save_path = plots_dir / f"heatmap_summary_multiapp.png"
                        create_heatmap_summary(multiapp_results_df, save_path=heatmap_save_path)
                else:
                    # Single app heatmap (less useful but still works)
                    heatmap_save_path = plots_dir / f"heatmap_summary_{FILENAME_FILTER}.png"
                    create_heatmap_summary(results_df, save_path=heatmap_save_path)
            
            if PLOT_SCATTER:
                print(f"  Creating scatter plot: pass@k vs energy_reduction@k...")
                if len(MULTIAPP_FILTERS) > 1:
                    # Multi-app scatter
                    multiapp_results_df = load_multiapp_results(MULTIAPP_FILTERS, SUBFOLDER, MULTIAPP_GPU_FILTER)
                    if not multiapp_results_df.empty:
                        # Debug check for Unknown GPU vendors
                        print(f"    DEBUG: Checking multiapp_results_df for Unknown GPU vendors...")
                        debug_unknown_gpu_vendors(multiapp_results_df)
                        scatter_save_path = plots_dir / f"scatter_pass_vs_energy_multiapp.png"
                        create_scatter_passatk_vs_energy(multiapp_results_df, save_path=scatter_save_path)
                else:
                    # Single app scatter (less useful)
                    scatter_save_path = plots_dir / f"scatter_pass_vs_energy_{FILENAME_FILTER}.png"
                    create_scatter_passatk_vs_energy(results_df, save_path=scatter_save_path)
            
            # if PLOT_EXPECTED_ENERGY_REDUCTION and COMPUTE_EXPECTED_ENERGY_REDUCTION:
            #     expected_data = results_df[results_df['metric_type'] == 'expected_energy_reduction_at_k']
            #     
            #     if not expected_data.empty:
            #         print(f"\n  Creating expected_energy_reduction@k plots...")
            #         
            #         # Cross-device comparison plot (if enabled)
            #         if PLOT_CROSSDEVICE and MULTIAPP_GPU_FILTER is None:
            #             # Check if we have both AMD and NVIDIA data
            #             gpu_vendors = expected_data['gpu_vendor'].unique()
            #             if len(gpu_vendors) >= 2:
            #                 print(f"    Creating combined AMD vs NVIDIA expected_energy_reduction@k plot")
            #                 save_path = plots_dir / f"combined_gpu_{FILENAME_FILTER}_expected_energy_reduction_at_k.png"
            #                 create_combined_gpu_comparison_plot(
            #                     expected_data, 
            #                     metric_type='expected_energy_reduction_at_k', 
            #                     app_name=FILENAME_FILTER,
            #                     save_path=save_path
            #                 )
            #         
            #         # Single-device plots (if enabled)
            #         if PLOT_SINGLEDEVICE:
            #             if len(MULTIAPP_FILTERS) > 1:
            #                 # Multi-app comparison
            #                 print(f"    Creating multi-app expected_energy_reduction@k plots")
            #                 for gpu_vendor in expected_data['gpu_vendor'].unique():
            #                     subset = expected_data[expected_data['gpu_vendor'] == gpu_vendor]
            #                     if not subset.empty:
            #                        save_path = plots_dir / f"multiapp_expected_energy_reduction_at_k_{gpu_vendor.lower()}_comparison.png"
            #                        create_multiapp_device_comparison_plot(
            #                            subset, 
            #                            metric_type='expected_energy_reduction_at_k', 
            #                            gpu_vendor=gpu_vendor, 
            #                            save_path=save_path,
            #                            gpu_device=MULTIAPP_GPU_FILTER
            #                        )
            #            else:
            #                # Single-app plots
            #                print(f"    Creating single-app expected_energy_reduction@k plots")
            #                for gpu_vendor in expected_data['gpu_vendor'].unique():
            #                    subset = expected_data[expected_data['gpu_vendor'] == gpu_vendor]
            #                    if not subset.empty:
            #                        save_path = plots_dir / f"singleapp_{FILENAME_FILTER}_expected_energy_reduction_at_k_{gpu_vendor.lower()}.png"
            #                        create_singleapp_device_plot(
            #                            subset, 
            #                            metric_type='expected_energy_reduction_at_k', 
            #                            gpu_vendor=gpu_vendor,
            #                            app_name=FILENAME_FILTER,
            #                            save_path=save_path,
            #                            gpu_device=MULTIAPP_GPU_FILTER
            #                        )

    else:
        print("\nNo results collected.")


if __name__ == "__main__":
    main()
