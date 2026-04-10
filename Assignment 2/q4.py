import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, FancyBboxPatch
import matplotlib.patches as mpatches

# ==========================================
# QUESTION 4: RADIAL SAMPLING PULSE SEQUENCE
# ==========================================

def draw_pulse_sequence():
    """
    Draws a professional pulse sequence diagram for radial sampling
    with spokes at 45°, 60°, 90°, and 135°.
    """
    
    # Create figure with appropriate size
    fig, axes = plt.subplots(3, 1, figsize=(14, 8))
    fig.suptitle('Radial Sampling Pulse Sequence Diagram', fontsize=16, fontweight='bold', y=0.98)
    
    # Time axis (normalized units)
    t = np.linspace(0, 10, 1000)
    
    # Define time points for different segments
    t_rf_start, t_rf_end = 0.5, 2.0
    t_adc_start, t_adc_end = 3.5, 8.5
    t_grad_dephase_start, t_grad_dephase_end = 1.0, 2.0
    t_grad_readout_start, t_grad_readout_end = 3.5, 8.5
    t_grad_crush_start, t_grad_crush_end = 9.0, 9.5
    
    # ==========================================
    # Subplot 1: RF and ADC
    # ==========================================
    ax1 = axes[0]
    ax1.set_ylim(-0.5, 1.5)
    ax1.set_xlim(0, 10)
    ax1.set_ylabel('RF / ADC', fontsize=12, fontweight='bold')
    ax1.set_title('RF Pulse and ADC Window', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    # Draw RF pulse (sinc-like shape)
    t_rf = np.linspace(t_rf_start, t_rf_end, 500)
    rf_envelope = np.sinc(4 * (t_rf - (t_rf_start + t_rf_end)/2)) * 1.2
    rf_envelope = np.clip(rf_envelope, 0, 1.2)
    ax1.fill_between(t_rf, 0, rf_envelope, color='black', alpha=0.8, linewidth=1.5)
    ax1.plot(t_rf, rf_envelope, 'k-', linewidth=1.5)
    
    # Add RF pulse label
    ax1.annotate('RF Pulse', xy=(1.2, 1.0), fontsize=10, ha='center', 
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black'))
    
    # Draw ADC window (yellow shaded region)
    ax1.add_patch(Rectangle((t_adc_start, -0.3), t_adc_end - t_adc_start, 0.8, 
                            facecolor='yellow', alpha=0.4, edgecolor='gold', linewidth=1.5))
    ax1.annotate('ADC ON', xy=((t_adc_start + t_adc_end)/2, 0.2), fontsize=11, 
                 ha='center', fontweight='bold', color='darkgoldenrod')
    
    # Add baseline
    ax1.axhline(y=0, color='gray', linewidth=0.5)
    
    # Formatting
    ax1.set_xticklabels([])
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # ==========================================
    # Subplot 2: Gx Gradient
    # ==========================================
    ax2 = axes[1]
    ax2.set_ylim(-1.0, 1.2)
    ax2.set_xlim(0, 10)
    ax2.set_ylabel('G$_x$ Gradient', fontsize=12, fontweight='bold')
    ax2.set_title('Frequency Encoding Gradient', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    # Define spokes with their angles and colours (matching Student C style)
    spokes = [
        {'angle': 45, 'color': '#E69F00', 'linestyle': '-', 'label': '45° (Gx = 0.707G₀)'},      # Orange
        {'angle': 60, 'color': '#56B4E9', 'linestyle': '--', 'label': '60° (Gx = 0.500G₀)'},      # Light blue
        {'angle': 90, 'color': '#009E73', 'linestyle': ':', 'label': '90° (Gx = 0G₀)'},           # Green
        {'angle': 135, 'color': '#D55E00', 'linestyle': '-.', 'label': '135° (Gx = -0.707G₀)'}     # Dark orange
    ]
    
    for spoke in spokes:
        angle = spoke['angle']
        Gx_amp = np.cos(np.radians(angle))
        
        # Build gradient waveform for this spoke
        # Dephasing lobe (negative, half amplitude)
        t_dephase = np.linspace(t_grad_dephase_start, t_grad_dephase_end, 200)
        dephase_wave = -Gx_amp/2 * np.ones_like(t_dephase)
        
        # Readout lobe (positive, full amplitude)
        t_readout = np.linspace(t_grad_readout_start, t_grad_readout_end, 500)
        readout_wave = Gx_amp * np.ones_like(t_readout)
        
        # Crush lobe (optional, small blip)
        t_crush = np.linspace(t_grad_crush_start, t_grad_crush_end, 100)
        crush_wave = Gx_amp * 0.3 * np.ones_like(t_crush)
        
        # Zero regions
        t_pre = np.linspace(0, t_grad_dephase_start, 100)
        pre_wave = np.zeros_like(t_pre)
        t_mid = np.linspace(t_grad_dephase_end, t_grad_readout_start, 100)
        mid_wave = np.zeros_like(t_mid)
        t_post = np.linspace(t_grad_readout_end, 10, 100)
        post_wave = np.zeros_like(t_post)
        
        # Concatenate all segments
        t_full = np.concatenate([t_pre, t_dephase, t_mid, t_readout, t_post])
        wave_full = np.concatenate([pre_wave, dephase_wave, mid_wave, readout_wave, post_wave])
        
        # Plot
        ax2.plot(t_full, wave_full, color=spoke['color'], linestyle=spoke['linestyle'], 
                linewidth=1.5, label=spoke['label'])
    
    # Add baseline
    ax2.axhline(y=0, color='gray', linewidth=0.5)
    
    # Add annotations for gradient lobes
    ax2.annotate('Dephasing\nLobe', xy=(1.5, -0.6), fontsize=8, ha='center', 
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
    ax2.annotate('Readout\nLobe', xy=(6, 0.8), fontsize=8, ha='center',
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
    
    # Formatting
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    # ==========================================
    # Subplot 3: Gy Gradient
    # ==========================================
    ax3 = axes[2]
    ax3.set_ylim(-1.0, 1.2)
    ax3.set_xlim(0, 10)
    ax3.set_ylabel('G$_y$ Gradient', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Time (ms)', fontsize=12, fontweight='bold')
    ax3.set_title('Phase Encoding Gradient', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, linestyle='--')
    
    for spoke in spokes:
        angle = spoke['angle']
        Gy_amp = np.sin(np.radians(angle))
        
        # Build gradient waveform for this spoke
        t_dephase = np.linspace(t_grad_dephase_start, t_grad_dephase_end, 200)
        dephase_wave = -Gy_amp/2 * np.ones_like(t_dephase)
        
        t_readout = np.linspace(t_grad_readout_start, t_grad_readout_end, 500)
        readout_wave = Gy_amp * np.ones_like(t_readout)
        
        t_crush = np.linspace(t_grad_crush_start, t_grad_crush_end, 100)
        crush_wave = Gy_amp * 0.3 * np.ones_like(t_crush)
        
        t_pre = np.linspace(0, t_grad_dephase_start, 100)
        pre_wave = np.zeros_like(t_pre)
        t_mid = np.linspace(t_grad_dephase_end, t_grad_readout_start, 100)
        mid_wave = np.zeros_like(t_mid)
        t_post = np.linspace(t_grad_readout_end, 10, 100)
        post_wave = np.zeros_like(t_post)
        
        t_full = np.concatenate([t_pre, t_dephase, t_mid, t_readout, t_post])
        wave_full = np.concatenate([pre_wave, dephase_wave, mid_wave, readout_wave, post_wave])
        
        ax3.plot(t_full, wave_full, color=spoke['color'], linestyle=spoke['linestyle'], 
                linewidth=1.5, label=spoke['label'])
    
    # Add baseline
    ax3.axhline(y=0, color='gray', linewidth=0.5)
    
    # Add annotations
    ax3.annotate('Dephasing\nLobe', xy=(1.5, -0.6), fontsize=8, ha='center',
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
    ax3.annotate('Readout\nLobe', xy=(6, 0.8), fontsize=8, ha='center',
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
    
    # Formatting
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    
    # ==========================================
    # Add legend to the figure
    # ==========================================
    legend_elements = []
    for spoke in spokes:
        legend_elements.append(plt.Line2D([0], [0], color=spoke['color'], 
                                          linestyle=spoke['linestyle'], linewidth=2,
                                          label=spoke['label']))
    
    fig.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, -0.02),
               ncol=4, fontsize=9, frameon=True, fancybox=True, shadow=True)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12)
    plt.show()
    
    return fig

# ==========================================
# EXTRA: Plot k-space trajectory (radial spokes)
# ==========================================

def plot_radial_trajectory():
    """
    Plots the k-space trajectory for radial sampling showing all spokes.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    fig.suptitle('Radial K-Space Trajectory', fontsize=16, fontweight='bold')
    
    # Define angles for spokes (0 to 180 degrees)
    angles = np.arange(0, 180, 15)  # Every 15 degrees
    
    # Colormap for spokes
    colors = plt.cm.viridis(np.linspace(0, 1, len(angles)))
    
    for i, theta in enumerate(angles):
        # Spoke direction
        kx = np.cos(np.radians(theta))
        ky = np.sin(np.radians(theta))
        
        # Plot spoke from -1 to 1 in k-space
        ax.plot([-kx, kx], [-ky, ky], color=colors[i], linewidth=1.5, alpha=0.7)
    
    # Plot the four specific spokes requested in the assignment
    specific_angles = [45, 60, 90, 135]
    specific_colors = ['#E69F00', '#56B4E9', '#009E73', '#D55E00']
    specific_styles = ['-', '--', ':', '-.']
    
    for angle, color, style in zip(specific_angles, specific_colors, specific_styles):
        kx = np.cos(np.radians(angle))
        ky = np.sin(np.radians(angle))
        ax.plot([-kx, kx], [-ky, ky], color=color, linestyle=style, linewidth=3, 
                label=f'{angle}° spoke')
    
    # Formatting
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_xlabel('k$_x$', fontsize=14)
    ax.set_ylabel('k$_y$', fontsize=14)
    ax.set_title('Radial K-Space Sampling Pattern', fontsize=14, fontweight='bold')
    ax.axhline(y=0, color='gray', linewidth=0.5, linestyle='--')
    ax.axvline(x=0, color='gray', linewidth=0.5, linestyle='--')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # Add legend
    ax.legend(loc='upper right', fontsize=10)
    
    # Add circle representing k-space extent
    circle = plt.Circle((0, 0), 1, fill=False, edgecolor='black', linewidth=1.5, linestyle=':')
    ax.add_patch(circle)
    
    plt.tight_layout()
    plt.show()
    
    return fig

# ==========================================
# EXTRA: Table of gradient amplitudes
# ==========================================

def print_gradient_table():
    """
    Prints a formatted table of gradient amplitudes for each spoke.
    """
    print("\n" + "=" * 60)
    print("RADIAL SAMPLING: GRADIENT AMPLITUDES")
    print("=" * 60)
    print(f"{'Spoke':^10} | {'Angle (θ)':^10} | {'Gx = G₀·cos(θ)':^20} | {'Gy = G₀·sin(θ)':^20}")
    print("-" * 65)
    
    spokes = [
        ('a', 45, 0.707, 0.707),
        ('b', 60, 0.500, 0.866),
        ('c', 90, 0.000, 1.000),
        ('d', 135, -0.707, 0.707)
    ]
    
    for label, angle, gx, gy in spokes:
        print(f"{label:^10} | {angle:^10}° | Gx = {gx:+.3f}G₀{' ' * 12} | Gy = {gy:+.3f}G₀{' ' * 12}")
    
    print("=" * 60)
    print("\nKey Principles:")
    print("  1. Gx = G₀·cos(θ) and Gy = G₀·sin(θ)")
    print("  2. Both gradients are applied SIMULTANEOUSLY during readout")
    print("  3. The dephasing lobe is applied at half amplitude in the opposite direction")
    print("  4. Each spoke samples a different line through the centre of k-space")
    print("=" * 60)

# ==========================================
# RUN ALL VISUALIZATIONS
# ==========================================

if __name__ == "__main__":
    # Print gradient table to console
    print_gradient_table()
    
    # Draw the pulse sequence diagram
    print("\nGenerating pulse sequence diagram...")
    fig1 = draw_pulse_sequence()
    
    # Draw k-space trajectory
    print("\nGenerating k-space trajectory plot...")
    fig2 = plot_radial_trajectory()
    
    print("\n✅ All figures generated successfully!")