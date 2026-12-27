"""Figure style for the JCAP paper (user's own style, unchanged).  Every figure script starts with:  from jcap_style import *"""
import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

# JCAP-compliant width in points (single column)
JCAP_WIDTH = 246

# Custom color palette
NORD = {
    "red": ["#D62728"],
    "blue": ["#1F77B4", "#17BECF"],
    "orange": ["#FF7F0E"],
    "yellow": ["#BCBD22"],
    "green": ["#2CA02C"],
    "purple": ["#9467BD"],
    "navy": ["#2E3440", "#3B4252", "#434C5E", "#4C566A"],
    "gray": ["#7F7F7F"],
}

def fig_size(width=JCAP_WIDTH, ratio="golden", fraction=1, subplots=(1, 1)):
    """Set aesthetic figure dimensions for JCAP LaTeX compatibility."""
    fig_width_pt = width * fraction
    inches_per_pt = 1 / 72.27
    if ratio == "golden":
        ratio_ = (5 ** 0.5 - 1) / 2
    elif ratio == "square":
        ratio_ = 1
    else:
        ratio_ = ratio
    rows, cols = subplots
    fig_width_in = fig_width_pt * inches_per_pt
    fig_height_in = fig_width_in * ratio_ * (rows / cols)
    return fig_width_in, fig_height_in

def load_spectrum(filepath):
    """Safe loader with validation and numeric conversion."""
    try:
        data = pd.read_csv(filepath, header=None)
        if data.shape[1] < 2:
            raise ValueError("Insufficient columns")
        x = pd.to_numeric(data.iloc[:, 0], errors='coerce').values
        y = pd.to_numeric(data.iloc[:, 1], errors='coerce').values
        valid = ~(pd.isna(x) | pd.isna(y))
        return x[valid], y[valid]
    except Exception as e:
        print(f"\u26a0\ufe0f Error loading {os.path.basename(filepath)}: {str(e)}")
        return None, None

# Set JCAP-compliant style
plt.style.use('classic')
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif', 'Times New Roman', 'Computer Modern Roman'],
    'font.size': 10,
    'axes.labelsize': 10,
    'axes.titlesize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8,
    'figure.facecolor': 'white',
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.minor.width': 0.6,
    'ytick.minor.width': 0.6,
    'xtick.major.size': 3.5,
    'ytick.major.size': 3.5,
    'xtick.minor.size': 2.0,
    'ytick.minor.size': 2.0,
    'axes.grid': False,
    'grid.linewidth': 0.5,
    'lines.linewidth': 1.0,
    'text.usetex': False,  # Disabled LaTeX to avoid missing package errors
    'mathtext.fontset': 'dejavuserif',  # Use matplotlib's math renderer
    'figure.dpi': 600,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05
})
