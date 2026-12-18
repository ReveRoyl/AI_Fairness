#!/usr/bin/env python
# coding: utf-8

# In[2]:


# Title: Functions to create figures
# Author: Ciel Burges
# Started: 29/06/2026

# Import libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Plot function adapted from Dang et al. (2024)
# see <https://github.com/ngoc-vien-dang/FairML-Depression/blob/main/FairML/utils/plot.py>
color_cols = {'female':'#60ace3', 'male':'#A52A2A'}

# Define font and font size
arial_font = {'fontname': 'Arial'}
font_size = 20

def plot_sim2(tukey, xlabel='True positive rate', xticks=None, x_start=0, x_end=1, n_g=1, m_g=None, figsize=(10,5)):
    
    """
    Creates plots of group-wise true positive rates with confidence intervals
    """
    
    tukey._simultaneous_ci()
    
    # Extract group means
    means = tukey._multicomp.groupstats.groupmean
    minrange = [means[i] - tukey.halfwidths[i] for i in range(len(means))]
    maxrange = [means[i] + tukey.halfwidths[i] for i in range(len(means))]
    
    # Prepare figure
    fig, ax = plt.subplots(figsize=figsize) 
    ax.margins(0.5)
    x_vals = range(len(means))
    protected = tukey.groupsunique
    
    # If more than 2 subgroups in protected feature (not applicable)
    if n_g == 2:
      protected = tukey.groupsunique
      protected = protected.tolist()
      protected.remove(m_g)
    else:
      protected = tukey.groupsunique
    
    # Create dictionnaries for plot
    errN = dict()
    meansN = dict()
    mksN = dict()
    colorsN = dict()
    
    # For loop to get data and colors for each subgroup
    for pix, p in enumerate(protected):
        errN[p] = tukey.halfwidths[pix]
        meansN[p] = means[pix]
        colorsN[p] = color_cols[p.lower()] 
        mksN[p] = 's'
    sort_prot = sorted(protected)
    
    # Create error bars for each subgroup
    for pix2, p in enumerate(sort_prot):
        ax.errorbar(meansN[p], len(protected) - 1 -x_vals[pix2], marker='s', markersize=25, xerr=errN[p],\
        lw=2, capsize=10, capthick=3, color=colorsN[p], elinewidth=3)
    
    # Adjust axes
    ax.xaxis.grid()
    r = np.max(maxrange) - np.min(minrange)
    if n_g == 2:
      ax.set_ylim([-1, tukey._multicomp.ngroups-1])
    else:
      ax.set_ylim([-1, tukey._multicomp.ngroups])
    ax.set_xlim(x_start, x_end)

    # Cleaning function
    def clean_p(x):
        spltx = x.split('_')
        if len(spltx) == 1:
            return x
        else:
            return spltx[1]
    
    # Put together plot for each subgroup for protected feature
    sort_prot2 = sorted([clean_p(i) for i in protected], reverse=True)

    # Adjust labels and ticks
    ax.set_yticklabels(sort_prot2, fontsize=20, **arial_font)
    ax.set_yticks(np.arange(0, len(means)))
    plt.setp(ax.get_xticklabels(), fontsize=16, **arial_font)
    if xticks != None:
        plt.xticks(xticks) # x ticks
    plt.tight_layout()
    plt.xlabel(xlabel, fontsize=20, **arial_font) # x labels
    #fig.subplots_adjust(left=0.2)


def plot_sim2(tukey, xlabel='False positive rate', xticks=None, x_start=0, x_end=1, n_g=1, m_g=None, figsize=(10,5)):

    """
    Creates plots of group-wise false positive rates with confidence intervals
    """
    
    tukey._simultaneous_ci()
    # Extract group means
    means = tukey._multicomp.groupstats.groupmean
    minrange = [means[i] - tukey.halfwidths[i] for i in range(len(means))]
    maxrange = [means[i] + tukey.halfwidths[i] for i in range(len(means))]
    # Prepare figure
    fig, ax = plt.subplots(figsize=figsize) # Do no create individual borders here!
    ax.margins(0.5)
    x_vals = range(len(means))
    protected = tukey.groupsunique
    # If more than 2 subgroups in protected feature (not applicable)
    if n_g == 2:
      protected = tukey.groupsunique
      protected = protected.tolist()
      protected.remove(m_g)
    else:
      protected = tukey.groupsunique
    # Create dictionnaries for plot
    errN = dict()
    meansN = dict()
    mksN = dict()
    colorsN = dict()
    # For loop to get data and colors for each subgroup
    for pix, p in enumerate(protected):
        errN[p] = tukey.halfwidths[pix]
        meansN[p] = means[pix]
        colorsN[p] = color_cols[p.lower()] # changed to gender_color_cols previously
        mksN[p] = 's'
    sort_prot = sorted(protected)
    # Create error bars for each subgroup
    for pix2, p in enumerate(sort_prot):
        ax.errorbar(meansN[p], len(protected) - 1 -x_vals[pix2], marker='s', markersize=25, xerr=errN[p],\
        lw=2, capsize=10, capthick=3, color=colorsN[p], elinewidth=3)
    # Adjust axes
    ax.xaxis.grid()
    r = np.max(maxrange) - np.min(minrange)
    if n_g == 2:
      ax.set_ylim([-1, tukey._multicomp.ngroups-1])
    else:
      ax.set_ylim([-1, tukey._multicomp.ngroups])
    ax.set_xlim(x_start, x_end)

    # Cleaning function
    def clean_p(x):
        spltx = x.split('_')
        if len(spltx) == 1:
            return x
        else:
            return spltx[1]
    # Piece together plot for each subgroup for protected feature
    sort_prot2 = sorted([clean_p(i) for i in protected], reverse=True)
    ax.set_yticklabels(sort_prot2, fontsize=20, **arial_font)
    ax.set_yticks(np.arange(0, len(means)))
    plt.setp(ax.get_xticklabels(), fontsize=16, **arial_font)
    if xticks != None:
        plt.xticks(xticks) # x ticks
    plt.tight_layout()
    plt.xlabel(xlabel, fontsize=20, **arial_font) # x labels
    #fig.subplots_adjust(left=0.2)


def plot_tradeoff_EOD_AUC(orig, rw, cpp, title, imgpath, x_start, x_end, y_start, y_end, xticks=None, yticks=None):

    """
    Creates performance vs fairness trade-off plots (AUC vs EOD)
    """
    
    # Adjust plot size
    plt.figure(figsize=(8,4))
    
    # Get uncertainty intervals: 2.5 and 97.5 percentiles for asymmetric error bars
    EOD_p2, EOD_p98 = np.percentile(orig['EOD'], [2.5, 97.5])
    AUC_p2, AUC_p98 = np.percentile(orig['roc_auc_test'], [2.5, 97.5])
    EOD_rw_p2, EOD_rw_p98 = np.percentile(rw['EOD'], [2.5, 97.5])
    AUC_rw_p2, AUC_rw_p98 = np.percentile(rw['roc_auc_test'], [2.5, 97.5])
    EOD_cpp_p2, EOD_cpp_p98 = np.percentile(cpp['EOD'], [2.5, 97.5])
    AUC_cpp_p2, AUC_cpp_p98 = np.percentile(cpp['roc_auc_test'], [2.5, 97.5])
    
    # Error bars defined for baseline model (grey)
    plt.errorbar(orig['EOD'].median(), orig['roc_auc_test'].median(), 
                 xerr=np.array([[orig['EOD'].median()-EOD_p2], [EOD_p98-orig['EOD'].median()]]),
                 yerr=np.array([[orig['roc_auc_test'].median()-AUC_p2], [AUC_p98-orig['roc_auc_test'].median()]]), 
                 marker='s',color = '#808080', ms=10, 
                 ecolor = '#808080', elinewidth=2) 
    
    # Error bars defined by model with reweighing (green)
    plt.errorbar(rw['EOD'].median(), rw['roc_auc_test'].median(), 
                 xerr=np.array([[rw['EOD'].median()-EOD_rw_p2], [EOD_rw_p98-rw['EOD'].median()]]),
                 yerr=np.array([[rw['roc_auc_test'].median()-AUC_rw_p2], [AUC_rw_p98-rw['roc_auc_test'].median()]]), 
                 marker='s',color = '#2ca02c', ms=10,
                 ecolor = '#2ca02c', elinewidth=2) 

    # Error bars defined by model with CPP (purple)
    plt.errorbar(cpp['EOD'].median(), cpp['roc_auc_test'].median(), 
                 xerr=np.array([[cpp['EOD'].median()-EOD_cpp_p2], [EOD_cpp_p98-cpp['EOD'].median()]]),
                 yerr=np.array([[cpp['roc_auc_test'].median()-AUC_cpp_p2], [AUC_cpp_p98-cpp['roc_auc_test'].median()]]), 
                 marker='s',color = '#9467bd', ms=10,
                 ecolor = '#9467bd', elinewidth=2) 
    
    # Adjust labels and titles
    plt.ylabel('AUC', fontsize=16, **arial_font)
    plt.xlabel('Equal opportunity difference', fontsize=16, **arial_font)
    plt.title(title, fontsize=16, **arial_font, weight='bold')
    
    # Adjust ticks
    plt.xticks(fontsize=14, **arial_font)
    plt.yticks(fontsize=14, **arial_font)
    if xticks != None:
        plt.xticks(xticks) # x ticks
    if yticks != None:
        plt.yticks(yticks) # y ticks 
    plt.xlim(x_start, x_end)
    plt.ylim(y_start, y_end)
    
    # Save figure
    plt.savefig(imgpath, dpi=1000, bbox_inches='tight')
    

# FUNCTION to plot fairness vs performance plots (AOD vs AUC) 
def plot_tradeoff_AOD_AUC(orig, rw, cpp, title, imgpath, x_start, x_end, y_start, y_end, xticks=None, yticks=None):

    """
    Creates performance vs fairness trade-off plots (AUC vs AOD)
    """
    
    # Adjust plot size
    plt.figure(figsize=(8,4))
    
    # Get uncertainty intervals: 2.5 and 97.5 percentiles for asymmetric error bars
    AOD_p2, AOD_p98 = np.percentile(orig['AOD'], [2.5, 97.5])
    AUC_p2, AUC_p98 = np.percentile(orig['roc_auc_test'], [2.5, 97.5])
    AOD_rw_p2, AOD_rw_p98 = np.percentile(rw['AOD'], [2.5, 97.5])
    AUC_rw_p2, AUC_rw_p98 = np.percentile(rw['roc_auc_test'], [2.5, 97.5])
    EOD_cpp_p2, EOD_cpp_p98 = np.percentile(cpp['AOD'], [2.5, 97.5])
    AUC_cpp_p2, AUC_cpp_p98 = np.percentile(cpp['roc_auc_test'], [2.5, 97.5])

    # Error bars defined for baseline model (dark grey)
    plt.errorbar(orig['AOD'].mean(), orig['roc_auc_test'].mean(), 
                 xerr=np.array([[orig['AOD'].median()-AOD_p2], [AOD_p98-orig['AOD'].median()]]),
                 yerr=np.array([[orig['roc_auc_test'].median()-AUC_p2], [AUC_p98-orig['roc_auc_test'].median()]]), 
                 marker='s',color = '#808080', ms=10, 
                 ecolor = '#808080', elinewidth=2) 
    
    # Error bars defined by model with reweighing (green)
    plt.errorbar(rw['AOD'].mean(), rw['roc_auc_test'].mean(), 
                 xerr=np.array([[rw['AOD'].median()-AOD_rw_p2], [AOD_rw_p98-rw['AOD'].median()]]),
                 yerr=np.array([[rw['roc_auc_test'].median()-AUC_rw_p2], [AUC_rw_p98-rw['roc_auc_test'].median()]]), 
                 marker='s',color='#2ca02c', ms=10,
                 ecolor = '#2ca02c', elinewidth=2) 

    # Error bars defined by model with CPP (purple)
    plt.errorbar(cpp['AOD'].median(), cpp['roc_auc_test'].median(), 
                 xerr=np.array([[cpp['AOD'].median()-EOD_cpp_p2], [EOD_cpp_p98-cpp['AOD'].median()]]),
                 yerr=np.array([[cpp['roc_auc_test'].median()-AUC_cpp_p2], [AUC_cpp_p98-cpp['roc_auc_test'].median()]]), 
                 marker='s',color = '#9467bd', ms=10,
                 ecolor = '#9467bd', elinewidth=2) 
    
    # Adjust labels and titles
    plt.ylabel('AUC', fontsize=16, **arial_font)
    plt.xlabel('Average odds difference', fontsize=16, **arial_font)
    plt.title(title, fontsize=16, **arial_font, weight='bold')
    
    # Adjust ticks
    plt.xticks(fontsize=14, **arial_font)
    plt.yticks(fontsize=14, **arial_font)
    if xticks != None:
        plt.xticks(xticks) # x ticks
    if yticks != None:
        plt.yticks(yticks) # y ticks 
    plt.xlim(x_start, x_end)
    plt.ylim(y_start, y_end)
    
    # Save figure
    plt.savefig(imgpath, dpi=1000, bbox_inches='tight')



# In[2]:


# FUNCTION to plot compare model fairness in bar chart (EOD)
# using medians and uncetainty intervals (2.5 and 97.5 percentiles for asymmetrical error bars)

bar_palette = ['#0b559f', '#539ecd', '#bad6eb']

def plot_EOD_bars(orig, rw, cpp, imgpath, y_start, y_end, yticks=None):

    """
    Creates median EOD comparison barplot
    """
    
    # Format results data for plotting
    orig['Method'] = "BL"
    rw['Method'] = "RW"
    cpp['Method'] = "CPP"
    results = pd.concat([orig, rw, cpp],
                    ignore_index =True,
                    sort = False)
    
    # Plot
    fig, ax = plt.subplots(figsize=(5,5))
    
    sns.barplot(results, x="Method", y="EOD", ax=ax,
                estimator="median", hue="Method", palette=bar_palette, legend=False, 
                errorbar="pi", err_kws={"linewidth":1},
                linewidth=0.75, edgecolor="black")
    
    # Customise axes
    plt.ylim(y_start, y_end) 
    plt.yticks(fontsize=14, **arial_font)
    if yticks != None:
        plt.yticks(yticks) # y ticks
    plt.xticks(fontsize=14, **arial_font)

    for axis in ['top','bottom','left','right']:
        ax.spines[axis].set_linewidth(0.75)
    ax.tick_params(width=0.75)   
    plt.tight_layout()

    # Adjust labels and titles
    plt.title("Equal opportunity difference", fontsize=16, **arial_font) 
    plt.ylabel("Value", fontsize=16, **arial_font)
    plt.xlabel("") 

    # Add reference lines for example acceptable fairness thresholds
    ax.axhline(y=0, color='black', linewidth=1, linestyle='--')
    ax.axhline(y=0.1, color='green', linewidth=1, linestyle='--')
    ax.axhline(y=-0.1, color='green', linewidth=1, linestyle='--')

    # Save figure
    plt.savefig(imgpath, dpi=1000, bbox_inches='tight')


# FUNCTION to plot compare model fairness in bar chart (AOD)
# using medians and uncetainty intervals (2.5 and 97.5 percentiles for asymmetrical error bars)
def plot_AOD_bars(orig, rw, cpp, imgpath, y_start, y_end, yticks=None):

    """
    Creates median AOD comparison barplot
    """
    
    # Format results data for plotting
    orig['Method'] = "BL"
    rw['Method'] = "RW"
    cpp['Method'] = "CPP"
    results = pd.concat([orig, rw, cpp],
                    ignore_index =True,
                    sort = False)
    
    # Plot
    fig, ax = plt.subplots(figsize=(5,5))
    
    sns.barplot(results, x="Method", y="AOD", ax=ax,
                estimator="median", hue="Method", palette=bar_palette, legend=False, 
                errorbar="pi", err_kws={"linewidth":1},
                linewidth=0.75, edgecolor="black")
    
    # Customise axes
    plt.ylim(y_start, y_end) 
    plt.yticks(fontsize=14, **arial_font)
    if yticks != None:
        plt.yticks(yticks) # y ticks
    plt.xticks(fontsize=14, **arial_font)

    for axis in ['top','bottom','left','right']:
        ax.spines[axis].set_linewidth(0.75)
    ax.tick_params(width=0.75)   
    plt.tight_layout()

    # Adjust labels and titles
    plt.title("Average odds difference", fontsize=16, **arial_font) 
    plt.ylabel("Value", fontsize=16, **arial_font)
    plt.xlabel("") 

    # Add reference lines for example acceptable fairness thresholds
    ax.axhline(y=0, color='black', linewidth=1, linestyle='--')
    ax.axhline(y=0.1, color='green', linewidth=1, linestyle='--')
    ax.axhline(y=-0.1, color='green', linewidth=1, linestyle='--')

    # Save figure
    plt.savefig(imgpath, dpi=1000, bbox_inches='tight')


# In[ ]:




