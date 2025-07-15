# Correlation-related functions
import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np

def calculate_rater_correlation(error_csv_path):
    """
    Calculates the correlation matrix between raters based on the total number of errors.
    Uses the Kendall method for correlation.
    """
    error_data = pd.read_csv(error_csv_path)
    # Group errors by study, candidate type, and rater index
    grouped_data = error_data.groupby(['study_number', 'candidate_type', 'rater_index'])['num_errors'].sum().reset_index()
    # Pivot the grouped data to have rater indices as columns
    pivot_data = grouped_data.pivot(index=['study_number', 'candidate_type'], columns='rater_index', values='num_errors').fillna(0)
    # Calculate and return the correlation matrix using Kendall's method
    correlation_matrix = pivot_data.corr(method='kendall')
    return correlation_matrix

def calculate_rater_average_correlation(error_csv_path):
    """
    Calculates the correlation between individual rater error counts and the average error count.
    """
    error_data = pd.read_csv(error_csv_path)
    # Group errors by study, candidate type, and rater index
    grouped_data = error_data.groupby(['study_number', 'candidate_type', 'rater_index'])['num_errors'].sum().reset_index()
    # Pivot the data to format for correlation calculation
    pivot_data = grouped_data.pivot(index=['study_number', 'candidate_type'], columns='rater_index', values='num_errors').fillna(0)
    # Compute the average error count per study and candidate type
    avg_error = error_data.groupby(['study_number', 'candidate_type'])['num_errors'].mean()
    # Compute correlation between each rater's error counts and the average error count
    correlation_with_avg = pivot_data.corrwith(avg_error, method='kendall')
    return correlation_with_avg

def calculate_filtered_correlation(error_csv_path, error_category, clinically_significant=True):
    """
    Filters the error data based on a specified error category and clinical significance,
    then calculates and returns the correlation matrix of the filtered data.
    """
    error_data = pd.read_csv(error_csv_path)
    filtered_data = error_data[
        (error_data['error_category'] == error_category) &
        (error_data['clinically_significant'] == clinically_significant)
    ]
    grouped_filtered_data = filtered_data.groupby(['study_number', 'candidate_type', 'rater_index'])['num_errors'].sum().reset_index()
    pivot_filtered_data = grouped_filtered_data.pivot(index=['study_number', 'candidate_type'], columns='rater_index', values='num_errors').fillna(0)
    filtered_correlation_matrix = pivot_filtered_data.corr(method='kendall')
    return filtered_correlation_matrix


def calculate_tau_correlation(error_gt_csv_path, error_pred_csv_path, saving_dir, suffix=""):
    error_count_gt = pd.read_csv(error_gt_csv_path)
    error_count_pred = pd.read_csv(error_pred_csv_path)
    
    average_errors_gt = error_count_gt.groupby(['study_number', 'candidate_type', 'rater_index'])['num_errors'].sum().reset_index()
    average_errors_gt = average_errors_gt.groupby(['study_number', 'candidate_type'])['num_errors'].mean().reset_index()

    error_count_pred.columns = ['study_number', 'candidate_type', 'num_errors']
    error_count_pred.sort_values(by=['study_number', 'candidate_type'], inplace=True)
    error_count_pred.candidate_type = error_count_pred.candidate_type.replace({'s': 's_emb'})
    error_count_pred.set_index(['study_number', 'candidate_type'], inplace=True)

    # calculate the correlation between a certain rater_index and average error count
    correlation_matrix_with_average = error_count_pred.corrwith(average_errors_gt.set_index(['study_number', 'candidate_type'])['num_errors'], method='kendall')
    with open(os.path.join(saving_dir, f'_tau_correlation{suffix}.txt'), 'w') as f:
        f.write(str(correlation_matrix_with_average))

    # plot dot plot and correlation line
    plt.figure(figsize=(8, 6))
    
    # Get the data points for plotting
    x = error_count_pred['num_errors']
    y = average_errors_gt.set_index(['study_number', 'candidate_type'])['num_errors']
    
    # Create scatter plot
    plt.scatter(x, y, alpha=0.5)
    
    # Calculate and plot correlation line
    z = np.polyfit(x, y, 1)
    p = np.poly1d(z)
    plt.plot(x, p(x), "r--", alpha=0.8)
    
    # Add labels and title
    plt.xlabel('Predicted Error Count')
    plt.ylabel('Ground Truth Average Error Count')
    plt.title('Correlation between Predicted and Ground Truth Errors')
    
    # Add correlation coefficient to plot
    tau_corr = correlation_matrix_with_average.iloc[0]
    plt.text(0.05, 0.95, f'τ = {tau_corr:.3f}', 
             transform=plt.gca().transAxes, 
             bbox=dict(facecolor='white', alpha=0.8))
    
    # Save the plot
    plt.savefig(os.path.join(saving_dir, f'_error_correlation_plot{suffix}.png'))
    plt.close()
