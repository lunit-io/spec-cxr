import pandas as pd

def calc_discrepancy(rexval_df, output_df):
    """
    Calculate the discrepancy between the REXVAL and the output.
    """
    # Merge the two dataframes on the 'finding_id' column
    merged_df = pd.merge(rexval_df, output_df, on='finding_id', how='outer', suffixes=('_rexval', '_output'))
    # Calculate the discrepancy
    merged_df['discrepancy'] = merged_df['score_rexval'] - merged_df['score_output']
    return merged_df

def make_rexval_total_error_df(rexval_path):
    """
    Load the REXVAL file and return a dataframe.
    """
    rexval_df = pd.read_csv(rexval_path)
    rexval_df.groupby(['study_number', 'candidate_type'])['num_errors'].sum()
    return rexval_df

def make_output_total_error_df(output_dir):
    """
    Load the output files and return a dataframe.
    """
    output_files = os.listdir(output_dir)
    output_paths = [os.path.join(output_dir, f) for f in output_files]
    output_list = []
    for output_path in output_paths:
        with open(output_path, 'r') as f:
            output_json = json.load(f)
        basename_parts = os.path.basename(output_path).split('_')
        gt_report = basename_parts[0]
        candidate_report = basename_parts[1].replace('.txt', '')
        total_error = count_errors(output_json, only_presence_entities)
        output_list.append({
            'gt_report': gt_report,
            'candidate_report': candidate_report,
            'total_error': total_error
        })
    output_df = pd.DataFrame(output_list)
    return output_df