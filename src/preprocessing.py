import pandas as pd


def load_data(file_path):
    df = pd.read_excel(file_path)
    return df


def preprocess_data(df):
    """
    Clean and preprocess dataset
    """
    # Rename Total -> Sales for consistency
    df = df.rename(columns={'Total': 'Sales'})

    # Convert date column
    df['Date'] = pd.to_datetime(df['Date'])

    # Sort values
    df = df.sort_values(by=['State', 'Date'])

    # Aggregate by State + Date (sum across categories)
    df = df.groupby(['State', 'Date'], as_index=False)['Sales'].sum()

    # Process each state separately
    processed_dfs = []

    for state in df['State'].unique():

        state_df = df[df['State'] == state].copy()

        # Set date as index
        state_df = state_df.set_index('Date')

        # Resample to weekly frequency
        state_df = state_df['Sales'].resample('W').sum()

        # Interpolate any missing weeks
        state_df = state_df.interpolate(method='linear')

        # Reset index and rename
        state_df = state_df.reset_index()
        state_df.columns = ['Date', 'Sales']
        state_df['State'] = state

        processed_dfs.append(state_df)

    final_df = pd.concat(processed_dfs).reset_index(drop=True)

    return final_df