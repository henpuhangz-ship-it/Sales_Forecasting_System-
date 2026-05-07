import pandas as pd
import holidays


def create_features(df):

    india_holidays = holidays.CountryHoliday('US')  # US data, so US holidays

    featured_dfs = []

    for state in df['State'].unique():

        state_df = df[df['State'] == state].copy()
        state_df = state_df.sort_values(by='Date')

        # Lag Features (in weeks since data is weekly)
        state_df['lag_1'] = state_df['Sales'].shift(1)   # 1 week ago
        state_df['lag_4'] = state_df['Sales'].shift(4)   # 4 weeks ago
        state_df['lag_8'] = state_df['Sales'].shift(8)   # 8 weeks ago

        # Rolling Features
        state_df['rolling_mean_4'] = state_df['Sales'].rolling(window=4).mean()
        state_df['rolling_std_4'] = state_df['Sales'].rolling(window=4).std()

        # Date Features
        state_df['month'] = state_df['Date'].dt.month
        state_df['quarter'] = state_df['Date'].dt.quarter
        state_df['week_of_year'] = state_df['Date'].dt.isocalendar().week.astype(int)

        # Holiday Feature
        state_df['holiday'] = state_df['Date'].apply(
            lambda x: 1 if x in india_holidays else 0
        )

        featured_dfs.append(state_df)

    final_df = pd.concat(featured_dfs)

    # Drop NaN rows created by lags
    final_df = final_df.dropna()

    final_df = final_df.reset_index(drop=True)

    return final_df