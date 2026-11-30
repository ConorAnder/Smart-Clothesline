import pandas as pd
import numpy as np

def preprocess_csv(filepath):
    # Read in the CSV file
    csv = pd.read_csv(
        filepath,
        na_values=' ',
        usecols=['date', 'ind', 'rain', 'temp', 'rhum']
    )

    # Convert dates from string to datetime
    csv['date'] = pd.to_datetime(csv['date'].str.strip(), format='%d-%b-%Y %H:%M', errors='coerce')

    # Identify rows where rain happened in the current hour
    valid_measurements = csv['rain'].notna() & ~csv['ind'].isin([1, 3, 5, 7, 8])
    is_rain = (csv['rain'] > 0) | (csv['ind'].isin([2, 6]))
    csv['is_rain'] = is_rain.where(valid_measurements).astype('boolean')

    # Include change in temp, humidity
    csv['delta_temp_1h'] = csv['temp'] - csv['temp'].shift(1)
    csv['delta_temp_2h'] = csv['temp'] - csv['temp'].shift(2)
    csv['delta_temp_3h'] = csv['temp'] - csv['temp'].shift(3)

    csv['delta_rhum_1h'] = csv['rhum'] - csv['rhum'].shift(1)
    csv['delta_rhum_2h'] = csv['rhum'] - csv['rhum'].shift(2)
    csv['delta_rhum_3h'] = csv['rhum'] - csv['rhum'].shift(3)

    # The seasons and time of day
    day = csv['date'].dt.dayofyear
    csv['yearsin'] = np.sin(2 * np.pi * day / 365.2425)
    csv['yearcos'] = np.cos(2 * np.pi * day / 365.2425)

    hour = csv['date'].dt.hour
    csv['hoursin'] = np.sin(2 * np.pi * hour / 24)
    csv['hourcos'] = np.cos(2 * np.pi * hour / 24)

    # I don't need these columns anymore
    csv = csv.drop(columns=['ind', 'rain'])

    # Drop invalid values
    csv = csv.dropna()

    return csv
