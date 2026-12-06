from pathlib import Path
import torch
import numpy as np
import pandas as pd
import requests
import os
from datetime import datetime, timedelta, timezone
import json
from firebase_admin import credentials, db, initialize_app
from dotenv import load_dotenv

from broad.model import CreateModel as CreateModelBroad
from fine.model import CreateModel as CreateModelFine

# Load environment variables
load_dotenv()

# Initialise firebase
service_account = json.loads(os.environ['FIREBASE_SERVICE_ACCOUNT_JSON'])
url = os.environ['DATABASE_URL']
c = credentials.Certificate(service_account)
initialize_app(c, {"databaseURL": url})

BASE_FILEPATH = Path(__file__).resolve().parent      # Won't find the models without this
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def LoadModel(path, CreateModel):
    checkpoint = torch.load(path, map_location=device, weights_only=True)

    model = CreateModel(len(checkpoint['features']))
    model.load_state_dict(checkpoint['model_state_dict'])

    model = model.to(device)
    model.eval()

    return model, checkpoint

# Pull in the model weights and extra parameters
broad_model, broad_checkpoint = LoadModel(str(BASE_FILEPATH) + '/broad/broad_model.pth', CreateModelBroad)
fine_model, fine_checkpoint = LoadModel(str(BASE_FILEPATH) + '/fine/fine_model.pth', CreateModelFine)

def Predict(model, checkpoint, inputs):
    features = checkpoint['features']

    X = torch.tensor(inputs[features].to_numpy(dtype=np.float32), device=device)

    # We need to standardise all inputs by the same amount they were when training
    mean = checkpoint['mean'].to(device)
    std = checkpoint['std'].to(device)
    X = (X - mean) / std

    model.eval()
    with torch.no_grad():
        logits = model(X).squeeze(1)
        scores = torch.sigmoid(logits)

    return np.asarray(scores.cpu().tolist(), dtype=np.float32)

# Combine the Predictions from the 2 models together using a constant to control the ratio of one to another
def Fuse(broad, fine, const=0.5):
    return const * broad + (1 - const) * fine

# Test the predictions against a csv file from a random station
def TestPred(csv):
    from broad.preprocess import preprocess_csv
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    test_csv = preprocess_csv(csv)

    broad_scores = Predict(broad_model, broad_checkpoint, test_csv)
    fine_scores = Predict(fine_model, fine_checkpoint, test_csv)
    actual = test_csv['is_rain'].astype(int).to_numpy()
    best_acc = best_prec = best_recall = best_f1 = best_overall = [0, 0]

    for i in range(101):
        fused_scores = Fuse(broad_scores, fine_scores, i / 100.0)
        fused_pred = np.int16(fused_scores >= 0.5)

        accuracy = accuracy_score(actual, fused_pred)
        precision = precision_score(actual, fused_pred)
        recall = recall_score(actual, fused_pred)
        f1 = f1_score(actual, fused_pred)
        overall = sum([accuracy, precision, recall, f1]) / 4

        best_acc = [accuracy, i] if accuracy > best_acc[0] else best_acc
        best_prec = [precision, i] if precision > best_prec[0] else best_prec
        best_recall = [recall, i] if recall > best_recall[0] else best_recall
        best_f1 = [f1, i] if f1 > best_f1[0] else best_f1
        best_overall = [overall, i] if overall > best_overall[0] else best_overall

    print(f'Best weight for accuracy : {(best_acc[1] / 100.0):.2f} with {best_acc[0]:.4f}')
    print(f'Best weight for precision: {(best_prec[1] / 100.0):.2f} with {best_prec[0]:.4f}')
    print(f'Best weight for recall   : {(best_recall[1] / 100.0):.2f} with {best_recall[0]:.4f}')
    print(f'Best weight for f1       : {(best_f1[1] / 100.0):.2f} with {best_f1[0]:.4f}')
    print(f'Best weight overall      : {(best_overall[1] / 100.0):.2f} with {best_overall[0]:.4f}')

# Update the database with opendata
def FetchOpenData():
    file = requests.get("https://prodapi.met.ie/observations/casement/today", timeout=15)

    formatted = {}
    for data in file.json():
        temp = int(data["temperature"])
        hum = int(data["humidity"])
        pressure = int(data["pressure"])
        wind_speed = int(data["windSpeed"])
        wind_dir = int(data["windDirection"])
        rain = float(data["rainfall"])
        timestamp = datetime.strptime(data["date"] + ' ' + data["reportTime"],"%d-%m-%Y %H:%M").strftime("%Y-%m-%dT%H:%M")

        formatted[timestamp] = {"rhum" : hum, "temp" : temp, "msl" : pressure, "wdsp" : wind_speed, "wddir" : wind_dir, "rain" : rain}
    return formatted

# Get the input features into a format for either of the models
# Apply similar translations to the model preprocessing
def PrepareFeatures(data, checkpoint, IsBroad=False):
    data = data.sort_index().resample('h').mean(numeric_only=True)

    columns = ['temp', 'rhum', 'msl'] if IsBroad else ['temp', 'rhum']

    for col in columns:
        for h in (1, 2, 3):
            data[f'delta_{col}_{h}h'] = data[col] - data[col].shift(h)

    hour = data.index.hour
    day = data.index.dayofyear

    data['hoursin'] = np.sin(2 * np.pi * hour / 24)
    data['hourcos'] = np.cos(2 * np.pi * hour / 24)
    data['yearsin'] = np.sin(2 * np.pi * day / 365.25)
    data['yearcos'] = np.cos(2 * np.pi * day / 365.25)

    if IsBroad:
        direction = np.deg2rad(data['wddir'])
        data['windsin'] = np.sin(direction)
        data['windcos'] = np.cos(direction)

        previous_rain = data['rain'].shift(1)
        data['was_rain'] = (previous_rain > 0).astype(float).where(previous_rain.notna())

    features = checkpoint['features']

    return data[features]

# Fetch data from firebase to use as inputs
def GetInputs():
    station_data = db.reference('/open_data/casement').order_by_key().limit_to_last(24).get() or {}

    sensor_ref = db.reference('/esp32_001/readings')
    latest = sensor_ref.order_by_key().limit_to_last(1).get() or {}

    sensor_time = next(iter(latest))
    start = (
        datetime.strptime(sensor_time, '%Y-%m-%d %H:%M:%S')
        - timedelta(hours=6)
    ).strftime('%Y-%m-%d %H:%M:%S')

    sensor_data = sensor_ref.order_by_key().start_at(start).get() or {}

    station = pd.DataFrame.from_dict(station_data, orient='index')
    sensor = pd.DataFrame.from_dict(sensor_data, orient='index')

    station.index = pd.to_datetime(station.index)
    sensor.index = pd.to_datetime(sensor.index)

    sensor = sensor.rename(columns={'temperature': 'temp', 'humidity': 'rhum'})

    station = station.apply(pd.to_numeric, errors='coerce')
    sensor = sensor.apply(pd.to_numeric, errors='coerce')

    broad = PrepareFeatures(station, broad_checkpoint, True)
    fine = PrepareFeatures(sensor, fine_checkpoint)

    valid = broad.dropna().index.intersection(fine.dropna().index)
    timestamp = valid.max()

    return broad.loc[[timestamp]], fine.loc[[timestamp]], timestamp

def UploadInference(broad_score, fine_score, timestamp):
    fused_score = float(Fuse(broad_score, fine_score, const=0.8))

    result = {
        'timestamp': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'source_time': timestamp.isoformat(),
        'broad_score': float(broad_score),
        'fine_score': float(fine_score),
        'fused_score': fused_score,
    }

    db.reference('/inference').set(result)

def main():
    readings = FetchOpenData()
    db.reference('/open_data/casement').update(readings)

    broad_input, fine_input, timestamp = GetInputs()

    broad_score = Predict(broad_model, broad_checkpoint, broad_input)[0]
    fine_score = Predict(fine_model, fine_checkpoint, fine_input)[0]

    UploadInference(broad_score, fine_score, timestamp)

if __name__ == '__main__':
    main()