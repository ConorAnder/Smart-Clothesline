import json
import os
from dotenv import load_dotenv
from firebase_admin import credentials, db, initialize_app
from nicegui import run, ui
from styling import *

THRESHOLD = 0.5

# Authenticate for firebase
load_dotenv()
service_account = json.loads(os.environ['FIREBASE_SERVICE_ACCOUNT_JSON'])
url = os.environ['DATABASE_URL']
c = credentials.Certificate(service_account)
initialize_app(c, {"databaseURL": url})

def GetLatestVal(filepath):
    ref = db.reference(filepath)
    latest = ref.order_by_key().limit_to_last(1).get()

    return list(latest.items())[0]

def ExtractData():
    sensor_time, sensor = GetLatestVal('/esp32_001/readings')
    station_time, station = GetLatestVal('/open_data/casement')
    inference = db.reference('/inference').get() or {}
    return sensor_time, sensor, station_time, station, inference

def DisplayNum(value, unit='', decimal_places=1):
    if value == None or value == '':
        return '—'
    else:
        return f'{float(value):.{decimal_places}f}{unit}'

def MakeMenuBox(title):
    with ui.card().classes(CARD):
        ui.label(title).classes(MENU_BOX_LBL)
        value = ui.label('—').classes(MENU_BOX_VAL)
    return value

# Run the dashboard as root
@ui.page('/')
def dashboard():
    ui.colors(primary='#2DD881', dark='#0C0C0C')

    # Title of the page
    with ui.column().classes(PAGE):
        ui.label('Smart Clothesline').classes(TITLE)
        connection = ui.label('Connecting to Firebase…').classes(SMALL_MUTED)       # While the database is still connecting

        # The main indicator for whether you should put your clothes on the line
        with ui.card().classes(STATUS_CARD):
            ui.label('CLOTHESLINE STATUS').classes(STATUS_LBL)
            status = ui.label('Inference not yet available').classes(STATUS_VAL)

        # Makes the display box for the raw sensor values
        ui.label('Local sensor · ESP32').classes(HEADING)
        with ui.element('div').classes(SENSOR_GRID):
            temp = MakeMenuBox('Temperature')
            humidity = MakeMenuBox('Humidity')
        sensor_updated = ui.label('Sensor time: —').classes(CAPTION)

        # Similar to above but for the station values
        ui.label('Met Éireann · Casement').classes(HEADING)
        with ui.element('div').classes(STATION_GRID):
            station_temp = MakeMenuBox('Temperature')
            station_humidity = MakeMenuBox('Humidity')
            pressure = MakeMenuBox('Pressure')
            wind = MakeMenuBox('Wind speed')
        station_updated = ui.label('Station time: —').classes(CAPTION)

        # Prediction scores from the two models and the combined score
        ui.label('Model inference').classes(HEADING)
        with ui.element('div').classes(INFERENCE_GRID):
            broad = MakeMenuBox('Broad score')
            fine = MakeMenuBox('Fine score')
            fused = MakeMenuBox('Fused score')
        inference_updated = ui.label('Inference time: —').classes(CAPTION)

        # Dynamic updates go here
        async def refresh():
            try:
                st, sensor, mt, station, result = await run.io_bound(ExtractData)   # Pull data using another thread otherwise the page
            except Exception as exc:                                                # momentarily freezes
                connection.set_text(f'Firebase read failed')
                return

            # Update all of the text in the display boxes starting with sensor
            connection.set_text('Connected!').classes(add='text-primary')
            temp.set_text(DisplayNum(sensor.get('temperature'), ' °C'))
            humidity.set_text(DisplayNum(sensor.get('humidity'), '%', 0))
            sensor_updated.set_text(f'Sensor time: {st or "No readings"}')

            # Update station boxes
            station_temp.set_text(DisplayNum(station.get('temp'), ' °C'))
            station_humidity.set_text(DisplayNum(station.get('rhum'), '%', 0))
            pressure.set_text(DisplayNum(station.get('msl'), ' hPa', 0))
            wind.set_text(DisplayNum(station.get('wdsp'), '', 0))
            station_updated.set_text(f'Station time: {mt or "No readings"}')

            # Update the model outputs
            broad.set_text(DisplayNum(result.get('broad_score'), '', 3))
            fine.set_text(DisplayNum(result.get('fine_score'), '', 3))
            fused.set_text(DisplayNum(result.get('fused_score'), '', 3))
            inference_updated.set_text(f'Inference time: {result.get("timestamp") or "Not yet available"}')

            # Update indicator
            if result.get('fused_score') != None:
                fused_score = float(result['fused_score'])
                warning = fused_score >= THRESHOLD
                status.set_text('Rain Likely Soon!' if warning else 'Rain Unlikely')
                status.classes(remove=f'{SAFE} {WARNING}', add=WARNING if warning else SAFE)    # Change the colour based on threshold
            else:
                status.set_text('Awaiting inference')
                status.classes(remove=f'{SAFE} {WARNING}')

        ui.timer(30, refresh)

ui.run(title='Smart Clothesline', dark=True, host='0.0.0.0', port=8080)