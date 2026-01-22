from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from tensorflow.keras.models import load_model
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict
from sklearn.preprocessing import MinMaxScaler
import io
import ast

router = APIRouter(tags=["Forecast"])

# Path ke model di dalam container
MODEL_NO_EVENT_PATH = "models/gru_forecast_sales.h5"
MODEL_WITH_EVENT_PATH = "models/gru_forecast_sales_event.h5"

# Load models sekali saat startup (efisien)
try:
    model_no_event = load_model(MODEL_NO_EVENT_PATH)
    model_with_event = load_model(MODEL_WITH_EVENT_PATH)
    print("Models GRU berhasil dimuat!")
except Exception as e:
    print(f"Error loading models: {e}")
    model_no_event = None
    model_with_event = None


def process_daily_sales(file_content: bytes, filename: str) -> pd.DataFrame:
    """
    Proses file CSV menjadi DataFrame daily sales.
    """
    try:
        if not filename.lower().endswith(".csv"):
            raise ValueError("Saat ini hanya mendukung file CSV")

        df = pd.read_csv(io.BytesIO(file_content))

        if "date" in df.columns and "daily_sale" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date"])
            daily = df.groupby("date")["daily_sale"].sum()
            daily = daily.resample("D").sum().fillna(0)
            return daily.to_frame("sales")

        if "sales_dates" in df.columns and "daily_sales" in df.columns:
            dates = ast.literal_eval(df["sales_dates"].iloc[0])
            values = ast.literal_eval(df["daily_sales"].iloc[0])
            daily = pd.DataFrame(
                {"date": pd.to_datetime(dates), "sales": values}
            ).set_index("date")
            daily = daily.resample("D").sum().fillna(0)
            return daily

        raise ValueError(
            "Kolom tidak dikenali. Harus ada 'date' & 'daily_sale' "
            "atau 'sales_dates' & 'daily_sales'"
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error memproses CSV: {str(e)}")


def build_event_feature(dates: pd.DatetimeIndex, events: List[Dict]) -> np.ndarray:
    """
    Buat fitur event (1 jika ada event di hari tersebut, 0 jika tidak).
    """
    event_days = set()

    for e in events:
        if not e.get("start_date") or not e.get("end_date"):
            continue

        start = pd.to_datetime(e["start_date"]).date()
        end = pd.to_datetime(e["end_date"]).date()

        for d in pd.date_range(start, end):
            event_days.add(d.date())

    return np.array([1 if d.date() in event_days else 0 for d in dates])


def create_sequences(data, seq_len=30):
    """
    Buat sequences untuk input GRU (shape: [samples, timesteps, features]).
    """
    X = []
    for i in range(len(data) - seq_len):
        X.append(data[i : i + seq_len])
    return np.array(X)


def run_forecast_core(
    daily_df: pd.DataFrame, horizon: int, use_events: bool, events: List[Dict] = None
):
    """
    Core logic forecasting menggunakan model GRU.
    """
    if model_no_event is None or model_with_event is None:
        raise HTTPException(status_code=500, detail="Model gagal dimuat")

    model = model_with_event if use_events else model_no_event

    if use_events:
        if events is None:
            events = []
        daily_df["event"] = build_event_feature(daily_df.index, events)
        features = ["sales", "event"]
    else:
        features = ["sales"]

    # Scaling semua fitur
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(daily_df[features])

    seq_len = 30
    X = create_sequences(scaled, seq_len)
    if len(X) == 0:
        raise HTTPException(status_code=400, detail="Data historis kurang dari 30 hari")

    current = X[-1:]  # sequence terakhir sebagai starting point
    preds_scaled = []

    for step in range(horizon):
        pred = model.predict(current, verbose=0)[0][0]
        preds_scaled.append(pred)

        # Siapkan next input
        next_row = [pred]
        if use_events:
            next_date = daily_df.index[-1] + timedelta(days=step + 1)
            next_event = build_event_feature(
                pd.DatetimeIndex([next_date]), events
            )[0]
            next_row.append(next_event)

        next_row = np.array(next_row).reshape(1, 1, -1)
        current = np.concatenate([current[:, 1:, :], next_row], axis=1)

    # Inverse transform hanya kolom sales
    sales_scaler = MinMaxScaler()
    sales_scaler.fit(daily_df[["sales"]])
    preds = sales_scaler.inverse_transform(
        np.array(preds_scaled).reshape(-1, 1)
    ).flatten()

    last_date = daily_df.index[-1]
    forecast_dates = [last_date + timedelta(days=i + 1) for i in range(horizon)]

    return {
        "historical": {
            "dates": daily_df.index[-180:].strftime("%Y-%m-%d").tolist(),
            "sales": daily_df["sales"].iloc[-180:].tolist(),
        },
        "forecast": [
            {"date": d.strftime("%Y-%m-%d"), "sales": float(p)}
            for d, p in zip(forecast_dates, preds)
        ],
    }


@router.get("/")
async def root():
    return {
        "message": "GRU Sales Forecasting API berjalan!",
        "endpoints": [
            "POST /forecast/run (tanpa events)",
            "POST /forecast/run-with-events (dengan events)",
        ],
        "docs": "Buka /docs untuk Swagger UI dan test upload CSV",
    }


@router.post("/forecast/run")
async def forecast_no_event(
    file: UploadFile = File(...),
    horizon: int = Query(90, ge=1, le=365, description="Jumlah hari yang ingin di-forecast"),
):
    """
    Forecasting tanpa fitur event.
    Upload file CSV sales historis.
    """
    content = await file.read()
    daily_df = process_daily_sales(content, file.filename)
    return run_forecast_core(daily_df, horizon, use_events=False)


@router.post("/forecast/run-with-events")
async def forecast_with_event(
    file: UploadFile = File(...),
    events: str = Query(
        None,
        description="JSON string list events, contoh: "
        "[{'start_date':'2026-01-01','end_date':'2026-01-05'}, ...]",
    ),
    horizon: int = Query(90, ge=1, le=365, description="Jumlah hari yang ingin di-forecast"),
):
    """
    Forecasting dengan fitur event.
    Upload file CSV + kirim events via query param (string JSON).
    """
    content = await file.read()
    daily_df = process_daily_sales(content, file.filename)

    events_list = []
    if events:
        try:
            events_list = ast.literal_eval(events)
            if not isinstance(events_list, list):
                raise ValueError("Events harus berupa list of dict")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Format events tidak valid: {str(e)}")

    return run_forecast_core(daily_df, horizon, use_events=True, events=events_list)