import datetime
import hashlib
import json
import os
import sys
import time
import joblib
import pandas as pd
import redis
from flask import Flask, jsonify, request
from pymongo import MongoClient

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ml.features import CATEGORICAL_COLS, NUMERIC_COLS, engineer_features

app = Flask(__name__)

MODEL_PATH = os.getenv("MODEL_PATH", "/app/models/flight_delay_model.joblib")
STATS_PATH = os.getenv("STATS_PATH", "/app/models/stats_summary.json")
REDIS_HOST = os.getenv("REDIS_HOST", "redis")
MONGO_URI = os.getenv("MONGO_URI", "mongodb://mongodb:27017/")

model = joblib.load(MODEL_PATH)
with open(STATS_PATH, "r", encoding="utf-8") as f:
    stats_summary = json.load(f)

top_origins = set(stats_summary.get("top_origins", []))
top_dests = set(stats_summary.get("top_dests", []))

redis_client = redis.Redis(host=REDIS_HOST, port=6379, db=0, decode_responses=True)
mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
db = mongo_client["skyguard_db"]
audit_col = db["flight_delay_logs"]


def generate_flight_recommendations(payload: dict, delay_prob_pct: float) -> list[str]:
    recs = []
    time_blk = payload.get("dep_time_blk", "")
    carrier = payload.get("carrier", "")
    day = int(payload.get("day_of_week", 3))

    if time_blk >= "1600-1659":
        recs.append("Вечірній слот має накопичений ефект затримок. Перенесення вильоту на ранок (06:00–10:00) знижує ризик у середньому на 8–12%.")
    if day in (5, 7):
        recs.append("П'ятниця та неділя — дні пікового навантаження аеропортів. Якщо поїздка гнучка, розгляньте вівторок або середу.")
    if delay_prob_pct >= 30.0:
        recs.append("Високий ризик затримки понад 15 хв: закладайте мінімум 2.5–3 години на стикувальні рейси.")
    else:
        recs.append("Сприятливі параметри вильоту: рейс має високу ймовірність відправлення за розкладом.")

    by_carrier = stats_summary.get("by_carrier", {})
    if carrier in by_carrier and by_carrier[carrier] > stats_summary.get("base_delay_rate_pct", 18.0):
        recs.append(f"Перевізник {carrier} має підвищений середній рівень затримок ({by_carrier[carrier]}% у вибірці).")
    return recs


@app.route("/health", methods=["GET"])
def health():
    redis_ok = False
    mongo_ok = False
    try:
        redis_ok = bool(redis_client.ping())
    except Exception:
        pass
    try:
        mongo_client.admin.command("ping")
        mongo_ok = True
    except Exception:
        pass
    return jsonify({
        "status": "ok",
        "flask": True,
        "redis": redis_ok,
        "mongodb": mongo_ok,
        "model": stats_summary.get("best_model", "Unknown"),
    })


@app.route("/stats/summary", methods=["GET"])
def get_stats():
    return jsonify(stats_summary)


@app.route("/predict/delay", methods=["POST"])
def predict_delay():
    t0 = time.perf_counter()
    data = request.get_json(silent=True)
    if not data or not isinstance(data, dict):
        return jsonify({"error": "Очікується JSON із параметрами авіарейсу"}), 400

    clean_payload = {
        "carrier": str(data.get("carrier", "DL")),
        "origin": str(data.get("origin", "ATL")),
        "dest": str(data.get("dest", "ORD")),
        "day_of_week": int(data.get("day_of_week", 3)),
        "dep_time_blk": str(data.get("dep_time_blk", "0800-0859")),
        "distance": float(data.get("distance", 750.0)),
    }

    cache_key = "flight:" + hashlib.sha256(json.dumps(clean_payload, sort_keys=True).encode()).hexdigest()
    try:
        cached = redis_client.get(cache_key)
        if cached:
            res = json.loads(cached)
            res["cached"] = True
            res["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return jsonify(res)
    except Exception:
        pass

    model_row = clean_payload.copy()
    if top_origins and model_row["origin"] not in top_origins:
        model_row["origin"] = "Other"
    if top_dests and model_row["dest"] not in top_dests:
        model_row["dest"] = "Other"

    df_in = engineer_features(pd.DataFrame([model_row]))
    prob = float(model.predict_proba(df_in[NUMERIC_COLS + CATEGORICAL_COLS])[0][1])
    delay_pct = round(prob * 100, 2)
    on_time_pct = round(100.0 - delay_pct, 2)

    if delay_pct >= 30.0:
        risk_level = "Високий ризик"
    elif delay_pct >= 18.0:
        risk_level = "Помірний ризик"
    else:
        risk_level = "Низький ризик"

    res = {
        "delay_probability_pct": delay_pct,
        "on_time_probability_pct": on_time_pct,
        "risk_level": risk_level,
        "recommendations": generate_flight_recommendations(clean_payload, delay_pct),
        "cached": False,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }

    try:
        redis_client.setex(cache_key, 3600, json.dumps(res))
    except Exception:
        pass

    try:
        audit_col.insert_one({
            "timestamp": datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            "carrier": clean_payload["carrier"],
            "route": f"{clean_payload['origin']} → {clean_payload['dest']}",
            "day_of_week": clean_payload["day_of_week"],
            "dep_time_blk": clean_payload["dep_time_blk"],
            "distance": clean_payload["distance"],
            "delay_probability_pct": delay_pct,
            "risk_level": risk_level,
        })
    except Exception:
        pass

    return jsonify(res)


@app.route("/monitoring/recent", methods=["GET"])
def monitoring_recent():
    try:
        docs = list(audit_col.find({}, {"_id": 0}).sort("_id", -1).limit(20))
        total_logs = audit_col.count_documents({})
        return jsonify({"total_predictions": total_logs, "recent": docs})
    except Exception as e:
        return jsonify({"total_predictions": 0, "recent": [], "error": str(e)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)