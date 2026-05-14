from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
import os
import uuid
import httpx
import mysql.connector
import random

app = FastAPI(title="Fashion Recommendation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

TEMP_DIR = "temp_imgs"
os.makedirs(TEMP_DIR, exist_ok=True)
CNN_SERVICE_URL = os.getenv("CNN_SERVICE_URL", "http://fashion-cnn-service:80")

def get_db():
    return mysql.connector.connect(
        host='a587c23fc955b.ap-south-noi-1-ace-dbaas.acecloud.ai',
        port=10000,
        user='root',
        password='Fashion@123',
        database='fashion_db'
    )

def get_recommendations(occasion=None, body_shape=None, limit=4):
    db = get_db()
    cursor = db.cursor(dictionary=True)
    
    # Try with both occasion and body_shape
    if occasion and body_shape:
        cursor.execute(
            "SELECT * FROM outfits WHERE occasion = %s AND body_shape LIKE %s ORDER BY RAND() LIMIT %s",
            (occasion, f"%{body_shape}%", limit)
        )
        results = cursor.fetchall()
        if results:
            db.close()
            return results
    
    # Fall back to occasion only
    if occasion:
        cursor.execute(
            "SELECT * FROM outfits WHERE occasion = %s ORDER BY RAND() LIMIT %s",
            (occasion, limit)
        )
        results = cursor.fetchall()
        if results:
            db.close()
            return results
    
    # Fall back to body_shape only
    if body_shape:
        cursor.execute(
            "SELECT * FROM outfits WHERE body_shape LIKE %s ORDER BY RAND() LIMIT %s",
            (f"%{body_shape}%", limit)
        )
        results = cursor.fetchall()
        if results:
            db.close()
            return results
    
    # Return any random records
    cursor.execute("SELECT * FROM outfits WHERE image_url IS NOT NULL ORDER BY RAND() LIMIT %s", (limit,))
    results = cursor.fetchall()
    db.close()
    return results

@app.post("/predict")
async def auto_recommendation(
    image: UploadFile = File(...),
    occasion: Optional[str] = Form(None)
):
    image_bytes = await image.read()
    image_path = os.path.join(TEMP_DIR, f"{uuid.uuid4()}.jpg")
    with open(image_path, "wb") as f:
        f.write(image_bytes)

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{CNN_SERVICE_URL}/predict",
                files={"image": (image.filename, image_bytes, image.content_type)},
            )
            predicted_attributes = response.json()
    except Exception:
        predicted_attributes = {
            "body_shape": "Hourglass",
            "hair_type": "Wavy",
            "height": "Average",
            "age_group": "young_adult",
            "skin_tone": "Medium"
        }

    body_shape = predicted_attributes.get("body_shape", "")
    recommendations = get_recommendations(occasion=occasion, body_shape=body_shape)
    
    if not recommendations:
        recommendations = get_recommendations(occasion=occasion)
    
    return {
        "mode": "auto",
        "inputs": {"occasion": occasion},
        "predicted_attributes": predicted_attributes,
        "recommendations": [
            {
                "title": r["title"].replace("_", " ").replace(".jpg", ""),
                "occasion": occasion,
                "reason": f"Matches your {body_shape} body type",
                "image_url": r["image_url"]
            }
            for r in recommendations
        ]
    }

@app.post("/recommend/manual")
async def manual_recommendation(
    body_shape: str = Form(...),
    hair_type: str = Form(...),
    occasion: Optional[str] = Form(None),
    height: str = Form(...),
    age_group: str = Form(...),
    skin_tone: str = Form(...)
):
    recommendations = get_recommendations(occasion=occasion, body_shape=body_shape)
    if not recommendations:
        recommendations = get_recommendations(occasion=occasion)

    return {
        "mode": "manual",
        "inputs": {
            "body_shape": body_shape,
            "hair_type": hair_type,
            "occasion": occasion,
            "height": height,
            "age_group": age_group,
            "skin_tone": skin_tone
        },
        "recommendations": [
            {
                "title": r["title"].replace("_", " ").replace(".jpg", ""),
                "occasion": occasion,
                "reason": f"Matches your {body_shape} body type",
                "image_url": r["image_url"]
            }
            for r in recommendations
        ]
    }

@app.post("/feedback")
async def submit_feedback(
    recommendation_id: Optional[str] = Form(None),
    rating: Optional[int] = Form(None),
    comment: Optional[str] = Form(None),
    liked: Optional[bool] = Form(None)
):
    return {
        "status": "success",
        "message": "Feedback received. Thank you!",
        "data": {
            "recommendation_id": recommendation_id,
            "rating": rating,
            "comment": comment,
            "liked": liked
        }
    }