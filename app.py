from fastapi import FastAPI, UploadFile, File
import shutil
import os

from predict import predict_image

app = FastAPI()

UPLOAD_FOLDER = "uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.get("/")
def home():

    return {
        "message": "Skin Disease Detection API is running"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    file_path = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    predictions = predict_image(file_path)

    os.remove(file_path)

    return {
        "predictions": predictions
    }