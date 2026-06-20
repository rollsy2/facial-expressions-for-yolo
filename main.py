from fastapi import FastAPI, File, UploadFile
from fastapi.responses import StreamingResponse, JSONResponse
from ultralytics import YOLO
from PIL import Image
import io

app = FastAPI(title="PPE Detection API")
model = YOLO("best.pt") 

@app.get("/")
def root():
    return {"message": "Welcome to PPE Detection API!"}

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
  
        img_bytes = await file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

  
        results = model(img)

     
        annotated_img = results[0].plot() 
        annotated_img_pil = Image.fromarray(annotated_img)

    
        buf = io.BytesIO()
        annotated_img_pil.save(buf, format="JPEG")
        buf.seek(0)

  
        return StreamingResponse(buf, media_type="image/jpeg")

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)