# Automatic Image Captioning

This project is a simple end-to-end demo of automatic image captioning with:

- FastAPI backend
- Pretrained vision-language model (`nlpconnect/vit-gpt2-image-captioning`)
- Minimal CNN-RNN prototype (for learning/report)
- Plain HTML/CSS/JS frontend for uploading an image and viewing the caption

## Backend

### Setup

```bash
cd image_captioning/backend
python -m venv .venv
# activate your venv, then
pip install -r requirements.txt
```

### Run the API

```bash
uvicorn backend.app:app --reload
```

By default the API will be available at `http://127.0.0.1:8000`.

- Health check: `GET /`
- Caption endpoint: `POST /caption` (multipart form-data, field name: `file`)

## Frontend

Open `frontend/index.html` directly in your browser, or serve it with a simple static server.

Update `API_URL` in `frontend/app.js` if your backend runs on a different host or port.

## CNN-RNN Prototype

The file `backend/cnn_rnn_prototype.py` contains a small CNN (ResNet-18) + RNN (LSTM)
architecture that demonstrates how a classic image captioning model can be built.

It is not wired into the FastAPI app, but it can be referenced in your report or
extended into a training script if you want to train on a dataset like MS COCO.
