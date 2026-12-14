# WasteWise YYC
Snap it. Sort it. Sustain it.

React/Vite frontend and FastAPI/PyTorch backend.

## Run locally
From the project root, open two terminals.

Terminal 1 (Windows PowerShell):
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py
python -m uvicorn app:app --port 8000
```
On macOS/Linux activate with `source .venv/bin/activate` instead. Training requires internet for ImageNet weights on first run. GPU is optional. Training writes weights.pt and metrics.json. No checkpoint is bundled. API refuses predictions until trained; restart after training.

Terminal 2:
```sh
cd frontend
npm install
npm run dev
```
Open http://localhost:5173. API docs: http://localhost:8000/docs. For another API host set VITE_API_URL and configure CORS accordingly.
