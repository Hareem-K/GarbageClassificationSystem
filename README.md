# WasteWise YYC
Snap it. Sort it. Sustain it.

React/Vite frontend and FastAPI/PyTorch backend. Python 3.10+ and Node 20+ recommended.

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

## Model audit
Original dataset.py encoded the target class directly as text, leaking answers across all splits. Original notebook referenced a larger external dataset not included here. This version uses filename stems as proxy descriptions and a train-only vocabulary, a frozen pretrained ResNet18 and learned text/fusion layers. Exact duplicate files are removed; identical normalized titles are grouped in stratified splits. Near-duplicates and related objects still require manual audit. Filename descriptions are not representative of all user phrasing. The included 136 images are a small pilot dataset. For a larger dataset, arrange images in Black/Blue/Green/Other folders with descriptive filenames and pass `python train.py --data PATH`. Audit labels against Calgary rules and collect independent real-world photos and descriptions before deployment.

Validation macro F1 selects the checkpoint; test is evaluated after selection. The metrics include full classification and input ablations (zero text or constant normalized image, not separately trained unimodal models). Scores are uncalibrated; uncertainty thresholds are provisional. No accuracy is claimed until training and independent testing. Avoid tuning on the test set. Disposal guidance is advisory; the app uses the provided packaging-box link for exact matching titles and otherwise links to the city's general lookup. It does not infer exact item-specific disposal rules from bin category alone.

## Verification status
Python source compiled and all 136 supplied images passed Pillow verification. Full training and frontend dependency installation/build could not be completed in the offline environment. No pretrained weights were available locally. Run the above commands to complete verification. The original group images are included for local experimentation; confirm permission before publishing them.
