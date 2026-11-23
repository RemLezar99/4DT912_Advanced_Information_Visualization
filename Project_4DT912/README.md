py -3.12 -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip

python -m pip install -r requirements.txt

python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000

cd frontend
npm install
npm run dev