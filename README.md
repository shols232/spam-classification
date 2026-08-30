# LightGBM Spam Detector — Deployment

## Files
- `app.py` — main Streamlit app
- `gmail_auth.py` — Gmail OAuth + API helpers
- `requirements.txt` — Python dependencies
- `.streamlit/config.toml` — forces light theme (committed, safe)
- `.streamlit/secrets.toml.example` — template only; the real `secrets.toml` is gitignored
- `LEVI_DATASET.csv` — **you need to add this yourself**, load_resources() reads it at startup

## 1. Push to GitHub
```
git init
git add .
git commit -m "Deploy spam detector"
git branch -M main
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```
Double-check `secrets.toml` is NOT in the commit (`git status` should not list it — `.gitignore` already excludes it).

## 2. Deploy on Streamlit Community Cloud
1. Go to share.streamlit.io, sign in with GitHub
2. "New app" → pick this repo/branch → main file path: `app.py`
3. Deploy — you'll get a URL like `https://your-app-name.streamlit.app`

## 3. Add secrets in the Cloud dashboard
App → Settings → Secrets → paste:
```toml
[gmail]
client_id = "..."
client_secret = "..."
redirect_uri = "https://your-app-name.streamlit.app"
```
Use your **actual deployed URL** here, not localhost.

## 4. Update Google Cloud Console
Credentials → your OAuth client → Authorized redirect URIs → add
`https://your-app-name.streamlit.app` (keep `http://localhost:8501` too, for local dev).
Must match `redirect_uri` above exactly — no trailing slash.

## 5. Confirm OAuth consent screen
Still in Testing status → confirm your Gmail (and supervisor's, if needed) is listed under Test users.
This is independent of the deployed URL.

## 6. Reboot the app
Secrets only apply on next start — use "Reboot app" in the Cloud dashboard after saving secrets.

## Note on cold start
This app loads `lightgbm` + `shap` + `scikit-learn` + `nltk` together. Streamlit Cloud's free
tier caps out at 1GB RAM — first load (training the model + building the SHAP explainer) is the
heaviest moment. If it crashes on cold start, that's the likely cause.
