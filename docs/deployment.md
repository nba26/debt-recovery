# Deployment

Two free-tier options give a public demo link for the README. Both build from a fresh clone. The trained model is committed so the Streamlit app starts quickly.

## Streamlit app: Streamlit Community Cloud

1. Push the repository to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create an app:
   - Repository: this repo, branch `main`
   - Main file path: `app/Home.py`
   - Advanced settings: Python 3.12
3. Optional: under **Secrets**, point the app at a deployed API:

   ```toml
   API_URL = "https://bank-recovery-api.onrender.com"
   API_KEY = "..."   # only if the API has one
   ```

Without `API_URL`, or if the API is unreachable, the app scores in-process. If the model file is missing it generates the data and trains one in fast mode on first load (under a minute), without overwriting the committed reports. The sidebar shows which backend is in use.

## API: Render

`render.yaml` is a Render Blueprint for the Docker image (the model is trained during the build).

1. On [render.com](https://render.com), choose **New → Blueprint** and select the repository.
2. Set `API_KEY` when prompted, or leave it empty for an open demo.
3. Health check: `/health`. Swagger UI: `https://<service>.onrender.com/docs`.

Free Render services sleep after inactivity; the first request after a pause can take about a minute.

## Any container host

```bash
docker build --target api -t bank-recovery-api .
docker run -p 8000:8000 -e API_KEY=change-me bank-recovery-api

docker build --target app -t bank-recovery-app .
docker run -p 8501:8501 -e API_URL=http://<api-host>:8000 bank-recovery-app
```

The API honours `$PORT` and `$WEB_CONCURRENCY`, so it also runs as-is on Fly.io, Railway, Cloud Run or a Hugging Face Docker Space (set `PORT=7860` there).
