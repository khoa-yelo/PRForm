# PRForm Web Deployment

This branch contains the deployable PRForm web app:

- `prform_web/`: FastAPI API, Celery tasks, database models, and artifact handling.
- `frontend/`: static-exported Next.js frontend for S3 or CloudFront.
- `prform_pkg/`: package source and bundled test FASTA fixtures retained for reference.
- `annotations/`: Prokka wrapper helpers, PRF product generation, and six-frame ORF utilities.
- `Dockerfile` and `docker-compose.aws.yml`: EC2 backend deployment.

The web runtime installs the published, pinned `prform==0.2.1` package from
`requirements-web.txt`. It does not install `prform_pkg/` as the production
predictor.

Research notebooks, training scripts, SLURM scripts, and test fixtures were removed from this deployment branch to keep the Docker build context and repository smaller.

## Backend

```bash
cp .env.aws.example .env.aws
docker compose --env-file .env.aws -f docker-compose.aws.yml up -d --build
```

The backend stack runs:

- FastAPI on port `8000`
- Celery worker
- Celery beat cleanup scheduler
- Postgres
- Redis

## Local development

Start the complete backend stack from PowerShell (Docker Desktop must be
running):

```powershell
Copy-Item .env.aws.example .env.aws  # first run only; choose a local database password
$env:PUBLIC_API_BASE_URL = "http://localhost:8000"
$env:FRONTEND_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"
docker compose --env-file .env.aws -f docker-compose.aws.yml up -d --build
```

Then start the frontend in a second PowerShell window:

```powershell
Set-Location frontend
$env:NEXT_PUBLIC_API_BASE_URL = "http://localhost:8000"
npm ci
npm run dev
```

Open `http://localhost:3000`. The API health endpoint is
`http://localhost:8000/healthz`.

The **Score both strands** option is off by default. When enabled, PRForm
scores the forward sequence and reverse complement, keeps the winning
orientation in the main result tracks, and includes both `fwd` and `rev`
views in CSV/HDF5 artifacts. Reverse positions stay in the input genome's
coordinate system.

## Frontend

Set the deployed backend API URL before building:

```bash
cd frontend
cp .env.production.example .env.production
npm ci
npm run build:static
```

Upload `frontend/out` to S3:

```bash
aws s3 sync out s3://YOUR_BUCKET_NAME --delete
```

Full AWS notes are in `AWS_DEPLOYMENT.md`.
