# PRForm Web Deployment

This branch contains the deployable PRForm web app:

- `prform_web/`: FastAPI API, Celery tasks, database models, and artifact handling.
- `frontend/`: static-exported Next.js frontend for S3 or CloudFront.
- `prform_pkg/`: local `prform` prediction package, including bundled model data.
- `annotations/`: Prokka wrapper helpers, PRF product generation, and six-frame ORF utilities.
- `Dockerfile` and `docker-compose.aws.yml`: EC2 backend deployment.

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
