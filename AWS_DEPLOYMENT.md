# PRForm AWS Deployment

Goal: run the FastAPI/Celery backend on one EC2 instance with Docker Compose, and host the static Next.js frontend from S3.

## Why this deployment shape

- Backend must stay on EC2 because it runs FastAPI, Celery workers, Redis, Postgres, Prokka, and PRForm prediction jobs.
- Frontend can live on S3 because it is exported as static HTML/CSS/JS into `frontend/out`.
- The frontend API URL is controlled by `NEXT_PUBLIC_API_BASE_URL` in `frontend/lib/api.ts`.
- The backend public URL and browser CORS allow-list are controlled by `PUBLIC_API_BASE_URL` and `FRONTEND_ORIGINS` in `prform_web/settings.py`.
- The result route uses `/jobs?jobId=...` instead of `/jobs/[jobId]` so S3 can serve a static `/jobs/index.html` page for any backend-generated job ID.

## Backend on EC2

Use Amazon Linux 2023 or another Linux image with Docker and the Docker Compose plugin.

```bash
sudo yum update -y
sudo yum install -y docker docker-compose-plugin
sudo service docker start
sudo usermod -aG docker ec2-user
```

Log out and SSH back in so the Docker group change applies.

Copy this repo onto EC2, then configure the backend:

```bash
cd PRForm
cp .env.aws.example .env.aws
```

Edit `.env.aws`:

```bash
PUBLIC_API_BASE_URL=http://YOUR_EC2_PUBLIC_DNS_OR_IP:8000
FRONTEND_ORIGINS=http://YOUR_BUCKET.s3-website-us-east-1.amazonaws.com
POSTGRES_PASSWORD=replace-with-a-long-random-password
```

Start the backend stack:

```bash
docker compose --env-file .env.aws -f docker-compose.aws.yml up -d --build
```

Check it:

```bash
docker compose --env-file .env.aws -f docker-compose.aws.yml ps
curl http://localhost:8000/healthz
curl http://YOUR_EC2_PUBLIC_DNS_OR_IP:8000/healthz
```

EC2 security group:

- For a simple test, allow inbound TCP `8000` from your IP or from the internet.
- For a real public deployment, put HTTPS in front of the API with a domain, reverse proxy, load balancer, or CloudFront/ALB setup, then set `PUBLIC_API_BASE_URL` to the HTTPS URL.

## Frontend on S3

Build the frontend after the backend API URL is known:

```bash
cd frontend
cp .env.production.example .env.production
```

Edit `frontend/.env.production`:

```bash
NEXT_PUBLIC_API_BASE_URL=http://YOUR_EC2_PUBLIC_DNS_OR_IP:8000
```

Build static files:

```bash
npm ci
npm run build:static
```

Upload `frontend/out` to S3:

```bash
aws s3 sync out s3://YOUR_BUCKET_NAME --delete
```

### Windows frontend deployment helper

For the configured PRForm production targets, use the checked-in PowerShell
helper from the repository root instead of manually copying the commands:

```powershell
.\scripts\deploy-frontend.ps1
```

It opens the AWS CLI browser login (unless `-SkipLogin` is supplied), verifies
the expected AWS account, S3 bucket, and CloudFront distribution before it
uploads, builds the static frontend, synchronizes the dedicated frontend
bucket, and invalidates CloudFront. It accepts either root or IAM/role browser
sessions, but routine deployment should use a least-privilege IAM identity.

Preview the S3 changes without uploading or invalidating CloudFront:

```powershell
.\scripts\deploy-frontend.ps1 -DryRun
```

S3 static website settings:

- Enable static website hosting.
- Set index document to `index.html`.
- Set error document to `404.html`.

After S3 gives you the website endpoint, update `.env.aws` on EC2:

```bash
FRONTEND_ORIGINS=http://YOUR_BUCKET.s3-website-us-east-1.amazonaws.com
```

Then restart the API:

```bash
docker compose --env-file .env.aws -f docker-compose.aws.yml up -d
```

## CloudFront note

Direct S3 website endpoints are HTTP-only. Use CloudFront in front of S3 if you need HTTPS for the frontend. If you use CloudFront, add the CloudFront URL or custom domain to `FRONTEND_ORIGINS`, and rebuild the frontend if the backend API URL changes.

## Useful operations

View logs:

```bash
docker compose --env-file .env.aws -f docker-compose.aws.yml logs -f api
docker compose --env-file .env.aws -f docker-compose.aws.yml logs -f worker
```

Restart:

```bash
docker compose --env-file .env.aws -f docker-compose.aws.yml restart
```

Update after code changes:

```bash
docker compose --env-file .env.aws -f docker-compose.aws.yml up -d --build
```

Stop without deleting data:

```bash
docker compose --env-file .env.aws -f docker-compose.aws.yml down
```

The named Docker volumes keep Postgres, Redis, Celery beat schedule, and job artifacts. Do not remove volumes unless you intentionally want to delete backend state.
