# Security Policies

## API Security
- **Authentication:** The current implementation does not include authentication. In a production environment, the `/api/v1/predict` endpoint MUST be protected by OAuth2 (e.g., integrating with an enterprise identity provider).
- **Input Validation:** All inputs are strictly validated against Pydantic schemas in FastAPI, preventing SQL injection, XSS, and buffer overflows caused by malformed types.

## Data Security
- **Data Minimization:** PII (Personally Identifiable Information) such as Names, Social Security Numbers, or internal Employee IDs MUST NEVER be sent to the API. The model does not use them, and sending them creates unnecessary compliance risks (e.g., GDPR/CCPA).
- **Encryption:** All requests to the API must occur over TLS (HTTPS).

## Secrets Management
- Database passwords and MLflow Tracking URIs are injected via environment variables.
- NEVER hardcode secrets into the repository or `docker-compose.yml` in a production environment. Use a secrets manager like HashiCorp Vault or AWS Key Management Service.
