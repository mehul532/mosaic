# Mosaic web

The React/vinext workbench submits research questions to the versioned Mosaic
API and renders the memo, four analytical lenses, grounding score, atomic-claim
audit, evidence pointers, explicit insufficiency states, and run metrics.

## Local development

Node.js `>=22.13.0` is required.

```bash
npm ci
NEXT_PUBLIC_MOSAIC_API_URL=http://127.0.0.1:8000 npm run dev
```

Without an available API, the page shows a built-in sample report with invented
figures. The Python service permits `http://localhost:3000` by default.

## Verification

```bash
npm run lint
npm test
```

`npm test` builds the production server bundle, renders `/` through the worker,
and asserts the Mosaic product contract rather than starter-template markup.

## Deployment

Set `NEXT_PUBLIC_MOSAIC_API_URL` to the public HTTPS URL of the separately
deployed FastAPI service. Keep the frontend origin in
`MOSAIC_ALLOWED_ORIGINS`; do not expose database credentials to this app.
