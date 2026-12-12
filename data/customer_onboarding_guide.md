# Enterprise Customer Onboarding Guide

## Sandbox Environment Provisioning

New enterprise accounts receive an isolated staging sandbox within 24 hours of contract signature. The sandbox mirrors production API schemas and includes synthetic benchmark datasets so customer engineers can validate ingestion pipelines without uploading proprietary records.

## Identity Provider Integration

Workspace administrators configure SAML 2.0 or OpenID Connect (OIDC) by uploading their Identity Provider metadata XML or discovery URL. Role-based access control maps IdP groups to three built-in roles: Viewer, Analyst, and Workspace Admin. SCIM 2.0 automated user deprovisioning is supported on Enterprise tiers.

## Regional Data Residency

Customers select their primary data residency region during initial provisioning: US-East (Virginia), EU-Central (Frankfurt), or AP-Southeast (Singapore). Vector indices, document blobs, and encrypted backups remain pinned strictly inside the chosen jurisdiction.

## API Rate Tiers and Quotas

Standard workspaces allow 120 API requests per minute and up to 50,000 indexed chunks. Business workspaces raise limits to 600 requests per minute and 500,000 chunks. Enterprise tiers support custom burst quotas and dedicated single-tenant compute pools.

## Webhook Delivery and Retries

Ingestion completion and index rebuild webhooks are signed with HMAC-SHA256 headers (`X-Lodestar-Signature`). Failed deliveries retry up to 5 times using exponential backoff over 6 hours before moving to a dead-letter queue inspectable in the admin console.

## Dedicated Support Channels

Enterprise customers are assigned a named Technical Account Manager (TAM) and a private shared Slack channel for implementation questions. Critical production tickets receive a 1-hour initial response SLA 24x7, while standard how-to inquiries are answered within 1 business day.

## Go-Live Readiness Checklist

Before switching traffic to production, onboarding engineers verify four gates: IdP login test with MFA enforced, successful end-to-end document ingestion and citation check, webhook signature validation, and configured billing/usage alert thresholds at 80% of monthly quota.
