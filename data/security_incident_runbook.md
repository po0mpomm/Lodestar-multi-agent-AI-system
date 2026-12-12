# Security Incident Response Runbook

## Severity Classification

Severity 1 (SEV1) incidents involve confirmed unauthorized data exposure, full production outage affecting more than 25% of tenants, or active credential compromise. Initial engineering response must begin within 15 minutes, with executive notification within 30 minutes.

## Severity 2 and 3 Triage

Severity 2 (SEV2) incidents cover degraded latency exceeding 3x baseline, partial regional failover, or isolated integration failures. Response target is 1 hour during business hours and 2 hours off-hours. Severity 3 (SEV3) issues are non-urgent defects tracked in the standard sprint backlog.

## Credential Rotation Procedure

When an API key or service account token is suspected of leakage, the incident commander revokes the token immediately through the identity console before investigating root cause. Replacement secrets are issued with a 90-day maximum lifetime and distributed exclusively through the secrets manager.

## Network Isolation and DDoS Mitigation

Edge rate limiting activates automatically when a single ASN exceeds 10,000 requests per minute. During sustained layer-7 attacks, on-call engineers enable strict WAF challenge rules and block offending CIDR ranges at the load balancer without disrupting authenticated enterprise API keys.

## Audit Log Preservation

All authentication events, privilege escalations, and data export requests are streamed to immutable WORM storage with a 7-year retention period. During an active investigation, responders snapshot log partitions before rotating compromised hosts to preserve forensic integrity.

## PII Redaction Controls

Application logs pass through a structured scrubber that redacts bearer tokens, credit card patterns, email addresses, and API keys matching standard provider prefixes prior to disk persistence. Raw prompt payloads are never written to shared telemetry pipelines.

## Postmortem and Action Items

Every SEV1 and SEV2 event requires a blameless postmortem published internally within 5 business days. Postmortems document exact UTC timelines, contributing factors, detection gaps, and tracked remediation tickets with named owners and due dates.

## Disaster Recovery Drills

The infrastructure team conducts quarterly failover drills simulating complete primary region loss. Recovery verification checks database replication lag, DNS TTL convergence under 60 seconds, and automated synthetic transaction health across all critical endpoints.
