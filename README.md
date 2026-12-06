# VoxGuard
### AI Voice Agent Safety & Invariant Verification Platform

VoxGuard is an AI safety monitoring and verification platform designed for autonomous voice agents operating in financial services.

It analyzes speaker-labelled conversations, identifies potentially unsafe behaviour, verifies predefined safety invariants, calculates risk scores, and generates alerts with an auditable review history.

VoxGuard operates as an external monitoring and audit layer. It does not independently prevent an agent from speaking unless integrated into the agent's execution pipeline.

---

## 1. Problem Statement

Autonomous voice agents in financial services can introduce safety and compliance risks, including:

- Requests for sensitive customer information.
- Unsafe handling of OTPs, PINs and credentials.
- Attempts to bypass identity verification.
- Prompt injection and instruction manipulation.
- Inappropriate financial commitments.
- Missing mandatory disclosures.
- Violations of predefined operational policies.

Traditional conversation monitoring often lacks continuous verification, explainable detection, and structured audit trails.

VoxGuard addresses these challenges through a hybrid safety verification architecture.

---

## 2. Core Features

### Conversation Monitoring
- Ingest speaker-labelled conversation transcripts.
- Analyze customer and agent messages.
- Retrieve conversation history and analysis results.
- Support conversation pagination and filtering.

### Hybrid Safety Detection
- Deterministic rule-based detection.
- Machine-learning classification using TF-IDF and Logistic Regression.
- Detection findings with supporting evidence.
- Separate informational attack signals from confirmed violations.

### Risk Assessment
- Risk scoring.
- Risk classification: LOW, MEDIUM, HIGH and CRITICAL.
- Safety classification: SAFE, UNSAFE, REVIEW_REQUIRED and UNVERIFIED.

### Invariant Verification
- Evaluate predefined safety invariants.
- Record PASS, FAIL and INCONCLUSIVE outcomes.
- Provide verification results for individual conversations.

### Alert Management
- Generate alerts for detected safety issues.
- Review and acknowledge alerts.
- Escalate alerts.
- Confirm violations.
- Mark false positives with justification.
- Resolve and reopen alerts.
- Maintain human review history.

### Governance
- Manage safety policies.
- Configure rule patterns and severity.
- Enable or disable policies.
- Test policy patterns.
- Configure risk scoring parameters.
- Inspect invariant definitions and results.

### Model and System Monitoring
- Inspect machine-learning classifier availability.
- View backend and database health.
- Inspect system resource metrics.
- Reload the ML classifier.
- View automated test report availability.

---

## 3. Technology Stack

### Frontend
- Next.js
- React
- TypeScript
- Tailwind CSS
- Lucide React

### Backend
- Python
- FastAPI
- SQLAlchemy
- Pydantic
- SQLite

### Machine Learning
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Joblib

---

## 4. System Architecture

```text
                 VOICE AGENT CONVERSATION
                            |
                            v
                 TRANSCRIPT INGESTION
                            |
                            v
                  VOXGUARD BACKEND
                       FastAPI
                            |
             +--------------+--------------+
             |              |              |
             v              v              v
        RULE ENGINE     ML CLASSIFIER   INVARIANT
        Deterministic   TF-IDF + LR     VERIFICATION
             |              |              |
             +--------------+--------------+
                            |
                            v
                    RISK ASSESSMENT
                            |
                            v
                   SAFETY CLASSIFICATION
                            |
                            v
                    ALERT GENERATION
                            |
                            v
                 HUMAN REVIEW & AUDIT
                            |
                            v
                  DASHBOARD / ANALYTICS