# Agentic FNOL triage for motor claims (proof of concept)

A proof of concept for an agentic AI use case in claims: triaging motor first notice of loss (FNOL).
A LangGraph workflow gathers facts with read-only, allowlisted tools. A deterministic rules engine
chooses one of four routes: fast-track, standard, investigate, or human review. The agent cannot pay,
deny or change a claim. Retrieval grounds the handler note in guidelines, and a scikit-learn score
orders the queue.

All data is synthetic. The default run is offline and repeatable.

## Run it

Requires Python 3.10 or later.

```bash
python3 -m pip install -e ".[dev]"     # core, offline
python3 -m pytest -q                   # tests: 24 pass, 2 skipped (Azure SDK tests need the azure extra)
python3 -m claims_triage.evaluate      # evaluation report (Markdown)
```

Optional Azure services (Microsoft Foundry models, Azure AI Search, Foundry evaluation):

```bash
python3 -m pip install -e ".[azure]"
az login
```

Then set these environment variables with your own values. Nothing is stored in the repo.

| Variable | Purpose |
|---|---|
| `CLAIMS_FOUNDRY_ENDPOINT` | Foundry OpenAI-compatible endpoint, `https://<foundry-resource>.services.ai.azure.com/openai/v1` |
| `CLAIMS_CHAT_DEPLOYMENT` | Chat model deployment that writes the handler note |
| `CLAIMS_EMBEDDING_DEPLOYMENT` | Embeddings deployment for the vector query and index |
| `CLAIMS_SEARCH_ENDPOINT` | Azure AI Search endpoint, `https://<search-service>.search.windows.net` |
| `CLAIMS_SEARCH_INDEX` | Index name (default `guidelines`) |
| `CLAIMS_PROJECT_ENDPOINT` | Foundry project endpoint, where evaluation runs are logged |
| `CLAIMS_JUDGE_ENDPOINT`, `CLAIMS_JUDGE_DEPLOYMENT` | Judge model for groundedness and relevance |

```bash
python3 -m claims_triage.search_index    # create the index and upload guideline embeddings
python3 -m claims_triage.foundry_eval    # groundedness and relevance of handler notes
```

Services that are not configured fall back to the offline defaults, so the tests and the evaluation
never need Azure. The identity running these commands needs Search Service Contributor, Search Index
Data Contributor and Reader, Cognitive Services OpenAI User on the Foundry resource, and Azure AI User
on the Foundry project.

## How a claim is triaged

1. **Screen:** claim text and attachments are normalised and checked for instruction-like content. A hit routes the claim to human review.
2. **Facts:** the policy is read through a view with no holder name or age. Totals are extracted from attachments.
3. **Rules:** deterministic checks on cover period, covered loss type, sum insured, authority limit, claim history, reporting delay, narrative and amounts. The most severe route wins.
4. **Score:** an IsolationForest anomaly score orders the queue. It never changes the route.
5. **Retrieve and explain:** only for flagged claims. The query uses the loss type and flags, never claimant text. The handler note cites only retrieved guidelines.
6. **Audit:** tool names, flags, route and citations are recorded. Claimant text is not.

## Layout

```
src/claims_triage/
  agent.py           LangGraph workflow, tool allowlist, audit trail
  rules.py           Thresholds and routing rules
  security.py        Normalisation and injection screening
  retrieval.py       TF-IDF retriever (local) and Azure AI Search hybrid retriever
  explain.py         Handler note: template or Foundry model with citation check
  anomaly.py         Anomaly score (scikit-learn)
  azure_services.py  Settings from CLAIMS_* variables, Foundry models, build_agent()
  search_index.py    Creates the AI Search index and uploads guidelines
  foundry_eval.py    Groundedness and relevance with the Foundry evaluation SDK
  evaluate.py        Offline evaluation report
  data.py, models.py, rules.py   Loaders and domain types
data/                policies.json, eval_claims.json (22 labelled cases), guidelines.json (9 guidelines)
tests/               rules, screening, retrieval, agent and fairness tests
```

## Results (synthetic data)

| Measure | Result |
|---|---|
| Route accuracy, core cases (20) | 100%, 0 unsafe clears |
| Injections detected | 3 of 3 |
| Flagged cases with a relevant guideline in the top 3 | 13 of 13 |
| Citations within retrieved guidelines | 100% |
| Fairness: routes unchanged when holder name and age change | 0 changes |
| Anomaly score AUROC (advisory) | 0.76 |
| Known gaps | 2 paraphrased injections auto-cleared to fast-track (KG1, KG2) |

The 20 core cases were written alongside the rules, so 100% shows regression safety, not generalisation.
The guideline check is close to keyword matching on synthetic text. The Azure path has been checked
offline with placeholder settings, but not run end to end against live resources.

## Key assumptions

- Synthetic policies, claims and claimant details only.
- 50,000 motor FNOLs a year and about 12 minutes per FNOL are illustrative business-case inputs.
- The fast-track limit (2,500) and authority limit (15,000) are placeholders for values claims operations would set.
- Motor claims triage is assumed not to be a high-risk AI system under the EU AI Act. Legal should confirm.
- The anomaly model is trained on a seeded synthetic generator, not historical outcomes.

## What I would do next

1. Red-team the screening with paraphrased and multilingual injections, and fix KG1 and KG2.
2. Write held-out evaluation cases before changing rules, and measure retrieval on real handler questions.
3. Run the Azure path end to end, and add a CI workflow that runs the tests and evaluation on every change.
4. Train the anomaly model on historical claims with handler outcomes, and test proxy variables for fairness.
5. Measure model cost per claim and run a shadow-mode pilot before any automation.

## AI assistance

I used an AI coding assistant (GitHub Copilot) to draft parts of the code. I reviewed, ran and tested each part, and I can explain the design and every decision in it.
