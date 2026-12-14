# PhishOff: AI-Powered Lightweight DNS Filtering System

PhishOff detects malicious domains, phishing and typosquatting, DNS tunneling and resolution anomalies at the DNS
layer. It combines **rule-based filtering (RPZ)** with **machine learning (Random Forest)**, **WHOIS metadata**,
**string-similarity phishing detection** and **resolver comparison**, and returns every decision with a
**risk score, a confidence score and human-readable reasons**. It runs on a single machine, needs only
scikit-learn, and ships with a live web dashboard.

## Problem

DNS is a primary vector for phishing, malware command-and-control and data exfiltration. Many research systems rely
on heavy models (federated learning, deep or spiking neural networks, LLMs) that are hard to deploy in small
organisations, schools and labs. PhishOff targets the gap: lightweight deployment with strong detection and
transparent decisions.

## How it works

```
 DNS query
    │
    ▼
 (1) RPZ policy zones ── known-malicious feeds / passthru rules ──► BLOCK or ALLOW immediately   (first line of defence)
    │ no match
    ▼
 (2) Feature extraction: 18 lexical features + 9 WHOIS/DNS metadata features (cached, fails open)
    ├─► (3) Random Forest  →  P(malicious) + per-prediction feature attribution
    ├─► (4) String similarity: Levenshtein, homoglyphs, generated typo variants, combosquatting
    ├─► (5) Tunneling: per-query entropy/encoding + per-domain behavioural window
    └─► (6) Resolver comparison: same name through several resolvers, flag unexplained disagreement   (optional)
    ▼
 (7) Noisy-OR risk fusion → risk 0–100, confidence 0–100 %, ranked reasons
    ▼
 (8) Policy: ALLOW < 35 ≤ MONITOR < 60 ≤ BLOCK   (configurable)
    ▼
 (9) Enforcement: blocked names written back to an RPZ zone (BIND / Knot / PowerDNS), live DNS proxy,
     Unbound and dnsmasq exports  →  logged for the dashboard
```

### Technology stack

| Component | Role in PhishOff | Where |
|---|---|---|
| **Response Policy Zones (RPZ)** | First line of defence. Every `*.rpz` file in `rpz/feeds/` is loaded at start-up and checked before any ML runs. Supports `CNAME .` (NXDOMAIN), `CNAME *.` (NODATA), `A <ip>` (sinkhole), `rpz-passthru.` and `*.` wildcards. PhishOff also *writes* the domains it blocks to `rpz/phishoff.rpz` so a production resolver can enforce them. | `phishoff/rpz.py` |
| **Random Forest classifier** | Core model for DGA/malware and suspicious names. 150 trees; the probability is the average tree vote. Feature importance (global) and decision-path attribution (per query) explain each result. | `phishoff/model.py` |
| **WHOIS metadata** | RDAP lookups (the modern WHOIS protocol): domain age, registration length, days to expiry, privacy/proxy registrant, nameservers. Used as model features *and* as explicit rules (newly registered, 1-year registration, privacy on a young domain). Cached, with a timeout; if lookups fail the model falls back to lexical features. | `phishoff/metadata.py`, `phishoff/risk.py` |
| **String-based phishing detection** | Levenshtein distance, homoglyph/leet normalisation, and **variant generation**: for each protected brand PhishOff pre-computes ~80 typo permutations (omission, repetition, transposition, adjacent-key replacement and insertion, homoglyph, vowel swap, hyphenation), so a lookup is one dictionary hit. Also combosquatting and brand-in-subdomain checks. | `phishoff/typosquat.py` |
| **Resolver comparison** | Resolves the name through several independent resolvers and scores disagreement: a non-routable answer where others are public, NXDOMAIN where others resolve, or entirely non-overlapping answers (low weight, CDNs do this). Fused as one signal; never decides alone. A separate censorship layer labels unavailability as security block, possible censorship, nonexistent or outage. | `phishoff/censorship.py` |
| **Confidence scoring and explainability** | Every verdict carries a 0–100 % confidence (distance from the decision threshold plus agreement between detectors) and ranked reasons tagged by source (`rpz`, `ml`, `typosquat`, `metadata`, `tunneling`, `resolver`). | `phishoff/risk.py`, `phishoff/engine.py` |

## Quick start

```bash
pip install -r requirements.txt

python main.py web --demo                 # live dashboard at http://127.0.0.1:8080 with a "Check a domain" box
python main.py check paypa1-secure-login.tk googel.com bluecoffee.com
python main.py check suspicious-new.com --whois                          # add live WHOIS/RDAP (needs network)
python main.py check example.com --resolvers 1.1.1.1 8.8.8.8 9.9.9.9     # add resolver comparison (needs network)
python main.py variants paypal            # the typo variants PhishOff generates for a brand
python main.py importance                 # Random Forest global feature importance
python main.py batch data/sample_domains.txt          # score a file, write rpz/phishoff.rpz
python main.py serve --listen 127.0.0.1:5353 --upstream 1.1.1.1
dig @127.0.0.1 -p 5353 paypa1-secure-login.tk          # → NXDOMAIN, logged to phishoff.log.jsonl
python main.py web                         # dashboard over the proxy's log
python main.py dashboard --demo            # static report → results/dashboard.html
python main.py train --csv data/combined_v2_replace.csv   # retrain (copy the CSV back from PhishOFF_archive first)
python main.py eval                        # baseline + ablation + tunneling + latency
python main.py compare                     # RF vs LogReg / Tree / Gradient Boosting, calibration
python -m unittest discover -s tests       # 49 tests
```

On Windows use `py` instead of `python3` if `python` is not on your PATH. For `serve`, port 53 needs admin rights;
the default 5353 does not.

Example output:

```
[X] BLOCK   risk= 99/100  confidence=100% (high)  typosquatting/phishing   faceboook-login.top
      components: ml=1.00  typosquat=1.00  tunneling=0.00  metadata=0.00
      - [typosquat] 'faceboook-login' combines a repetition variant of 'facebook' with extra words
      - [typosquat] Brand look-alike on high-abuse TLD .top
      - [ml] High-abuse TLD
      - [ml] Label is not made of recognisable words
[X] BLOCK   risk=100/100  confidence=99% (high)  rpz/known-malicious      cdn.malware-test.phishoff.invalid
      components: rpz=1.00
      - [rpz] Listed in RPZ policy zone 'known_malicious' (*.malware-test.phishoff.invalid)
[ok] ALLOW  risk=  2/100  confidence=97% (high)  benign                   bluecoffee.com
```

### Dashboard

`python main.py web` serves the dashboard and a JSON API (standard library only, no extra packages):

| Route | Purpose |
|---|---|
| `GET /` | Dashboard: traffic split, a domain checker, blocked categories, impersonated brands, risk signals, which detection layer caught each lookup, model metrics and feature importance, risk distribution, a searchable table with confidence, recent allowed traffic. Light and dark themes. |
| `POST /api/check` | `{"domain": "example.com"}` → full verdict JSON (risk, confidence, components, reasons). Each check is appended to the log. |
| `GET /api/stats` | The dashboard data as JSON. |

`python main.py dashboard` writes the same page as a single offline HTML file. The page template is
`phishoff/web/dashboard_template.html`; all aggregation is in `phishoff/dashboard.py`.

### Adding RPZ feeds

Drop any RPZ zone file into `rpz/feeds/` (for example a PhishTank, OpenPhish or URLhaus export converted to RPZ,
or a commercial RPZ feed). It is loaded on the next start. `known_malicious.rpz` and `local_passthru.rpz` are
examples using reserved `.invalid` names. To enforce PhishOff's own blocks in BIND, load `rpz/phishoff.rpz` as
`response-policy { zone "rpz.phishoff.local"; };`.

## Deploying on AWS (EC2 + Docker)

The repository is ready to build as a Docker image. Only the runtime files are copied into the image
(see `.dockerignore`): `phishoff/`, `main.py`, `models/`, `data/*.txt`, `rpz/` and the demo log.

1. **Launch an EC2 instance**: Amazon Linux 2023 or Ubuntu 24.04, `t3.small` or larger (the model needs ~300 MB RAM).
2. **Security group**: allow inbound TCP **22** (SSH) and TCP **8080** from **your own IP only**. The dashboard
   has no login, so do not open 8080 to `0.0.0.0/0`.
3. **Install Docker** on the instance:
   ```bash
   sudo dnf install -y docker && sudo systemctl enable --now docker      # Amazon Linux
   # or: sudo apt-get update && sudo apt-get install -y docker.io          # Ubuntu
   ```
4. **Copy the project and build**:
   ```bash
   scp -i key.pem -r PhishOFF_PROJECT ec2-user@<public-ip>:~/
   ssh -i key.pem ec2-user@<public-ip>
   cd PhishOFF_PROJECT
   sudo docker build -t phishoff .
   sudo docker run -d --name phishoff --restart unless-stopped -p 8080:8080 \
        -v phishoff-logs:/app/logs phishoff
   ```
5. Open `http://<public-ip>:8080/`. Test the API:
   ```bash
   curl -X POST http://<public-ip>:8080/api/check -H "Content-Type: application/json" \
        -d '{"domain": "paypa1-secure-login.tk"}'
   ```

Options: append `--demo` to the `docker run` command (after the image name: `phishoff python main.py web --host 0.0.0.0 --demo`)
to start with sample traffic; add `--whois` for live RDAP lookups (the instance needs outbound internet).
For HTTPS and a domain name, put an Application Load Balancer or Nginx with a certificate in front of port 8080.
The same image runs on AWS App Runner or ECS Fargate (container port 8080).

Run locally to check the image before deploying: `docker build -t phishoff . && docker run -p 8080:8080 phishoff`.

## Results

Model trained on real data (Tranco, DGA families, OpenPhish/blocklists, CIC-Bell-DNS-2021, abuse.ch URLhaus and
ThreatFox; 72,069 domains). Split 60/20/20 by registrable domain so no domain appears in both training and test.
All settings were selected on the validation set; the test set was scored once.

| Stacked model (RF + char n-gram LR → HistGradientBoosting), test set 14,892 domains | Value |
|---|---|
| Accuracy | 89.9 % |
| Precision | 93.7 % |
| Recall | 87.2 % |
| F1 | 0.903 |
| ROC-AUC | 0.959 |
| False-positive rate | 6.9 % |

Full system (all detectors fused): accuracy 89.0 %, F1 0.893. DNS tunnelling on real data (Daumel dataset):
behavioural-window recall 0.94. Latency: ~17 ms per query cold, ~0.02 ms from cache. Current metrics:
`models/metrics.json`.

## Known limitations

- **Malware recall** is lower than phishing and DGA recall; domains with two or more hyphens are over-flagged.
- **Confidence** is a heuristic (threshold margin + detector agreement), not a statistically calibrated probability. `compare` shows how to calibrate the RF itself.
- **Explanations** use Saabas decision-path attribution: fast and additive, not Shapley-consistent.
- **Brand list is small** (32 brands, `data/brands.txt`). Short brands (under 4 letters) are excluded from variant generation and variants that are ordinary words are skipped, but legitimate look-alike names can still be flagged; add them to `data/allowlist.txt` or an RPZ passthru zone.
- **WHOIS/RDAP** and **resolver comparison** need network access; both cache results and fail open.
- **Resolver comparison** can be confused by CDN and geo-DNS; that case is weighted low.
- **Encrypted DNS (DoH/DoT/DoQ)**: PhishOff filters classic UDP/53 where it is the resolver; it cannot inspect third-party encrypted DNS.
- **Tunneling** uses transparent heuristics (entropy, encoding, volume), not payload decoding; slow low-entropy tunnels are hardest.

## How it compares with related work

| Related work | Focus | PhishOff's position |
|---|---|---|
| PAFA-DoH (federated learning, spiking NNs, quantum crypto) | Privacy-preserving DoH | Single node, no federated setup; far lighter |
| Metadata leakage in DoQ | Encrypted-DNS privacy | Out of scope: PhishOff targets malicious domains |
| Botnet detection via multi-branch knowledge distillation | Encrypted botnet traffic | Simpler model; anomaly ideas inform tunneling heuristics |
| DIDAD (ensemble ML) | Censorship anomaly detection | Resolver comparison + censorship labelling as one lightweight layer |
| RPZ + DGA + ML | Hybrid malicious-domain detection | Closest work. PhishOff adopts RPZ + RF and adds phishing, WHOIS, tunneling, resolver comparison, confidence and explanations |
| TypoGuard (multi-algorithm + GPT-4o) | Phishing and typosquatting | Cheap string rules + variant generation + WHOIS instead of an LLM |
| DNS tunneling via statistics + ML | Covert channels | Statistical per-query and per-domain heuristics, fused with other signals |
| Federated learning for DNS threats | Collaborative detection | Local only; RPZ feeds provide shared intelligence instead |
| WHOIS + ML integration | Malicious domains | WHOIS used as one fused signal, not the sole classifier |

## Project layout

```
main.py                    CLI (check, batch, serve, web, dashboard, variants, importance, train, eval, compare, censor)
phishoff/engine.py         the pipeline above
phishoff/rpz.py            RPZ policy loader (first line) + RPZ writer and Unbound/dnsmasq export
phishoff/model.py          Random Forest, metrics, explanations
phishoff/features.py       27 lexical + metadata features
phishoff/metadata.py       WHOIS/RDAP provider (cached, fails open)
phishoff/typosquat.py      Levenshtein, homoglyphs, variant generation, combosquatting
phishoff/tunneling.py      tunneling heuristics
phishoff/censorship.py     resolver comparison + censorship awareness
phishoff/risk.py           fusion, confidence, policy
phishoff/proxy.py          UDP DNS filtering proxy, log format
phishoff/dashboard.py      dashboard data + rendering
phishoff/webapp.py         live dashboard server and API
phishoff/web/              dashboard template
rpz/feeds/                 RPZ zones loaded at start-up
data/                      brands, allow/block lists, sample domains (training CSVs are in PhishOFF_archive)
models/                    trained model + metrics
results/                   dashboard, evaluation, model comparison, demo log
tests/                     49 unit and integration tests
```
