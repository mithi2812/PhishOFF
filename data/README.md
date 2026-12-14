# data/

Small files the engine reads at runtime.

| File | What it is |
|---|---|
| `allowlist.txt` | Domains always allowed (e.g. google.com) |
| `blocklist.txt` | Domains always blocked |
| `brands.txt` | Brands protected by the typosquatting detector |
| `sample_domains.txt` | Demo list: `python main.py batch data/sample_domains.txt` |
| `rdap_cache.json` | Cache of live WHOIS/RDAP answers (created when `--whois` is used) |

The training datasets (`combined_v2_replace.csv` etc.) are not part of the deployment. They are kept in
`Desktop/PhishOFF_archive/data/`. Copy them back here only if you want to retrain with `scripts/train_hybrid.py`.

CSV schema: `domain,label,category,age_days,reg_length_days,days_to_expiry,privacy,nameservers,a_records,min_ttl,mx`
(`label` 1 = malicious, 0 = benign; empty metadata = unknown).
