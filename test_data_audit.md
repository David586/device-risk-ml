# Аудит данных

Актуальный текст собирается командой

```bash
python -m device_risk.eda --train train_binar.csv --test test_binar.csv --reports-dir reports
```

и пишется в `reports/test_data_audit.md` и `reports/eda_report.json`.

Разбор решения, который не зависит от этой генерации, лежит в `ANALYSIS.md`. Разметку test эта команда не читает.
