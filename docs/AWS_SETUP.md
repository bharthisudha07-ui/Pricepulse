# AWS free-tier setup

| Component | Service | Free-tier note |
|---|---|---|
| FastAPI backend | EC2 t2.micro (or t3.micro, whichever your account's free tier lists) | 750 hours/month |
| Event streaming | Amazon MSK or local Kafka | check current MSK free-tier terms in your account - they change |
| Pricing rules + history | S3 | 5 GB |
| Batch / event pricing | Lambda (`deploy/lambda_handler.py`) | 1M requests/month |
| Monitoring | CloudWatch Logs + alarms (optionally Grafana) | basic free tier |

Check your own AWS Billing > Free Tier page before launching anything.

## Steps
1. **S3**: create a bucket, upload `models/*.joblib` and `data/pricing_data.csv`.
2. **EC2**: launch an instance, open port 8000 in the security group (restrict to your IP), then
   ```bash
   sudo apt update && sudo apt install -y python3-pip git
   git clone https://github.com/<you>/pricepulse.git && cd pricepulse
   pip install -r requirements.txt
   python -m src.data_generator && python -m src.train
   nohup uvicorn api.main:app --host 0.0.0.0 --port 8000 &
   ```
3. **CloudWatch**: install the CloudWatch agent on EC2 to ship stdout/log files. The API writes JSON
   lines; entries with `"alert": true` are large price changes. Create a metric filter on
   `{ $.alert = true }` and attach an alarm.
4. **Lambda**: package as a container image (include `models/`), handler `deploy.lambda_handler.handler`.
5. **Redis** (optional): any Redis endpoint; set `REDIS_URL`. Without it an in-memory cache is used.

## Flink note
Apache Flink CEP is a Java/Scala API. `streaming/flash_sale.py` implements the same pattern
(order-volume spike vs. baseline in a sliding window) in Python so it runs and is tested here.
To run it on real Flink, port that logic to a Flink Java job reading from Kafka/MSK.
