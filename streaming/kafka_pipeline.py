"""Event streaming with Kafka (local Kafka or Amazon MSK free tier).

Optional dependency: pip install kafka-python
  python -m streaming.kafka_pipeline produce   # sends simulated order events
  python -m streaming.kafka_pipeline consume   # runs flash-sale detection on the stream

Set KAFKA_BOOTSTRAP (default localhost:9092). For MSK, add your TLS/IAM settings.
"""
import json
import os
import sys
import time

from src.events import generate_event_log
from streaming.flash_sale import FlashSaleDetector

TOPIC = "orders"
BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")


def produce():
    from kafka import KafkaProducer
    p = KafkaProducer(bootstrap_servers=BOOTSTRAP,
                      value_serializer=lambda v: json.dumps(v).encode())
    for row in generate_event_log().to_dict("records"):
        p.send(TOPIC, {"product_id": "SKU-1", **{k: int(v) for k, v in row.items()}})
        time.sleep(0.05)
    p.flush()


def consume():
    from kafka import KafkaConsumer
    det = FlashSaleDetector()
    for msg in KafkaConsumer(TOPIC, bootstrap_servers=BOOTSTRAP,
                             value_deserializer=lambda b: json.loads(b.decode())):
        ev = msg.value
        out = det.update(ev["minute"], ev["orders"])
        if out["flash_sale"]:
            print("FLASH SALE", ev["product_id"], out)


if __name__ == "__main__":
    {"produce": produce, "consume": consume}[sys.argv[1]]()
