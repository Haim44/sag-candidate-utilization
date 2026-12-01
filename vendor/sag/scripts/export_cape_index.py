"""Export local SAG document and event/entity tables for CAPE."""

import argparse
import asyncio
import json
from pathlib import Path

from sqlalchemy import select

from pipeline.db.base import get_session_factory
from pipeline.db.models import EventEntity, SourceChunk, SourceEvent


async def export(source, path):
    async with get_session_factory()() as session:
        documents = await session.execute(
            select(SourceEvent.id, SourceChunk.heading, SourceChunk.content)
            .join(SourceChunk, SourceChunk.id == SourceEvent.chunk_id)
            .where(SourceEvent.source_config_id == source)
        )
        events = {
            str(event_id): {"title": title or "", "text": text or ""}
            for event_id, title, text in documents
        }
        if not events:
            raise ValueError(f"No indexed events for {source}")
        links = await session.execute(
            select(EventEntity.event_id, EventEntity.entity_id)
            .join(SourceEvent, SourceEvent.id == EventEntity.event_id)
            .where(SourceEvent.source_config_id == source)
        )
        payload = {"source_config_id": source, "events": events,
                   "event_entities": [[str(event), str(entity)] for event, entity in links]}
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    pending.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    asyncio.run(export(args.source, args.path))
