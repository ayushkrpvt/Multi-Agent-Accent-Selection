# schemas/reporting_schema.py

from __future__ import annotations

from pydantic import BaseModel


class AccentReport(BaseModel):
    agent: str

    report: str