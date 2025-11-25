from pydantic import BaseModel


class AnalyzeRequest(BaseModel):
    """Request model for architecture analysis"""
    project_hash: str