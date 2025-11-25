from pydantic import BaseModel
from typing import Dict, List, Optional


class AnalysisResult(BaseModel):
    """Response model for architecture analysis results"""
    compliant: bool
    score: float
    issues: List[str]
    recommendations: List[str]
    details: Dict
    required_architecture: Optional[str] = None
    architecture_description: Optional[str] = None