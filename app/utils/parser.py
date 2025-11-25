import re
from typing import Dict, List
from settings import settings


def parse_model_response(response: str, required_arch: str) -> Dict:
    """Parse the model's response to extract structured information"""
    response_lower = response.lower()
    
    # determine compliance
    compliant = False
    if any(phrase in response_lower for phrase in ['is compliant', 'follows the', 'complies with', 'yes']):
        if not any(phrase in response_lower for phrase in ['not compliant', 'does not follow', 'non-compliant', 'no']):
            compliant = True
    
    # extract score
    score = 50  # default
    score_patterns = [
        r'score[:\s]+(\d+)',
        r'(\d+)/100',
        r'(\d+)%',
        r'rating[:\s]+(\d+)'
    ]
    for pattern in score_patterns:
        match = re.search(pattern, response_lower)
        if match:
            score = int(match.group(1))
            break
    
    # extract issues
    issues = _extract_issues(response)
    
    # extract recommendations
    recommendations = _extract_recommendations(response)
    
    # fallback recommendations if none found
    if not recommendations:
        if not compliant:
            recommendations = [
                f"Restructure project to follow {required_arch} architecture pattern",
                "Review architecture documentation and refactor code accordingly",
                "Ensure proper separation of concerns between layers"
            ]
        else:
            recommendations = [f"Project follows {required_arch} architecture correctly"]
    
    # fallback issues if none found but not compliant
    if not issues and not compliant:
        issues = [f"Project does not follow {required_arch} architecture pattern"]
    elif not issues and compliant:
        issues = ["No significant architectural issues found"]
    
    return {
        'compliant': compliant,
        'score': score,
        'issues': issues[:settings.MAX_ISSUES],
        'recommendations': recommendations[:settings.MAX_RECOMMENDATIONS]
    }


def _extract_issues(response: str) -> List[str]:
    """Extract issues from the model response"""
    issues = []
    lines = response.split('\n')
    
    issue_section = False
    recommendation_section = False
    
    for line in lines:
        line_stripped = line.strip()
        line_lower = line_stripped.lower()
        
        # detect sections
        if any(keyword in line_lower for keyword in ['issue', 'problem', 'violation', 'missing']):
            issue_section = True
            recommendation_section = False
            continue
        elif any(keyword in line_lower for keyword in ['recommendation', 'fix', 'improve', 'should']):
            issue_section = False
            recommendation_section = True
            continue
        
        # extract issues
        if issue_section or (not recommendation_section and any(keyword in line_lower for keyword in 
            ['missing', 'not found', 'absent', 'lacking', 'violation', 'incorrect', 'wrong', 'no '])):
            cleaned = line_stripped.lstrip('- •*1234567890.):')
            if len(cleaned) > 15 and cleaned not in issues:
                issues.append(cleaned)
    
    return issues


def _extract_recommendations(response: str) -> List[str]:
    """Extract recommendations from the model response"""
    recommendations = []
    lines = response.split('\n')
    recommendation_section = False
    
    for line in lines:
        line_stripped = line.strip()
        line_lower = line_stripped.lower()
        
        if any(keyword in line_lower for keyword in ['recommendation', 'should', 'need to', 'must', 'fix', 'improve']):
            recommendation_section = True
        
        if recommendation_section:
            cleaned = line_stripped.lstrip('- •*1234567890.):')
            if len(cleaned) > 20 and cleaned not in recommendations:
                recommendations.append(cleaned)
    
    return recommendations