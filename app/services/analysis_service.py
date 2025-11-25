from typing import Dict
from settings import settings
from services.model_service import model_service
from utils.parser import parse_model_response


class AnalysisService:
    """Service for performing architecture compliance analysis"""
    
    def analyze_code(self, files: Dict[str, str], required_arch: str, arch_description: str) -> Dict:
        """Analyze code for architecture compliance using the trained model"""
        
        # prepare file contents
        file_contents = []
        for path, content in files.items():
            file_contents.append(
                f"File: {path}\n```python\n{content[:settings.MAX_FILE_LENGTH]}\n```"
            )
        
        combined_files = "\n\n".join(file_contents)
        
        messages = [
            {
                "role": "system",
                "content": f"You are a software architect expert. Analyze if code follows {required_arch} architecture pattern. Provide a detailed analysis including: compliance status (compliant/non-compliant), specific issues found, missing components, architectural violations, and actionable recommendations."
            },
            {
                "role": "user",
                "content": f"""REQUIRED ARCHITECTURE: {required_arch}
{arch_description}

Analyze if this Python project follows the required architecture:

{combined_files}

Provide a structured analysis:
1. Compliance Status: Is it compliant? (Yes/No)
2. Score: Rate from 0-100
3. Issues Found: List all architectural issues
4. Missing Components: What's missing?
5. Violations: What rules are broken?
6. Recommendations: How to fix it?

Be specific and actionable."""
            }
        ]
        
        prompt = model_service.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        response = model_service.generate_analysis(prompt)
        
        print(f"\n=== model response ===\n{response}\n===================\n")
        
        # parse the model's response
        parsed_result = parse_model_response(response, required_arch)
        
        return {
            'compliant': parsed_result['compliant'],
            'score': parsed_result['score'],
            'issues': parsed_result['issues'],
            'recommendations': parsed_result['recommendations'],
            'required_architecture': required_arch,
            'architecture_description': arch_description,
            'details': {
                'raw_analysis': response,
                'model': 'arch-compliance-lora',
                'required_architecture': required_arch,
                'device': model_service.device
            }
        }


analysis_service = AnalysisService()