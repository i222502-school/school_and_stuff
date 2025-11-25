from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
import redis
import json
import os
from typing import Dict, List, Optional

app = FastAPI(title="Architecture Compliance Analyzer")

# redis connection
redis_client = redis.Redis(host='localhost', port=6379, db=0, decode_responses=False)

# load base model and lora adapter
MODEL_PATH = "./arch-compliance-lora/final"
BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("loading model...")

# Check GPU availability
use_gpu = torch.cuda.is_available()
device = "cuda" if use_gpu else "cpu"
print(f"GPU available: {use_gpu}")
print(f"Using device: {device}")

# Configure device and memory settings
if use_gpu:
    device_map = "auto"
    offload_folder = "./offload"
    dtype = torch.float16
    os.makedirs(offload_folder, exist_ok=True)
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
else:
    device_map = "cpu"
    offload_folder = None
    dtype = torch.float32
    print("Running on CPU (this will be slower)")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load base model with appropriate settings
model_kwargs = {
    "dtype": dtype,
    "device_map": device_map,
    "low_cpu_mem_usage": True
}

if offload_folder:
    model_kwargs["offload_folder"] = offload_folder

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    **model_kwargs
)

# load lora adapter
model = PeftModel.from_pretrained(base_model, MODEL_PATH)
model.eval()
print("model loaded successfully")
print(f"Model device: {next(model.parameters()).device}")

# Supported architectures (what the model was trained on)
SUPPORTED_ARCHITECTURES = [
    "3-layered",
    "hexagonal",
    "clean",
    "mvc",
    "event-driven",
    "microservices",
    "repository-pattern"
]


# request/response models
class AnalyzeRequest(BaseModel):
    project_hash: str


class AnalysisResult(BaseModel):
    compliant: bool
    score: float
    issues: List[str]
    recommendations: List[str]
    details: Dict
    required_architecture: Optional[str] = None
    architecture_description: Optional[str] = None


def get_architecture_config_from_redis(project_hash: str) -> Dict[str, str]:
    """fetch architecture config from redis for this project"""
    try:
        config_key = f"project:{project_hash}:architecture_config"
        config_data = redis_client.get(config_key)
        
        if not config_data:
            # fallback: try to get from architecture_compliance.json file
            file_key = f"project:{project_hash}:architecture_compliance.json"
            config_data = redis_client.get(file_key)
            
            if not config_data:
                raise ValueError("architecture configuration not found")
        
        config = json.loads(config_data.decode('utf-8'))
        
        required_arch = config.get('required_architecture')
        description = config.get('description', '')
        
        if not required_arch:
            raise ValueError("required_architecture field missing from config")
        
        return {
            'required_architecture': required_arch,
            'description': description
        }
        
    except Exception as e:
        print(f"error fetching architecture config: {e}")
        raise


def get_files_from_redis(project_hash: str) -> Dict[str, str]:
    """fetch all project files from redis"""
    try:
        files_key = f"project:{project_hash}:files"
        file_paths = redis_client.smembers(files_key)
        
        if not file_paths:
            return None
        
        files = {}
        for path_bytes in file_paths:
            path = path_bytes.decode('utf-8')
            file_key = f"project:{project_hash}:{path}"
            content = redis_client.get(file_key)
            if content:
                files[path] = content.decode('utf-8')
        
        return files
    except Exception as e:
        print(f"redis error: {e}")
        return None


def analyze_code(files: Dict[str, str], required_arch: str, arch_description: str) -> Dict:
    """analyze code for architecture compliance using the trained model"""
    
    # prepare file contents
    file_contents = []
    for path, content in files.items():
        file_contents.append(f"File: {path}\n```python\n{content[:2000]}\n```")
    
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
    
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.3,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.3,
            no_repeat_ngram_size=4
        )
    
    response = tokenizer.decode(
        outputs[0][inputs['input_ids'].shape[1]:],
        skip_special_tokens=True
    )
    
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
            'device': device
        }
    }


def parse_model_response(response: str, required_arch: str) -> Dict:
    """parse the model's response to extract structured information"""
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
    import re
    for pattern in score_patterns:
        match = re.search(pattern, response_lower)
        if match:
            score = int(match.group(1))
            break
    
    # extract issues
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
    
    # extract recommendations
    recommendations = []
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
        'issues': issues[:15],  # limit to 15 issues
        'recommendations': recommendations[:10]  # limit to 10 recommendations
    }


@app.post("/analyze", response_model=AnalysisResult)
async def analyze(request: AnalyzeRequest):
    """analyze architecture compliance for a project"""
    try:
        project_hash = request.project_hash
        
        # fetch architecture config from redis for THIS project
        try:
            arch_config = get_architecture_config_from_redis(project_hash)
            required_architecture = arch_config['required_architecture']
            architecture_description = arch_config['description']
        except Exception as e:
            raise HTTPException(
                status_code=404, 
                detail=f"architecture configuration not found: {str(e)}"
            )
        
        # validate architecture is supported
        if required_architecture not in SUPPORTED_ARCHITECTURES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported architecture: {required_architecture}. Supported: {', '.join(SUPPORTED_ARCHITECTURES)}"
            )
        
        print(f"analyzing project {project_hash}")
        print(f"required architecture: {required_architecture}")
        print(f"description: {architecture_description}")
        
        # fetch files from redis
        files = get_files_from_redis(project_hash)
        if not files:
            raise HTTPException(status_code=404, detail="project not found in redis")
        
        # filter only python files
        python_files = {k: v for k, v in files.items() 
                       if k.endswith('.py') and 'architecture_compliance.json' not in k}
        
        if not python_files:
            raise HTTPException(status_code=400, detail="no python files found in project")
        
        print(f"analyzing {len(python_files)} python files")
        
        result = analyze_code(python_files, required_architecture, architecture_description)
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    """health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": True,
        "device": device,
        "gpu_available": use_gpu,
        "supported_architectures": SUPPORTED_ARCHITECTURES
    }


@app.get("/architectures")
async def get_architectures():
    """get supported architecture patterns"""
    return {
        "supported_architectures": SUPPORTED_ARCHITECTURES
    }


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=5000)