from fastapi import FastAPI, HTTPException
from models import AnalyzeRequest, AnalysisResult
from services import redis_service, model_service, analysis_service
from settings import settings


app = FastAPI(title="Architecture Compliance Analyzer")


@app.post("/analyze", response_model=AnalysisResult)
async def analyze(request: AnalyzeRequest):
    """Analyze architecture compliance for a project"""
    try:
        project_hash = request.project_hash
        
        # fetch architecture config from redis for THIS project
        try:
            arch_config = redis_service.get_architecture_config(project_hash)
            required_architecture = arch_config['required_architecture']
            architecture_description = arch_config['description']
        except Exception as e:
            raise HTTPException(
                status_code=404, 
                detail=f"architecture configuration not found: {str(e)}"
            )
        
        # validate architecture is supported
        if required_architecture not in settings.SUPPORTED_ARCHITECTURES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported architecture: {required_architecture}. Supported: {', '.join(settings.SUPPORTED_ARCHITECTURES)}"
            )
        
        print(f"analyzing project {project_hash}")
        print(f"required architecture: {required_architecture}")
        print(f"description: {architecture_description}")
        
        # fetch files from redis
        files = redis_service.get_project_files(project_hash)
        if not files:
            raise HTTPException(status_code=404, detail="project not found in redis")
        
        # filter python files
        python_files = {k: v for k, v in files.items() 
                       if k.endswith('.py') and 'architecture_compliance.json' not in k}
        
        if not python_files:
            raise HTTPException(status_code=400, detail="no python files found in project")
        
        print(f"analyzing {len(python_files)} python files")
        
        result = analysis_service.analyze_code(
            python_files, 
            required_architecture, 
            architecture_description
        )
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
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": True,
        "device": model_service.device,
        "gpu_available": model_service.use_gpu,
        "supported_architectures": settings.SUPPORTED_ARCHITECTURES
    }


@app.get("/architectures")
async def get_architectures():
    """Get supported architecture patterns"""
    return {
        "supported_architectures": settings.SUPPORTED_ARCHITECTURES
    }


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(
        app, 
        host=settings.API_HOST, 
        port=settings.API_PORT
    )