import redis
import json
from typing import Dict
from settings import settings


class RedisService:
    """Service for interacting with Redis"""
    
    def __init__(self):
        self.client = redis.Redis(
            host=settings.REDIS_HOST,
            port=settings.REDIS_PORT,
            db=settings.REDIS_DB,
            decode_responses=False
        )
    
    def get_architecture_config(self, project_hash: str) -> Dict[str, str]:
        """Fetch architecture config from Redis for this project"""
        try:
            config_key = f"project:{project_hash}:architecture_config"
            config_data = self.client.get(config_key)
            
            if not config_data:
                # get from architecture_compliance.json file if config_date is NOne
                file_key = f"project:{project_hash}:architecture_compliance.json"
                config_data = self.client.get(file_key)
                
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
    
    def get_project_files(self, project_hash: str) -> Dict[str, str]:
        """Fetch all project files from Redis"""
        try:
            files_key = f"project:{project_hash}:files"
            file_paths = self.client.smembers(files_key)
            
            if not file_paths:
                return None
            
            files = {}
            for path_bytes in file_paths:
                path = path_bytes.decode('utf-8')
                file_key = f"project:{project_hash}:{path}"
                content = self.client.get(file_key)
                if content:
                    files[path] = content.decode('utf-8')
            
            return files
        except Exception as e:
            print(f"redis error: {e}")
            return None


redis_service = RedisService()