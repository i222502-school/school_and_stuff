import torch
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from settings import settings


class ModelService:
    """Service for loading and managing the ML model"""
    
    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.device = None
        self.use_gpu = False
        self._load_model()
    
    def _load_model(self):
        """Load the base model and LoRA adapter"""
        print("loading model...")
        
        # Check GPU availability
        self.use_gpu = torch.cuda.is_available()
        self.device = "cuda" if self.use_gpu else "cpu"
        print(f"GPU available: {self.use_gpu}")
        print(f"Using device: {self.device}")
        
        # Configure device and memory settings
        if self.use_gpu:
            device_map = "auto"
            offload_folder = settings.OFFLOAD_FOLDER
            dtype = torch.float16
            os.makedirs(offload_folder, exist_ok=True)
            print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        else:
            device_map = "cpu"
            offload_folder = None
            dtype = torch.float32
            print("Running on CPU (this will be slower)")
        
        # load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(settings.BASE_MODEL)
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # load base model with appropriate settings | dtype deprecated but we don't care about that
        model_kwargs = {
            "dtype": dtype,
            "device_map": device_map,
            "low_cpu_mem_usage": True
        }
        
        if offload_folder:
            model_kwargs["offload_folder"] = offload_folder
        
        base_model = AutoModelForCausalLM.from_pretrained(
            settings.BASE_MODEL,
            **model_kwargs
        )
        
        # load LoRA adapter
        self.model = PeftModel.from_pretrained(base_model, settings.MODEL_PATH)
        self.model.eval()
        print("model loaded successfully")
        print(f"Model device: {next(self.model.parameters()).device}")
    
    def generate_analysis(self, prompt: str) -> str:
        """Generate analysis using the model"""
        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt", 
            truncation=True, 
            max_length=settings.MAX_INPUT_LENGTH
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=settings.MAX_NEW_TOKENS,
                temperature=settings.TEMPERATURE,
                do_sample=True,
                top_p=settings.TOP_P,
                pad_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=settings.REPETITION_PENALTY,
                no_repeat_ngram_size=settings.NO_REPEAT_NGRAM_SIZE
            )
        
        response = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        return response


model_service = ModelService()