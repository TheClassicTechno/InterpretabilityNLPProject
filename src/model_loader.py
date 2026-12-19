import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Hugging Face Hub commits pinned for runs that record their revision.
# Qwen2.5-1.5B-Instruct: main as of 2026-12-03; it reproduces the saved
# copying baseline in qwen2.5-1.5b-instruct_meanablation_results.json
# (0.990 exact match, mean log-prob within 3e-8 of the saved value).
PINNED_REVISIONS = {
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}


class ModelLoader:
    """Load and manage a pretrained language model."""
    
    def __init__(self, model_name, device=None, revision=None):
        self.model_name = model_name
        self.revision = revision  # None: the Hub's default branch, as before
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None
    
    def load(self):
        """Load model and tokenizer."""
        print(f"Loading {self.model_name} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, revision=self.revision)
        
        if self.device == "cuda":
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                revision=self.revision,
                dtype=torch.float16,
                device_map="auto",
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                revision=self.revision,
                dtype=torch.float32,
            )
            self.model = self.model.to(self.device)
        
        self.model.eval()
        return self
    
    def get_model(self):
        """Return the loaded model."""
        return self.model
    
    def get_tokenizer(self):
        """Return the tokenizer."""
        return self.tokenizer
    
    def get_device(self):
        """Return the device."""
        return self.device
