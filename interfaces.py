from abc import ABC, abstractmethod
import torch
from PIL import Image

class FeatureExtractor(ABC):
    """
    Abstract Base Class acting as an interface for all data streams.
    Every stream extractor must implement the extract_features method.
    """
    
    @abstractmethod
    def extract_features(self, image: Image.Image, **kwargs) -> torch.Tensor:
        """
        Processes an input image and extracts a high-dimensional feature tensor.
        
        Args:
            image: The input PIL Image.
            
        Returns:
            A torch.Tensor containing the extracted embedding.
        """
        pass