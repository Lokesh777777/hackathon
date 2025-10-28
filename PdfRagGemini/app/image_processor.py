from typing import List, Dict, Any
from google import genai
from google.genai import types
import config
import io
from PIL import Image


class ImageProcessor:
    """Process images from PDFs using Gemini vision capabilities."""
    
    def __init__(self):
        self.client = genai.Client(api_key=config.GEMINI_API_KEY)
        self.vision_model = "gemini-2.5-flash"
    
    def describe_image(self, image_bytes: bytes) -> str:
        """Generate text description of image using Gemini vision."""
        try:
            image = Image.open(io.BytesIO(image_bytes))
            
            if image.mode == 'RGBA':
                image = image.convert('RGB')
            
            img_byte_arr = io.BytesIO()
            image.save(img_byte_arr, format='JPEG')
            img_byte_arr = img_byte_arr.getvalue()
            
            response = self.client.models.generate_content(
                model=self.vision_model,
                contents=[
                    types.Part.from_bytes(
                        data=img_byte_arr,
                        mime_type="image/jpeg",
                    ),
                    "Describe this image from a PDF document in detail. " +
                    "Focus on text content, charts, diagrams, and key visual elements. " +
                    "Be concise but comprehensive.",
                ],
            )
            
            return response.text if response.text else ""
        except Exception as e:
            print(f"Error describing image: {e}")
            return "[Image could not be processed]"
    
    def extract_images_from_page(self, page) -> List[Dict[str, Any]]:
        """Extract and describe images from a PDF page."""
        image_descriptions = []
        
        try:
            if hasattr(page, 'images') and page.images:
                for i, img in enumerate(page.images):
                    try:
                        img_bytes = img.data if hasattr(img, 'data') else None
                        if img_bytes:
                            description = self.describe_image(img_bytes)
                            if description:
                                image_descriptions.append({
                                    "index": i,
                                    "description": description
                                })
                    except Exception as e:
                        print(f"Error processing image {i}: {e}")
        except Exception as e:
            print(f"Error extracting images: {e}")
        
        return image_descriptions
