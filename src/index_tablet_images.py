import os
import json
import base64
import google.generativeai as genai
from PIL import Image
import io

API_KEY = "AIzaSyC6wmVVsG8RFovOyKt64LPrJ2qDdTKDTo4"
IMG_DIR = r"C:\Users\muzam\.cache\kagglehub\datasets\nitesh31mishra\medicine-tablet-pack-image-dataset\versions\1\Medicine_data"
OUTPUT_JSON = "C:/Users/muzam/Desktop/PharmaTrackor/data/gold/tablet_gallery.json"
TARGET_DIR = "C:/Users/muzam/Desktop/PharmaTrackor/assets/gallery"

def index_gallery(limit=10):
    genai.configure(api_key=API_KEY)
    model = genai.GenerativeModel('gemini-1.5-flash')
    
    os.makedirs(TARGET_DIR, exist_ok=True)
    
    gallery = []
    files = [f for f in os.listdir(IMG_DIR) if f.endswith('.jpg')][:limit]
    
    print(f"🖼️ Indexing {len(files)} tablet images...")
    
    for filename in files:
        src_path = os.path.join(IMG_DIR, filename)
        dest_path = os.path.join(TARGET_DIR, filename)
        
        # Copy to workspace
        import shutil
        shutil.copy(src_path, dest_path)
        
        # Describe with Gemini
        img = Image.open(src_path)
        prompt = "Identify this medicine tablet pack. Return only the Medicine Name and a 1-sentence description."
        response = model.generate_content([prompt, img])
        desc = response.text.strip()
        
        gallery.append({
            'filename': filename,
            'description': desc,
            'local_path': f"assets/gallery/{filename}"
        })
        print(f"✅ Indexed {filename}: {desc[:50]}...")
        
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(gallery, f)
    print(f"🚀 Gallery of {len(gallery)} tablets ready at {OUTPUT_JSON}")

if __name__ == "__main__":
    index_gallery()
