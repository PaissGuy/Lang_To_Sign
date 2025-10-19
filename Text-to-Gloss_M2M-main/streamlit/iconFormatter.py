# convert_icon.py
from PIL import Image
import os

# Convert PNG to ICO format (required for Streamlit page icon)
def convert_png_to_ico(png_path, ico_path=None):
    if ico_path is None:
        ico_path = os.path.splitext(png_path)[0] + '.ico'
    
    img = Image.open(png_path)
    img.save(ico_path, format='ICO')
    print(f"Converted {png_path} to {ico_path}")
    return ico_path

# Example usage:
if __name__ == "__main__":
    convert_png_to_ico("ASL.png")